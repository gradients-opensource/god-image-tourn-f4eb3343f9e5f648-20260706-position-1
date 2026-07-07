"""
Single-pass caption builder.

The training datasets are synthetic: each image ships with a rich source prompt in
its .txt file, and the validator's eval prompts derive from those source prompts.
So the source prompt is the highest-value caption signal. We keep it VERBATIM and,
only when there is room left under the text-encoder truncation window (75 tokens for
SDXL/CLIP, 220 for Flux/T5), append one short visual tail from a SINGLE VLM pass.
A long concatenated description (or a second BLIP-2 model) just pushes the source
prompt out of the window and drifts the learned prior away from the eval prompts.
"""

import os
import gc
import traceback
from pathlib import Path


# Visual attributes a short tail should surface per category, used only when there
# is token budget left after the verbatim source prompt (or for the rare image that
# arrives with no source prompt at all).
_CATEGORY_TAIL_CUES = {
    "person": "expression, hair, clothing and colors, setting, lighting, shot framing",
    "style": "rendering style, dominant palette, texture and technique, lighting, mood",
    "logo": "mark type, exact brand text in quotes, typography, palette, layout, treatment",
    "social": "format, every visible headline and call-to-action in quotes, hierarchy, palette",
    "design": "screen purpose, visible labels and buttons in quotes, layout pattern, icons, palette",
    "product": "product type, materials and finish, colorway, signature details, angle, lighting, staging",
}
_FALLBACK_CATEGORY = "style"


def _caption_mode(category: str | None = None) -> str:
    """Caption build strategy.
      inc      : one VLM rewrite per image that folds the source prompt in
                 organically (caption REPLACED). Real-eval showed this beats the
                 verbatim+tail build on STYLE content (dc5ef531 0.13906->0.13770,
                 fd1790a4 0.03534->0.03509), so it is the DEFAULT for the style
                 aesthetic category only.
      tail     : verbatim source + short budget-fitted VLM tail. DEFAULT for person
                 and the text-heavy categories (logo/social/design) and product,
                 where the source prompt (incl. the trigger and the validator's own
                 token distribution) must survive verbatim at the FRONT. On person
                 specifically, a full inc-rewrite drops that distribution and can
                 dilute the trigger -> it lost us the mann-e person task (rank 12);
                 all four repos that beat us there kept the source verbatim and only
                 APPENDED expression/clothing/setting detail. tail does exactly that.
      verbatim : source prompts untouched, no VLM.
    ZAYDEN_CAPTION_TAIL overrides: 0/off->verbatim, inc->inc, anything else->tail."""
    v = os.getenv("ZAYDEN_CAPTION_TAIL", "").strip().lower()
    if v in {"0", "false", "no", "off"}:
        return "verbatim"
    if v in {"inc", "incorporate", "rewrite"}:
        return "inc"
    if v in {"1", "tail", "true", "yes", "on"}:
        return "tail"
    # no override -> route by category. Only style takes the rewrite; person joins
    # the source-verbatim + appended-tail path (see docstring).
    cat = (category or "").lower().strip()
    return "inc" if cat == "style" else "tail"


def _tail_enabled(category=None) -> bool:
    return _caption_mode(category) != "verbatim"


_INC_FOCUS = {
    "person": "their emotion or expression, their clothing, and the background setting",
    "product": "the product's materials, finish and signature details, and the scene around it",
}
_INC_FOCUS_DEFAULT = ("the distinctive visual characteristics of this style — specific visual "
                      "elements, textures, colors, and techniques")


def _inc_prompt(category: str, original: str) -> str:
    focus = _INC_FOCUS.get((category or "").lower().strip(), _INC_FOCUS_DEFAULT)
    return (
        f'USER: <image>\nThe original caption is: "{original}". Study this image and write one '
        f"improved, highly detailed training caption grounded in what is visibly present. "
        f"Make sure to cover {focus}, and weave the original caption in naturally. "
        f"Reply with the caption text only.\nASSISTANT:"
    )


def _est_tokens(text: str) -> int:
    """Conservative CLIP/T5 sub-word count proxy (offline, no tokenizer load)."""
    if not text:
        return 0
    return round(len(text.split()) * 1.35) + text.count(",")


def _resolve_cue(category: str) -> str:
    return _CATEGORY_TAIL_CUES.get((category or "").lower().strip(),
                                   _CATEGORY_TAIL_CUES[_FALLBACK_CATEGORY])


def _tail_prompt(category: str, original: str, tail_words: int) -> str:
    return (
        f'USER: <image>\nThis image already has the caption: "{original}". '
        f"In at most {tail_words} words, add ONLY concrete visual details that are clearly "
        f"present but missing from that caption ({_resolve_cue(category)}). "
        f"Reply with a short comma-separated tag phrase only — no restatement, no preamble.\nASSISTANT:"
    )


def _full_prompt(category: str, word_budget: int) -> str:
    return (
        f"USER: <image>\nWrite one dense training caption describing only what is visibly "
        f"present in this image ({_resolve_cue(category)}). At most {word_budget} words, "
        f"comma-separated, no preamble.\nASSISTANT:"
    )


def auto_caption_dataset(dataset_dir: str, category: str = "style",
                         trigger_word: str | None = None, token_budget: int = 75):
    """Keep each source prompt verbatim; append a short budget-fitted tail only when
    there is room. `token_budget` is the text-encoder truncation window (75 SDXL, 220 Flux).
    Set ZAYDEN_CAPTION_TAIL=0 to keep source prompts verbatim with no VLM tail."""
    print(f"--- Caption build (single-pass, budget={token_budget}, category={category}, "
          f"trigger={trigger_word or 'none'}, mode={_caption_mode(category)}) for {dataset_dir} ---", flush=True)

    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    images = []
    for root, _, files in os.walk(dataset_dir):
        for f in files:
            p = Path(os.path.join(root, f))
            if p.suffix.lower() in image_extensions:
                images.append(p)
    if not images:
        print("No images found; skipping captioning.", flush=True)
        return
    print(f"Found {len(images)} images to caption.", flush=True)

    def _read_original(p):
        t = p.with_suffix('.txt')
        if t.exists():
            try:
                return open(t, encoding="utf-8").read().strip()
            except Exception:
                return ""
        return ""

    def _apply_trigger(cap):
        if trigger_word:
            tw = trigger_word.strip()
            if tw and tw.lower() not in (cap or "").lower():
                return f"{tw}, {cap}" if cap else tw
        return cap

    def _write(p, cap):
        with open(p.with_suffix('.txt'), "w", encoding="utf-8") as fh:
            fh.write(cap)

    # Decide per image: keep the source prompt verbatim, append a tail when there is
    # budget room, rewrite-with-incorporation, or generate fresh when no source.
    cmode = _caption_mode(category)
    plan = []  # (path, original, mode, tail_words)
    for p in images:
        original = _read_original(p)
        ot = _est_tokens(original)
        if cmode == "verbatim":
            plan.append((p, original, "verbatim", 0))
        elif not original:
            plan.append((p, original, "full", max(8, round(token_budget / 1.6))))
        elif cmode == "inc":
            plan.append((p, original, "inc", 0))
        elif ot < token_budget - 12:
            room = token_budget - ot - 4
            tail_max = max(0, min(64, round(48 * (1 - min(ot / token_budget, 1)))))
            tail_words = max(0, round(min(room, tail_max) / 1.35))
            plan.append((p, original, "tail" if tail_words >= 3 else "verbatim", tail_words))
        else:
            plan.append((p, original, "verbatim", 0))

    if not any(m in ("tail", "full", "inc") for _, _, m, _ in plan):
        for p, original, _, _ in plan:
            _write(p, _apply_trigger(original))
        print("All source prompts fill the budget; kept verbatim (no VLM pass).", flush=True)
        return

    try:
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        from PIL import Image
        import torch
    except ImportError as e:
        print(f"VLM deps missing ({e}); writing source prompts verbatim.", flush=True)
        for p, original, _, _ in plan:
            _write(p, _apply_trigger(original))
        return

    local_dir = "/opt/models/llava"
    model = None
    processor = None
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"Loading LLaVA v1.5 7B from {local_dir}...", flush=True)
        processor = AutoProcessor.from_pretrained(local_dir, use_fast=False)
        model = LlavaForConditionalGeneration.from_pretrained(
            local_dir, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)
        model.eval()

        for p, original, mode, tail_words in plan:
            try:
                if mode == "verbatim":
                    _write(p, _apply_trigger(original))
                    continue
                if mode == "inc":
                    prompt = _inc_prompt(category, original)
                    max_new = 300
                elif mode == "full":
                    prompt = _full_prompt(category, tail_words)
                    max_new = max(16, tail_words * 2 + 8)
                else:
                    prompt = _tail_prompt(category, original, tail_words)
                    max_new = max(16, tail_words * 2 + 8)
                raw = Image.open(p).convert("RGB")
                inputs = processor(text=prompt, images=raw, return_tensors="pt").to(device, dtype)
                with torch.no_grad():
                    out_ids = model.generate(**inputs, max_new_tokens=max_new)
                out = processor.batch_decode(out_ids, skip_special_tokens=True,
                                             clean_up_tokenization_spaces=False)[0]
                piece = " ".join(out.split("ASSISTANT:")[-1].split())
                if mode == "tail" and tail_words > 0:
                    piece = " ".join(piece.split()[:tail_words]).strip(" ,;.")
                if mode in ("full", "inc"):
                    final = piece or original
                else:
                    final = f"{original}, {piece}" if piece else original
                _write(p, _apply_trigger(final))
            except Exception as e:
                print(f"Caption failed for {p.name}: {e}; keeping source prompt.", flush=True)
                _write(p, _apply_trigger(original))
    except Exception as e:
        print(f"VLM load/run error: {e}; writing source prompts verbatim.", flush=True)
        traceback.print_exc()
        for p, original, _, _ in plan:
            _write(p, _apply_trigger(original))
    finally:
        try:
            del model, processor
        except (NameError, UnboundLocalError):
            pass
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print("--- Caption build complete ---", flush=True)
