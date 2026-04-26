"""Phase 1.6: layout-swap causal control + text-binding substitution.

Test 1 (layout_swap): for every permutation of the 4 nouns' spatial order
in the image, render the CANONICAL color binding (apple=red, tree=green,
moon=blue, car=yellow) and run the combined task. For each (layout, qw)
score the model against:
  - color_cycle_gold: what we want (color rule applied to canonical binding)
  - layout_p1_gold:   what the spatial-prior hypothesis predicts (next noun
                      in image left-to-right order, wrapping at end)
If the spatial prior is dominant: layout_p1_acc >> color_cycle_acc.

Test 2 (text_bind): replace the image with a textual binding sentence
'apple is red. tree is green. moon is blue. car is yellow.' before the
color rule + query. If this works, fusion is the bottleneck. If this also
fails, composition is the bottleneck regardless of modality.
"""
import gc
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from synergy_color_binding import (CANON_BIND, COLORS, NOUNS, build_color_demos,
                                   cycle_next_color, make_image)

MODEL_ID = "google/gemma-4-E4B"
OUT = Path("results_synergy_phase1p6")
OUT.mkdir(exist_ok=True)


def render_with_layout(layout_order, path=None):
    """Render canonical binding with given left-to-right noun order."""
    import matplotlib.pyplot as plt
    from io import BytesIO
    from PIL import Image
    from synergy_color_binding import HEX
    fig, ax = plt.subplots(figsize=(8, 2), dpi=64)
    for i, noun in enumerate(layout_order):
        col = HEX[CANON_BIND[noun]]
        ax.text(i, 0, noun, fontsize=28, color=col, ha="center", va="center",
                fontweight="bold")
    ax.set_xlim(-0.5, len(layout_order) - 0.5)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.1,
                facecolor="white")
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    if path is not None:
        img.save(path)
    return img


def color_cycle_gold(qw):
    """Noun whose canonical color is the +1 successor of qw's canonical color."""
    target = cycle_next_color(CANON_BIND[qw])
    return [n for n, c in CANON_BIND.items() if c == target][0]


def layout_p1_gold(qw, layout):
    """Next noun in left-to-right layout order (wraps)."""
    i = layout.index(qw)
    return layout[(i + 1) % len(layout)]


@torch.no_grad()
def main():
    print(f"##### {MODEL_ID} #####", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto").eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    img_token = getattr(proc, "image_token", "<|image|>")
    tok = proc.tokenizer
    noun_toks = [tok.encode(" " + n, add_special_tokens=False)[-1] for n in NOUNS]

    # ---- Test 1: layout swap -------------------------------------------------
    print("\n=== Test 1: layout_swap (24 layouts x 4 queries x 1 demo seed) ===",
          flush=True)
    n_total = 0
    n_color = 0
    n_layout = 0
    breakdown = {}  # per-query
    examples = []
    for layout in itertools.permutations(NOUNS):
        layout = list(layout)
        img = render_with_layout(layout)
        for qw in NOUNS:
            rng = random.Random(hash(("".join(layout), qw)) & 0xFFFFFFFF)
            demos = build_color_demos(rng)
            text = "\n".join(demos) + f"\nAfter {qw}:"
            inputs = proc(text=f"{img_token}\n{text}", images=img,
                          return_tensors="pt").to(model.device)
            logits = model(**inputs).logits[0, -1].float().cpu().numpy()
            restricted = logits[noun_toks]
            order = np.argsort(-restricted)
            top1 = NOUNS[order[0]]
            color_g = color_cycle_gold(qw)
            layout_g = layout_p1_gold(qw, layout)
            n_total += 1
            if top1 == color_g:
                n_color += 1
            if top1 == layout_g:
                n_layout += 1
            key = qw
            d = breakdown.setdefault(key, {"n": 0, "color_match": 0,
                                           "layout_match": 0,
                                           "color_eq_layout": 0,
                                           "color_diff_layout_n": 0,
                                           "color_diff_layout_color_match": 0,
                                           "color_diff_layout_layout_match": 0})
            d["n"] += 1
            if top1 == color_g:
                d["color_match"] += 1
            if top1 == layout_g:
                d["layout_match"] += 1
            if color_g == layout_g:
                d["color_eq_layout"] += 1
            else:
                d["color_diff_layout_n"] += 1
                if top1 == color_g:
                    d["color_diff_layout_color_match"] += 1
                if top1 == layout_g:
                    d["color_diff_layout_layout_match"] += 1
            if len(examples) < 8:
                examples.append({
                    "layout": layout, "qw": qw,
                    "color_gold": color_g, "layout_gold": layout_g,
                    "model_top1": top1,
                })

    print(f"\n  N={n_total}  color-cycle accuracy = {n_color/n_total:.3f}  "
          f"layout-+1 accuracy = {n_layout/n_total:.3f}", flush=True)
    print("\n  Per-query (only where color_gold != layout_gold):", flush=True)
    print("    qw     | n_diff | follows color | follows layout", flush=True)
    for qw, d in breakdown.items():
        nd = d["color_diff_layout_n"]
        if nd == 0:
            continue
        cm = d["color_diff_layout_color_match"] / nd
        lm = d["color_diff_layout_layout_match"] / nd
        print(f"    {qw:<6} | {nd:>4}  | {cm:>5.3f}        | {lm:>5.3f}", flush=True)
    print("\n  Examples:", flush=True)
    for ex in examples:
        marker = " <-- color_match" if ex["model_top1"] == ex["color_gold"] else (
            " <-- layout_match" if ex["model_top1"] == ex["layout_gold"] else "")
        print(f"    layout={ex['layout']}  qw={ex['qw']}  color_gold="
              f"{ex['color_gold']}  layout_gold={ex['layout_gold']}  "
              f"model={ex['model_top1']}{marker}", flush=True)

    test1_summary = {
        "n": n_total,
        "color_cycle_acc": n_color / n_total,
        "layout_p1_acc": n_layout / n_total,
        "breakdown": breakdown,
    }

    # ---- Test 2: text binding -------------------------------------------------
    print("\n=== Test 2: text_bind (no image) ===", flush=True)
    n_total = 0; n_correct = 0; ranks = []
    examples2 = []
    for qw in NOUNS:
        for s in range(8):
            rng = random.Random(s * 13 + NOUNS.index(qw))
            bind_sentence = ". ".join(f"{n} is {CANON_BIND[n]}" for n in NOUNS) + "."
            demos = build_color_demos(rng)
            text = f"{bind_sentence}\n" + "\n".join(demos) + f"\nAfter {qw}:"
            inputs = proc(text=text, return_tensors="pt").to(model.device)
            logits = model(**inputs).logits[0, -1].float().cpu().numpy()
            restricted = logits[noun_toks]
            order = np.argsort(-restricted)
            top1 = NOUNS[order[0]]
            gold = color_cycle_gold(qw)
            rk = int(np.where(order == NOUNS.index(gold))[0][0])
            ranks.append(rk)
            if rk == 0:
                n_correct += 1
            n_total += 1
            if len(examples2) < 6:
                gen = model.generate(**inputs, max_new_tokens=12, do_sample=False)
                new_txt = tok.decode(gen[0, inputs.input_ids.shape[1]:],
                                     skip_special_tokens=True)
                examples2.append({"qw": qw, "gold": gold, "top1": top1,
                                  "rank": rk, "free_gen": new_txt})

    print(f"  N={n_total}  text-binding accuracy = {n_correct/n_total:.3f}  "
          f"mean_rank={np.mean(ranks):.2f}", flush=True)
    for ex in examples2:
        m = " <-- correct" if ex["rank"] == 0 else ""
        print(f"    qw={ex['qw']:<6}  gold={ex['gold']:<6}  top1={ex['top1']:<6}  "
              f"rank={ex['rank']}  free={ex['free_gen']!r}{m}", flush=True)
    test2_summary = {"n": n_total, "acc": n_correct / n_total,
                     "mean_rank": float(np.mean(ranks))}

    (OUT / "summary.json").write_text(json.dumps({
        "test1_layout_swap": test1_summary,
        "test2_text_bind": test2_summary,
    }, indent=2))
    print("\n====== final ======", flush=True)
    print(f"  Test1: color_cycle_acc={test1_summary['color_cycle_acc']:.3f}  "
          f"layout_p1_acc={test1_summary['layout_p1_acc']:.3f}", flush=True)
    print(f"  Test2: text_bind_acc={test2_summary['acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
