"""Phase 1: synergistic text+image cyclic ICL via color-binding.

Task. 4 single-token nouns rendered in 4 distinct colors in an image, in a
row (non-cyclic order). Text demos give a +1 cycle in color names only.
Query `After {noun}:` requires:
  noun -> (image) color -> (text rule) +1 color -> (image) noun .

Five cells per model:
  (a) text_only_color    : text rule + 'After {color}:'   -> color
      Sanity: cyclic ICL on colors works.
  (b) text_only_noun     : text rule + 'After {noun}:'    -> noun
      No binding info -> expect chance.
  (c) image_only_noun    : image + 'After {noun}:'        -> noun
      No rule -> expect chance.
  (d) combined           : image + text rule + 'After {noun}:'
      Synergy test.
  (e) combined_shuffled  : image with permuted color binding + text rule
                           + 'After {noun}:'.
      Image binding wrong -> answer should follow the SHUFFLED binding,
      not the canonical one. Causal control.
"""
import argparse
import gc
import json
import random
import time
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

NOUNS  = ["apple", "tree", "moon", "car"]
COLORS = ["red", "green", "blue", "yellow"]
HEX = {"red": "#d62728", "green": "#2ca02c", "blue": "#1f77b4", "yellow": "#bcbd22"}

# canonical noun->color binding
CANON_BIND = dict(zip(NOUNS, COLORS))   # apple=red, tree=green, moon=blue, car=yellow

N_SEEDS_PER_QW = 5


def make_image(binding, layout_seed=0, size=512, path=None):
    """Render the 4 nouns, each in its bound color, in a horizontal row.

    Layout order is independent of the cyclic order of colors so the image
    cannot leak the +1 topology by spatial position.
    """
    rng = random.Random(layout_seed)
    order = list(NOUNS)
    rng.shuffle(order)
    fig, ax = plt.subplots(figsize=(8, 2), dpi=size // 8)
    for i, noun in enumerate(order):
        col = HEX[binding[noun]]
        ax.text(i, 0, noun, fontsize=28, color=col, ha="center", va="center",
                fontweight="bold")
    ax.set_xlim(-0.5, len(order) - 0.5)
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


def build_color_demos(rng):
    """Return shuffled list of 'Next after C: D' demos that close the +1 cycle."""
    demos = [f"Next after {COLORS[i]}: {COLORS[(i + 1) % 4]}" for i in range(4)]
    rng.shuffle(demos)
    return demos


def cycle_next_color(c):
    return COLORS[(COLORS.index(c) + 1) % 4]


def shuffled_binding(rng):
    """A noun->color permutation that is a derangement vs CANON_BIND."""
    while True:
        perm = COLORS.copy()
        rng.shuffle(perm)
        b = dict(zip(NOUNS, perm))
        if all(b[n] != CANON_BIND[n] for n in NOUNS):
            return b


@torch.no_grad()
def eval_model(model_id, out_dir):
    print(f"\n##### {model_id} #####", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()
    print(f"  loaded in {time.time()-t0:.1f}s", flush=True)

    img_token = getattr(proc, "image_token", "<|image|>")
    tok = proc.tokenizer
    color_toks = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]
    noun_toks  = [tok.encode(" " + n, add_special_tokens=False)[-1] for n in NOUNS]

    canon_img = make_image(CANON_BIND, layout_seed=0,
                           path=out_dir / "image_canonical.png")

    results = {}

    def score(cell_name, fn_build_input, gold_fn, anchors):
        """fn_build_input(qw, seed) -> (text, image_or_None).
        gold_fn(qw, image_binding) -> gold token-string (color or noun).
        anchors: list of token IDs over which we restrict argmax."""
        n_correct = 0
        ranks = []
        leak_to_qw = 0   # how often the model emits the query word itself
        for qw_idx, qw in enumerate(NOUNS if cell_name != "text_only_color" else COLORS):
            for s in range(N_SEEDS_PER_QW):
                text, img, bind = fn_build_input(qw, s)
                gold = gold_fn(qw, bind)
                gold_local = anchors.index(tok.encode(" " + gold,
                                                     add_special_tokens=False)[-1])
                qw_token = tok.encode(" " + qw, add_special_tokens=False)[-1]
                if img is not None:
                    text_in = f"{img_token}\n{text}"
                    inputs = proc(text=text_in, images=img,
                                  return_tensors="pt").to(model.device)
                else:
                    inputs = proc(text=text, return_tensors="pt").to(model.device)
                logits = model(**inputs).logits[0, -1].float().cpu().numpy()
                restricted = logits[anchors]
                order = np.argsort(-restricted)
                if order[0] == gold_local:
                    n_correct += 1
                ranks.append(int(np.where(order == gold_local)[0][0]))
                if qw_token in anchors and order[0] == anchors.index(qw_token):
                    leak_to_qw += 1
        n = len(ranks)
        results[cell_name] = {
            "top1": n_correct / n,
            "mean_rank": float(np.mean(ranks)),
            "n": n,
            "self_loop_rate": leak_to_qw / n,
        }
        print(f"  {cell_name:<22} top1={n_correct/n:.3f}  mr={np.mean(ranks):.2f}  "
              f"n={n}  self={leak_to_qw}/{n}", flush=True)

    # (a) text_only_color: query is a color, answer is a color. No image.
    def build_a(qw, s):
        rng = random.Random(1000 + s * 7 + COLORS.index(qw))
        demos = build_color_demos(rng)
        return "\n".join(demos) + f"\nAfter {qw}:", None, CANON_BIND
    score("text_only_color", build_a,
          gold_fn=lambda qw, b: cycle_next_color(qw),
          anchors=color_toks)

    # (b) text_only_noun: rule given but no binding. Answer should be at chance.
    def build_b(qw, s):
        rng = random.Random(2000 + s * 7 + NOUNS.index(qw))
        demos = build_color_demos(rng)
        return "\n".join(demos) + f"\nAfter {qw}:", None, CANON_BIND
    def gold_b(qw, b):
        # canonical gold if model could solve: b[qw] -> next color -> noun whose color is that
        c = b[qw]
        nxt = cycle_next_color(c)
        for n, col in b.items():
            if col == nxt:
                return n
        return NOUNS[0]
    score("text_only_noun", build_b, gold_fn=gold_b, anchors=noun_toks)

    # (c) image_only_noun: image + query, no rule. Answer at chance.
    def build_c(qw, s):
        return f"After {qw}:", canon_img, CANON_BIND
    score("image_only_noun", build_c, gold_fn=gold_b, anchors=noun_toks)

    # (d) combined: image + rule + noun query.
    def build_d(qw, s):
        rng = random.Random(3000 + s * 7 + NOUNS.index(qw))
        demos = build_color_demos(rng)
        return "\n".join(demos) + f"\nAfter {qw}:", canon_img, CANON_BIND
    score("combined", build_d, gold_fn=gold_b, anchors=noun_toks)

    # (e) combined_shuffled: image binding is a derangement; gold follows shuffled bind.
    def build_e(qw, s):
        rng = random.Random(4000 + s * 7 + NOUNS.index(qw))
        bind = shuffled_binding(rng)
        img = make_image(bind, layout_seed=s,
                         path=out_dir / f"image_shuf_{s}_{qw}.png")
        demos = build_color_demos(rng)
        return "\n".join(demos) + f"\nAfter {qw}:", img, bind
    score("combined_shuffled", build_e, gold_fn=gold_b, anchors=noun_toks)

    # (f) extra: combined but score against CANONICAL gold (what answer would be if
    # model ignored the shuffled image and used canonical binding from training prior)
    def build_f(qw, s):
        rng = random.Random(4000 + s * 7 + NOUNS.index(qw))
        bind = shuffled_binding(rng)
        img = make_image(bind, layout_seed=s,
                         path=out_dir / f"image_shuf_canon_{s}_{qw}.png")
        demos = build_color_demos(rng)
        return "\n".join(demos) + f"\nAfter {qw}:", img, CANON_BIND  # gold uses canon
    score("combined_shuf_vs_canon_gold", build_f, gold_fn=gold_b, anchors=noun_toks)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{model_id.replace('/', '_')}.json").write_text(
        json.dumps({"model": model_id, "cells": results}, indent=2))

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["google/gemma-4-E4B", "google/gemma-4-E4B-it",
                             "google/gemma-4-E2B"])
    args = ap.parse_args()

    out = Path("results_synergy_phase1")
    out.mkdir(exist_ok=True)
    summary = {}
    for mid in args.models:
        try:
            summary[mid] = eval_model(mid, out)
            (out / "_summary.json").write_text(json.dumps(summary, indent=2))
        except Exception as e:
            print(f"  FAILED {mid}: {type(e).__name__}: {e}", flush=True)
            summary[mid] = {"error": str(e)}
            gc.collect(); torch.cuda.empty_cache()

    print("\n====== SUMMARY (chance for color-cell=0.25, noun-cell=0.25) ======",
          flush=True)
    for mid, res in summary.items():
        if "error" in res:
            print(f"{mid}: ERROR {res['error'][:120]}")
            continue
        print(f"\n{mid}")
        for cell, v in res.items():
            print(f"  {cell:<28} top1={v['top1']:.3f} mr={v['mean_rank']:.2f} "
                  f"self_loop={v['self_loop_rate']:.2f} n={v['n']}")


if __name__ == "__main__":
    main()
