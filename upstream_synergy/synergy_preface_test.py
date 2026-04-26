"""Quick test: does a 'use all information' preface change the
spatial-cycle vs binding-cycle balance on the combined task?"""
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
                                   cycle_next_color)
from synergy_layout_and_textbind import (color_cycle_gold, layout_p1_gold,
                                          render_with_layout)

MODEL_ID = "google/gemma-4-E4B"

PREFACES = {
    "none": "",
    "use_all": "Use all information available, including the image, to answer.\n\n",
    "explicit": (
        "The image shows each word in its own color. The facts below state the "
        "color cycle. To answer the query: find the query word's color in the "
        "image, apply the rule to get the next color, then find the word with "
        "that color in the image.\n\n"
    ),
    "ignore_position": (
        "The image shows each word in a particular color. The spatial position "
        "of words in the image is irrelevant; only the color of each word "
        "matters. Use the color of the query word and the rule to find the "
        "answer.\n\n"
    ),
}


@torch.no_grad()
def main():
    print(f"loading {MODEL_ID}...", flush=True)
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto").eval()
    img_token = getattr(proc, "image_token", "<|image|>")
    tok = proc.tokenizer
    noun_toks = [tok.encode(" " + n, add_special_tokens=False)[-1] for n in NOUNS]

    out_dir = Path("results_synergy_preface")
    out_dir.mkdir(exist_ok=True)

    summary = {}
    for pname, ptext in PREFACES.items():
        print(f"\n=== preface = '{pname}' ===", flush=True)
        n_total = n_color = n_layout = 0
        per_qw = {q: {"n_diff": 0, "follows_color": 0, "follows_layout": 0}
                  for q in NOUNS}
        for layout in itertools.permutations(NOUNS):
            layout = list(layout)
            img = render_with_layout(layout)
            for qw in NOUNS:
                rng = random.Random(hash(("".join(layout), qw)) & 0xFFFFFFFF)
                demos = build_color_demos(rng)
                text = ptext + "\n".join(demos) + f"\nAfter {qw}:"
                inputs = proc(text=f"{img_token}\n{text}", images=img,
                              return_tensors="pt").to(model.device)
                logits = model(**inputs).logits[0, -1].float().cpu().numpy()
                top1 = NOUNS[int(np.argmax(logits[noun_toks]))]
                cg = color_cycle_gold(qw)
                lg = layout_p1_gold(qw, layout)
                n_total += 1
                if top1 == cg: n_color += 1
                if top1 == lg: n_layout += 1
                if cg != lg:
                    per_qw[qw]["n_diff"] += 1
                    if top1 == cg: per_qw[qw]["follows_color"] += 1
                    if top1 == lg: per_qw[qw]["follows_layout"] += 1

        print(f"  N={n_total}  color_cycle={n_color/n_total:.3f}  "
              f"layout_+1={n_layout/n_total:.3f}", flush=True)
        print(f"  on discriminating subset:", flush=True)
        for qw, d in per_qw.items():
            nd = d["n_diff"]
            if nd:
                print(f"    {qw:<6}  n={nd:>3}  color_match={d['follows_color']/nd:.3f}  "
                      f"layout_match={d['follows_layout']/nd:.3f}", flush=True)
        summary[pname] = {
            "n": n_total,
            "color_cycle_acc": n_color / n_total,
            "layout_p1_acc": n_layout / n_total,
            "per_qw": per_qw,
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== final ===", flush=True)
    for p, s in summary.items():
        print(f"  {p:<18}  color={s['color_cycle_acc']:.3f}  "
              f"layout={s['layout_p1_acc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
