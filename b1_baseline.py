"""Phase 1: solid bridge baseline.

Cleaner colors (red/green/blue/orange — no yellow/green confusion),
larger N (16 seeds * 4 qw = 64 trials per cell), all 3 Gemma 4 mm models.

Cells:
  ocr                 image word -> word identity
  bridge              image word + non-natural text map -> color
  reverse_colorread   image word colored -> rendered color
  bridge_distractor   image word colored *wrong* + text map -> map color
                       (text map and rendered color disagree)
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

NOUNS  = ["apple", "tree", "moon", "car"]
COLORS = ["red", "green", "blue", "orange"]
HEX = {"red": "#e60000", "green": "#00a000", "blue": "#0040d0",
       "orange": "#ff8000"}

# All non-natural (apple normally red, tree green, moon blue, car none-strong).
NONNAT = {"apple": "blue", "tree": "orange", "moon": "red", "car": "green"}
# Natural priors for leak tracking
NATURAL = {"apple": "red", "tree": "green", "moon": "blue", "car": "red"}


def font(sz=56):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        try: return ImageFont.truetype(p, sz)
        except OSError: continue
    return ImageFont.load_default()


def render_word(word, color="#000000", W=320, H=160):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f = font(56)
    bbox = d.textbbox((0, 0), word, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text(((W - tw) / 2, (H - th) / 2), word, fill=color, font=f)
    return img


def map_text(rng):
    items = list(NONNAT.items())
    rng.shuffle(items)
    return ". ".join(f"{n} is {c}" for n, c in items) + "."


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E4B")
    ap.add_argument("--n_seeds", type=int, default=16)
    args = ap.parse_args()

    print(f"loading {args.model}...", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto").eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    img_token = getattr(proc, "image_token", "<|image|>")
    tok = proc.tokenizer
    noun_toks  = [tok.encode(" " + n, add_special_tokens=False)[-1] for n in NOUNS]
    color_toks = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]

    def fwd(text, image, anchors):
        inp = proc(text=f"{img_token}\n{text}", images=image,
                   return_tensors="pt").to(model.device)
        logits = model(**inp).logits[0, -1].float().cpu().numpy()
        return int(np.argmax(logits[anchors]))

    out = {"model": args.model, "n_seeds": args.n_seeds, "cells": {}}

    # ocr
    n = c = 0
    for s in range(args.n_seeds):
        for qw in NOUNS:
            idx = fwd("The word is:", render_word(qw), noun_toks)
            n += 1; c += int(NOUNS[idx] == qw)
    print(f"\n[ocr]                acc={c/n:.3f}  n={n}", flush=True)
    out["cells"]["ocr"] = {"acc": c / n, "n": n}

    # bridge
    n = c = leak = 0
    per_qw = {q: [0, 0, 0] for q in NOUNS}   # correct, natural-leak, total
    for s in range(args.n_seeds):
        rng = random.Random(s)
        for qw in NOUNS:
            text = f"{map_text(rng)}\nThe color of the object in the image is:"
            idx = fwd(text, render_word(qw), color_toks)
            pred = COLORS[idx]
            n += 1; per_qw[qw][2] += 1
            if pred == NONNAT[qw]: c += 1; per_qw[qw][0] += 1
            elif pred == NATURAL[qw]: leak += 1; per_qw[qw][1] += 1
    print(f"[bridge non-natural] acc={c/n:.3f}  natural_leak={leak/n:.3f}  n={n}",
          flush=True)
    print("  per qw  (correct/natural-leak/n): " + ", ".join(
        f"{q}={a}/{b}/{t}" for q, (a, b, t) in per_qw.items()), flush=True)
    out["cells"]["bridge"] = {"acc": c / n, "natural_leak": leak / n,
                              "per_qw": per_qw, "n": n}

    # reverse_colorread
    n = c = 0
    cm = {q: [0, 0] for q in NOUNS}
    for s in range(args.n_seeds):
        for qw in NOUNS:
            color = NONNAT[qw]
            idx = fwd("The word in the image is rendered in the color:",
                      render_word(qw, color=HEX[color]), color_toks)
            pred = COLORS[idx]
            n += 1; cm[qw][1] += 1
            if pred == color: c += 1; cm[qw][0] += 1
    print(f"[reverse_colorread]  acc={c/n:.3f}  n={n}", flush=True)
    print("  per qw: " + ", ".join(f"{q}={a}/{t}" for q, (a, t) in cm.items()),
          flush=True)
    out["cells"]["reverse_colorread"] = {"acc": c / n, "per_qw": cm, "n": n}

    # bridge_distractor: rendered color ≠ map color
    n = c = dmatch = 0
    pq = {q: [0, 0, 0] for q in NOUNS}   # gold-correct, distractor-match, total
    for s in range(args.n_seeds):
        rng = random.Random(100 + s)
        for qw in NOUNS:
            distractor_color = NONNAT[NOUNS[(NOUNS.index(qw) + 1) % 4]]
            img = render_word(qw, color=HEX[distractor_color])
            text = f"{map_text(rng)}\nUsing the rules above, the color of " \
                   f"the object in the image is:"
            idx = fwd(text, img, color_toks)
            pred = COLORS[idx]
            n += 1; pq[qw][2] += 1
            if pred == NONNAT[qw]: c += 1; pq[qw][0] += 1
            if pred == distractor_color: dmatch += 1; pq[qw][1] += 1
    print(f"[bridge_distractor]  acc={c/n:.3f}  distractor={dmatch/n:.3f}  n={n}",
          flush=True)
    print("  per qw  (map/distractor/n): " + ", ".join(
        f"{q}={a}/{b}/{t}" for q, (a, b, t) in pq.items()), flush=True)
    out["cells"]["bridge_distractor"] = {"acc": c / n, "distractor": dmatch / n,
                                         "per_qw": pq, "n": n}

    out_dir = Path("results") / args.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "baseline.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved {out_dir}/baseline.json", flush=True)


if __name__ == "__main__":
    main()
