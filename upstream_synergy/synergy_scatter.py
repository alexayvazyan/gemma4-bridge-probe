"""Kill the spatial cycle: scatter 4 nouns at random (x,y) so no
left-to-right reading order exists. Re-run combined task.

If color_cycle accuracy stays at chance: model has no binding circuit.
If it climbs above chance: spatial shortcut was suppressing the binding
route, and we now have a working binding circuit to mech-interp.

Spatial-shortcut sanity probes (in case the model picks a different
spatial cue):
  - left_most:    answer = noun with smallest x (regardless of qw)
  - nearest:      answer = noun nearest to qw in 2D
  - same_row:     answer = next noun to the right of qw (if approx
                  same row), else color_cycle gold

Outputs results_synergy_scatter/summary.json
"""
import argparse
import gc
import json
import random
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

from synergy_color_binding import (CANON_BIND, COLORS, HEX, NOUNS,
                                   build_color_demos, cycle_next_color)
from synergy_layout_and_textbind import color_cycle_gold

N_SEEDS = 30   # 30 random scatters x 4 qw = 120 trials


def scatter_positions(seed):
    """4 non-overlapping (x,y) in [0,5] x [0,3] with min-sep 1.4. Bounded retries."""
    rng = random.Random(seed)
    for _attempt in range(2000):
        pts = []
        ok = True
        for _ in range(4):
            placed = False
            for _try in range(200):
                x = rng.uniform(0.4, 4.6)
                y = rng.uniform(0.4, 2.6)
                if all((x - px) ** 2 + (y - py) ** 2 >= 1.4 ** 2 for px, py in pts):
                    pts.append((x, y)); placed = True; break
            if not placed:
                ok = False; break
        if ok:
            order = list(NOUNS)
            rng.shuffle(order)
            return dict(zip(order, pts))
    raise RuntimeError(f"scatter_positions: no valid layout for seed {seed}")


_FONT = None
def _font():
    global _FONT
    if _FONT is None:
        for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                  "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
            try:
                _FONT = ImageFont.truetype(p, 36)
                break
            except OSError:
                continue
        if _FONT is None:
            _FONT = ImageFont.load_default()
    return _FONT


def render_scattered(positions, path=None):
    """PIL-based: 5 'units' wide x 3 'units' tall, scaled to 512x307 px."""
    W, H = 512, 308
    UX = W / 5.0
    UY = H / 3.0
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    font = _font()
    for noun, (x, y) in positions.items():
        px = int(x * UX)
        py = int((3 - y) * UY)  # invert y so up is up
        # center the text
        bbox = draw.textbbox((0, 0), noun, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((px - tw / 2, py - th / 2), noun,
                  fill=HEX[CANON_BIND[noun]], font=font)
    if path is not None:
        img.save(path)
    return img


def left_most_gold(qw, positions):
    return min(positions.items(), key=lambda kv: kv[1][0])[0]


def top_most_gold(qw, positions):
    # higher y = lower in matplotlib display? we used origin lower; biggest y is on top.
    return max(positions.items(), key=lambda kv: kv[1][1])[0]


def nearest_gold(qw, positions):
    qx, qy = positions[qw]
    others = [(n, p) for n, p in positions.items() if n != qw]
    return min(others, key=lambda kv: (kv[1][0] - qx) ** 2 + (kv[1][1] - qy) ** 2)[0]


def right_neighbor_gold(qw, positions):
    """Closest noun to the right of qw (greater x). If none, wrap to leftmost."""
    qx, _ = positions[qw]
    rights = [(n, p) for n, p in positions.items() if p[0] > qx]
    if not rights:
        return left_most_gold(qw, positions)
    return min(rights, key=lambda kv: kv[1][0] - qx)[0]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E4B")
    ap.add_argument("--out_subdir", default=None)
    args = ap.parse_args()
    MODEL_ID = args.model
    print(f"loading {MODEL_ID}...", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto").eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    img_token = getattr(proc, "image_token", "<|image|>")
    tok = proc.tokenizer
    noun_toks = [tok.encode(" " + n, add_special_tokens=False)[-1] for n in NOUNS]

    sub = args.out_subdir or MODEL_ID.replace("/", "_")
    out_dir = Path("results_synergy_scatter") / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    # save 3 example images for inspection
    for s in range(3):
        render_scattered(scatter_positions(s), path=out_dir / f"example_{s}.png")

    counts = {"n": 0, "color": 0, "left": 0, "top": 0, "near": 0,
              "right": 0, "qw_self": 0}
    per_qw = {q: {"n": 0, "color": 0, "right": 0, "near": 0} for q in NOUNS}
    sample_examples = []

    t_loop = time.time()
    for seed in range(N_SEEDS):
        t_seed = time.time()
        positions = scatter_positions(seed)
        img = render_scattered(positions)
        t_render = time.time() - t_seed
        for qw in NOUNS:
            rng = random.Random(7000 + seed * 11 + NOUNS.index(qw))
            demos = build_color_demos(rng)
            text = "\n".join(demos) + f"\nAfter {qw}:"
            inputs = proc(text=f"{img_token}\n{text}", images=img,
                          return_tensors="pt").to(model.device)
            logits = model(**inputs).logits[0, -1].float().cpu().numpy()
            top1 = NOUNS[int(np.argmax(logits[noun_toks]))]
            del inputs, logits

            cg = color_cycle_gold(qw)
            lg = left_most_gold(qw, positions)
            tg = top_most_gold(qw, positions)
            ng = nearest_gold(qw, positions)
            rg = right_neighbor_gold(qw, positions)

            counts["n"] += 1
            counts["color"] += int(top1 == cg)
            counts["left"]  += int(top1 == lg)
            counts["top"]   += int(top1 == tg)
            counts["near"]  += int(top1 == ng)
            counts["right"] += int(top1 == rg)
            counts["qw_self"] += int(top1 == qw)
            d = per_qw[qw]
            d["n"] += 1
            d["color"] += int(top1 == cg)
            d["right"] += int(top1 == rg)
            d["near"]  += int(top1 == ng)

            if len(sample_examples) < 12:
                sample_examples.append({
                    "seed": seed, "qw": qw, "positions": positions,
                    "color_gold": cg, "right_gold": rg, "near_gold": ng,
                    "top1": top1,
                })
        print(f"  seed {seed:>2}/{N_SEEDS}  render={t_render:.2f}s  "
              f"total={time.time()-t_seed:.2f}s  elapsed={time.time()-t_loop:.1f}s",
              flush=True)

    n = counts["n"]
    print(f"\nN={n}  (chance for any single-target metric = 0.25)", flush=True)
    print(f"  color_cycle:    {counts['color']/n:.3f}", flush=True)
    print(f"  right_neighbor: {counts['right']/n:.3f}", flush=True)
    print(f"  nearest:        {counts['near']/n:.3f}", flush=True)
    print(f"  left_most:      {counts['left']/n:.3f}", flush=True)
    print(f"  top_most:       {counts['top']/n:.3f}", flush=True)
    print(f"  qw_self_loop:   {counts['qw_self']/n:.3f}", flush=True)
    print("\nper qw:", flush=True)
    for q, d in per_qw.items():
        print(f"  {q:<6} n={d['n']:>3}  color={d['color']/d['n']:.3f}  "
              f"right={d['right']/d['n']:.3f}  near={d['near']/d['n']:.3f}",
              flush=True)
    print("\nexamples:", flush=True)
    for ex in sample_examples:
        m = ""
        if ex["top1"] == ex["color_gold"]: m = " <- color"
        elif ex["top1"] == ex["right_gold"]: m = " <- right"
        elif ex["top1"] == ex["near_gold"]: m = " <- near"
        print(f"  seed={ex['seed']:<2} qw={ex['qw']:<6} cg={ex['color_gold']:<6} "
              f"rg={ex['right_gold']:<6} ng={ex['near_gold']:<6} "
              f"top1={ex['top1']}{m}", flush=True)

    summary = {"n": n, "model": MODEL_ID,
               "rates": {k: v / n for k, v in counts.items() if k != "n"},
               "per_qw": {q: {"n": d["n"],
                              "color": d["color"] / d["n"],
                              "right": d["right"] / d["n"],
                              "near": d["near"] / d["n"]}
                          for q, d in per_qw.items()}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nsaved results_synergy_scatter/summary.json", flush=True)


if __name__ == "__main__":
    main()
