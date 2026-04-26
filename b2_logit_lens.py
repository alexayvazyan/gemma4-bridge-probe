"""Phase 2: logit lens on bridge & bridge_distractor.

For each (cell, qw): build prompt, forward with output_hidden_states.
Project last-token residual at each layer through final_norm + lm_head,
restrict to the 4 color anchors. Track per-layer:
  - top color
  - logit(gold_map_color) - logit(distractor_color)  [bridge_distractor only]
  - argmax-color trajectory

Aggregate across seeds & qw to find the layer at which the model
commits to map vs distractor.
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
NONNAT = {"apple": "blue", "tree": "orange", "moon": "red", "car": "green"}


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
    bb = d.textbbox((0, 0), word, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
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
    ap.add_argument("--n_seeds", type=int, default=8)
    args = ap.parse_args()

    print(f"loading {args.model}...", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto").eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    img_token = getattr(proc, "image_token", "<|image|>")
    tok = proc.tokenizer
    color_toks = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]
    final_norm = model.model.language_model.norm
    lm_head = model.lm_head

    def lens(text, image):
        inp = proc(text=f"{img_token}\n{text}", images=image,
                   return_tensors="pt").to(model.device)
        out = model(**inp, output_hidden_states=True)
        hs = out.hidden_states
        per_layer = []
        for L in range(len(hs)):
            h = hs[L][0, -1].to(model.device)
            l = lm_head(final_norm(h.unsqueeze(0))).squeeze(0).float().cpu().numpy()
            per_layer.append([float(l[t]) for t in color_toks])
        return np.array(per_layer)   # (L+1, 4)

    n_layers_total = None
    # cell, qw, seed -> per_layer color logits (L+1, 4)
    bridge_logits = []     # (qw_idx, gold_color_idx, layers)
    distr_logits = []      # (qw_idx, gold_color_idx, distractor_color_idx, layers)

    for s in range(args.n_seeds):
        rng = random.Random(s)
        for qw in NOUNS:
            # bridge
            text = f"{map_text(rng)}\nThe color of the object in the image is:"
            arr = lens(text, render_word(qw))
            n_layers_total = arr.shape[0]
            bridge_logits.append({"qw": qw, "gold": NONNAT[qw], "arr": arr})

            # distractor
            distractor = NONNAT[NOUNS[(NOUNS.index(qw) + 1) % 4]]
            text = f"{map_text(rng)}\nUsing the rules above, the color of " \
                   f"the object in the image is:"
            arr2 = lens(text, render_word(qw, color=HEX[distractor]))
            distr_logits.append({"qw": qw, "gold": NONNAT[qw],
                                 "distractor": distractor, "arr": arr2})

    L = n_layers_total
    print(f"\nLayers (incl. embed): {L}", flush=True)

    def report(name, items, has_distr):
        # mean trajectories of (logit_gold - logit_other) where:
        #  bridge: logit_gold - mean(other 3)
        #  distr : logit_gold - logit_distractor
        traj = np.zeros(L)
        argmax_correct = np.zeros(L)
        argmax_distr   = np.zeros(L) if has_distr else None
        for it in items:
            arr = it["arr"]   # (L,4)
            gi = COLORS.index(it["gold"])
            for li in range(L):
                row = arr[li]
                if has_distr:
                    di = COLORS.index(it["distractor"])
                    traj[li] += float(row[gi] - row[di])
                    argmax_distr[li] += int(np.argmax(row) == di)
                else:
                    traj[li] += float(row[gi] - (row.sum() - row[gi]) / 3)
                argmax_correct[li] += int(np.argmax(row) == gi)
        traj /= len(items)
        argmax_correct /= len(items)
        if has_distr:
            argmax_distr /= len(items)
        print(f"\n=== {name} (n={len(items)}) ===", flush=True)
        hdr = "  L | logit-gap | argmax_gold"
        if has_distr:
            hdr += " | argmax_distractor"
        print(hdr, flush=True)
        for li in range(L):
            line = f"  {li:>2} | {traj[li]:+8.3f} | {argmax_correct[li]:.3f}"
            if has_distr:
                line += f"     | {argmax_distr[li]:.3f}"
            print(line, flush=True)
        return {"logit_gap": traj.tolist(),
                "argmax_gold": argmax_correct.tolist(),
                "argmax_distractor": (argmax_distr.tolist() if has_distr
                                      else None)}

    rb = report("bridge",  bridge_logits, has_distr=False)
    rd = report("bridge_distractor", distr_logits, has_distr=True)

    out_dir = Path("results") / args.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logit_lens.json").write_text(json.dumps({
        "model": args.model,
        "n_seeds": args.n_seeds,
        "n_layers": L,
        "bridge": rb,
        "bridge_distractor": rd,
    }, indent=2))
    print(f"\nsaved {out_dir}/logit_lens.json", flush=True)


if __name__ == "__main__":
    main()
