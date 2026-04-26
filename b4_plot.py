"""Same patching sweep as b3, but at every layer, recording softmax
probabilities over the 4 color anchors (sum to 1, ignoring all other
vocab). Plots P(gold), P(distractor), P(other_avg) vs patch layer L.
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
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


def render_word(word, color, W=320, H=160):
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


def find_image_positions(input_ids):
    ids = input_ids.cpu().tolist()
    best_start = best_len = 0
    i = 0
    while i < len(ids):
        j = i + 1
        while j < len(ids) and ids[j] == ids[i]:
            j += 1
        if j - i > best_len:
            best_len = j - i
            best_start = i
        i = j
    return list(range(best_start, best_start + best_len))


def softmax_4(arr4):
    a = arr4 - arr4.max()
    e = np.exp(a)
    return e / e.sum()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E4B")
    ap.add_argument("--n_seeds", type=int, default=4)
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
    layers_module = model.model.language_model.layers
    n_layers = len(layers_module)
    print(f"LM layers: {n_layers}", flush=True)
    layers_to_probe = list(range(1, n_layers + 1))   # every layer

    # accumulators per layer: sums of softmax probs over color order [gold,
    # distractor, other_a, other_b] (other_a < other_b in COLORS index for
    # determinism).
    sum_p = {L: np.zeros(4) for L in layers_to_probe}
    base_p = np.zeros(4)
    n_trials = 0

    for s in range(args.n_seeds):
        rng = random.Random(s)
        for qw in NOUNS:
            gold = NONNAT[qw]
            distractor = NONNAT[NOUNS[(NOUNS.index(qw) + 1) % 4]]
            mp = map_text(rng)
            text = f"{mp}\nUsing the rules above, the color of the object " \
                   f"in the image is:"
            img_A = render_word(qw, color=HEX[gold])
            img_B = render_word(qw, color=HEX[distractor])
            inp_A = proc(text=f"{img_token}\n{text}", images=img_A,
                         return_tensors="pt").to(model.device)
            inp_B = proc(text=f"{img_token}\n{text}", images=img_B,
                         return_tensors="pt").to(model.device)
            img_pos = find_image_positions(inp_A.input_ids[0])

            # cache A residuals
            out_A = model(**inp_A, output_hidden_states=True)
            hs_A = out_A.hidden_states
            cached_A = [h[0, img_pos, :].clone() for h in hs_A]

            # baseline B
            out_B = model(**inp_B)
            lb = out_B.logits[0, -1].float().cpu().numpy()
            cb = lb[color_toks]
            p = softmax_4(cb)
            gi = COLORS.index(gold); di = COLORS.index(distractor)
            others = [i for i in range(4) if i != gi and i != di]
            others.sort()
            base_p += np.array([p[gi], p[di], p[others[0]], p[others[1]]])

            for L in layers_to_probe:
                target_layer = layers_module[L - 1]
                target = cached_A[L].to(torch.bfloat16)
                positions = img_pos
                def hook(module, inp_, out, _t=target, _p=positions):
                    if isinstance(out, tuple):
                        new = out[0].clone()
                        new[0, _p, :] = _t
                        return (new,) + out[1:]
                    new = out.clone()
                    new[0, _p, :] = _t
                    return new
                h = target_layer.register_forward_hook(hook)
                try:
                    out_p = model(**inp_B)
                finally:
                    h.remove()
                lp = out_p.logits[0, -1].float().cpu().numpy()
                cp = lp[color_toks]
                pp = softmax_4(cp)
                sum_p[L] += np.array([pp[gi], pp[di],
                                       pp[others[0]], pp[others[1]]])

            n_trials += 1
            if n_trials % 4 == 0:
                print(f"  done {n_trials}", flush=True)

    base_p /= n_trials
    means = {L: sum_p[L] / n_trials for L in layers_to_probe}

    out_dir = Path("results") / args.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "model": args.model,
        "n_trials": n_trials,
        "n_layers": n_layers,
        "layers": layers_to_probe,
        "baseline": {
            "gold": float(base_p[0]), "distractor": float(base_p[1]),
            "other_a": float(base_p[2]), "other_b": float(base_p[3]),
        },
        "patched": [
            {"L": L,
             "gold": float(means[L][0]),
             "distractor": float(means[L][1]),
             "other_a": float(means[L][2]),
             "other_b": float(means[L][3])}
            for L in layers_to_probe
        ],
    }
    (out_dir / "patch_softmax.json").write_text(json.dumps(data, indent=2))

    # plot
    Ls = layers_to_probe
    p_gold = [means[L][0] for L in Ls]
    p_distr = [means[L][1] for L in Ls]
    p_otheravg = [(means[L][2] + means[L][3]) / 2 for L in Ls]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(Ls, p_gold, "o-", color="#1a7f37", label="P(gold = text-map color)",
            linewidth=2)
    ax.plot(Ls, p_distr, "o-", color="#cf222e",
            label="P(distractor = rendered color)", linewidth=2)
    ax.plot(Ls, p_otheravg, "o-", color="#888", label="P(other) avg",
            linewidth=1, alpha=0.7)
    ax.axhline(base_p[0], color="#1a7f37", linestyle=":", alpha=0.5,
               label=f"baseline P(gold)={base_p[0]:.2f}")
    ax.axhline(base_p[1], color="#cf222e", linestyle=":", alpha=0.5,
               label=f"baseline P(distractor)={base_p[1]:.2f}")
    ax.axhline(0.25, color="k", linestyle="--", alpha=0.2, label="chance 0.25")
    ax.set_xlabel("Patch layer L (image-token residuals replaced with A's)")
    ax.set_ylabel("Softmax probability over 4 colors")
    ax.set_title(f"{args.model.split('/')[-1]} — image-patch sweep "
                 f"(softmax over color anchors, N={n_trials})")
    ax.set_ylim(0, 1)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "patch_softmax.png", dpi=140)
    print(f"saved {out_dir}/patch_softmax.png", flush=True)


if __name__ == "__main__":
    main()
