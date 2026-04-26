"""Phase 3: image-token activation patching.

Same prompt template, same qw, same map. Two renderings of the image
that differ ONLY in the rendered text color:
  A: qw rendered in NONNAT[qw]      (text-map gold color)
  B: qw rendered in DISTRACTOR      (a different non-natural color)

Forward A, cache residuals at every layer at the image-token positions.
For each layer L, forward B with a hook on layer L-1 that overwrites its
output at image-token positions with run A's cached residual.
Measure logit(gold) - logit(distractor) at the final output:
  - baseline B (no patch)
  - patched B at layer L, for L in [1..n_layers+1]

If the patch flips the answer at some layer L*, the image's rendered
color is being read into the LM stream around L*.

Aggregate over qw and seed.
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
    """Return positions where consecutive ids form a long constant run
    (> 100), assumed to be the image-token span."""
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


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E4B")
    ap.add_argument("--n_seeds", type=int, default=4)
    ap.add_argument("--layer_step", type=int, default=2,
                    help="patch every Nth layer to keep runtime down")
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

    layers_to_probe = list(range(1, n_layers + 1, args.layer_step))
    print(f"Will patch at layers: {layers_to_probe}", flush=True)

    # accumulators: per-layer mean (logit_gold - logit_distr) of patched B
    sum_diff = {L: 0.0 for L in layers_to_probe}
    sum_argmax_gold = {L: 0 for L in layers_to_probe}
    sum_argmax_distr = {L: 0 for L in layers_to_probe}
    n_trials = 0

    base_diff = 0.0; base_arg_gold = 0; base_arg_distr = 0

    for s in range(args.n_seeds):
        rng = random.Random(s)
        for qw in NOUNS:
            gold_color = NONNAT[qw]
            distractor = NONNAT[NOUNS[(NOUNS.index(qw) + 1) % 4]]
            mp = map_text(rng)
            text = f"{mp}\nUsing the rules above, the color of the object " \
                   f"in the image is:"

            img_A = render_word(qw, color=HEX[gold_color])      # supports gold
            img_B = render_word(qw, color=HEX[distractor])      # supports distractor

            inp_A = proc(text=f"{img_token}\n{text}", images=img_A,
                         return_tensors="pt").to(model.device)
            inp_B = proc(text=f"{img_token}\n{text}", images=img_B,
                         return_tensors="pt").to(model.device)
            assert inp_A.input_ids.shape == inp_B.input_ids.shape

            img_pos = find_image_positions(inp_A.input_ids[0])
            assert len(img_pos) > 100, \
                f"unexpected image span len={len(img_pos)}"

            # cache A residuals at every layer (only at image positions)
            out_A = model(**inp_A, output_hidden_states=True)
            hs_A = out_A.hidden_states
            cached_A = [h[0, img_pos, :].clone() for h in hs_A]

            # baseline B
            out_B = model(**inp_B)
            lb = out_B.logits[0, -1].float().cpu().numpy()
            cb = lb[color_toks]
            gi = COLORS.index(gold_color); di = COLORS.index(distractor)
            base_diff += float(cb[gi] - cb[di])
            base_arg_gold  += int(np.argmax(cb) == gi)
            base_arg_distr += int(np.argmax(cb) == di)

            # patch at each layer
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
                sum_diff[L] += float(cp[gi] - cp[di])
                sum_argmax_gold[L]  += int(np.argmax(cp) == gi)
                sum_argmax_distr[L] += int(np.argmax(cp) == di)

            n_trials += 1
            if n_trials % 4 == 0:
                print(f"  done {n_trials} trials", flush=True)

    print(f"\nN trials = {n_trials}", flush=True)
    print(f"\nBaseline B (no patch):", flush=True)
    print(f"  logit_gold - logit_distr = {base_diff/n_trials:+.3f}", flush=True)
    print(f"  argmax_gold = {base_arg_gold/n_trials:.3f}", flush=True)
    print(f"  argmax_distr = {base_arg_distr/n_trials:.3f}", flush=True)

    print(f"\nPatched B (image tokens replaced with A's residual at layer L):",
          flush=True)
    print("  L  | gold-distr | argmax_gold | argmax_distr", flush=True)
    for L in layers_to_probe:
        print(f"  {L:>3} | {sum_diff[L]/n_trials:+.3f}     | "
              f"{sum_argmax_gold[L]/n_trials:.3f}        | "
              f"{sum_argmax_distr[L]/n_trials:.3f}", flush=True)

    out_dir = Path("results") / args.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "image_patch.json").write_text(json.dumps({
        "model": args.model,
        "n_trials": n_trials,
        "n_layers": n_layers,
        "layers_probed": layers_to_probe,
        "baseline": {
            "diff": base_diff / n_trials,
            "argmax_gold": base_arg_gold / n_trials,
            "argmax_distr": base_arg_distr / n_trials,
        },
        "patched": [
            {"L": L,
             "diff": sum_diff[L] / n_trials,
             "argmax_gold": sum_argmax_gold[L] / n_trials,
             "argmax_distr": sum_argmax_distr[L] / n_trials}
            for L in layers_to_probe
        ],
    }, indent=2))
    print(f"\nsaved {out_dir}/image_patch.json", flush=True)


if __name__ == "__main__":
    main()
