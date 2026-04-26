"""Per-head ablation on the combined task.

For each (layer L, head h), zero that head's contribution to the residual
by hooking the input to o_proj and zeroing its head-slice. Measure
delta-color and delta-layout vs. the no-ablation baseline.

Heads where ablation pushes color UP / layout DOWN are 'image-dump'
heads responsible for the spatial-prior shortcut.

Outputs results_synergy_head_ablate/summary.json with per-head deltas.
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

from synergy_color_binding import NOUNS, build_color_demos
from synergy_layout_and_textbind import (color_cycle_gold, layout_p1_gold,
                                          render_with_layout)

MODEL_ID = "google/gemma-4-E4B"
EVAL_LAYOUTS = 6
LAYERS_TO_SWEEP = list(range(28, 42))  # 14 layers near output


def make_inputs(proc, img_token, layout, qw):
    rng = random.Random(hash(("a", qw, "".join(layout))) & 0xFFFFFFFF)
    demos = build_color_demos(rng)
    text = "\n".join(demos) + f"\nAfter {qw}:"
    img = render_with_layout(layout)
    return proc(text=f"{img_token}\n{text}", images=img, return_tensors="pt")


@torch.no_grad()
def main():
    print(f"loading {MODEL_ID}...", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto").eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    img_token = getattr(proc, "image_token", "<|image|>")
    tok = proc.tokenizer
    noun_toks = [tok.encode(" " + n, add_special_tokens=False)[-1] for n in NOUNS]

    layers_module = model.model.language_model.layers
    n_layers = len(layers_module)
    # discover head dim from o_proj weight
    o_proj0 = layers_module[0].self_attn.o_proj
    in_dim = o_proj0.in_features
    n_heads = model.config.text_config.num_attention_heads
    head_dim = in_dim // n_heads
    print(f"LM layers={n_layers} num_heads={n_heads} head_dim={head_dim} "
          f"o_proj in={in_dim}", flush=True)

    eval_perms = list(itertools.permutations(NOUNS))[:EVAL_LAYOUTS]

    def evaluate():
        n = nc = nl = 0
        for layout in eval_perms:
            layout = list(layout)
            for qw in NOUNS:
                inp = make_inputs(proc, img_token, layout, qw).to(model.device)
                logits = model(**inp).logits[0, -1].float().cpu().numpy()
                top1 = NOUNS[int(np.argmax(logits[noun_toks]))]
                cg = color_cycle_gold(qw); lg = layout_p1_gold(qw, layout)
                n += 1
                nc += int(top1 == cg); nl += int(top1 == lg)
        return n, nc, nl

    print("\n[1] baseline", flush=True)
    n_b, nc_b, nl_b = evaluate()
    print(f"   N={n_b} color={nc_b/n_b:.3f} layout={nl_b/n_b:.3f}", flush=True)

    print("\n[2] per-(layer,head) ablation", flush=True)
    print(f"  {'L':>3} {'h':>2} | {'color':>6} {'dC':>6} | {'layout':>6} {'dL':>6}",
          flush=True)
    rows = []
    for L in LAYERS_TO_SWEEP:
        o_proj = layers_module[L].self_attn.o_proj
        for h in range(n_heads):
            sl_start = h * head_dim
            sl_end = (h + 1) * head_dim
            def pre_hook(module, args, kwargs=None, _s=sl_start, _e=sl_end):
                # forward_pre_hook: signature (module, args) or (module, args, kwargs)
                x = args[0]
                x = x.clone()
                x[..., _s:_e] = 0
                return (x,) + args[1:]
            hook = o_proj.register_forward_pre_hook(pre_hook)
            try:
                n, nc, nl = evaluate()
            finally:
                hook.remove()
            dC = nc / n - nc_b / n_b
            dL = nl / n - nl_b / n_b
            print(f"  {L:>3} {h:>2} | {nc/n:>6.3f} {dC:>+6.3f} | "
                  f"{nl/n:>6.3f} {dL:>+6.3f}", flush=True)
            rows.append({"L": L, "h": h, "n": n,
                         "color": nc / n, "layout": nl / n,
                         "dC": dC, "dL": dL})

    out_dir = Path("results_synergy_head_ablate")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps({
        "baseline": {"n": n_b, "color": nc_b / n_b, "layout": nl_b / n_b},
        "rows": rows,
    }, indent=2))

    # rank
    print("\n[3] top heads by (dC - dL) [push toward color, away from layout]:",
          flush=True)
    ranked = sorted(rows, key=lambda r: -(r["dC"] - r["dL"]))
    for r in ranked[:10]:
        print(f"  L{r['L']:>2} h{r['h']}  dC={r['dC']:+.3f} dL={r['dL']:+.3f} "
              f"net={r['dC']-r['dL']:+.3f}", flush=True)
    print("\n[4] top heads by -dC (most damage to color when ablated -> "
          "candidate color-route heads):", flush=True)
    for r in sorted(rows, key=lambda r: r["dC"])[:10]:
        print(f"  L{r['L']:>2} h{r['h']}  dC={r['dC']:+.3f} dL={r['dL']:+.3f}",
              flush=True)


if __name__ == "__main__":
    main()
