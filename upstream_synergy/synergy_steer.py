"""Binding-direction steering on the combined task.

Hypothesis: textbind run carries a 'binding-readout' direction in the
last-token residual that the combined run lacks. If we extract
diff[L] = mean_qw( h_textbind[L] - h_combined[L] )
and add alpha * diff[L] to the combined run's residual at layer L, can we
shift the model from the spatial route (layout_+1) to the binding route
(color_cycle)?

Outputs results_synergy_steer/summary.json.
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
                                   cycle_next_color)
from synergy_layout_and_textbind import (color_cycle_gold, layout_p1_gold,
                                          render_with_layout)

MODEL_ID = "google/gemma-4-E4B"
EVAL_LAYOUTS = 6      # first 6 of 24 permutations
LAYERS = [10, 15, 20, 25, 30, 35]
ALPHAS = [-2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0]


def make_combined_inputs(proc, img_token, layout, qw, demo_seed):
    rng = random.Random(demo_seed)
    demos = build_color_demos(rng)
    text = "\n".join(demos) + f"\nAfter {qw}:"
    img = render_with_layout(layout)
    return proc(text=f"{img_token}\n{text}", images=img, return_tensors="pt"), demos


def make_textbind_inputs(proc, qw, demos):
    bind = ". ".join(f"{n} is {CANON_BIND[n]}" for n in NOUNS) + "."
    text = f"{bind}\n" + "\n".join(demos) + f"\nAfter {qw}:"
    return proc(text=text, return_tensors="pt")


@torch.no_grad()
def collect_residuals(model, inputs, n_layers):
    out = model(**inputs, output_hidden_states=True)
    # hidden_states tuple of length n_layers+1; take last token of each.
    return [hs[0, -1].float().cpu() for hs in out.hidden_states]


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
    print(f"LM has {n_layers} layers", flush=True)

    # ---- Step 1: build per-layer binding-direction vector --------------
    # Use a fixed reference layout so combined and textbind differ only by
    # the image-vs-text-bind substitution.
    print("\n[1] computing binding direction (mean over qw)", flush=True)
    ref_layout = list(NOUNS)
    diffs = [torch.zeros(model.config.text_config.hidden_size) for _ in range(n_layers + 1)]
    for qw in NOUNS:
        demo_seed = 7 + NOUNS.index(qw)
        comb_in, demos = make_combined_inputs(proc, img_token, ref_layout, qw, demo_seed)
        comb_in = comb_in.to(model.device)
        tb_in = make_textbind_inputs(proc, qw, demos).to(model.device)
        h_c = collect_residuals(model, comb_in, n_layers)
        h_t = collect_residuals(model, tb_in, n_layers)
        for L in range(n_layers + 1):
            diffs[L] += (h_t[L] - h_c[L]) / len(NOUNS)
    print("  diff norms by layer (every 4):", flush=True)
    for L in range(0, n_layers + 1, 4):
        print(f"    L{L:>2}: ||diff||={diffs[L].norm().item():.3f}", flush=True)

    # ---- Step 2: sweep (L, alpha) on eval set --------------------------
    eval_perms = list(itertools.permutations(NOUNS))[:EVAL_LAYOUTS]

    def eval_with_steer(L_target, alpha):
        if L_target is None or alpha == 0.0:
            hook = None
        else:
            steer = (alpha * diffs[L_target]).to(model.device, dtype=torch.bfloat16)
            def hook_fn(module, inp, out):
                if isinstance(out, tuple):
                    h = out[0]
                    h = h.clone()
                    h[:, -1, :] = h[:, -1, :] + steer
                    return (h,) + out[1:]
                else:
                    h = out.clone()
                    h[:, -1, :] = h[:, -1, :] + steer
                    return h
            # layers_module[L] outputs the residual *after* layer L; hidden_states
            # index L+1 corresponds to layers_module[L] output. Hook the layer at
            # index L_target - 1 (so its output is hs[L_target]). If L_target == 0,
            # we'd need to hook embed; skip that case.
            assert L_target >= 1
            hook = layers_module[L_target - 1].register_forward_hook(hook_fn)
        try:
            n = nc = nl = 0
            for layout in eval_perms:
                layout = list(layout)
                for qw in NOUNS:
                    inp, _ = make_combined_inputs(proc, img_token, layout, qw,
                                                  demo_seed=hash(("e", qw, "".join(layout))) & 0xFFFF)
                    inp = inp.to(model.device)
                    logits = model(**inp).logits[0, -1].float().cpu().numpy()
                    top1 = NOUNS[int(np.argmax(logits[noun_toks]))]
                    cg = color_cycle_gold(qw); lg = layout_p1_gold(qw, layout)
                    n += 1
                    nc += int(top1 == cg); nl += int(top1 == lg)
            return n, nc, nl
        finally:
            if hook is not None:
                hook.remove()

    print("\n[2] baseline (no steer)", flush=True)
    n, nc, nl = eval_with_steer(None, 0.0)
    print(f"   N={n} color={nc/n:.3f} layout={nl/n:.3f}", flush=True)

    print("\n[3] sweep", flush=True)
    print(f"  {'L':>3} {'alpha':>6} | {'color':>6} {'layout':>6}", flush=True)
    grid = {"baseline": {"n": n, "color": nc / n, "layout": nl / n}, "sweep": []}
    for L in LAYERS:
        for a in ALPHAS:
            if a == 0.0:
                continue
            n, nc, nl = eval_with_steer(L, a)
            print(f"  {L:>3} {a:>6.1f} | {nc/n:>6.3f} {nl/n:>6.3f}", flush=True)
            grid["sweep"].append({"L": L, "alpha": a, "n": n,
                                  "color": nc / n, "layout": nl / n})

    out_dir = Path("results_synergy_steer")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(grid, indent=2))
    print("\nsaved results_synergy_steer/summary.json", flush=True)


if __name__ == "__main__":
    main()
