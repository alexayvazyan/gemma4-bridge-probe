"""Phase 2.1: mech interp on CoT internals.

Same text-binding context (which works at 59% in 1-step), but with a 3-step
CoT structure that gives the model 3 prediction sites:

  Step 1 ("noun -> color"):   "Apple is colored"          -> red
  Step 2 ("color -> +1 color"): "...after red is"          -> green
  Step 3 ("color -> noun"):    "...the green thing is"    -> tree

For each query noun (apple, tree, moon, car) we teacher-force the gold trajectory
so each step's prediction site has identical structure across queries -- only
the input color/noun varies. Then for each step we:
  - run logit lens at every layer
  - cache the last-token residual at every layer
  - PCA over the 4 query nouns -> PC1/PC2 plot per layer

Step 2 is the color-cycle prediction. The 4 residuals (one per input color) at
the right layer should form a 4-point cycle in PC1-PC2 (a 'color ring' analog
of the cyclic-ICL ring) -- this is the geometric signature of CoT step-2.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from synergy_color_binding import COLORS, NOUNS, CANON_BIND

MODEL_ID = "google/gemma-4-E4B"
OUT = Path("results_synergy_cot")
OUT.mkdir(exist_ok=True)


def build_prompt(qw, partial="full"):
    """Construct the teacher-forced CoT for query noun qw.

    partial='step1' stops just before step-1 prediction site.
    partial='step2' includes step-1's gold, stops before step-2 site.
    partial='step3' includes steps 1 and 2, stops before step-3 site.
    partial='full'  gives the entire prompt (for sanity check).
    """
    bind_sent = ". ".join(f"{n} is {CANON_BIND[n]}" for n in NOUNS) + "."
    demos = (
        "Next after blue: yellow\n"
        "Next after red: green\n"
        "Next after yellow: red\n"
        "Next after green: blue\n"
    )
    qw_color = CANON_BIND[qw]
    next_color = COLORS[(COLORS.index(qw_color) + 1) % 4]
    next_noun = [n for n, c in CANON_BIND.items() if c == next_color][0]

    head = bind_sent + "\n" + demos + "\n"
    s1 = f"{qw.capitalize()} is colored"
    s2_after_s1 = f" {qw_color}. The next color in the cycle after {qw_color} is"
    s3_after_s2 = f" {next_color}. The thing colored {next_color} is"
    s3_target = f" {next_noun}"

    if partial == "step1":
        return head + s1, qw_color
    if partial == "step2":
        return head + s1 + s2_after_s1, next_color
    if partial == "step3":
        return head + s1 + s2_after_s1 + s3_after_s2, next_noun
    return head + s1 + s2_after_s1 + s3_after_s2 + s3_target, next_noun


@torch.no_grad()
def main():
    print(f"loading {MODEL_ID}...", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto").eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    tok = proc.tokenizer
    final_norm = model.model.language_model.norm
    lm_head = model.lm_head
    color_toks = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]
    noun_toks  = [tok.encode(" " + n, add_special_tokens=False)[-1] for n in NOUNS]

    # ---- (0) Free-gen accuracy of CoT --------------------------------------
    print("\n=== CoT free-gen accuracy ===", flush=True)
    n_correct = 0
    for qw in NOUNS:
        prompt, gold_noun = build_prompt(qw, partial="step3")
        inputs = proc(text=prompt, return_tensors="pt").to(model.device)
        gen = model.generate(**inputs, max_new_tokens=4, do_sample=False)
        new = tok.decode(gen[0, inputs.input_ids.shape[1]:],
                         skip_special_tokens=True).strip()
        ok = new.split()[0] == gold_noun if new.split() else False
        n_correct += int(ok)
        print(f"  qw={qw:<6}  gold={gold_noun:<7}  emitted={new!r}  {'OK' if ok else 'wrong'}",
              flush=True)
    print(f"  accuracy = {n_correct}/{len(NOUNS)}", flush=True)

    # ---- (1) Logit lens + residuals at each CoT step site -------------------
    # Per step, per layer, cache (4, dim) residual stack.
    n_layers = None
    residuals = {1: [], 2: [], 3: []}     # step -> list of (n_layers+1, dim) per qw
    gold_strs = {1: [], 2: [], 3: []}
    anchors_by_step = {1: color_toks, 2: color_toks, 3: noun_toks}
    anchor_names_by_step = {1: COLORS, 2: COLORS, 3: NOUNS}

    for step in [1, 2, 3]:
        print(f"\n=== Step {step} logit lens ({['noun->color','color->+1color','color->noun'][step-1]}) ===",
              flush=True)
        for qw in NOUNS:
            prompt, gold = build_prompt(qw, partial=f"step{step}")
            gold_strs[step].append(gold)
            inputs = proc(text=prompt, return_tensors="pt").to(model.device)
            out = model(**inputs, output_hidden_states=True)
            hs = out.hidden_states  # tuple len n_layers+1
            n_layers = len(hs) - 1
            stack = np.stack([h[0, -1].float().cpu().numpy() for h in hs], axis=0)
            residuals[step].append(stack)
            # logit lens on a few key layers
            print(f"  qw={qw} (gold={gold})", flush=True)
            for L in [0, 16, 28, 35, 38, 41, 42]:
                h = hs[L][0, -1].to(model.device)
                logits = lm_head(final_norm(h.unsqueeze(0))).squeeze(0).float().cpu().numpy()
                top1 = tok.decode([int(np.argmax(logits))]).strip()
                anchors = anchors_by_step[step]
                anames = anchor_names_by_step[step]
                aprobs = [logits[t] for t in anchors]
                top_anchor = anames[int(np.argmax(aprobs))]
                print(f"    L{L:>2}: top1={top1!r:<18} anchors=[{', '.join(f'{a}={v:.1f}' for a,v in zip(anames,aprobs))}]  top_anchor={top_anchor}",
                      flush=True)

    # convert lists -> arrays
    res = {s: np.stack(residuals[s], axis=0) for s in [1,2,3]}  # (4 qw, L+1, dim)
    print(f"\nresidual shapes: step1 {res[1].shape}, step2 {res[2].shape}, step3 {res[3].shape}",
          flush=True)

    # ---- (2) Per-layer PCA over the 4 query trials at each step --------------
    from sklearn.decomposition import PCA
    print("\n=== PCA spread per layer (variance fraction in PC1+PC2) ===", flush=True)
    print(f"  L  | step1   step2   step3", flush=True)
    spreads = {1: [], 2: [], 3: []}
    pca_coords = {1: [], 2: [], 3: []}
    for L in range(n_layers + 1):
        for s in [1, 2, 3]:
            X = res[s][:, L, :]   # (4, dim)
            Xc = X - X.mean(0)
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            evr = (S ** 2) / (S ** 2).sum()
            spread = evr[:2].sum()
            spreads[s].append(spread)
            pca_coords[s].append(U[:, :2] * S[:2])  # (4, 2)
        if L % 4 == 0 or L >= 35:
            print(f"  {L:>3} | {spreads[1][-1]:.3f}   {spreads[2][-1]:.3f}   {spreads[3][-1]:.3f}",
                  flush=True)

    # ---- (3) Plot PC1-PC2 across layers, one panel per layer ---------------
    fig, axes = plt.subplots(7, 7, figsize=(20, 20))
    axes = axes.flatten()
    color_for = {"red": "#d62728", "green": "#2ca02c", "blue": "#1f77b4", "yellow": "#bcbd22"}
    noun_color = {n: color_for[CANON_BIND[n]] for n in NOUNS}
    step_to_plot = 2  # the color cycle step
    for L in range(n_layers + 1):
        ax = axes[L]
        coords = pca_coords[step_to_plot][L]   # (4, 2)
        # Color points by their gold step-2 answer (= +1 color)
        for i in range(4):
            gold = gold_strs[step_to_plot][i]
            ax.scatter(coords[i, 0], coords[i, 1], s=100, c=color_for[gold],
                       edgecolor="black", linewidth=1)
            qw_in = NOUNS[i]
            ax.annotate(qw_in[:3], (coords[i, 0], coords[i, 1]),
                        fontsize=7, ha="center", va="center")
        # connect in canonical color cycle order: red->green->blue->yellow->red
        ord_colors = ["red", "green", "blue", "yellow", "red"]
        ord_pts = []
        for c in ord_colors:
            i = gold_strs[step_to_plot].index(c)
            ord_pts.append(coords[i])
        ord_pts = np.array(ord_pts)
        ax.plot(ord_pts[:, 0], ord_pts[:, 1], "k-", alpha=0.3, lw=0.8)
        ax.set_title(f"L{L} (evr={spreads[step_to_plot][L]:.2f})", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.suptitle("Step 2 (color->+1 color) PC1-PC2 across layers; "
                 "points colored by gold +1-successor; lines = canonical cycle order",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "step2_pca_layers.png", dpi=120)
    plt.close(fig)
    print(f"  saved step2_pca_layers.png", flush=True)

    # similar for step1 and step3, smaller grid
    for step_idx in [1, 3]:
        fig, axes = plt.subplots(7, 7, figsize=(20, 20))
        axes = axes.flatten()
        for L in range(n_layers + 1):
            ax = axes[L]
            coords = pca_coords[step_idx][L]
            for i in range(4):
                gold = gold_strs[step_idx][i]
                if step_idx == 1:
                    c_for_pt = color_for[gold]   # gold = color name
                else:
                    c_for_pt = noun_color[gold]   # gold = noun name -> its color
                ax.scatter(coords[i, 0], coords[i, 1], s=100, c=c_for_pt,
                           edgecolor="black", linewidth=1)
                ax.annotate(NOUNS[i][:3], (coords[i, 0], coords[i, 1]),
                            fontsize=7, ha="center", va="center")
            ax.set_title(f"L{L} (evr={spreads[step_idx][L]:.2f})", fontsize=8)
            ax.tick_params(labelsize=6)
        fig.suptitle(f"Step {step_idx} PC1-PC2; points colored by gold-token color",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / f"step{step_idx}_pca_layers.png", dpi=120)
        plt.close(fig)
        print(f"  saved step{step_idx}_pca_layers.png", flush=True)

    # ---- (4) Compare step-1 L42 residual to broken-combined L42 residual ----
    # Broken case: just text binding + demos + "After apple:" (no CoT)
    print("\n=== Cross-prompt residual comparison at L42 ===", flush=True)
    bind_sent = ". ".join(f"{n} is {CANON_BIND[n]}" for n in NOUNS) + "."
    demos = (
        "Next after blue: yellow\nNext after red: green\n"
        "Next after yellow: red\nNext after green: blue\n"
    )
    broken_resids = []
    for qw in NOUNS:
        broken_prompt = bind_sent + "\n" + demos + f"\nAfter {qw}:"
        inputs = proc(text=broken_prompt, return_tensors="pt").to(model.device)
        out = model(**inputs, output_hidden_states=True)
        broken_resids.append(out.hidden_states[42][0, -1].float().cpu().numpy())
    broken_resids = np.stack(broken_resids, 0)  # (4, dim)

    # cosine similarities
    def cos(a, b):
        return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print("  cosine(broken_combined L42, CoT step1 L42):", flush=True)
    for i, qw in enumerate(NOUNS):
        c = cos(broken_resids[i], res[1][i, 42])
        print(f"    qw={qw}: cos = {c:.3f}", flush=True)
    print("  cosine(broken_combined L42, CoT step3 L42):  (both predict the noun)",
          flush=True)
    for i, qw in enumerate(NOUNS):
        c = cos(broken_resids[i], res[3][i, 42])
        print(f"    qw={qw}: cos = {c:.3f}", flush=True)

    # save residuals
    np.savez_compressed(OUT / "residuals.npz",
                        step1=res[1], step2=res[2], step3=res[3],
                        broken=broken_resids,
                        gold_step1=np.array(gold_strs[1]),
                        gold_step2=np.array(gold_strs[2]),
                        gold_step3=np.array(gold_strs[3]))
    print(f"\nsaved to {OUT}/", flush=True)


if __name__ == "__main__":
    main()
