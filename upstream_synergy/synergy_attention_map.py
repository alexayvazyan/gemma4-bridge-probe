"""Phase 2.0: attention-pattern analysis at the prediction site.

For the combined task (image + text rule + 'After {qw}:'), capture all
attention weights from the LAST token across every (layer, head). Map:

  1. How much last-token attention goes to:
       (a) BOS / boi / eoi markers
       (b) the 256 image embedding slots
       (c) the demo text tokens
       (d) the query 'After {qw}:' tokens themselves
     -> per layer line plot.

  2. (layer x head) heatmap of fraction of attention on image span. Picks
     out which heads route image content into the prediction site.

  3. Within-image attention distribution for the top image-attending heads:
     do they attend to a fixed offset (=> spatial layout), or to the
     specific image positions corresponding to the query noun's color
     region (=> content-based binding)?

Single canonical layout, sweep over 4 query words.
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from synergy_color_binding import (CANON_BIND, COLORS, NOUNS, build_color_demos,
                                   make_image)

MODEL_ID = "google/gemma-4-E4B"
OUT = Path("results_synergy_attn")
OUT.mkdir(exist_ok=True)


@torch.no_grad()
def main():
    print(f"##### {MODEL_ID} #####", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto",
        attn_implementation="eager").eval()
    print(f"loaded in {time.time()-t0:.1f}s  ({sum(p.numel() for p in model.parameters())/1e9:.2f}B params)",
          flush=True)

    img_token = getattr(proc, "image_token", "<|image|>")
    tok = proc.tokenizer
    img = make_image(CANON_BIND, layout_seed=0,
                     path=OUT / "image_canonical.png")
    layout = ["moon", "apple", "tree", "car"]  # left-to-right (layout_seed=0)
    print(f"image layout = {layout}", flush=True)

    image_token_id = 258880
    boi_id, eoi_id = 255999, 258882

    all_layer_image_attn = []   # (n_qw, n_layers, n_heads) total attn on image span
    all_qw_results = {}

    for qw in NOUNS:
        import random
        rng = random.Random(0)
        demos = build_color_demos(rng)
        text = "\n".join(demos) + f"\nAfter {qw}:"
        inputs = proc(text=f"{img_token}\n{text}", images=img,
                      return_tensors="pt").to(model.device)
        ids = inputs.input_ids[0].tolist()
        T = len(ids)
        # locate spans
        img_pos = [i for i, t in enumerate(ids) if t == image_token_id]
        boi_pos = [i for i, t in enumerate(ids) if t == boi_id]
        eoi_pos = [i for i, t in enumerate(ids) if t == eoi_id]
        # everything after eoi until end is "text" portion
        eoi_at = eoi_pos[0] if eoi_pos else (max(img_pos) + 1)
        text_start = eoi_at + 1
        # last token = T-1
        out = model(**inputs, output_attentions=True)
        # out.attentions: tuple length n_layers, each (1, n_heads, T, T)
        # but for multimodal models attentions might be in language_model_outputs
        attns = out.attentions
        if attns is None or attns[0] is None:
            # try language model attentions
            attns = (out.language_model_outputs.attentions
                     if hasattr(out, 'language_model_outputs') else None)
        n_layers = len(attns)
        n_heads = attns[0].shape[1]
        # focus on last-token row
        last_row = np.stack([a[0, :, -1, :].float().cpu().numpy() for a in attns])
        # last_row: (n_layers, n_heads, T)
        img_mask = np.zeros(T, dtype=bool); img_mask[img_pos] = True
        text_mask = np.zeros(T, dtype=bool); text_mask[text_start:] = True
        marker_mask = np.zeros(T, dtype=bool)
        for p in boi_pos + eoi_pos: marker_mask[p] = True
        marker_mask[0] = True  # BOS
        attn_to_image = last_row[:, :, img_mask].sum(axis=-1)   # (L, H)
        attn_to_text  = last_row[:, :, text_mask].sum(axis=-1)
        attn_to_marker= last_row[:, :, marker_mask].sum(axis=-1)
        # within-image distribution (mean over heads weighted by total)
        per_image_attn = last_row[:, :, img_mask]   # (L, H, 256)
        all_layer_image_attn.append(attn_to_image)

        # save per-query summary
        all_qw_results[qw] = {
            "T": T,
            "img_pos": img_pos,
            "text_start": text_start,
            "attn_to_image_layer_head": attn_to_image.tolist(),
            "attn_to_text_layer_head": attn_to_text.tolist(),
            "per_image_layer_head": per_image_attn.astype(np.float32).tolist(),
        }

        # print compact summary
        print(f"\n=== qw={qw} ===  T={T}, img_pos=[{img_pos[0]}..{img_pos[-1]}], "
              f"text_start={text_start}", flush=True)
        # per-layer mean over heads
        avg_img = attn_to_image.mean(axis=1)
        avg_text = attn_to_text.mean(axis=1)
        avg_mark = attn_to_marker.mean(axis=1)
        print(f"  layer | mean_attn_to_image | mean_attn_to_text | mean_attn_to_marker",
              flush=True)
        for L in [0, 5, 10, 15, 20, 25, 30, 35, 40, 41]:
            print(f"  {L:>5} | {avg_img[L]:.3f}              | {avg_text[L]:.3f}             | "
                  f"{avg_mark[L]:.3f}", flush=True)
        # find top image-attending heads overall
        flat = attn_to_image.flatten()
        idx = np.argsort(-flat)[:8]
        print("  top 8 image-attending (layer,head,attn_to_image):", flush=True)
        for i in idx:
            L, H = i // n_heads, i % n_heads
            # Where in the image does this head attend? top-3 image positions
            head_attn = per_image_attn[L, H]  # (256,)
            top3 = np.argsort(-head_attn)[:5]
            print(f"    L{L:>2} H{H}: total={attn_to_image[L,H]:.3f}   "
                  f"top-image-positions={top3.tolist()}  (image-relative)",
                  flush=True)

    # save
    summary = {"layout": layout, "model": MODEL_ID,
               "n_layers": n_layers, "n_heads": n_heads,
               "per_qw": all_qw_results}
    (OUT / "attn_summary.json").write_text(json.dumps(summary, indent=2,
                                                       default=lambda o: float(o)))
    # also save as npz for downstream plotting
    arrs = {}
    for qw in NOUNS:
        arrs[f"{qw}_per_image"] = np.array(all_qw_results[qw]["per_image_layer_head"])
        arrs[f"{qw}_attn_to_image"] = np.array(all_qw_results[qw]["attn_to_image_layer_head"])
    np.savez_compressed(OUT / "attn_arrays.npz", **arrs)
    print(f"\nsaved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
