# Bridge probe — image↔text round-trip in Gemma 4

## Origin
The synergy task (color-binding image + cyclic ICL) failed at chance across
all Gemma 4 multimodal models. Steering and per-head ablation found no
isolable circuit — the model just doesn't have a binding-then-cycle
fusion route. Negative result, but a fundamental one.

The bridge task (`synergy_bridge.py`) cut the task down to one image →
text-table look-up. Single-bridge image-to-text-mapping **does work**
(0.69 acc on Gemma 4 E4B vs chance 0.25), but with two failure modes:

- natural-prior leak: image word `apple` + map says `blue` → model still
  emits `red` ~half the time
- modality conflict: when the rendered color disagrees with the text map,
  rendered color wins ~37% (vs the gold text-map answer at 47%)

This gives us a *working* circuit to mech-interp, with a controllable
conflict knob.

## Goals (this folder)
1. Solidify the bridge baseline: cleaner colors (kill yellow/green
   confusion), more seeds, all 3 Gemma 4 multimodal models.
2. Logit lens on `bridge_distractor`: at which layer does the residual
   commit to the visual color vs the text-map color? Same lens on
   `bridge` (no distractor) for contrast.
3. Image-token activation patching: patch the 256 image tokens between
   matched runs (same word, *swapped* distractor color) at every layer.
   Δlogit(text_map_gold) − Δlogit(distractor) per layer localizes
   *where* the model reads the color of the rendered word.

## Scripts (this folder)
- `b1_baseline.py` — re-run `synergy_bridge.py` with maximally separated
  colors (drop yellow→use orange, or use red/green/blue/orange) and
  N_SEEDS=16. Per-model summary written to `results/<model>/baseline.json`.
- `b2_logit_lens.py` — for `bridge` and `bridge_distractor`, sweep all
  qw, capture last-token residual at every layer, project through
  final_norm + lm_head, restrict to color anchors. Output: per-layer
  argmax color trajectory and cross-cell logit diff.
- `b3_image_patch.py` — same prompt twice, swap rendered color. Patch
  image tokens (positions where the image embedding sits) at layer L
  from run A into run B. Sweep L=0..n_layers. Δlogit per layer.

Each script: separate, runnable, prints summary, dumps json.

## Models
Primary: `google/gemma-4-E4B`. Cross-check on `gemma-4-E2B`,
`gemma-4-E4B-it` after baseline.

## Open questions to answer
- Does the conflict resolve at the same layer for every qw, or is it
  word-specific?
- Is the image-token contribution to the color decision concentrated in
  a few layers (like the L42 "dump" we found in synergy) or spread out?
- Does instruction tuning shift the conflict resolution earlier/later?

## What we're NOT doing
- No more synergy task (already characterised, dead-end).
- No CoT (we already showed CoT trivially solves; not interesting).
- No 31B at this stage — base on E4B; only scale up if a clear circuit
  emerges and we need to test scale-invariance.

## Output
Each phase ends with a short `notes.md` capturing what was learned.
Final goal: a 2-3 paragraph blog-post-shaped summary of how Gemma 4
resolves image↔text conflicts at the residual level.
