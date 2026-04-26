# gemma4-bridge-probe

Mech-interp probes of cross-modal information flow in Google's Gemma 4 multimodal models (E2B, E4B, E4B-it). The goal: localize **where, inside the network, image content gets read into the text-side residual stream** when image and text disagree.

## TL;DR findings

1. **Image readout is layer-localized.** Patching image-token residuals between matched runs has effect concentrated in the lower-middle third of the network:
   - E4B: L11–23, peak L21
   - E4B-it: L11–23, peak L17
   - E2B: L9–13, peak L13

   Pre-window: text positions already absorbed image content via layer-0 attention; image-only patches can't override. Post-window: color info has migrated out of image-token positions; patching is a no-op.

2. **Instruction tuning inverts modality preference under conflict.** Base E4B prefers the explicit text rule (text-map 0.53 vs visual 0.41); E4B-it prefers the rendered visual (visual 0.42 vs text-map 0.28). The reweighting lives in L25–41; the readout circuit itself is unchanged. Clean mech-interp fingerprint of RLHF.

3. **The L42 dump is universal.** Logit lens shows the final color logit barely changes through most layers, then jumps massively at the last LM layer (E4B bridge: gold-vs-mean +2.2 → +8.8 just at L42). Same pattern visible in the upstream synergy task. Treat L42 separately in any Gemma 4 mech-interp work — don't average over late layers.

4. **Natural-prior leak.** Even with explicit `apple is blue` mapping, models emit `red` 12–27% of the time. Bridge accuracy is a competition between in-context rule and pretrained association. Smaller / IT models leak more.

## Origin

The original ambition was a fused **synergy** task: a color-binding image + cyclic ICL deduction (find the upstream code in `upstream_synergy/`). It failed at chance across the entire Gemma 4 family — no isolable circuit for binding-then-cycle fusion. Steering and per-head ablation found nothing.

`upstream_synergy/synergy_bridge.py` cut the task down to a single bridge: image of one word → text-map → emit color. That works (0.69 acc on E4B vs 0.25 chance), with two failure modes — natural-prior leak, and rendered-color winning under conflict. That gave a working circuit with a controllable conflict knob, which is what `bridge_probe/` (this repo's main folder) characterizes.

## Repo layout

```
.
├── b1_baseline.py          # cleaner colors, N=64 seeds, 4 cells per model
├── b2_logit_lens.py        # last-token residual through final_norm + lm_head per layer
├── b3_image_patch.py       # image-token activation patching across layers
├── b4_single.py            # single-trial walkthrough (paired with SINGLE_TRIAL_WRITEUP.md)
├── b4_plot.py              # plot helpers
├── results/                # per-model JSON + PNG outputs (committed)
│   ├── google_gemma-4-E2B/
│   ├── google_gemma-4-E4B/
│   └── google_gemma-4-E4B-it/
├── PLAN.md                 # original plan, scope, what's NOT in scope
├── notes.md                # results writeup with all numbers
├── SINGLE_TRIAL_WRITEUP.md # standalone walkthrough of the patch_single.png plot
└── upstream_synergy/       # the dead-end synergy task this work descended from
```

## Reproducing

Hardware: tested on RTX 5090 (32 GB). E4B fits comfortably; E2B is small. No multi-GPU sharding needed.

```bash
pip install -r requirements.txt

python b1_baseline.py --model google/gemma-4-E4B
python b2_logit_lens.py --model google/gemma-4-E4B
python b3_image_patch.py --model google/gemma-4-E4B
python b4_single.py
```

Each script prints a summary, dumps JSON to `results/<model>/`, and (where applicable) writes a PNG.

Cross-check on `google/gemma-4-E2B` and `google/gemma-4-E4B-it` by swapping `--model`. Logs from prior runs are committed at the repo root (`b{1,2,3}_google_gemma-4-*.log`).

## Key plot

`results/google_gemma-4-E4B/patch_single.png` — single-trial illustration of the readout window. `SINGLE_TRIAL_WRITEUP.md` walks through it from scratch (no prior project context required).

## Open ends / next probes

- **Per-head ablation L25–42** to localize the IT modality flip. Hypothesized to be a small set of late-layer attention heads.
- **Text-position patching** to isolate the layer-0 leak path that prevents full B→A recovery at the readout peak.
- **Non-color attributes** (position, font, size) to test whether the readout window is content-specific or attribute-general.
- **Multi-image prompts** — does each image get its own readout window, or do they share?

## What's deliberately out of scope

- The fused synergy task (already characterized as dead-end across the family).
- CoT (trivially solves; not interesting for mech-interp).
- 31B scale-up (only worth it if a clear circuit emerges that needs scale-invariance testing).

## Status

Paused as of 2026-04-26. Cross-model sweep + single-trial writeup done. Resumes when the open ends above get picked up.
