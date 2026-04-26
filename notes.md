# Bridge probe — results summary

## Setup
Single image (a noun rendered as text in a chosen color) + text providing
a non-natural noun→color mapping (`apple is blue. tree is orange. ...`) +
query "the color of the object in the image is:". Four cells:

| cell                | image                       | text rule | answer source           |
| ------------------- | --------------------------- | --------- | ----------------------- |
| ocr                 | noun in black               | none      | image (word identity)   |
| reverse_colorread   | noun in non-natural color   | none      | image (rendered color)  |
| bridge              | noun in black               | mapping   | text-mapping color      |
| bridge_distractor   | noun in *wrong* color       | mapping   | text-mapping color      |

`bridge_distractor` is the conflict cell: rendered color says one thing,
text mapping says another.

## Headline numbers (cleaner colours, N=64)

```
                  ocr   color  bridge  bridge_distractor (map / distr)
gemma-4-E4B       1.00  1.00   0.69    0.53 / 0.41
gemma-4-E4B-it    1.00  1.00   0.56    0.28 / 0.42
gemma-4-E2B       1.00  1.00   0.50    0.56 / 0.28
```

All three models read the image perfectly in isolation. They differ in
how they resolve the conflict.

## Logit lens (last-token residual at every LM layer, projected to color
anchors via `final_norm + lm_head`)

- **bridge** (no conflict): the gold logit ramps up from ~mid-network and
  jumps massively at the last LM layer (E4B: gap +8.77 at L42, E2B:
  +3.46 at L35). Single-layer answer-commit.
- **bridge_distractor** (conflict): the same final-layer commit occurs,
  but it commits to different things:
  - E4B base: weakly to text-map gold (final gap +2.19)
  - E4B-it: strongly to **distractor** (final gap −3.21)
  - E2B base: weakly to text-map gold (+0.50, after oscillation)

## Image-token activation patching (the b3 result, see methodology
below) — readout window

Patching image-token residuals at layer L from a "supports gold"
rendering into a "supports distractor" rendering, measuring the effect
on final color logits:

| model   | no-effect | **readout window**             | post-readout no-effect |
| ------- | --------- | ------------------------------ | ----------------------- |
| E4B     | L1–L9     | L11–L23, peak L21 (gold→0.88) | L25+                    |
| E4B-it  | L1–L9     | L11–L23, peak L17 (gold→0.69) | L25+                    |
| E2B     | L1–L7     | L9–L13, peak L13 (gold→0.69)  | L15+                    |

So image colour is "read into" the LM around the *lower-middle* third of
the network and migrates out of the image-token positions by ~half-way.

## Synthesis

1. The image-readout circuit is universal across the Gemma 4 family.
   Same window structure, same migration pattern, scales linearly with
   depth.
2. The differences across models live in **layers 25+**, after the
   readout. Late layers re-weight modalities differently.
3. Instruction tuning specifically **inverts the modality preference**:
   base models prefer the explicit text rule, IT prefers the rendered
   visual signal. This is a clean mech-interp fingerprint of RLHF.
4. The "L42 dump" we found in synergy is universal — the final LM layer
   does most of the answer commit, regardless of task.

## Loose ends / next probes

- Why does IT flip preference? Likely a small set of late-layer attention
  heads. Per-head ablation across L25–42 should localise.
- Is the readout window content-specific (only colour) or general
  (any rendered attribute, e.g. position, font)? Reverse_colorread cell
  doesn't distinguish them; would need a multi-attribute test.
- Single-image setup. Does the same window structure hold for multi-image
  prompts, or does each image get its own pass?
