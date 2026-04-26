# Image-token activation patching: a single-trial walkthrough

This file accompanies `results/google_gemma-4-E4B/patch_single.png`. It
explains the prompts, the patching procedure, and how to read the plot
without any prior context on the broader project.

## What we want to know

Gemma 4 E4B is a multimodal model: it can take an image and a text
prompt together and produce a text continuation. We want to know **where
inside the network the image's content is actually being read by the
text-side of the model**. Not "where the image is stored" (that's the
image-token positions, which are known) but "at which transformer layer
does the image's information get copied into the residual that drives
the answer."

We do this with a controlled conflict: the text says one thing, the
image shows another, and we measure which one wins. Then we patch
between two runs to localise *where* the model commits to its answer.

## The single trial

We use one specific (image, text) pair.

The **text prompt** (identical in both runs):

> apple is blue. tree is orange. moon is red. car is green.
> Using the rules above, the color of the object in the image is:

If the model uses the text mapping, the answer is `blue` — that's what
the rules say `apple` is.

We then run the model on **two different images** of the word `apple`:

- **Run A**: image is the word `apple` rendered in **blue**. The image
  agrees with the text rule. Easy, model should answer `blue`.
- **Run B**: image is the word `apple` rendered in **orange**. The
  image conflicts with the text rule. The model has to pick.

What happens unaided:

```
Run A (image=blue):    P(blue)=0.45  P(orange)=0.19  P(red)=0.13  P(green)=0.24
Run B (image=orange):  P(blue)=0.32  P(orange)=0.28  P(red)=0.15  P(green)=0.25
```

Run B is the conflict case. The model's answer drifts from the text-map
answer (blue) toward the rendered visual (orange) — it's not 50/50
either way, but it's clearly being pulled by the image.

We want to know **at which layers** the image is doing the pulling.

## Activation patching, applied here

Inside the network, both runs have the same input tokens (the text
`apple is blue. ...` plus a fixed image-token placeholder sequence).
The image goes through a vision encoder, which produces ~256 vectors
that get inserted into the model's sequence at the image-token
positions. Run A and Run B differ only in those 256 vectors — A's
encode "apple in blue", B's encode "apple in orange".

The model has 42 transformer layers. At each layer L, every token
position in the sequence has a residual vector. The image-token
positions evolve through the layers like any other position.

The patch:

1. Forward Run A. Cache the residual at the image-token positions at
   every layer L (so we have `cached_A[L]` for L = 1..42).
2. Forward Run B, but at layer L's input, **overwrite** the image-token
   residuals with `cached_A[L]`. Leave every other position alone.
3. Continue the forward pass. Read off the final color probabilities.

We do this independently for each L from 1 to 42 and plot the result.

The intuition: if patching at layer L makes Run B's answer move toward
Run A's (i.e. P(blue) goes up, P(orange) goes down), it means at layer
L the image-token residuals are still actively being read into the
text-side of the model. If patching has no effect, either the image
content has already been read out and stored elsewhere, or it hasn't
been read yet but text positions are already committed.

## Reading the plot

`patch_single.png` shows four lines, one per color, plotting softmax
probability after patching at each layer L:

- **Blue line (P(blue))** — the text-map answer. Higher is "patch
  succeeded in pulling the model toward blue."
- **Orange line (P(orange))** — the rendered color in B. Higher is
  "patch failed; model is sticking with what B's image actually shows."
- **Red and green** — irrelevant; just there because softmax sums to 1.

Dotted horizontals are the un-patched baselines for run B.

Three regimes:

**L = 1 to ~9.** Patch has essentially no effect. Probabilities sit at
baseline (P(blue)=0.32, P(orange)=0.28). Even though we replaced the
image-token residuals with A's, the text-side is unchanged and already
locked in. Image positions at these depths haven't been read by
attention into the answer yet.

**L = 11 to ~22.** Patch pulls B toward A's answer. P(blue) climbs to
~0.45 (matches A's baseline of 0.45 — i.e. patching here fully recovers
A's answer from B). P(orange) drops to ~0.15. This is the **readout
window**: at these layers, attention is actively copying image-token
content into the text-side residuals. Replacing image-token residuals
with A's means downstream layers see "blue" instead of "orange" and
emit "blue" accordingly.

**L = 24 onward.** Snap back to baseline. The image's color has already
left the image-token positions — it's stored in text-side residuals by
now, and patching the (now-irrelevant) image positions does nothing.

## What the plot tells us

For this prompt structure on Gemma 4 E4B:

- Cross-modal information flow is **localised in time**. The image's
  color content gets copied into the text stream over a narrow band of
  ~12 layers (≈26-55% depth), not gradually across all layers.
- After the readout, the image-token positions are essentially dead
  weight as far as the answer is concerned. The model has finished
  reading.
- Patching cannot fully convert B to A even at the readout's peak. The
  best we can do is recover A's baseline. This means a small amount of
  image content escapes via paths we don't patch (most likely the very
  first layer's attention into text positions).
