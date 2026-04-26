"""Logit lens on the combined task. Single prompt, qw=apple.

Caches the last-token residual at every LM layer, applies final_norm + lm_head
to each, and reports:
  - top-5 over the full vocab
  - logits restricted to the 4 noun anchors
  - logits restricted to the 4 color anchors
"""
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from synergy_color_binding import CANON_BIND, COLORS, NOUNS, make_image

MODEL_ID = "google/gemma-4-E4B"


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
    color_toks = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]

    img = make_image(CANON_BIND, layout_seed=0)  # layout: moon, apple, tree, car
    demos = [
        "Next after blue: yellow",
        "Next after red: green",
        "Next after yellow: red",
        "Next after green: blue",
    ]
    qw = "apple"
    text = "\n".join(demos) + f"\nAfter {qw}:"
    print(f"\nPrompt (text part after image):\n{text}\n", flush=True)
    inputs = proc(text=f"{img_token}\n{text}", images=img,
                  return_tensors="pt").to(model.device)

    # We need hidden states at every layer. Use output_hidden_states.
    out = model(**inputs, output_hidden_states=True)
    # out.hidden_states is a tuple length n_layers+1 (embeddings + each layer's output)
    # Each (1, T, dim).
    hs = out.hidden_states  # length 43 for E4B (42 layers + embed)
    # The final norm + lm_head are exposed:
    final_norm = model.model.language_model.norm
    lm_head = model.lm_head

    # Final logits sanity
    final_logits = out.logits[0, -1].float().cpu().numpy()
    print("=== Final-output logits (last token) ===", flush=True)
    top5 = np.argsort(-final_logits)[:5]
    for i in top5:
        print(f"  {tok.decode([int(i)]).strip()!r:<15} {final_logits[i]:.3f}", flush=True)
    print("  Restricted to nouns:", flush=True)
    for n, t in zip(NOUNS, noun_toks):
        print(f"    {n:<8} {final_logits[t]:.3f}", flush=True)
    print("  Restricted to colors:", flush=True)
    for c, t in zip(COLORS, color_toks):
        print(f"    {c:<8} {final_logits[t]:.3f}", flush=True)

    # Logit lens per layer
    print("\n=== Logit lens (last-token residual at each layer -> final_norm -> lm_head) ===",
          flush=True)
    print(f"{'L':>3} | top1 (vocab)              | nouns: apple tree moon car  | "
          f"colors: red gr bl yl | top-noun  top-color", flush=True)

    n_layers = len(hs) - 1
    rows = []
    for L in range(len(hs)):
        h = hs[L][0, -1].to(model.device)
        h_normed = final_norm(h.unsqueeze(0))
        logits = lm_head(h_normed).squeeze(0).float().cpu().numpy()
        top1_id = int(np.argmax(logits))
        top1_str = tok.decode([top1_id]).strip()
        nlogits = [logits[t] for t in noun_toks]
        clogits = [logits[t] for t in color_toks]
        top_noun = NOUNS[int(np.argmax(nlogits))]
        top_color = COLORS[int(np.argmax(clogits))]
        rows.append((L, top1_str, nlogits, clogits, top_noun, top_color))

    # Print every 4 layers + last few
    show = sorted(set(list(range(0, n_layers + 1, 4)) + list(range(35, n_layers + 1))))
    for L in show:
        _, top1_str, nlogits, clogits, top_noun, top_color = rows[L]
        nl_str = " ".join(f"{x:5.1f}" for x in nlogits)
        cl_str = " ".join(f"{x:5.1f}" for x in clogits)
        print(f"{L:>3} | {top1_str!r:<24} | {nl_str} | {cl_str} | "
              f"{top_noun:<6}    {top_color}", flush=True)

    # also: which layer first puts the right noun (gold = tree) at top among nouns?
    print("\n=== When does each candidate become the top-noun? ===", flush=True)
    target_seq = []
    for L in range(len(rows)):
        target_seq.append(rows[L][4])  # top_noun
    # find runs
    prev = None
    for L, n in enumerate(target_seq):
        if n != prev:
            print(f"  layer {L:>2}: top-noun -> {n}", flush=True)
            prev = n


if __name__ == "__main__":
    main()
