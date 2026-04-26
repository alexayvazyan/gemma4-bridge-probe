"""Logit lens on the same prompt without the image."""
import time

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from synergy_color_binding import COLORS, NOUNS

MODEL_ID = "google/gemma-4-E4B"


@torch.no_grad()
def main():
    print(f"loading {MODEL_ID}...", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto").eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    tok = proc.tokenizer
    noun_toks = [tok.encode(" " + n, add_special_tokens=False)[-1] for n in NOUNS]
    color_toks = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]

    demos = [
        "Next after blue: yellow",
        "Next after red: green",
        "Next after yellow: red",
        "Next after green: blue",
    ]
    qw = "apple"
    text = "\n".join(demos) + f"\nAfter {qw}:"
    print(f"\nPrompt:\n{text}\n", flush=True)
    inputs = proc(text=text, return_tensors="pt").to(model.device)

    out = model(**inputs, output_hidden_states=True)
    hs = out.hidden_states
    final_norm = model.model.language_model.norm
    lm_head = model.lm_head

    final_logits = out.logits[0, -1].float().cpu().numpy()
    print("=== Final-output logits ===", flush=True)
    top5 = np.argsort(-final_logits)[:5]
    for i in top5:
        print(f"  {tok.decode([int(i)]).strip()!r:<15} {final_logits[i]:.3f}", flush=True)
    print("  Restricted to nouns:", flush=True)
    for n, t in zip(NOUNS, noun_toks):
        print(f"    {n:<8} {final_logits[t]:.3f}", flush=True)
    print("  Restricted to colors:", flush=True)
    for c, t in zip(COLORS, color_toks):
        print(f"    {c:<8} {final_logits[t]:.3f}", flush=True)

    print("\n=== Logit lens per layer ===", flush=True)
    print(f"{'L':>3} | top1 (vocab)            | apple tree moon car  | red gr bl yl |"
          f" top-noun  top-color", flush=True)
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

    show = sorted(set(list(range(0, len(hs), 4)) + list(range(35, len(hs)))))
    for L in show:
        _, top1_str, nlogits, clogits, top_noun, top_color = rows[L]
        nl_str = " ".join(f"{x:5.1f}" for x in nlogits)
        cl_str = " ".join(f"{x:5.1f}" for x in clogits)
        print(f"{L:>3} | {top1_str!r:<22} | {nl_str} | {cl_str} | "
              f"{top_noun:<6}    {top_color}", flush=True)

    print("\n=== top-color trajectory ===", flush=True)
    prev = None
    for L in range(len(rows)):
        c = rows[L][5]
        if c != prev:
            print(f"  layer {L:>2}: top-color -> {c}", flush=True)
            prev = c


if __name__ == "__main__":
    main()
