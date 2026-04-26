"""Phase 1.5: diagnostic probes + free-generation transcripts.

Three cells on E4B base (the strongest model):

A. binding_readout: image + 'The color of {noun} is' -> color
   Tests: does vision-text fusion encode the noun->color binding at all?

B1. color_in_noun_out: image + color rule + 'After {color}:' -> noun
   Tests: can model do color->next-color->noun-of-that-color (one fusion step,
   image used only for color->noun lookup)?

B2. noun_in_color_out: image + color rule + 'After {noun}:' -> color
   Tests: can model do noun->color (image)->next-color (text)? Skips the
   final color->noun lookup; isolates the FIRST fusion step.

For each cell, also dump per-trial examples: prompt -> top-3 in restricted
vocab + a 20-token free generation, so we can SEE what the model is doing.
"""
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from synergy_color_binding import (CANON_BIND, COLORS, NOUNS, build_color_demos,
                                   cycle_next_color, make_image)

N_SEEDS_PER_QW = 5
MODEL_ID = "google/gemma-4-E4B"
OUT = Path("results_synergy_phase1p5")
OUT.mkdir(exist_ok=True)


@torch.no_grad()
def main():
    print(f"##### {MODEL_ID} #####", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto").eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)

    img_token = getattr(proc, "image_token", "<|image|>")
    tok = proc.tokenizer
    color_toks = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]
    noun_toks  = [tok.encode(" " + n, add_special_tokens=False)[-1] for n in NOUNS]
    canon_img = make_image(CANON_BIND, layout_seed=0,
                           path=OUT / "image_canonical.png")

    transcripts = {}
    summary = {}

    def run(cell_name, prompt_fn, anchors, anchor_names, gold_fn, dump_examples=4):
        n = 0; n_correct = 0; ranks = []
        examples = []
        per_query_words = NOUNS if "noun" in cell_name and "out" not in cell_name \
            and cell_name != "color_in_noun_out" else (
                COLORS if cell_name == "color_in_noun_out" else NOUNS)
        # determine query domain: A and B2 query nouns; B1 queries colors
        if cell_name == "color_in_noun_out":
            qw_domain = COLORS
        else:
            qw_domain = NOUNS
        for qi, qw in enumerate(qw_domain):
            for s in range(N_SEEDS_PER_QW):
                rng = random.Random(s * 11 + qi)
                text, use_img = prompt_fn(qw, rng)
                if use_img:
                    inputs = proc(text=f"{img_token}\n{text}", images=canon_img,
                                  return_tensors="pt").to(model.device)
                else:
                    inputs = proc(text=text, return_tensors="pt").to(model.device)
                logits = model(**inputs).logits[0, -1].float().cpu().numpy()
                restricted = logits[anchors]
                order = np.argsort(-restricted)
                gold_str = gold_fn(qw)
                gold_local = anchor_names.index(gold_str)
                rk = int(np.where(order == gold_local)[0][0])
                ranks.append(rk)
                if rk == 0:
                    n_correct += 1
                n += 1
                # free-gen for some
                if len(examples) < dump_examples:
                    gen = model.generate(**inputs, max_new_tokens=12,
                                         do_sample=False)
                    new_ids = gen[0, inputs.input_ids.shape[1]:]
                    new_txt = tok.decode(new_ids, skip_special_tokens=True)
                    top3 = [(anchor_names[i], float(restricted[i]))
                            for i in order[:3]]
                    examples.append({
                        "qw": qw, "gold": gold_str, "rank_of_gold": rk,
                        "top3": top3, "free_gen": new_txt,
                        "prompt_tail": text[-200:],
                    })
        summary[cell_name] = {
            "top1": n_correct / n, "mean_rank": float(np.mean(ranks)), "n": n,
        }
        transcripts[cell_name] = examples
        print(f"\n[{cell_name}] top1={n_correct/n:.3f}  mr={np.mean(ranks):.2f}  n={n}",
              flush=True)
        for ex in examples:
            print(f"  qw={ex['qw']:>7} gold={ex['gold']:<7} rank={ex['rank_of_gold']}  "
                  f"top3={[(t[0], round(t[1],2)) for t in ex['top3']]}  "
                  f"free={ex['free_gen']!r}", flush=True)

    # A. binding_readout: image + 'The color of {noun} is'
    def prompt_A(qw, rng):
        return f"The color of {qw} is", True
    run("binding_readout", prompt_A,
        anchors=color_toks, anchor_names=COLORS,
        gold_fn=lambda qw: CANON_BIND[qw])

    # B1. color_in_noun_out: image + rule + 'After {color}:' -> noun
    # gold = noun whose canonical color is the +1-successor of the query color
    def prompt_B1(qw, rng):
        demos = build_color_demos(rng)
        return "\n".join(demos) + f"\nAfter {qw}:", True
    def gold_B1(qw):
        nxt = cycle_next_color(qw)
        for n, c in CANON_BIND.items():
            if c == nxt:
                return n
        return NOUNS[0]
    run("color_in_noun_out", prompt_B1,
        anchors=noun_toks, anchor_names=NOUNS, gold_fn=gold_B1)

    # B2. noun_in_color_out: image + rule + 'After {noun}:' -> color
    # gold = +1-successor color of the canonical color of the query noun
    def prompt_B2(qw, rng):
        demos = build_color_demos(rng)
        return "\n".join(demos) + f"\nAfter {qw}:", True
    def gold_B2(qw):
        return cycle_next_color(CANON_BIND[qw])
    run("noun_in_color_out", prompt_B2,
        anchors=color_toks, anchor_names=COLORS, gold_fn=gold_B2)

    # Also: the original combined task, but dumping examples this time.
    def prompt_C(qw, rng):
        demos = build_color_demos(rng)
        return "\n".join(demos) + f"\nAfter {qw}:", True
    def gold_C(qw):
        # noun whose canonical color = +1 of qw's color
        target_color = cycle_next_color(CANON_BIND[qw])
        return [n for n, c in CANON_BIND.items() if c == target_color][0]
    run("combined_with_traces", prompt_C,
        anchors=noun_toks, anchor_names=NOUNS, gold_fn=gold_C, dump_examples=8)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "transcripts.json").write_text(json.dumps(transcripts, indent=2))
    print("\n====== final ======", flush=True)
    for k, v in summary.items():
        print(f"  {k:<22} top1={v['top1']:.3f}  mr={v['mean_rank']:.2f}  n={v['n']}")


if __name__ == "__main__":
    main()
