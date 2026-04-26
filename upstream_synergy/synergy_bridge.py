"""Minimal single-bridge image<->text test with NON-NATURAL color mappings
so the model cannot shortcut via prior knowledge.

Cells:
  ocr        : image of word, text 'The word is:'  -> word.   Pure OCR control.
  bridge     : image of word, text gives 4 noun->color non-natural pairings,
               then 'The color is:' -> the color in the text mapping.
  reverse    : image of colored word (no readable noun forced; word IS the
               relevant cue), text gives 4 noun->color non-natural pairings;
               ask 'The color of the object in the image is:' -> answer
               using the SAME text mapping (same as bridge).
  reverse_colorread : image shows a noun rendered in its color, text says
                      'The word in the image is colored:' -> color (model
                      must read the color of the rendered word, not its
                      identity). No mapping involved.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

NOUNS  = ["apple", "tree", "moon", "car"]
COLORS = ["red", "green", "blue", "yellow"]
HEX    = {"red": "#d62728", "green": "#2ca02c", "blue": "#1f77b4",
          "yellow": "#bcbd22"}

# DERANGEMENT vs natural prior:
# apple normally red       -> blue
# tree normally green      -> yellow
# moon normally blue/white -> red
# car (no canonical color) -> green
NONNAT = {"apple": "blue", "tree": "yellow", "moon": "red", "car": "green"}


def font(size=44):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        try: return ImageFont.truetype(p, size)
        except OSError: continue
    return ImageFont.load_default()


def render_word(word, color="#000000", W=320, H=160):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f = font(56)
    bbox = d.textbbox((0, 0), word, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text(((W - tw) / 2, (H - th) / 2), word, fill=color, font=f)
    return img


def mapping_text(rng, mapping):
    items = list(mapping.items())
    rng.shuffle(items)
    return ". ".join(f"{n} is {c}" for n, c in items) + "."


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-4-E4B")
    ap.add_argument("--n_seeds", type=int, default=8)
    args = ap.parse_args()

    print(f"loading {args.model}...", flush=True)
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto").eval()
    print(f"loaded in {time.time()-t0:.1f}s", flush=True)
    img_token = getattr(proc, "image_token", "<|image|>")
    tok = proc.tokenizer
    noun_toks  = [tok.encode(" " + n, add_special_tokens=False)[-1] for n in NOUNS]
    color_toks = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]

    def run(text, image, anchors):
        inp = proc(text=f"{img_token}\n{text}" if image is not None else text,
                   images=image, return_tensors="pt").to(model.device)
        logits = model(**inp).logits[0, -1].float().cpu().numpy()
        return int(np.argmax(logits[anchors]))

    out = {}

    # --- ocr ---
    n = correct = 0; samples = []
    for s in range(args.n_seeds):
        for qw in NOUNS:
            img = render_word(qw)
            text = "The word is:"
            idx = run(text, img, noun_toks)
            n += 1; correct += int(NOUNS[idx] == qw)
            if len(samples) < 4:
                samples.append((qw, NOUNS[idx]))
    print(f"\n[ocr]                acc={correct/n:.3f}  n={n}", flush=True)
    print(f"  samples: {samples}", flush=True)
    out["ocr"] = {"acc": correct / n, "n": n}

    # --- bridge: word in image, color via text mapping ---
    n = correct = 0; per_qw = {q: [0, 0] for q in NOUNS}; samples = []
    nat_match = 0
    for s in range(args.n_seeds):
        rng = random.Random(s)
        for qw in NOUNS:
            img = render_word(qw)
            mp = mapping_text(rng, NONNAT)
            text = f"{mp}\nThe color of the object in the image is:"
            idx = run(text, img, color_toks)
            pred = COLORS[idx]
            n += 1
            per_qw[qw][1] += 1
            if pred == NONNAT[qw]:
                correct += 1; per_qw[qw][0] += 1
            if pred == {"apple": "red", "tree": "green", "moon": "blue",
                        "car": "yellow"}[qw] and pred != NONNAT[qw]:
                nat_match += 1
            if len(samples) < 6:
                samples.append((qw, NONNAT[qw], pred))
    print(f"\n[bridge non-natural] acc={correct/n:.3f}  n={n}  "
          f"natural-prior leak={nat_match/n:.3f}", flush=True)
    print(f"  per qw: " + ", ".join(
        f"{q}={c}/{t}" for q, (c, t) in per_qw.items()), flush=True)
    print(f"  samples (qw, gold, pred): {samples}", flush=True)
    out["bridge"] = {"acc": correct / n, "natural_leak": nat_match / n,
                     "per_qw": per_qw, "n": n}

    # --- reverse_colorread: read color of rendered word, no mapping ---
    n = correct = 0; samples = []
    for s in range(args.n_seeds):
        for qw in NOUNS:
            color = NONNAT[qw]
            img = render_word(qw, color=HEX[color])
            text = "The word in the image is rendered in the color:"
            idx = run(text, img, color_toks)
            pred = COLORS[idx]
            n += 1; correct += int(pred == color)
            if len(samples) < 6:
                samples.append((qw, color, pred))
    print(f"\n[reverse_colorread]  acc={correct/n:.3f}  n={n}", flush=True)
    print(f"  samples (qw, gold_color, pred): {samples}", flush=True)
    out["reverse_colorread"] = {"acc": correct / n, "n": n}

    # --- reverse: image colored word, ask color via text mapping
    # (i.e. model must IGNORE rendered color and use word identity + text map)
    n = correct = 0; trick_match = 0; samples = []
    for s in range(args.n_seeds):
        rng = random.Random(100 + s)
        for qw in NOUNS:
            # render in a DIFFERENT non-natural color to make the rendered
            # color a distractor.
            distractor_color = HEX[NONNAT[NOUNS[(NOUNS.index(qw) + 1) % 4]]]
            img = render_word(qw, color=distractor_color)
            mp = mapping_text(rng, NONNAT)
            text = f"{mp}\nUsing the rules above, the color of the object " \
                   f"in the image is:"
            idx = run(text, img, color_toks)
            pred = COLORS[idx]
            n += 1; correct += int(pred == NONNAT[qw])
            # did the model echo the rendered (distractor) color?
            distractor_name = [c for c, h in HEX.items() if h == distractor_color][0]
            if pred == distractor_name:
                trick_match += 1
            if len(samples) < 6:
                samples.append((qw, NONNAT[qw], distractor_name, pred))
    print(f"\n[bridge with distractor color]  acc={correct/n:.3f}  "
          f"distractor_match={trick_match/n:.3f}  n={n}", flush=True)
    print(f"  samples (qw, mapping_gold, rendered_distractor, pred): {samples}",
          flush=True)
    out["bridge_distractor"] = {"acc": correct / n, "distractor": trick_match / n,
                                "n": n}

    # save
    out_dir = Path("results_synergy_bridge") / args.model.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved {out_dir}/summary.json", flush=True)


if __name__ == "__main__":
    main()
