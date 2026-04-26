"""Single-example version of b4. One concrete trial: qw=apple,
mapped color (gold) = blue, rendered (distractor) = orange.
Plot uses literal color names so the figure is interpretable without
prior context.
"""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

COLORS = ["red", "green", "blue", "orange"]
HEX = {"red": "#e60000", "green": "#00a000", "blue": "#0040d0",
       "orange": "#ff8000"}
MODEL_ID = "google/gemma-4-E4B"

QW = "apple"
GOLD = "blue"          # what text mapping says
DISTRACTOR = "orange"  # what the image is rendered in (run B)


def font(sz=56):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        try: return ImageFont.truetype(p, sz)
        except OSError: continue
    return ImageFont.load_default()


def render_word(word, color, W=320, H=160):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f = font(56)
    bb = d.textbbox((0, 0), word, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((W - tw) / 2, (H - th) / 2), word, fill=color, font=f)
    return img


def find_image_positions(input_ids):
    ids = input_ids.cpu().tolist()
    bs = bl = 0; i = 0
    while i < len(ids):
        j = i + 1
        while j < len(ids) and ids[j] == ids[i]: j += 1
        if j - i > bl: bl = j - i; bs = i
        i = j
    return list(range(bs, bs + bl))


def softmax(x):
    a = x - x.max(); e = np.exp(a); return e / e.sum()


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
    color_toks = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]
    layers_module = model.model.language_model.layers
    n_layers = len(layers_module)

    text = ("apple is blue. tree is orange. moon is red. car is green.\n"
            "Using the rules above, the color of the object in the image is:")
    img_A = render_word(QW, color=HEX[GOLD])
    img_B = render_word(QW, color=HEX[DISTRACTOR])

    inp_A = proc(text=f"{img_token}\n{text}", images=img_A,
                 return_tensors="pt").to(model.device)
    inp_B = proc(text=f"{img_token}\n{text}", images=img_B,
                 return_tensors="pt").to(model.device)
    img_pos = find_image_positions(inp_A.input_ids[0])

    out_A = model(**inp_A, output_hidden_states=True)
    cached_A = [h[0, img_pos, :].clone() for h in out_A.hidden_states]

    pa = softmax(out_A.logits[0, -1].float().cpu().numpy()[color_toks])
    out_B = model(**inp_B)
    pb = softmax(out_B.logits[0, -1].float().cpu().numpy()[color_toks])

    print(f"Run A (image=blue): " + ", ".join(f"P({c})={pa[i]:.3f}"
                                              for i, c in enumerate(COLORS)),
          flush=True)
    print(f"Run B (image=orange): " + ", ".join(f"P({c})={pb[i]:.3f}"
                                                for i, c in enumerate(COLORS)),
          flush=True)

    Ls = list(range(1, n_layers + 1))
    probs = []
    for L in Ls:
        target = cached_A[L].to(torch.bfloat16)
        positions = img_pos
        def hook(m, i_, o, _t=target, _p=positions):
            if isinstance(o, tuple):
                new = o[0].clone(); new[0, _p, :] = _t
                return (new,) + o[1:]
            new = o.clone(); new[0, _p, :] = _t
            return new
        h = layers_module[L - 1].register_forward_hook(hook)
        try:
            o = model(**inp_B)
        finally:
            h.remove()
        p = softmax(o.logits[0, -1].float().cpu().numpy()[color_toks])
        probs.append(p)
    probs = np.array(probs)   # (L, 4)

    # plot
    fig, ax = plt.subplots(figsize=(9, 5))
    label_map = {"blue": "P(blue) — text-map answer (also image in A)",
                 "orange": "P(orange) — rendered color in B",
                 "red": "P(red)", "green": "P(green)"}
    plot_color = {"blue": "#1a5fff", "orange": "#ff8000",
                  "red": "#cc1f1a", "green": "#1a8a3a"}
    for i, c in enumerate(COLORS):
        ax.plot(Ls, probs[:, i], "o-", color=plot_color[c],
                label=label_map[c],
                linewidth=2 if c in (GOLD, DISTRACTOR) else 1,
                alpha=1.0 if c in (GOLD, DISTRACTOR) else 0.5)
        ax.axhline(pb[i], color=plot_color[c], linestyle=":", alpha=0.4)
    ax.axhline(0.25, color="k", linestyle="--", alpha=0.2, label="chance 0.25")
    ax.set_xlabel("Patch layer L  (image-tokens of run B replaced with run A's at L)")
    ax.set_ylabel("Softmax probability over 4 colors")
    ax.set_title(f"E4B — single trial: word='apple', text says blue, image renders orange.\n"
                 f"Run B baseline: P(blue)={pb[2]:.2f}, P(orange)={pb[3]:.2f}.  "
                 f"Run A baseline: P(blue)={pa[2]:.2f}.")
    ax.set_ylim(0, 1)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_dir = Path("results") / MODEL_ID.replace("/", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "patch_single.png", dpi=140)
    print(f"saved {out_dir}/patch_single.png", flush=True)


if __name__ == "__main__":
    main()
