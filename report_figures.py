"""
report_figures.py - extra figures used in the project report.

    python report_figures.py      (after evaluate.py)

Saves in outputs/:
  architecture.png     block diagram of the autoencoder
  noise_samples.png    one photo with every test noise setting
  psnr_vs_noise.png    PSNR of every method against the noise strength
  gui_modes.png        what the three GUI modes produce on one photo
"""

import csv

import numpy as np

import config
import dataset
import utils

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from tensorflow import keras

OUT = config.OUTPUT_DIR
PHOTO = config.PHOTO_DIR / "101085.jpg"


def architecture():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    blocks = [  # x, y, height, label, colour
        (0.2, 1.4, 1.8, "Noisy\nimage\nH×W×3", "#dddddd"),
        (1.5, 1.2, 2.2, "Enc 1\n64\nH×W", "#c6dbef"),
        (2.8, 1.5, 1.6, "Enc 2\n128\nH/2", "#9ecae1"),
        (4.1, 1.75, 1.1, "Enc 3\n256\nH/4", "#6baed6"),
        (5.4, 1.95, 0.7, "Bottleneck\n512, H/8", "#4292c6"),
        (6.9, 1.75, 1.1, "Dec 1\n256\nH/4", "#fdd0a2"),
        (8.2, 1.5, 1.6, "Dec 2\n128\nH/2", "#fdae6b"),
        (9.5, 1.2, 2.2, "Dec 3\n64\nH×W", "#fd8d3c"),
        (10.8, 1.4, 1.8, "Noise\nestimate\nH×W×3", "#dddddd"),
    ]
    for x, y, h, text, colour in blocks:
        ax.add_patch(FancyBboxPatch((x, y), 1.0, h, boxstyle="round,pad=0.03",
                                    fc=colour, ec="black", lw=1))
        ax.text(x + 0.5, y + h / 2, text, ha="center", va="center", fontsize=8.5)
    for (x1, *_), (x2, *_) in zip(blocks[:-1], blocks[1:]):
        ax.annotate("", (x2, 2.3), (x1 + 1.0, 2.3), arrowprops=dict(arrowstyle="->"))
    for enc, dec in ((1, 7), (2, 6), (3, 5)):
        x1 = blocks[enc][0] + 0.5
        x2 = blocks[dec][0] + 0.5
        top = blocks[enc][1] + blocks[enc][2] + 0.15
        ax.annotate("", (x2, top), (x1, top),
                    arrowprops=dict(arrowstyle="->", ls="--", connectionstyle="arc3,rad=-0.25"))
    ax.text(6.0, 4.35, "skip connections (concatenate)", ha="center", fontsize=9, style="italic")
    ax.text(3.1, 0.75, "Encoder: 2 × (Conv 3×3 + ReLU), MaxPool 2×2", ha="center", fontsize=9)
    ax.text(9.0, 0.75, "Decoder: Upsample 2×, concat, 2 × (Conv 3×3 + ReLU)", ha="center", fontsize=9)
    ax.text(6.0, 0.15, "Output:  denoised image = noisy image − noise estimate  (residual learning)",
            ha="center", fontsize=10, weight="bold")
    fig.savefig(OUT / "architecture.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_photo():
    img = np.asarray(Image.open(PHOTO).convert("RGB"), dtype=np.float32) / 255.0
    return img[:304, :464]


def noise_samples(clean):
    settings = [("Clean", None, None, None),
                ("Gaussian σ=0.10", "gaussian", 0.10, None), ("Gaussian σ=0.20", "gaussian", 0.20, None),
                ("Gaussian σ=0.30", "gaussian", 0.30, None), ("S&P 5%", "salt_pepper", None, 0.05),
                ("S&P 10%", "salt_pepper", None, 0.10), ("S&P 20%", "salt_pepper", None, 0.20)]
    crop = clean[40:200, 120:360]
    fig, axes = plt.subplots(1, 7, figsize=(16, 2.6))
    for ax, (title, kind, s, a) in zip(axes, settings):
        img = crop if kind is None else dataset.add_noise(
            crop, noise_type=kind, noise_factor=s, sp_amount=a, rng=np.random.default_rng(1))
        ax.imshow(img)
        ax.set_title(title if kind is None else "%s\n%.2f dB" % (title, utils.psnr(crop, img)), fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "noise_samples.png", dpi=150)
    plt.close(fig)


def psnr_vs_noise():
    rows = [r for r in csv.DictReader(open(OUT / "evaluation_results.csv")) if r["test_set"].startswith("BSDS")]
    methods = ["Noisy input", "Gaussian blur", "Median filter", "Bilateral filter", "Non-local means",
               "Autoencoder (ours)"]
    groups = [("Gaussian noise", ["Gaussian s=0.10", "Gaussian s=0.20", "Gaussian s=0.30"], [0.10, 0.20, 0.30], "σ"),
              ("Salt-and-pepper noise", ["S&P 5%", "S&P 10%", "S&P 20%"], [5, 10, 20], "corrupted pixels (%)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, (title, labels, xs, xlabel) in zip(axes, groups):
        for m in methods:
            ys = [float(next(r["psnr_db"] for r in rows if r["noise"] == lab and r["method"] == m)) for lab in labels]
            ax.plot(xs, ys, marker="o", lw=2.5 if "ours" in m else 1.3,
                    color="black" if "ours" in m else None, label=m)
        ax.set_title(title + " (BSDS500 photos)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("PSNR (dB)")
        ax.set_xticks(xs)
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "psnr_vs_noise.png", dpi=150)
    plt.close(fig)


def gui_modes(model, clean):
    g = dataset.add_noise(clean, noise_type="gaussian", noise_factor=0.25, rng=np.random.default_rng(3))
    sp = dataset.add_noise(clean, noise_type="salt_pepper", sp_amount=0.15, rng=np.random.default_rng(3))
    small = cv2.resize(clean, (232, 152), interpolation=cv2.INTER_AREA)
    bad = np.clip(cv2.GaussianBlur(small, (0, 0), 0.8)
                  + np.random.default_rng(3).normal(0, 0.07, small.shape), 0, 1).astype(np.float32)
    rows = [("Gaussian mode (σ = 0.25)", g, utils.denoise_full_image(model, g), clean),
            ("Salt & Pepper mode (15%)", sp, utils.denoise_full_image(model, sp), clean),
            ("Fix my photo mode", bad, utils.enhance_image(model, bad), None)]
    fig, axes = plt.subplots(3, 2, figsize=(10, 10))
    for (title, inp, out, ref), (a1, a2) in zip(rows, axes):
        a1.imshow(inp)
        a2.imshow(out)
        if ref is not None:
            a1.set_title("%s: input  %.2f dB" % (title, utils.psnr(ref, inp)), fontsize=10)
            a2.set_title("Output  %.2f dB, SSIM %.3f" % (utils.psnr(ref, out), utils.ssim(ref, out)), fontsize=10)
        else:
            a1.set_title("%s: input %d×%d (noisy + blurry)" % (title, inp.shape[1], inp.shape[0]), fontsize=10)
            a2.set_title("Output %d×%d (denoised, sharpened, 2× upscaled)" % (out.shape[1], out.shape[0]), fontsize=10)
        a1.axis("off")
        a2.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "gui_modes.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    model = keras.models.load_model(str(config.MODEL_PATH), compile=False)
    utils.disable_xla(model)
    print("parameters:", model.count_params())
    clean = load_photo()
    architecture()
    noise_samples(clean)
    psnr_vs_noise()
    gui_modes(model, clean)
    print("saved figures in", OUT)
