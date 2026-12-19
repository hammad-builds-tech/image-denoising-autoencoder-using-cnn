"""
evaluate.py
===========
Full quantitative evaluation of the trained denoising autoencoder.

What it does
------------
1. Loads model.keras and two test sets:
     * the official CIFAR-10 test split (32 x 32 colour images), and
     * the held-out BSDS500 photos (every 10th photo, never used for training).
2. Corrupts every test image with several noise types and strengths
   (fixed random seed, so the numbers are repeatable).
3. Denoises them with the autoencoder and with four classical filters
   (Gaussian blur, median filter, bilateral filter, non-local means).
4. Reports MSE, PSNR and SSIM for every method and saves:
     outputs/evaluation_results.csv    every number in one table
     outputs/evaluation_summary.txt    readable summary (also printed)
     outputs/comparison_psnr.png       PSNR of all methods vs noise level
     outputs/comparison_examples.png   visual side-by-side comparison

For image denoising there is no "classification accuracy". The usual
accuracy measures are PSNR (dB, higher is better) and SSIM (0..1, higher is
better). SSIM x 100 can be read as a structural-similarity percentage.

Run:  python evaluate.py
"""

import csv
import sys
import time

import numpy as np

import config  # noqa: F401  (sets TensorFlow environment flags first)
import dataset
import utils

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras

SEED = 2026
CIFAR_SAMPLES = 2000        # CIFAR-10 test images per setting (of 10 000)
PHOTO_CROP = 256            # BSDS photos are centre-cropped to 256 x 256

# (label, noise_type, gaussian sigma, salt-and-pepper amount)
SETTINGS = [
    ("Gaussian s=0.10", "gaussian", 0.10, None),
    ("Gaussian s=0.20", "gaussian", 0.20, None),
    ("Gaussian s=0.30", "gaussian", 0.30, None),
    ("S&P 5%", "salt_pepper", None, 0.05),
    ("S&P 10%", "salt_pepper", None, 0.10),
    ("S&P 20%", "salt_pepper", None, 0.20),
]


# --------------------------------------------------------------------------
# Classical baselines (input / output: float32 image in [0, 1], H x W x C)
# --------------------------------------------------------------------------
def _u8(image):
    return (np.clip(image, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def _f32(image, channels):
    image = image.astype(np.float32) / 255.0
    return image.reshape(image.shape[:2] + (channels,))


def gaussian_blur(image):
    return np.clip(cv2.GaussianBlur(image, (3, 3), 0.8), 0, 1).reshape(image.shape)


def median_filter(image):
    return _f32(cv2.medianBlur(_u8(image), 3), image.shape[-1])


def bilateral_filter(image):
    return np.clip(cv2.bilateralFilter(image, 5, 0.15, 5), 0, 1).reshape(image.shape)


def nl_means(image):
    small = image.shape[0] <= 64
    window, search = (3, 7) if small else (7, 21)
    if image.shape[-1] == 3:
        out = cv2.fastNlMeansDenoisingColored(_u8(image), None, 15, 15, window, search)
    else:
        out = cv2.fastNlMeansDenoising(_u8(image), None, 15, window, search)
    return _f32(out, image.shape[-1])


BASELINES = [
    ("Gaussian blur", gaussian_blur),
    ("Median filter", median_filter),
    ("Bilateral filter", bilateral_filter),
    ("Non-local means", nl_means),
]
METHODS = ["Noisy input"] + [name for name, _ in BASELINES] + ["Autoencoder (ours)"]


# --------------------------------------------------------------------------
def load_photo_test_set():
    _, held_out = dataset.load_photos()
    crops = []
    for photo in held_out:
        h, w = photo.shape[:2]
        if min(h, w) < PHOTO_CROP:
            continue
        top, left = (h - PHOTO_CROP) // 2, (w - PHOTO_CROP) // 2
        crops.append(photo[top:top + PHOTO_CROP, left:left + PHOTO_CROP])
    return np.stack(crops).astype(np.float32) / 255.0


def metrics_for(clean, restored):
    mse = float(np.mean(utils.batch_mse(clean, restored)))
    psnr = float(np.mean(utils.batch_psnr(clean, restored)))
    ssim = float(np.mean([utils.ssim(c, r) for c, r in zip(clean, restored)]))
    return mse, psnr, ssim


def evaluate_set(name, model, clean, full_size, rows, examples):
    print("\n=== Test set: %s (%d images, %s) ===" % (name, len(clean), "x".join(map(str, clean.shape[1:]))))
    for label, noise_type, sigma, amount in SETTINGS:
        rng = np.random.default_rng(SEED)
        noisy = dataset.add_noise(clean, noise_type=noise_type,
                                  noise_factor=sigma, sp_amount=amount, rng=rng)
        outputs = {"Noisy input": noisy}
        for method, fn in BASELINES:
            outputs[method] = np.stack([fn(img) for img in noisy])
        start = time.time()
        if full_size:
            outputs["Autoencoder (ours)"] = np.stack(
                [utils.denoise_full_image(model, img) for img in noisy])
        else:
            outputs["Autoencoder (ours)"] = utils.denoise_batch(model, noisy)
        ae_time = (time.time() - start) / len(noisy) * 1000.0

        print("\n  %s   (autoencoder: %.1f ms / image)" % (label, ae_time))
        print("  %-20s %10s %10s %8s" % ("Method", "MSE", "PSNR", "SSIM"))
        for method in METHODS:
            mse, psnr, ssim = metrics_for(clean, outputs[method])
            rows.append({"test_set": name, "noise": label, "method": method,
                         "mse": round(mse, 6), "psnr_db": round(psnr, 3),
                         "ssim": round(ssim, 4)})
            print("  %-20s %10.5f %8.2f dB %8.4f" % (method, mse, psnr, ssim))
        examples[(name, label)] = {k: v[:1] for k, v in outputs.items()} | {"Clean": clean[:1]}


# --------------------------------------------------------------------------
def plot_psnr(rows, path):
    sets = sorted({r["test_set"] for r in rows})
    fig, axes = plt.subplots(1, len(sets), figsize=(7 * len(sets), 4.8))
    axes = np.atleast_1d(axes)
    labels = [s[0] for s in SETTINGS]
    for ax, test_set in zip(axes, sets):
        x = np.arange(len(labels))
        width = 0.8 / len(METHODS)
        for i, method in enumerate(METHODS):
            values = [next(r["psnr_db"] for r in rows if r["test_set"] == test_set
                           and r["noise"] == lab and r["method"] == method) for lab in labels]
            ax.bar(x + (i - len(METHODS) / 2 + 0.5) * width, values, width, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20)
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(test_set)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(examples, path):
    keys = [k for k in examples if k[0].startswith("BSDS")]
    keys = [k for k in keys if k[1] in ("Gaussian s=0.20", "S&P 10%")] or list(examples)[:2]
    cols = ["Clean"] + METHODS
    fig, axes = plt.subplots(len(keys), len(cols), figsize=(2.6 * len(cols), 2.9 * len(keys)))
    axes = np.atleast_2d(axes)
    for r, key in enumerate(keys):
        clean = examples[key]["Clean"][0]
        for c, col in enumerate(cols):
            img = examples[key][col][0]
            ax = axes[r, c]
            ax.imshow(np.clip(img.squeeze(), 0, 1), cmap="gray" if img.shape[-1] == 1 else None)
            ax.set_xticks([])
            ax.set_yticks([])
            title = col if col == "Clean" else "%s\n%.2f dB" % (col, utils.psnr(clean, img))
            ax.set_title(title, fontsize=8)
            if c == 0:
                ax.set_ylabel(key[1], fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_summary(rows, path):
    lines = ["Image Denoising Autoencoder - evaluation summary", "=" * 60, ""]
    for test_set in sorted({r["test_set"] for r in rows}):
        lines.append("Test set: %s" % test_set)
        lines.append("  %-18s %-20s %9s %8s" % ("Noise", "Method", "PSNR", "SSIM"))
        for r in rows:
            if r["test_set"] == test_set:
                lines.append("  %-18s %-20s %6.2f dB %8.4f"
                             % (r["noise"], r["method"], r["psnr_db"], r["ssim"]))
        ae = [r for r in rows if r["test_set"] == test_set and r["method"] == "Autoencoder (ours)"]
        noisy = [r for r in rows if r["test_set"] == test_set and r["method"] == "Noisy input"]
        lines.append("  Average autoencoder PSNR %.2f dB (noisy %.2f dB, gain %+.2f dB), "
                     "average SSIM %.4f (noisy %.4f)"
                     % (np.mean([r["psnr_db"] for r in ae]), np.mean([r["psnr_db"] for r in noisy]),
                        np.mean([r["psnr_db"] for r in ae]) - np.mean([r["psnr_db"] for r in noisy]),
                        np.mean([r["ssim"] for r in ae]), np.mean([r["ssim"] for r in noisy])))
        wins = 0
        for label, *_ in SETTINGS:
            best = max((r for r in rows if r["test_set"] == test_set and r["noise"] == label),
                       key=lambda r: r["psnr_db"])
            wins += best["method"] == "Autoencoder (ours)"
        lines.append("  Autoencoder best PSNR in %d of %d noise settings" % (wins, len(SETTINGS)))
        lines.append("")
    text = "\n".join(lines)
    path.write_text(text)
    return text


def main():
    config.ensure_dirs()
    if not config.MODEL_PATH.is_file():
        print("ERROR: model.keras not found - run  python train.py  first.")
        return 1
    print("Loading model: %s" % config.MODEL_PATH)
    model = keras.models.load_model(str(config.MODEL_PATH), compile=False)
    utils.disable_xla(model)
    print("Parameters: %s" % format(model.count_params(), ","))

    rows, examples = [], {}
    x_test = dataset.load_test_data()
    picks = np.random.default_rng(SEED).choice(len(x_test), CIFAR_SAMPLES, replace=False)
    evaluate_set("CIFAR-10 test (32x32)", model, x_test[picks], False, rows, examples)

    photos = load_photo_test_set()
    if len(photos):
        evaluate_set("BSDS500 held-out photos (256x256)", model, photos, True, rows, examples)

    out = config.OUTPUT_DIR
    with open(out / "evaluation_results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_psnr(rows, out / "comparison_psnr.png")
    plot_examples(examples, out / "comparison_examples.png")
    print("\n" + write_summary(rows, out / "evaluation_summary.txt"))
    print("Saved: evaluation_results.csv, evaluation_summary.txt, "
          "comparison_psnr.png, comparison_examples.png in %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
