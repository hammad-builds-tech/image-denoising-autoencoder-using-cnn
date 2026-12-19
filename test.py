"""
test.py
=======
Mode A - fully automatic test. No user input and no image files needed.

    python test.py

What it does:
    1. loads the trained model.keras (it does NOT retrain anything)
    2. loads the standard test split of the dataset
    3. adds synthetic noise and denoises the whole test set
    4. prints average MSE / PSNR / SSIM (noisy vs. denoised)
    5. opens a maximised Matplotlib grid (rows Original / Noisy / Denoised,
       one column per randomly picked test image) with MSE and PSNR for
       every image (also saved to outputs\\test_results.png)
"""

import sys

import numpy as np

import config

config.configure_console()

try:
    from tensorflow import keras
except ImportError as exc:
    raise SystemExit(
        "TensorFlow could not be imported (%s).\n"
        "Install the project requirements first:\n"
        "    pip install -r requirements.txt" % exc
    )

import matplotlib.pyplot as plt

import dataset
import utils


def _show_image(ax, image):
    """Draw one [0, 1] image on a Matplotlib axis without ticks."""
    pixels = utils.to_uint8(image)
    if pixels.ndim == 2:
        ax.imshow(pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    else:
        ax.imshow(pixels, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_results(originals, noisy, denoised, summary, save_path, show=True):
    """Grid with one column per sample and the rows Original / Noisy / Denoised.

    Samples run from left to right, so the grid fills a wide (maximised)
    window and every picture is drawn as large as possible.
    """
    count = len(originals)
    fig, axes = plt.subplots(3, count, figsize=(2.6 * count + 1.2, 8.6), squeeze=False)

    for column in range(count):
        noisy_mse = utils.mse(originals[column], noisy[column])
        noisy_psnr = utils.psnr(originals[column], noisy[column])
        clean_mse = utils.mse(originals[column], denoised[column])
        clean_psnr = utils.psnr(originals[column], denoised[column])

        _show_image(axes[0, column], originals[column])
        _show_image(axes[1, column], noisy[column])
        _show_image(axes[2, column], denoised[column])

        axes[0, column].set_xlabel("reference", fontsize=9)
        axes[1, column].set_xlabel(
            "MSE %.4f | PSNR %s" % (noisy_mse, utils.format_psnr(noisy_psnr)), fontsize=9)
        axes[2, column].set_xlabel(
            "MSE %.4f | PSNR %s  (%+.1f dB)"
            % (clean_mse, utils.format_psnr(clean_psnr), clean_psnr - noisy_psnr),
            fontsize=8)

    for row, title in enumerate(("Original", "Noisy", "Denoised")):
        axes[row, 0].set_ylabel(title, fontsize=13, fontweight="bold")

    fig.suptitle(summary, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(str(save_path), dpi=150)

    if show:
        utils.maximize_plot_window(fig)
        plt.show()
    plt.close(fig)


def main():
    config.ensure_dirs()

    print("=" * 70)
    print(" Image Denoising Autoencoder - AUTOMATIC TEST")
    print("=" * 70)

    # ----------------------------------------------------------------- model
    if not config.MODEL_PATH.is_file():
        print(" ERROR: trained model not found:")
        print("        %s" % config.MODEL_PATH)
        print(" Train it first with:  python train.py")
        return 1

    print("[1/4] Loading model: %s" % config.MODEL_PATH)
    model = keras.models.load_model(str(config.MODEL_PATH), compile=False)
    utils.disable_xla(model)
    model_shape = utils.get_model_input_shape(model)

    # ------------------------------------------------------------------ data
    print("[2/4] Loading the %s test split ..." % config.DATASET)
    x_test = dataset.load_test_data()
    if not utils.model_accepts(model, x_test.shape[1:]):
        print(" ERROR: model.keras expects images shaped %s but config.DATASET = '%s'"
              % (model_shape, config.DATASET))
        print("        produces %s. Set config.DATASET back to the dataset the model"
              % (tuple(x_test.shape[1:]),))
        print("        was trained on, or retrain with:  python train.py")
        return 1

    # ------------------------------------------------------------- inference
    print("[3/4] Adding '%s' noise and denoising %d test images ..."
          % (config.NOISE_TYPE, len(x_test)))
    rng = np.random.default_rng(config.TEST_SEED)
    x_noisy = dataset.add_noise(x_test, rng=rng)
    x_denoised = utils.denoise_batch(model, x_noisy)

    # --------------------------------------------------------------- metrics
    noisy_mse = float(np.mean(utils.batch_mse(x_test, x_noisy)))
    clean_mse = float(np.mean(utils.batch_mse(x_test, x_denoised)))
    noisy_psnr = float(np.mean(utils.batch_psnr(x_test, x_noisy)))
    clean_psnr = float(np.mean(utils.batch_psnr(x_test, x_denoised)))

    ssim_count = min(len(x_test), config.SSIM_EVAL_SAMPLES)
    ssim_idx = rng.choice(len(x_test), size=ssim_count, replace=False)
    noisy_ssim = float(np.mean([utils.ssim(x_test[i], x_noisy[i]) for i in ssim_idx]))
    clean_ssim = float(np.mean([utils.ssim(x_test[i], x_denoised[i]) for i in ssim_idx]))

    print("")
    print(" Average over the test set (%d images, SSIM over %d of them)"
          % (len(x_test), ssim_count))
    print(" " + "-" * 56)
    print(" %-10s %14s %14s %14s" % ("", "MSE (lower)", "PSNR (higher)", "SSIM (higher)"))
    print(" %-10s %14.5f %11.2f dB %14.4f" % ("Noisy", noisy_mse, noisy_psnr, noisy_ssim))
    print(" %-10s %14.5f %11.2f dB %14.4f" % ("Denoised", clean_mse, clean_psnr, clean_ssim))
    print(" " + "-" * 56)
    print(" PSNR gain from denoising: %+.2f dB" % (clean_psnr - noisy_psnr))

    # ------------------------------------------------------------------ plot
    count = min(config.NUM_TEST_SAMPLES, len(x_test))
    picks = rng.choice(len(x_test), size=count, replace=False)
    summary = ("%s | noise: %s | test-set average PSNR: noisy %.2f dB -> denoised %.2f dB"
               % (config.DATASET, config.NOISE_TYPE, noisy_psnr, clean_psnr))

    print("")
    print("[4/4] Showing %d random test samples (indices: %s)"
          % (count, ", ".join(str(int(i)) for i in picks)))
    print(" Figure saved to: %s" % config.TEST_RESULTS_PATH)
    if config.SHOW_PLOTS:
        print(" Close the plot window to finish.")

    plot_results(x_test[picks], x_noisy[picks], x_denoised[picks], summary,
                 config.TEST_RESULTS_PATH, show=config.SHOW_PLOTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
