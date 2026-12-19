"""
config.py
=========
Central configuration for the Image Denoising Autoencoder project.

Every other module imports its settings from here, so this is the only file
you need to edit to change the dataset, the noise, the model or the training
schedule.

All paths are built with pathlib relative to THIS file, so the project works
from any folder on Windows (including paths with spaces) no matter which
directory the terminal is currently in.
"""

import os
from pathlib import Path

# Hide TensorFlow's start-up chatter and its harmless GPU memory messages
# in the terminal (Python errors are still shown).
# This must be set before TensorFlow is imported anywhere, which is why it
# lives in config.py (the first project module every script imports).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# --------------------------------------------------------------------------
# Hardware
# --------------------------------------------------------------------------
# False = use the GPU when TensorFlow finds a working one, otherwise the CPU.
# True  = always use the CPU. Set this to True if you get GPU / CUDA errors
#         (the model is small, CPU training is fine).
FORCE_CPU = False
if FORCE_CPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def _point_tensorflow_to_cuda():
    """Tell TensorFlow where the CUDA toolkit is, if one is installed.

    On a GPU, TensorFlow compiles a few operations at run time and needs the
    file nvvm/libdevice/libdevice.10.bc from the CUDA toolkit for that. If it
    does not know the toolkit folder, training crashes with
    "libdevice not found at ./libdevice.10.bc" / "JIT compilation failed".
    Nothing happens when no toolkit is found or the flag is already set.
    """
    if "xla_gpu_cuda_data_dir" in os.environ.get("XLA_FLAGS", ""):
        return
    candidates = [os.environ.get(name) for name in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT")]
    candidates += ["/usr/local/cuda", "/usr/lib/cuda", "/opt/cuda"]
    for candidate in candidates:
        if candidate and (Path(candidate) / "nvvm" / "libdevice" / "libdevice.10.bc").is_file():
            flags = os.environ.get("XLA_FLAGS", "")
            os.environ["XLA_FLAGS"] = (
                flags + " --xla_gpu_cuda_data_dir=%s" % candidate).strip()
            return


if not FORCE_CPU:
    _point_tensorflow_to_cuda()

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

PHOTO_DIR = BASE_DIR / "photos"                          # extra training photos (optional)

MODEL_PATH = BASE_DIR / "model.keras"                    # written by train.py
LOSS_PLOT_PATH = OUTPUT_DIR / "training_loss.png"        # written by train.py
HISTORY_PATH = OUTPUT_DIR / "training_history.json"      # written by train.py
TEST_RESULTS_PATH = OUTPUT_DIR / "test_results.png"      # written by test.py
# Training state saved after every epoch so an interrupted training (power
# cut, laptop switched off) continues where it stopped. Removed when done.
BACKUP_DIR = OUTPUT_DIR / "training_backup"

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
# One of: "cifar10" (32x32 colour), "mnist" (28x28 grey), "fashion_mnist".
# CIFAR-10 is the default because it contains natural colour photos, so the
# trained model also behaves sensibly on your own photos in gui.py.
# The dataset is downloaded automatically by Keras the first time it is used.
DATASET = "cifar10"

DATASET_SHAPES = {
    "mnist": (28, 28, 1),
    "fashion_mnist": (28, 28, 1),
    "cifar10": (32, 32, 3),
}

# Fraction of the official training split held out for validation.
VALIDATION_SPLIT = 0.1

# --- Extra training photos (colour models only) ----------------------------
# The benchmark images are tiny thumbnails; a 32x32 window of a real photo
# looks different (smoother areas, sharper edges). To make the model good on
# YOUR pictures, part of every training batch is made of random 32x32 crops
# from the photos in PHOTO_DIR. The folder ships with the 500 images of the
# Berkeley Segmentation Dataset (BSDS500), the standard training set of the
# image-denoising literature. You can add your own clean photos to it.
# If the folder is empty, train.py tries to download BSDS500 once; without
# photos the training simply uses the benchmark dataset alone.
# Photo crops are trained at a LARGER size than the 32x32 benchmark images:
# a bigger window gives the network more context (smooth areas, long edges,
# textures), which is the main thing that makes it clean real photos well.
# Because the sizes differ, a training batch is either all photo crops or
# all benchmark images; PHOTO_FRACTION is the share of photo batches.
PHOTO_FRACTION = 0.75            # share of training batches (0 = do not use photos)
PHOTO_PATCH_SIZE = 96            # side of a photo training crop (multiple of 16)
PHOTO_BATCH_SIZE = 16            # crops per photo batch (lower it if the GPU runs out of memory)
PHOTO_VALIDATION_PATCHES = 800   # fixed crops of the held-out photos used for val_loss
PHOTO_SCALE_MAX = 3.0            # a crop is taken from the photo shrunk by 1x ... 3x
PHOTO_VALIDATION_EVERY = 10      # every 10th photo is kept out of training (validation)
PHOTO_URL = "https://github.com/BIDS/BSDS500/archive/refs/heads/master.zip"

# --------------------------------------------------------------------------
# Noise synthesis
# --------------------------------------------------------------------------
# "gaussian"    : additive Gaussian noise only
# "salt_pepper" : salt-and-pepper (impulse) noise only
# "mixed"       : each image randomly gets one of the two (recommended, the
#                 model then handles both noise types in the GUI)
NOISE_TYPE = "mixed"

# Standard deviation of the Gaussian noise (pixels are in [0, 1]).
# Good values: 0.1 - 0.3 for cifar10, 0.4 - 0.5 for mnist / fashion_mnist.
NOISE_FACTOR = 0.2

# Fraction of pixels replaced by pure white (salt) or pure black (pepper).
SALT_PEPPER_AMOUNT = 0.08

# Training uses a RANGE of noise strengths (a new random strength for every
# image), so one model handles light and heavy noise. test.py still measures
# at the fixed NOISE_FACTOR / SALT_PEPPER_AMOUNT above.
# The ranges start close to 0 on purpose: the model then also learns to leave
# an (almost) clean picture alone instead of blurring it.
TRAIN_NOISE_FACTOR_RANGE = (0.01, 0.55)
TRAIN_SALT_PEPPER_RANGE = (0.01, 0.50)
# strength = low + (high - low) * u ** TRAIN_LEVEL_POWER, u uniform in [0, 1].
# 1 = all strengths equally often; above 1 = light / medium noise (what real
# pictures have) is practised more often than extreme noise.
TRAIN_LEVEL_POWER = 1.6
# Fraction of colour training images turned into grey images with grey noise,
# so the model also works on black-and-white photos.
TRAIN_GRAY_FRACTION = 0.20

# --- Training-only augmentation (dataset.make_training_pairs) --------------
# The benchmark images are tiny (32x32). A photo you open in gui.py is much
# larger, so one 32x32 window of it shows far less detail: it is smoother.
# To teach the model both looks, this fraction of every training batch is a
# random crop that is ENLARGED by a random factor up to TRAIN_ZOOM_MAX
# (plus random flips / 90 degree turns for all images).
TRAIN_ZOOM_FRACTION = 0.5
TRAIN_ZOOM_MAX = 4.0
# This fraction of the clean training images gets a random contrast and
# brightness change, so dull (low contrast), dark and very bright pictures
# with pure white / black areas are learned as well.
TRAIN_TONE_FRACTION = 0.3

# "mixed" training noise: share of images that get each kind of corruption.
# The rest (1 - sum) gets Gaussian noise only.
TRAIN_SALT_PEPPER_SHARE = 0.30     # salt-and-pepper only
TRAIN_BOTH_SHARE = 0.12            # Gaussian AND salt-and-pepper together
# Real noisy pictures were usually resized or JPEG-compressed after the noise
# was added, so their noise is slightly smeared instead of pixel-sharp. This
# share of the Gaussian cases is trained with such "correlated" noise.
TRAIN_CORRELATED_SHARE = 0.20
# Share of the salt-and-pepper cases where every colour channel is hit
# independently (coloured dots) instead of pure white / black dots.
TRAIN_COLOR_IMPULSE_SHARE = 0.30

# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
# "conv"  : convolutional denoising autoencoder (recommended)
# "basic" : fully connected (dense) autoencoder, kept for comparison
MODEL_TYPE = "conv"

# Convolutional autoencoder: one encoder block (and one mirrored decoder
# block) per entry. Every block halves / doubles the spatial size.
# Three blocks + a 512-filter bottleneck: the network "sees" a much larger
# area around every pixel than with two blocks, so it can tell noise from
# texture far better (about 7.8 million weights).
CONV_FILTERS = (64, 128, 256)
BOTTLENECK_FILTERS = 512

# Basic (dense) autoencoder.
BASIC_HIDDEN_UNITS = 512
BASIC_LATENT_DIM = 128

# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
BATCH_SIZE = 128                 # images per benchmark (32x32) batch
EPOCHS = 25
STEPS_PER_EPOCH = 500            # training batches per epoch
LEARNING_RATE = 4e-4             # start value; falls smoothly (cosine) to MIN_LEARNING_RATE
MIN_LEARNING_RATE = 5e-6
EARLY_STOPPING_PATIENCE = 15     # stop when val_loss has not improved for N epochs
# Training loss:
# "mse"         : mean squared error (recommended). Minimising it directly
#                 maximises PSNR = 10 * log10(1 / MSE).
# "charbonnier" : smooth L1, sqrt(error^2 + 0.001^2); keeps edges a little
#                 sharper, kept as an alternative.
LOSS = "mse"
SEED = 42                        # makes the split, the noise and the weights repeatable

# --------------------------------------------------------------------------
# Testing (test.py)
# --------------------------------------------------------------------------
NUM_TEST_SAMPLES = 6             # columns in the Original / Noisy / Denoised grid
TEST_SEED = None                 # None = different random samples on every run
SSIM_EVAL_SAMPLES = 1000         # SSIM is averaged over this many test images

# Open Matplotlib windows (the plots are ALWAYS saved to OUTPUT_DIR as well).
SHOW_PLOTS = True
# Open those plot windows maximised (full screen size, still a normal window).
MAXIMIZE_PLOTS = True

# --------------------------------------------------------------------------
# Denoising a whole picture (utils.denoise_full_image, used by gui.py)
# --------------------------------------------------------------------------
# The convolutional model accepts any image size, so a big picture is cut
# into large overlapping tiles (this only limits memory use) and the tiles
# are blended back together.
TILE_SIZE = 256                  # tile side in pixels (multiple of 16)
TILE_OVERLAP = 32                # neighbouring tiles share this many pixels
# Self-ensemble: the picture is also denoised mirrored (left-right, up-down,
# both) and the 4 results are averaged. Slightly more accurate, 4x slower.
TEST_TIME_AUGMENTATION = True
# Also average over the 4 turned (transposed) versions: 8 results instead of
# 4, a little more accurate again, but twice as slow. Turn it off if the GUI
# feels slow on your computer (for example without a GPU).
TTA_ROTATIONS = True

# --------------------------------------------------------------------------
# GUI (gui.py)
# --------------------------------------------------------------------------
GUI_TITLE = "Image Denoiser"     # window title and the heading inside the window
# Open the window maximised (it fills the screen but stays a normal window).
GUI_START_MAXIMIZED = True
# Your picture is denoised at its own resolution, up to this many pixels on
# the longest side (larger pictures are shrunk to it first). Higher = more
# detail but slower. The panels show the result scaled to the window; use
# the mouse wheel to zoom in to the real pixels.
GUI_PROCESS_MAX_SIDE = 1024
# Zoomed-in display: True = smooth, False = always sharp pixel squares.
GUI_SMOOTH_DISPLAY = True

# The first family that is installed is used for every text in the window.
GUI_FONT_FAMILIES = ("Segoe UI", "Inter", "Ubuntu", "Noto Sans", "DejaVu Sans",
                     "Helvetica", "Arial")

# Dark theme. "accent" is the single highlight colour (main button, slider,
# PSNR gain); everything else is a shade of grey.
GUI_COLORS = {
    "window": "#0f1115",         # window background (near black)
    "card": "#1a1d24",           # the three image panels
    "inset": "#12141a",          # empty image area inside a card
    "border": "#2a2e38",         # thin lines, slider track, selected segment
    "text": "#d7dae0",           # normal text (light grey)
    "muted": "#868c98",          # secondary text
    "accent": "#4f8cff",         # main action colour
    "accent_hover": "#6fa1ff",
    "accent_text": "#ffffff",    # text on top of the accent colour
    "error": "#ff6b6b",          # error messages in the status line
    "success": "#3ecf8e",        # "model ready" dot and a positive PSNR gain
    "warning": "#f0b34a",        # "busy" dot
    "card_hover": "#222630",     # a card / gallery tile under the mouse
}

# --------------------------------------------------------------------------
# Derived values and validation (no need to edit below this line)
# --------------------------------------------------------------------------
SUPPORTED_NOISE_TYPES = ("gaussian", "salt_pepper", "mixed")
SUPPORTED_MODEL_TYPES = ("conv", "basic")
SUPPORTED_LOSSES = ("charbonnier", "mse")


def _validate():
    if DATASET not in DATASET_SHAPES:
        raise ValueError(
            "config.DATASET must be one of %s, got %r"
            % (sorted(DATASET_SHAPES), DATASET)
        )
    if NOISE_TYPE not in SUPPORTED_NOISE_TYPES:
        raise ValueError(
            "config.NOISE_TYPE must be one of %s, got %r"
            % (SUPPORTED_NOISE_TYPES, NOISE_TYPE)
        )
    if MODEL_TYPE not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            "config.MODEL_TYPE must be one of %s, got %r"
            % (SUPPORTED_MODEL_TYPES, MODEL_TYPE)
        )
    if not 0.0 < VALIDATION_SPLIT < 0.5:
        raise ValueError("config.VALIDATION_SPLIT must be between 0 and 0.5")
    for name, (low, high) in (("TRAIN_NOISE_FACTOR_RANGE", TRAIN_NOISE_FACTOR_RANGE),
                              ("TRAIN_SALT_PEPPER_RANGE", TRAIN_SALT_PEPPER_RANGE)):
        if not 0.0 < low <= high < 1.0:
            raise ValueError("config.%s must be (low, high) with 0 < low <= high < 1" % name)
    if not 0.0 <= PHOTO_FRACTION < 1.0:
        raise ValueError("config.PHOTO_FRACTION must be at least 0 and smaller than 1")
    if not 0.0 <= TRAIN_GRAY_FRACTION <= 1.0:
        raise ValueError("config.TRAIN_GRAY_FRACTION must be between 0 and 1")
    if NOISE_FACTOR <= 0.0:
        raise ValueError("config.NOISE_FACTOR must be greater than 0")
    if not 0.0 < SALT_PEPPER_AMOUNT < 1.0:
        raise ValueError("config.SALT_PEPPER_AMOUNT must be between 0 and 1")
    if TILE_SIZE % 16 != 0 or not 0 <= TILE_OVERLAP < TILE_SIZE:
        raise ValueError("config.TILE_SIZE must be a multiple of 16 and larger than TILE_OVERLAP")
    if PHOTO_PATCH_SIZE % 16 != 0 or PHOTO_PATCH_SIZE < 16:
        raise ValueError("config.PHOTO_PATCH_SIZE must be a multiple of 16")
    if LOSS not in SUPPORTED_LOSSES:
        raise ValueError("config.LOSS must be one of %s, got %r" % (SUPPORTED_LOSSES, LOSS))
    if PHOTO_BATCH_SIZE < 1 or STEPS_PER_EPOCH < 1:
        raise ValueError("PHOTO_BATCH_SIZE and STEPS_PER_EPOCH must be at least 1")
    if BATCH_SIZE < 1 or EPOCHS < 1 or NUM_TEST_SAMPLES < 1:
        raise ValueError("BATCH_SIZE, EPOCHS and NUM_TEST_SAMPLES must be at least 1")


_validate()

INPUT_SHAPE = DATASET_SHAPES[DATASET]                    # (height, width, channels)
IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS = INPUT_SHAPE


def ensure_dirs():
    """Create the output folder if it does not exist yet."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def configure_console():
    """Make printing safe on every Windows console code page.

    If a character cannot be shown by the terminal's encoding (for example
    the Keras progress bar on an old cp1252 console, or when output is
    redirected to a file) it is replaced instead of crashing the script.
    """
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
