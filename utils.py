"""
utils.py
========
Shared helpers that do NOT depend on TensorFlow:

* dynamic preprocessing - turns ANY image file (JPG / JPEG / PNG / BMP / WEBP,
  any resolution, grey / RGB / RGBA / palette / 16-bit) into exactly the
  array the model expects: float32, [0, 1], shape (H, W, C),
* inference wrappers around a loaded Keras model, including full-resolution
  denoising of large images by overlapping tiles,
* quality metrics: MSE, PSNR and SSIM,
* small display helpers.
"""

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

import config

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# The convolutional model halves the picture once per encoder block, so tile
# sides must be divisible by 2 ** blocks. 16 covers up to four blocks.
SIZE_MULTIPLE = 16

# Pillow >= 9.1 moved the resampling constants into Image.Resampling.
_RESAMPLING = getattr(Image, "Resampling", Image)


# --------------------------------------------------------------------------
# Image loading and dynamic preprocessing
# --------------------------------------------------------------------------
def load_image(path):
    """Open an image file from disk and return a fully loaded PIL image.

    Pillow is used instead of cv2.imread() because cv2.imread() silently
    fails on Windows paths that contain non-English characters.
    The EXIF orientation of phone photos is applied, so portrait photos do
    not come out rotated.
    """
    path = Path(os.fspath(path))
    if not path.is_file():
        raise FileNotFoundError("Image file not found: %s" % path)
    try:
        with Image.open(path) as handle:
            image = ImageOps.exif_transpose(handle)
            image.load()
    except Exception as exc:
        raise ValueError(
            "Could not read '%s' as an image (%s). Supported formats: %s"
            % (path.name, exc, ", ".join(SUPPORTED_EXTENSIONS))
        ) from exc
    return image


def _array_to_pil(array):
    """Convert a numpy image (uint8 0-255 or float 0-1) to a PIL image."""
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[-1] not in (3, 4)):
        raise ValueError(
            "Image arrays must be shaped (H, W), (H, W, 1), (H, W, 3) or (H, W, 4), "
            "got %s" % (array.shape,)
        )
    if array.dtype != np.uint8:
        array = array.astype(np.float32)
        if array.size and float(array.max()) <= 1.0:
            array = array * 255.0
        array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def _convert_channels(image, channels):
    """Convert a PIL image of any mode to 8-bit grey ("L") or 8-bit "RGB"."""
    target_mode = "L" if channels == 1 else "RGB"

    # 16-bit / 32-bit / floating point images: rescale to 8-bit first.
    if image.mode.startswith("I") or image.mode == "F":
        data = np.asarray(image, dtype=np.float32)
        low, high = float(data.min()), float(data.max())
        if high > 255.0 or low < 0.0:
            data = (data - low) / max(high - low, 1e-12) * 255.0
        image = Image.fromarray(np.clip(np.rint(data), 0, 255).astype(np.uint8))

    # Transparency: paste onto a white background instead of turning it black.
    has_alpha = image.mode in ("RGBA", "LA", "PA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba).convert("RGB")

    if image.mode != target_mode:
        image = image.convert(target_mode)
    return image


def _center_crop_to_aspect(array, target_height, target_width):
    """Crop the largest centred region that has the target aspect ratio."""
    height, width = array.shape[:2]
    target_ratio = target_width / float(target_height)
    if width / float(height) > target_ratio:          # too wide -> trim the sides
        new_width = max(1, min(width, int(round(height * target_ratio))))
        left = (width - new_width) // 2
        return array[:, left:left + new_width]
    new_height = max(1, min(height, int(round(width / target_ratio))))   # too tall
    top = (height - new_height) // 2
    return array[top:top + new_height, :]


def preprocess_image(source, target_shape=None, keep_aspect=True):
    """Turn any image into the exact array the model expects.

    source       : file path (str / pathlib.Path), PIL image or numpy array
    target_shape : (height, width, channels), default config.INPUT_SHAPE
    keep_aspect  : True  = centre-crop to the target aspect ratio, then resize
                           (no stretching),
                   False = squash the whole image into the target size

    Returns a float32 array in [0, 1] with shape exactly target_shape.
    """
    if target_shape is None:
        target_shape = config.INPUT_SHAPE
    target_shape = tuple(int(v) for v in target_shape)
    if len(target_shape) != 3 or target_shape[2] not in (1, 3):
        raise ValueError(
            "target_shape must be (height, width, 1) or (height, width, 3), got %s"
            % (target_shape,)
        )
    target_height, target_width, channels = target_shape

    if isinstance(source, Image.Image):
        image = source
    elif isinstance(source, np.ndarray):
        image = _array_to_pil(source)
    else:
        image = load_image(source)

    image = _convert_channels(image, channels)
    array = np.asarray(image, dtype=np.uint8)          # (H, W) or (H, W, 3)

    if keep_aspect:
        array = _center_crop_to_aspect(array, target_height, target_width)
    array = np.ascontiguousarray(array)

    height, width = array.shape[:2]
    if (height, width) != (target_height, target_width):
        shrinking = height > target_height or width > target_width
        interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
        array = cv2.resize(array, (target_width, target_height),
                           interpolation=interpolation)

    array = array.astype(np.float32) / 255.0
    array = np.clip(array, 0.0, 1.0)
    if array.ndim == 2:                                # grey -> add channel axis
        array = array[..., np.newaxis]
    return array.reshape(target_shape)


def prepare_image(source, channels=None, max_side=512, min_side=None):
    """Load any image at (close to) its own resolution, keeping its shape.

    Unlike preprocess_image() nothing is cropped and the picture is NOT
    squeezed into the small model input. It is only shrunk when its longest
    side is larger than `max_side` (and enlarged when its shortest side is
    smaller than `min_side`). Use together with denoise_full_image().

    source   : file path (str / pathlib.Path), PIL image or numpy array
    channels : 1 or 3 (default: config.IMG_CHANNELS)
    Returns a float32 array in [0, 1] shaped (height, width, channels).
    """
    if channels is None:
        channels = config.IMG_CHANNELS
    if min_side is None:
        min_side = min(config.IMG_HEIGHT, config.IMG_WIDTH)

    if isinstance(source, Image.Image):
        image = source
    elif isinstance(source, np.ndarray):
        image = _array_to_pil(source)
    else:
        image = load_image(source)

    array = np.ascontiguousarray(np.asarray(_convert_channels(image, int(channels)),
                                            dtype=np.uint8))
    height, width = array.shape[:2]
    scale = min(1.0, float(max_side) / max(height, width))
    scale = max(scale, float(min_side) / min(height, width))
    if abs(scale - 1.0) > 1e-6:
        new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        array = cv2.resize(array, new_size, interpolation=interpolation)

    array = array.astype(np.float32) / 255.0
    if array.ndim == 2:                                # grey -> add channel axis
        array = array[..., np.newaxis]
    return array


# --------------------------------------------------------------------------
# Model helpers
# --------------------------------------------------------------------------
def get_model_input_shape(model):
    """Read (height, width, channels) from a loaded Keras model.

    The GUI and test.py use this instead of config.INPUT_SHAPE, so they keep
    working even if config.DATASET was changed after the model was trained.
    Height and width are None for a model that accepts any image size (the
    convolutional autoencoder); the dense autoencoder has fixed numbers.
    """
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    shape = tuple(shape)
    if len(shape) != 4 or shape[3] is None:
        raise ValueError(
            "Expected a model with an image input (None, H, W, C), got %s" % (shape,)
        )
    if (shape[1] is None) != (shape[2] is None):
        raise ValueError("Unsupported model input shape %s" % (shape,))
    return tuple(None if dim is None else int(dim) for dim in shape[1:])


def model_accepts(model, image_shape):
    """True if images shaped (H, W, C) can be fed to the model directly."""
    height, width, channels = get_model_input_shape(model)
    image_shape = tuple(int(v) for v in image_shape)
    if image_shape[2] != channels:
        return False
    if height is None:
        return image_shape[0] % SIZE_MULTIPLE == 0 and image_shape[1] % SIZE_MULTIPLE == 0
    return image_shape[:2] == (height, width)


def disable_xla(model):
    """Turn off XLA compilation for predict() on a loaded model.

    Keras otherwise enables XLA automatically, which on a GPU without the
    full CUDA toolkit fails with "libdevice not found at ./libdevice.10.bc".
    """
    try:
        model.jit_compile = False
    except Exception:
        pass
    return model


def denoise_batch(model, batch, batch_size=256):
    """Run the autoencoder on a batch shaped (N, H, W, C). Returns [0, 1] floats."""
    batch = np.asarray(batch, dtype=np.float32)
    if batch.ndim != 4:
        raise ValueError("denoise_batch expects shape (N, H, W, C), got %s" % (batch.shape,))
    output = model.predict(batch, batch_size=batch_size, verbose=0)
    return np.clip(np.asarray(output, dtype=np.float32), 0.0, 1.0)


def denoise_image(model, image):
    """Run the autoencoder on ONE image shaped (H, W, C). Returns (H, W, C)."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError("denoise_image expects shape (H, W, C), got %s" % (image.shape,))
    return denoise_batch(model, image[np.newaxis, ...], batch_size=1)[0]


def _blend_window(length, overlap):
    """1-D tile weight: 1 in the middle, a linear ramp over `overlap` pixels
    at both ends. Two neighbouring ramps always add up to a constant, so the
    blended picture has no visible seams."""
    position = np.arange(length, dtype=np.float32)
    ramp = np.minimum(position + 1.0, length - position) / float(overlap + 1)
    return np.minimum(1.0, ramp)


def _run_tiles(model, tiles, batch_size, mirrors):
    """Denoise tiles (N, h, w, C); optionally average over mirrored copies.

    Self-ensemble: a mirrored picture is just as valid an input, but the
    network makes slightly different errors on it. Denoising the 4 mirrored
    versions, mirroring the results back and averaging them cancels part of
    those errors (the error variance of an average of k estimates falls
    towards 1/k as far as the errors are independent).
    """
    if not mirrors:
        return denoise_batch(model, tiles, batch_size)
    transposes = (False, True) if getattr(config, "TTA_ROTATIONS", False) else (False,)
    total = np.zeros_like(tiles)
    count = 0
    for transpose in transposes:
        for flip_rows, flip_columns in ((False, False), (False, True),
                                        (True, False), (True, True)):
            view = tiles.transpose(0, 2, 1, 3) if transpose else tiles
            if flip_rows:
                view = view[:, ::-1]
            if flip_columns:
                view = view[:, :, ::-1]
            output = denoise_batch(model, np.ascontiguousarray(view), batch_size)
            if flip_rows:
                output = output[:, ::-1]
            if flip_columns:
                output = output[:, :, ::-1]
            total += output.transpose(0, 2, 1, 3) if transpose else output
            count += 1
    return total / float(count)


def denoise_full_image(model, image, tile_size=None, overlap=None, mirrors=None,
                       batch_size=None):
    """Denoise an image of ANY size. The result has the same shape as the input.

    The picture is cut into overlapping tiles, all tiles are denoised and
    blended back together with smooth weights, so no tile borders are visible.

    * Convolutional model (any input size): large tiles of config.TILE_SIZE
      that overlap by config.TILE_OVERLAP pixels. A picture that fits into
      one tile is denoised in a single pass.
    * Dense model (fixed input size): tiles of exactly the model input size,
      each overlapping its neighbours by half.

    The borders are mirrored first, so pixels at the edge of the picture also
    get real neighbours instead of the black padding of the convolutions.
    mirrors: average over 4 mirrored copies (default
    config.TEST_TIME_AUGMENTATION), see _run_tiles().
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError("denoise_full_image expects shape (H, W, C), got %s" % (image.shape,))
    fixed_h, fixed_w, channels = get_model_input_shape(model)
    if image.shape[-1] != channels:
        raise ValueError("The model expects %d channel(s), the image has %d"
                         % (channels, image.shape[-1]))
    if mirrors is None:
        mirrors = config.TEST_TIME_AUGMENTATION
    height, width = image.shape[:2]

    if fixed_h is None:
        tile_size = int(tile_size or config.TILE_SIZE)
        overlap = int(config.TILE_OVERLAP if overlap is None else overlap)
        margin = max(8, overlap // 2)                   # mirrored border in pixels

        def tile_length(size):                  # multiple of SIZE_MULTIPLE, at most tile_size
            return min(tile_size,
                       -(-(size + 2 * margin) // SIZE_MULTIPLE) * SIZE_MULTIPLE)

        tile_h, tile_w = tile_length(height), tile_length(width)
        overlap_h, overlap_w = min(overlap, tile_h // 2), min(overlap, tile_w // 2)
    else:
        tile_h, tile_w = fixed_h, fixed_w
        overlap_h, overlap_w = tile_h // 2, tile_w // 2
        margin = max(tile_h, tile_w) // 2
    step_h, step_w = tile_h - overlap_h, tile_w - overlap_w

    def extra(size, tile, step):
        """Padding at the far end so that a whole number of steps fits."""
        padded = size + 2 * margin
        return tile - padded if padded <= tile else (-(padded - tile)) % step

    padded = np.pad(image,
                    ((margin, margin + extra(height, tile_h, step_h)),
                     (margin, margin + extra(width, tile_w, step_w)), (0, 0)),
                    mode="reflect" if min(height, width) > 1 else "edge")
    tops = range(0, padded.shape[0] - tile_h + 1, step_h)
    lefts = range(0, padded.shape[1] - tile_w + 1, step_w)

    tiles = np.stack([padded[top:top + tile_h, left:left + tile_w]
                      for top in tops for left in lefts])
    if batch_size is None:                              # about 4 tiles of 256 x 256
        batch_size = int(np.clip((4 * 256 * 256) // (tile_h * tile_w), 1, 512))
    cleaned = _run_tiles(model, tiles, batch_size, mirrors)

    window = np.outer(_blend_window(tile_h, overlap_h), _blend_window(tile_w, overlap_w))
    window = window[..., np.newaxis].astype(np.float32)

    total = np.zeros_like(padded)
    weight = np.zeros(padded.shape[:2] + (1,), dtype=np.float32)
    index = 0
    for top in tops:
        for left in lefts:
            total[top:top + tile_h, left:left + tile_w] += cleaned[index] * window
            weight[top:top + tile_h, left:left + tile_w] += window
            index += 1
    result = total / weight
    return np.clip(result[margin:margin + height, margin:margin + width], 0.0, 1.0)


# --------------------------------------------------------------------------
# Metrics (all expect images in [0, 1])
# --------------------------------------------------------------------------
def _check_pair(reference, test):
    reference = np.asarray(reference, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    if reference.shape != test.shape:
        raise ValueError(
            "Images must have the same shape, got %s and %s"
            % (reference.shape, test.shape)
        )
    return reference, test


def mse(reference, test):
    """Mean squared error. 0 = identical, lower is better."""
    reference, test = _check_pair(reference, test)
    return float(np.mean((reference - test) ** 2))


def psnr(reference, test, max_value=1.0):
    """Peak signal-to-noise ratio in dB. Higher is better (inf = identical)."""
    error = mse(reference, test)
    if error <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10((max_value ** 2) / error))


def _ssim_channel(reference, test, max_value):
    """SSIM of one 2-D channel (Wang et al. 2004: 11x11 Gaussian window, sigma 1.5)."""
    c1 = (0.01 * max_value) ** 2
    c2 = (0.03 * max_value) ** 2
    window, sigma = 11, 1.5

    if min(reference.shape) < window:
        # Image smaller than the window: fall back to global statistics.
        mu_r, mu_t = reference.mean(), test.mean()
        var_r, var_t = reference.var(), test.var()
        cov = ((reference - mu_r) * (test - mu_t)).mean()
        return float(((2 * mu_r * mu_t + c1) * (2 * cov + c2))
                     / ((mu_r ** 2 + mu_t ** 2 + c1) * (var_r + var_t + c2)))

    def blur(values):
        return cv2.GaussianBlur(values, (window, window), sigma)

    mu_r, mu_t = blur(reference), blur(test)
    var_r = blur(reference * reference) - mu_r * mu_r
    var_t = blur(test * test) - mu_t * mu_t
    cov = blur(reference * test) - mu_r * mu_t

    ssim_map = ((2 * mu_r * mu_t + c1) * (2 * cov + c2)) / (
        (mu_r * mu_r + mu_t * mu_t + c1) * (var_r + var_t + c2)
    )
    pad = window // 2                                  # drop the border region
    return float(ssim_map[pad:-pad, pad:-pad].mean())


def ssim(reference, test, max_value=1.0):
    """Structural similarity index, averaged over channels. 1.0 = identical."""
    reference, test = _check_pair(reference, test)
    if reference.ndim == 2:
        reference, test = reference[..., np.newaxis], test[..., np.newaxis]
    if reference.ndim != 3:
        raise ValueError("ssim expects one image shaped (H, W) or (H, W, C)")
    scores = [
        _ssim_channel(np.ascontiguousarray(reference[..., c]),
                      np.ascontiguousarray(test[..., c]), max_value)
        for c in range(reference.shape[-1])
    ]
    return float(np.mean(scores))


def compute_metrics(reference, test):
    """Return {"mse": ..., "psnr": ..., "ssim": ...} for one image pair."""
    return {
        "mse": mse(reference, test),
        "psnr": psnr(reference, test),
        "ssim": ssim(reference, test),
    }


def batch_mse(reference, test):
    """Per-image MSE for two batches shaped (N, H, W, C). Returns shape (N,)."""
    reference, test = _check_pair(reference, test)
    return np.mean((reference - test) ** 2, axis=tuple(range(1, reference.ndim)))


def batch_psnr(reference, test, max_value=1.0):
    """Per-image PSNR in dB for two batches shaped (N, H, W, C). Returns shape (N,)."""
    errors = np.maximum(batch_mse(reference, test), 1e-12)
    return 10.0 * np.log10((max_value ** 2) / errors)


def format_psnr(value):
    """PSNR as text, safe for the 'identical images' case."""
    if not np.isfinite(value):
        return "inf dB"
    return "%.2f dB" % value


def format_metrics(metrics):
    """One-line summary such as 'MSE 0.0123 | PSNR 19.10 dB | SSIM 0.612'."""
    return "MSE %.4f | PSNR %s | SSIM %.3f" % (
        metrics["mse"], format_psnr(metrics["psnr"]), metrics["ssim"]
    )


# --------------------------------------------------------------------------
# Display helpers
# --------------------------------------------------------------------------
def to_uint8(image):
    """[0, 1] float image (H, W, C) -> uint8 (H, W) for grey or (H, W, 3) for RGB."""
    array = np.asarray(image, dtype=np.float32)
    array = np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return array


def to_pil(image, size=None, smooth=False):
    """[0, 1] float image -> PIL image, optionally resized to (size, size) max.

    The image is scaled as large as possible inside a size x size square
    while keeping its aspect ratio. smooth=False shows the true pixels.
    """
    pil_image = Image.fromarray(to_uint8(image))
    if size is not None:
        width, height = pil_image.size
        scale = float(size) / max(width, height)
        new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        if new_size != pil_image.size:
            if scale < 1.0:                            # shrinking: always smooth
                resample = _RESAMPLING.LANCZOS
            else:
                resample = _RESAMPLING.BICUBIC if smooth else _RESAMPLING.NEAREST
            pil_image = pil_image.resize(new_size, resample)
    return pil_image


def maximize_plot_window(figure):
    """Open a Matplotlib figure window maximised (TkAgg, Qt and wx backends).

    Does nothing when config.MAXIMIZE_PLOTS is False or when the backend has
    no window (for example when figures are only saved to files).
    """
    if not getattr(config, "MAXIMIZE_PLOTS", True):
        return
    window = getattr(getattr(figure.canvas, "manager", None), "window", None)
    if window is None:
        return
    attempts = (
        lambda: window.showMaximized(),                  # Qt
        lambda: window.state("zoomed"),                  # Tk on Windows
        lambda: window.attributes("-zoomed", True),      # Tk on Linux
        lambda: window.Maximize(True),                   # wx
    )
    for attempt in attempts:
        try:
            attempt()
            return
        except Exception:
            continue


# --------------------------------------------------------------------------
# Real-photo enhancement (our addition): denoise -> upscale -> deblur
# --------------------------------------------------------------------------
def enhance_image(model, image, upscale_below=900, sharpen_amount=0.8):
    """Repair a real, already damaged photo (noisy, blurry, low resolution).

    1. The autoencoder removes the noise (denoise_full_image).
    2. Small pictures (longest side < upscale_below) are enlarged 2x with
       Lanczos interpolation, so the result is shown at a higher resolution.
    3. Unsharp masking restores edge sharpness lost by blur / denoising:
           sharp = img + amount * (img - GaussianBlur(img))
    4. Mild CLAHE on the lightness channel improves dull / low-contrast photos.
    Returns float32 (H', W', C) in [0, 1].
    """
    import cv2

    out = denoise_full_image(model, image)
    height, width = out.shape[:2]
    if max(height, width) < upscale_below:
        out = cv2.resize(out, (width * 2, height * 2), interpolation=cv2.INTER_LANCZOS4)
        out = out.reshape(out.shape[:2] + (image.shape[-1],))
    blurred = cv2.GaussianBlur(out, (0, 0), 1.2).reshape(out.shape)
    out = np.clip(out + sharpen_amount * (out - blurred), 0.0, 1.0).astype(np.float32)
    if out.shape[-1] == 3:
        lab = cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return out
