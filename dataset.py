"""
dataset.py
==========
Data preparation module:

* downloads / loads a standard benchmark dataset through Keras
  (CIFAR-10, MNIST or Fashion-MNIST),
* normalises pixels to float32 in [0, 1] with shape (N, H, W, C),
* splits the data into train / validation / test,
* synthesises Gaussian and salt-and-pepper noise,
* provides an endless batch generator that yields (noisy, clean) pairs with
  FRESH noise on every epoch, which works as data augmentation,
* training-only augmentation (random zoom, flips, several noise variants)
  so the model also works on large photos and on real noisy pictures.

The noise functions are pure NumPy. TensorFlow is imported only inside the
functions that actually download data, so importing this module is instant
(gui.py relies on that to open its window immediately).
"""

import numpy as np

import config


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _get_rng(rng):
    """Accept None, an integer seed or an existing numpy Generator."""
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _as_float_image(images):
    """Return a float32 array and make sure it has a channel axis."""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim < 3:
        raise ValueError(
            "Expected an image shaped (H, W, C) or a batch shaped (N, H, W, C), "
            "got shape %s" % (images.shape,)
        )
    return images


def _noise_level(level, images, rng):
    """Turn a noise strength into something that broadcasts against `images`.

    level : one number (same strength everywhere) or a (low, high) pair, in
            which case every image of the batch gets its own random strength

                strength = low + (high - low) * u ** config.TRAIN_LEVEL_POWER

            with u uniform in [0, 1]. A power above 1 makes light and medium
            noise (the usual case) more frequent than extreme noise.
    """
    if np.ndim(level) == 0:
        return float(level)
    low, high = (float(v) for v in level)
    count = images.shape[0] if images.ndim == 4 else 1
    draws = rng.random(count) ** float(config.TRAIN_LEVEL_POWER)
    levels = (low + (high - low) * draws).astype(np.float32)
    if images.ndim == 4:
        return levels.reshape(-1, 1, 1, 1)
    return float(levels[0])


# --------------------------------------------------------------------------
# Noise synthesis
# --------------------------------------------------------------------------
def add_gaussian_noise(images, noise_factor=None, rng=None):
    """Add zero-mean Gaussian noise and clip the result back to [0, 1].

    images       : float array in [0, 1], shape (H, W, C) or (N, H, W, C)
    noise_factor : standard deviation of the noise (default: config.NOISE_FACTOR),
                   or a (low, high) pair for a random strength per image
    """
    if noise_factor is None:
        noise_factor = config.NOISE_FACTOR
    images = _as_float_image(images)
    rng = _get_rng(rng)
    scale = _noise_level(noise_factor, images, rng)
    noise = rng.standard_normal(size=images.shape, dtype=np.float32) * scale
    return np.clip(images + noise, 0.0, 1.0).astype(np.float32)


def add_salt_pepper_noise(images, amount=None, rng=None, per_channel=False):
    """Replace a random fraction of pixels with pure white or pure black.

    images : float array in [0, 1], shape (H, W, C) or (N, H, W, C)
    amount : fraction of corrupted pixels (default: config.SALT_PEPPER_AMOUNT),
             half of them become salt (1.0) and half pepper (0.0); a
             (low, high) pair gives every image its own random fraction
    per_channel : False = a corrupted pixel is corrupted in all of its
             channels (white / black dots, how impulse noise looks in a real
             colour image), True = every channel is hit independently
             (coloured dots).
    """
    if amount is None:
        amount = config.SALT_PEPPER_AMOUNT
    images = _as_float_image(images)
    rng = _get_rng(rng)
    amount = np.clip(_noise_level(amount, images, rng), 0.0, 1.0)

    # One random number per pixel (shared by its channels) or per value.
    draw_shape = images.shape if per_channel else images.shape[:-1] + (1,)
    draws = rng.random(draw_shape, dtype=np.float32)
    salt = draws < (amount / 2.0)
    pepper = draws > (1.0 - amount / 2.0)

    noisy = np.where(salt, np.float32(1.0), images)
    noisy = np.where(pepper, np.float32(0.0), noisy)
    return noisy.astype(np.float32)


def add_noise(images, noise_type=None, noise_factor=None, sp_amount=None, rng=None):
    """Corrupt an image or a batch with the configured noise.

    noise_type : "gaussian", "salt_pepper" or "mixed" (default: config.NOISE_TYPE).
                 "mixed" gives each image of the batch one of the two types
                 at random.
    Returns a float32 array with the same shape as the input, in [0, 1].
    """
    if noise_type is None:
        noise_type = config.NOISE_TYPE
    if noise_type not in config.SUPPORTED_NOISE_TYPES:
        raise ValueError(
            "noise_type must be one of %s, got %r"
            % (config.SUPPORTED_NOISE_TYPES, noise_type)
        )

    images = _as_float_image(images)
    rng = _get_rng(rng)

    single_image = images.ndim == 3
    batch = images[np.newaxis, ...] if single_image else images
    if batch.ndim != 4:
        raise ValueError(
            "Expected shape (H, W, C) or (N, H, W, C), got %s" % (images.shape,)
        )

    if noise_type == "gaussian":
        noisy = add_gaussian_noise(batch, noise_factor, rng)
    elif noise_type == "salt_pepper":
        noisy = add_salt_pepper_noise(batch, sp_amount, rng)
    else:  # "mixed"
        use_gaussian = rng.random(batch.shape[0]) < 0.5
        noisy = np.empty_like(batch)
        if use_gaussian.any():
            noisy[use_gaussian] = add_gaussian_noise(batch[use_gaussian], noise_factor, rng)
        if (~use_gaussian).any():
            noisy[~use_gaussian] = add_salt_pepper_noise(batch[~use_gaussian], sp_amount, rng)

    return noisy[0] if single_image else noisy


# --------------------------------------------------------------------------
# Training-only augmentation
# --------------------------------------------------------------------------
def random_zoom(clean, rng=None, zoom_fraction=None, zoom_max=None):
    """Enlarge random crops of a batch of CLEAN images (N, H, W, C).

    Why: the benchmark images are tiny, so every 32x32 picture is packed
    with detail. One 32x32 window of a large photo is much smoother. A random
    crop that is enlarged back to the full size by a factor z in
    [1, zoom_max] looks like such a window, so the model learns both.
    The factor is drawn log-uniformly (as many crops between 1x and 2x as
    between 2x and 4x).
    """
    if zoom_fraction is None:
        zoom_fraction = config.TRAIN_ZOOM_FRACTION
    if zoom_max is None:
        zoom_max = config.TRAIN_ZOOM_MAX

    clean = np.array(clean, dtype=np.float32)            # a copy we may modify
    rng = _get_rng(rng)
    count, height, width = clean.shape[:3]
    if zoom_fraction <= 0.0 or zoom_max <= 1.0:
        return clean

    import cv2                                           # only needed for training

    for index in np.flatnonzero(rng.random(count) < zoom_fraction):
        zoom = float(np.exp(rng.uniform(0.0, np.log(zoom_max))))
        crop_h = int(np.clip(round(height / zoom), 4, height))
        crop_w = int(np.clip(round(width / zoom), 4, width))
        if crop_h == height and crop_w == width:
            continue
        top = int(rng.integers(0, height - crop_h + 1))
        left = int(rng.integers(0, width - crop_w + 1))
        crop = clean[index, top:top + crop_h, left:left + crop_w]
        enlarged = cv2.resize(crop, (width, height), interpolation=cv2.INTER_CUBIC)
        clean[index] = np.clip(enlarged.reshape(clean[index].shape), 0.0, 1.0)
    return clean


def random_tone(clean, rng=None, fraction=None):
    """Random contrast and brightness for part of a batch of CLEAN images.

        x' = clip((x - 0.5) * contrast + 0.5 + brightness, 0, 1)

    contrast is log-uniform in [0.5, 1.7] (below 1 = dull picture) and
    brightness uniform in [-0.25, 0.25]. Values pushed past 0 or 1 are
    clipped, which creates the pure black / white areas of real pictures.
    """
    if fraction is None:
        fraction = config.TRAIN_TONE_FRACTION
    clean = np.array(clean, dtype=np.float32)
    rng = _get_rng(rng)
    chosen = np.flatnonzero(rng.random(len(clean)) < fraction)
    if len(chosen):
        shape = (len(chosen),) + (1,) * (clean.ndim - 1)
        contrast = np.exp(rng.uniform(np.log(0.5), np.log(1.7), size=shape)).astype(np.float32)
        brightness = rng.uniform(-0.25, 0.25, size=shape).astype(np.float32)
        clean[chosen] = np.clip((clean[chosen] - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
    return clean


def random_flips(clean, rng=None):
    """Random mirrors and 90 degree turns for a batch of CLEAN images."""
    clean = np.array(clean, dtype=np.float32)
    rng = _get_rng(rng)
    count, height, width = clean.shape[:3]
    flip = rng.random(count) < 0.5
    clean[flip] = clean[flip][:, :, ::-1]                # left-right mirror
    flip = rng.random(count) < 0.5
    clean[flip] = clean[flip][:, ::-1]                   # up-down mirror
    if height == width:
        turn = rng.random(count) < 0.5
        clean[turn] = clean[turn].transpose(0, 2, 1, 3)  # swap rows and columns
    return clean


def augment_clean(clean, rng=None):
    """All clean-image augmentations: zoom, contrast / brightness, flips."""
    rng = _get_rng(rng)
    return random_flips(random_tone(random_zoom(clean, rng), rng), rng)


def _correlated(noise, rng):
    """Slightly blur white noise fields (N, H, W, C) and restore their strength.

    Blurring makes neighbouring pixels similar ("smeared" grain, like noise
    that went through resizing or JPEG compression). A blur also lowers the
    standard deviation, so every field is rescaled back to the value it had.
    """
    import cv2

    for index in range(len(noise)):
        field = noise[index]
        before = float(field.std())
        blurred = cv2.GaussianBlur(field, (0, 0), float(rng.uniform(0.4, 1.0)))
        blurred = blurred.reshape(field.shape)
        noise[index] = blurred * (before / max(float(blurred.std()), 1e-8))
    return noise


def make_training_pairs(clean, rng=None, noise_type=None, noise_factor=None,
                        sp_amount=None, gray_fraction=None):
    """Build one (noisy, clean) training batch from clean images (N, H, W, C).

    Compared with add_noise() this makes the model much more robust:
    * every image gets its own random noise strength
      (config.TRAIN_NOISE_FACTOR_RANGE / config.TRAIN_SALT_PEPPER_RANGE),
    * with noise_type "mixed" an image gets Gaussian noise, salt-and-pepper
      noise or BOTH (config.TRAIN_SALT_PEPPER_SHARE / TRAIN_BOTH_SHARE),
    * part of the Gaussian noise is spatially correlated and part of the
      impulse noise is coloured (config.TRAIN_CORRELATED_SHARE /
      TRAIN_COLOR_IMPULSE_SHARE), like in real noisy pictures,
    * a fraction of colour images (config.TRAIN_GRAY_FRACTION) is turned into
      grey images with grey noise, like a noisy black-and-white photo.
    """
    if noise_type is None:
        noise_type = config.NOISE_TYPE
    if noise_type not in config.SUPPORTED_NOISE_TYPES:
        raise ValueError(
            "noise_type must be one of %s, got %r"
            % (config.SUPPORTED_NOISE_TYPES, noise_type)
        )
    if noise_factor is None:
        noise_factor = config.TRAIN_NOISE_FACTOR_RANGE
    if sp_amount is None:
        sp_amount = config.TRAIN_SALT_PEPPER_RANGE
    if gray_fraction is None:
        gray_fraction = config.TRAIN_GRAY_FRACTION

    clean = np.array(clean, dtype=np.float32)            # a copy we may modify
    if clean.ndim != 4:
        raise ValueError("make_training_pairs expects (N, H, W, C), got %s" % (clean.shape,))
    rng = _get_rng(rng)
    count, channels = clean.shape[0], clean.shape[-1]

    # ---- grey pictures: same value AND same noise in every channel --------
    gray = np.zeros(count, dtype=bool)
    if channels > 1 and gray_fraction > 0.0:
        gray = rng.random(count) < gray_fraction
        if gray.any():
            clean[gray] = clean[gray].mean(axis=-1, keepdims=True)

    # ---- which corruption does each image get? ----------------------------
    if noise_type == "gaussian":
        use_gaussian = np.ones(count, dtype=bool)
        use_impulse = np.zeros(count, dtype=bool)
    elif noise_type == "salt_pepper":
        use_gaussian = np.zeros(count, dtype=bool)
        use_impulse = np.ones(count, dtype=bool)
    else:  # "mixed"
        draw = rng.random(count)
        only_impulse = draw < config.TRAIN_SALT_PEPPER_SHARE
        both = (~only_impulse) & (
            draw < config.TRAIN_SALT_PEPPER_SHARE + config.TRAIN_BOTH_SHARE)
        use_gaussian = ~only_impulse
        use_impulse = only_impulse | both

    noisy = clean.copy()

    # ---- Gaussian part ----------------------------------------------------
    if use_gaussian.any():
        selected = np.flatnonzero(use_gaussian)
        part = clean[selected]
        noise = rng.standard_normal(size=part.shape, dtype=np.float32)
        gray_part = gray[selected]
        if gray_part.any():                              # grey noise for grey pictures
            noise[gray_part] = noise[gray_part][..., :1]
        correlated = rng.random(len(selected)) < config.TRAIN_CORRELATED_SHARE
        if correlated.any():
            noise[correlated] = _correlated(noise[correlated], rng)
        noise *= _noise_level(noise_factor, part, rng)
        noisy[selected] = np.clip(part + noise, 0.0, 1.0)

    # ---- salt-and-pepper part (on top of the Gaussian noise for "both") ---
    if use_impulse.any():
        coloured = use_impulse & (~gray) & (
            rng.random(count) < config.TRAIN_COLOR_IMPULSE_SHARE)
        plain = use_impulse & ~coloured
        if plain.any():
            noisy[plain] = add_salt_pepper_noise(noisy[plain], sp_amount, rng)
        if coloured.any():
            noisy[coloured] = add_salt_pepper_noise(noisy[coloured], sp_amount, rng,
                                                    per_channel=True)
    return noisy.astype(np.float32), clean


# --------------------------------------------------------------------------
# Dataset loading
# --------------------------------------------------------------------------
def normalize_images(images):
    """uint8 [0, 255] -> float32 [0, 1], always shaped (N, H, W, C)."""
    images = np.asarray(images)
    if images.ndim == 3:                       # grey datasets come as (N, H, W)
        images = images[..., np.newaxis]
    return images.astype(np.float32) / 255.0


def _load_raw(dataset_name):
    """Download (first run only) and return the raw uint8 train / test images."""
    if dataset_name is None:
        dataset_name = config.DATASET
    if dataset_name not in config.DATASET_SHAPES:
        raise ValueError(
            "Unknown dataset %r. Choose one of %s."
            % (dataset_name, sorted(config.DATASET_SHAPES))
        )

    # Imported here so that importing dataset.py itself stays lightweight.
    from tensorflow import keras

    loaders = {
        "mnist": keras.datasets.mnist.load_data,
        "fashion_mnist": keras.datasets.fashion_mnist.load_data,
        "cifar10": keras.datasets.cifar10.load_data,
    }
    try:
        (x_train, _), (x_test, _) = loaders[dataset_name]()
    except Exception as exc:
        raise RuntimeError(
            "Could not load the '%s' dataset. The first run needs an internet "
            "connection so Keras can download it (it is cached afterwards in "
            "your user folder under .keras\\datasets). Original error: %s"
            % (dataset_name, exc)
        ) from exc
    return x_train, x_test


def load_data(dataset_name=None, validation_split=None, seed=None):
    """Return (x_train, x_val, x_test) as float32 arrays in [0, 1], (N, H, W, C).

    The validation set is carved out of the official training split with a
    seeded shuffle, so the split is identical on every run.
    """
    if validation_split is None:
        validation_split = config.VALIDATION_SPLIT
    if seed is None:
        seed = config.SEED

    x_train_raw, x_test_raw = _load_raw(dataset_name)

    order = np.random.default_rng(seed).permutation(len(x_train_raw))
    val_count = max(1, int(round(len(x_train_raw) * validation_split)))
    val_idx, train_idx = order[:val_count], order[val_count:]

    x_train = normalize_images(x_train_raw[train_idx])
    x_val = normalize_images(x_train_raw[val_idx])
    x_test = normalize_images(x_test_raw)
    return x_train, x_val, x_test


def load_test_data(dataset_name=None):
    """Return only the official test split, float32 in [0, 1], (N, H, W, C)."""
    _, x_test_raw = _load_raw(dataset_name)
    return normalize_images(x_test_raw)


# --------------------------------------------------------------------------
# Extra training photos (config.PHOTO_DIR)
# --------------------------------------------------------------------------
PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _photo_files(folder=None):
    folder = config.PHOTO_DIR if folder is None else folder
    try:
        return sorted(path for path in folder.iterdir()
                      if path.suffix.lower() in PHOTO_EXTENSIONS and path.is_file())
    except OSError:
        return []


def download_photos(folder=None, url=None):
    """Download the BSDS500 photos into config.PHOTO_DIR (first run only).

    Returns the number of photo files in the folder afterwards. Any problem
    (no internet, ...) is only reported: the training then runs without them.
    """
    folder = config.PHOTO_DIR if folder is None else folder
    url = config.PHOTO_URL if url is None else url
    if _photo_files(folder) or not url:
        return len(_photo_files(folder))

    import io
    import urllib.request
    import zipfile

    try:
        folder.mkdir(parents=True, exist_ok=True)
        print("      downloading training photos (about 160 MB, only once) ...")
        with urllib.request.urlopen(url, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            base = name.rsplit("/", 1)[-1]
            if info.is_dir() or "/data/images/" not in name or not base.lower().endswith(".jpg"):
                continue
            (folder / base).write_bytes(archive.read(info))
    except Exception as exc:
        print("      could not download the photos (%s) - training without them." % exc)
    return len(_photo_files(folder))


def load_photos(folder=None, channels=None):
    """Load the photos of config.PHOTO_DIR as uint8 arrays (H, W, C).

    Returns (training_photos, validation_photos); every
    config.PHOTO_VALIDATION_EVERY-th file goes to the validation list.
    Unreadable files are skipped. Both lists are empty without photos.
    """
    if channels is None:
        channels = config.IMG_CHANNELS
    from PIL import Image

    training, validation = [], []
    for index, path in enumerate(_photo_files(folder)):
        try:
            with Image.open(path) as handle:
                picture = handle.convert("L" if channels == 1 else "RGB")
                array = np.asarray(picture, dtype=np.uint8)
        except Exception:
            continue
        if array.ndim == 2:
            array = array[..., np.newaxis]
        if min(array.shape[:2]) < 8:
            continue
        every = int(config.PHOTO_VALIDATION_EVERY)
        (validation if every > 0 and index % every == 0 else training).append(array)
    return training, validation


def photo_patches(photos, count, size, rng=None, scale_max=None):
    """Cut `count` random patches shaped (size_h, size_w, C) out of photos.

    A patch is a random square-ish region that is s times larger than the
    patch (s log-uniform in [1, scale_max]) and is then shrunk to the patch
    size with area averaging. s = 1 gives the photo's own pixels; larger s
    looks like a photo that was resized, which is what gui.py does with big
    pictures. Returns float32 in [0, 1], shape (count, size_h, size_w, C).
    """
    import cv2

    if scale_max is None:
        scale_max = config.PHOTO_SCALE_MAX
    rng = _get_rng(rng)
    size_h, size_w = (size, size) if np.ndim(size) == 0 else size
    channels = photos[0].shape[-1]
    patches = np.empty((count, size_h, size_w, channels), dtype=np.float32)
    for index in range(count):
        photo = photos[int(rng.integers(len(photos)))]
        height, width = photo.shape[:2]
        limit = min(float(scale_max), height / float(size_h), width / float(size_w))
        scale = float(np.exp(rng.uniform(0.0, np.log(max(1.0, limit)))))
        crop_h = int(min(height, round(size_h * scale)))
        crop_w = int(min(width, round(size_w * scale)))
        top = int(rng.integers(0, height - crop_h + 1))
        left = int(rng.integers(0, width - crop_w + 1))
        crop = photo[top:top + crop_h, left:left + crop_w]
        if (crop_h, crop_w) != (size_h, size_w):
            interpolation = cv2.INTER_AREA if scale >= 1.0 else cv2.INTER_CUBIC
            crop = cv2.resize(crop, (size_w, size_h), interpolation=interpolation)
        patches[index] = crop.reshape(size_h, size_w, channels)
    patches /= 255.0
    return patches


# --------------------------------------------------------------------------
# Training batches
# --------------------------------------------------------------------------
def steps_per_epoch(num_samples, batch_size=None):
    """Number of FULL batches in one pass over the data."""
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    return max(1, num_samples // batch_size)


def noisy_batch_generator(x_clean, batch_size=None, noise_type=None,
                          noise_factor=None, sp_amount=None, seed=None, augment=True,
                          photos=None, photo_fraction=None, photo_patch_size=None,
                          photo_batch_size=None):
    """Endless generator of (noisy_batch, clean_batch) pairs for model.fit().

    The data is reshuffled on every pass, every batch is augmented (random
    zoom / contrast / flips, see augment_clean) and new noise is drawn for
    every batch, so the network never sees exactly the same noisy image twice.
    photos: optional list from load_photos(); a share config.PHOTO_FRACTION
    of the batches is then made of random photo_patch_size x photo_patch_size
    crops of these photos (config.PHOTO_PATCH_SIZE / PHOTO_BATCH_SIZE) instead
    of benchmark images, so batches can have two different image sizes.
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    if seed is None:
        seed = config.SEED
    if photo_fraction is None:
        photo_fraction = config.PHOTO_FRACTION
    if photo_patch_size is None:
        photo_patch_size = config.PHOTO_PATCH_SIZE
    if photo_batch_size is None:
        photo_batch_size = config.PHOTO_BATCH_SIZE
    if not photos:
        photo_fraction = 0.0

    x_clean = np.asarray(x_clean, dtype=np.float32)
    num_samples = len(x_clean)
    batch_size = min(batch_size, num_samples)
    full_batches = max(1, num_samples // batch_size)
    rng = np.random.default_rng(seed)

    def benchmark_batches():
        while True:
            order = rng.permutation(num_samples)
            for batch_index in range(full_batches):
                idx = order[batch_index * batch_size:(batch_index + 1) * batch_size]
                batch = x_clean[idx]
                yield random_zoom(batch, rng) if augment else batch

    benchmark = benchmark_batches()
    while True:
        if photo_fraction > 0.0 and rng.random() < photo_fraction:
            batch = photo_patches(photos, int(photo_batch_size),
                                  (int(photo_patch_size), int(photo_patch_size)), rng)
        else:
            batch = next(benchmark)
        if augment:
            batch = random_flips(random_tone(batch, rng), rng)
        yield make_training_pairs(batch, rng, noise_type, noise_factor, sp_amount)


# --------------------------------------------------------------------------
# Quick self-check:  python dataset.py
# --------------------------------------------------------------------------
if __name__ == "__main__":
    train, val, test = load_data()
    print("Dataset      :", config.DATASET)
    print("Train images :", train.shape, train.dtype)
    print("Val images   :", val.shape, val.dtype)
    print("Test images  :", test.shape, test.dtype)
    print("Pixel range  : %.3f to %.3f" % (float(train.min()), float(train.max())))
    sample_noisy = add_noise(test[:8], rng=0)
    print("Noisy sample :", sample_noisy.shape,
          "range %.3f to %.3f" % (float(sample_noisy.min()), float(sample_noisy.max())))
