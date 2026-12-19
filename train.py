"""
train.py
========
Trains the denoising autoencoder and saves it as `model.keras`.

Run from the project folder (Windows Terminal, PowerShell, cmd or the
VS Code "Run Python File" button):

    python train.py

What it does:
    1. loads the dataset selected in config.py and splits train / val / test
       (plus the extra photos in the photos folder, see config.PHOTO_FRACTION)
    2. builds and compiles the autoencoder (config.MODEL_TYPE)
    3. trains on (noisy -> clean) pairs with fresh noise in every epoch
       (random zoom / flips, several noise types and strengths)
    4. keeps the best epoch (lowest validation loss) in model.keras
    5. saves and shows the training-loss curve (outputs\\training_loss.png)
"""

import json
import sys
import time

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
from model import build_autoencoder, compile_model


def plot_training_history(history, save_path, show=True):
    """Plot train / validation loss per epoch, save it as PNG, optionally show it."""
    train_loss = [float(v) for v in history.get("loss", [])]
    val_loss = [float(v) for v in history.get("val_loss", [])]
    epochs = np.arange(1, len(train_loss) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_loss, marker="o", linewidth=2, label="Training loss")
    if val_loss:
        ax.plot(epochs, val_loss, marker="s", linewidth=2, label="Validation loss")
        best_epoch = int(np.argmin(val_loss)) + 1
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1,
                   label="Best epoch (%d)" % best_epoch)
    ax.set_title("Training loss - %s autoencoder on %s"
                 % (config.MODEL_TYPE, config.DATASET))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (%s)" % getattr(config, "LOSS", "mse"))
    if len(epochs) > 0:
        ax.set_xticks(epochs if len(epochs) <= 20 else epochs[::max(1, len(epochs) // 10)])
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150)

    if show:
        utils.maximize_plot_window(fig)
        plt.show()
    plt.close(fig)


def cosine_learning_rate(epoch, _current=None):
    """Learning rate for a (0-based) epoch on a half cosine wave.

        lr(e) = lr_min + (lr_max - lr_min) * (1 + cos(pi * e / (E - 1))) / 2
    """
    progress = epoch / float(max(1, config.EPOCHS - 1))
    wave = 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress)))
    return float(config.MIN_LEARNING_RATE
                 + (config.LEARNING_RATE - config.MIN_LEARNING_RATE) * wave)


def main():
    config.ensure_dirs()
    keras.utils.set_random_seed(config.SEED)

    print("=" * 70)
    print(" Image Denoising Autoencoder - TRAINING")
    print("=" * 70)
    print(" Dataset      : %s  (input shape %s)" % (config.DATASET, config.INPUT_SHAPE))
    print(" Model type   : %s" % config.MODEL_TYPE)
    print(" Noise        : %s  (gaussian std %.2f-%.2f, salt-pepper amount %.2f-%.2f)"
          % ((config.NOISE_TYPE,) + tuple(config.TRAIN_NOISE_FACTOR_RANGE)
             + tuple(config.TRAIN_SALT_PEPPER_RANGE)))
    print(" Batch size   : %d  (photo batches: %d crops of %dx%d)"
          % (config.BATCH_SIZE, config.PHOTO_BATCH_SIZE,
             config.PHOTO_PATCH_SIZE, config.PHOTO_PATCH_SIZE))
    print(" Loss         : %s" % config.LOSS)
    print(" Max epochs   : %d" % config.EPOCHS)
    print("=" * 70)

    # ------------------------------------------------------------------ data
    print("\n[1/4] Loading dataset (downloaded automatically on the first run) ...")
    x_train, x_val, x_test = dataset.load_data()
    print("      train: %d   validation: %d   test: %d images"
          % (len(x_train), len(x_val), len(x_test)))

    # Extra photos: random crops of them are mixed into every batch.
    train_photos, val_photos = [], []
    if config.PHOTO_FRACTION > 0 and x_train.shape[-1] == 3:
        dataset.download_photos()
        train_photos, val_photos = dataset.load_photos(channels=3)
        print("      extra photos: %d for training, %d for validation  (%s)"
              % (len(train_photos), len(val_photos), config.PHOTO_DIR.name))
    val_batch_size = config.BATCH_SIZE
    if val_photos:
        # Validate on crops of photos the model never trains on: this is
        # what the GUI is used for, so the best epoch is picked for photos.
        x_val = dataset.photo_patches(val_photos, config.PHOTO_VALIDATION_PATCHES,
                                      config.PHOTO_PATCH_SIZE, rng=config.SEED + 2)
        val_batch_size = config.PHOTO_BATCH_SIZE
        print("      validation: %d crops (%dx%d) of the held-out photos"
              % ((len(x_val),) + (config.PHOTO_PATCH_SIZE,) * 2))

    # The validation noise is generated once so val_loss is comparable
    # from epoch to epoch. The training noise is regenerated every batch.
    x_val_noisy, x_val = dataset.make_training_pairs(x_val, rng=config.SEED + 1)
    generator = dataset.noisy_batch_generator(x_train, seed=config.SEED,
                                              photos=train_photos)
    # Photo batches (PHOTO_PATCH_SIZE) and benchmark batches (32x32) have
    # different sizes, so height and width are left open (None).
    import tensorflow as tf
    channels = x_train.shape[-1]
    spec = tf.TensorSpec(shape=(None, None, None, channels), dtype=tf.float32)
    train_data = tf.data.Dataset.from_generator(
        lambda: generator, output_signature=(spec, spec)).prefetch(4)
    steps = int(config.STEPS_PER_EPOCH)

    # ----------------------------------------------------------------- model
    print("\n[2/4] Building the model ...")
    autoencoder = build_autoencoder(input_shape=x_train.shape[1:])
    compile_model(autoencoder)
    autoencoder.summary(expand_nested=True)

    callbacks = [
        # Writes model.keras every time the validation loss improves, so the
        # file on disk is always the best epoch.
        keras.callbacks.ModelCheckpoint(
            filepath=str(config.MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
        ),
        # Smooth (cosine) fall of the learning rate from LEARNING_RATE to
        # MIN_LEARNING_RATE: big steps first, fine tuning at the end.
        keras.callbacks.LearningRateScheduler(cosine_learning_rate),
        # Saves the whole training state after every epoch. If the computer
        # switches off (power cut, empty battery), simply run
        # "python train.py" again: it continues from the last finished epoch
        # instead of starting from zero. Deleted automatically at the end.
        keras.callbacks.BackupAndRestore(backup_dir=str(config.BACKUP_DIR)),
    ]
    if config.BACKUP_DIR.is_dir():
        print("      a saved training state was found - continuing from it")

    # -------------------------------------------------------------- training
    print("\n[3/4] Training ...")
    start = time.time()
    history = autoencoder.fit(
        train_data,
        steps_per_epoch=steps,
        epochs=config.EPOCHS,
        validation_data=(x_val_noisy, x_val),
        validation_batch_size=val_batch_size,
        callbacks=callbacks,
        shuffle=False,               # the generator already reshuffles every pass
        verbose=1,
    )
    minutes = (time.time() - start) / 60.0

    # Safety net: the checkpoint callback normally created the file already.
    if not config.MODEL_PATH.is_file():
        autoencoder.save(str(config.MODEL_PATH))

    # --------------------------------------------------------------- results
    print("\n[4/4] Saving results ...")
    history_dict = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    with open(config.HISTORY_PATH, "w", encoding="utf-8") as handle:
        json.dump(history_dict, handle, indent=2)

    val_losses = history_dict.get("val_loss", [])
    print("")
    print("=" * 70)
    print(" Training finished in %.1f minutes (%d epochs run)"
          % (minutes, len(history_dict.get("loss", []))))
    if val_losses:
        best = int(np.argmin(val_losses))
        print(" Best validation loss (%s): %.5f at epoch %d"
              % (config.LOSS, val_losses[best], best + 1))
        val_mse = history_dict.get("val_mse", [])
        if len(val_mse) > best:
            print(" Validation PSNR at that epoch : %.2f dB"
                  % (10.0 * np.log10(1.0 / max(val_mse[best], 1e-12))))
    print(" Model saved to   : %s" % config.MODEL_PATH)
    print(" History saved to : %s" % config.HISTORY_PATH)
    print(" Loss plot saved  : %s" % config.LOSS_PLOT_PATH)
    print("=" * 70)
    print(" Next steps:  python test.py   (automatic test)")
    print("              python gui.py    (try your own images)")
    if config.SHOW_PLOTS:
        print(" Close the plot window to finish.")

    plot_training_history(history_dict, config.LOSS_PLOT_PATH, show=config.SHOW_PLOTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
