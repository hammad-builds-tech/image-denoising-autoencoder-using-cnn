"""
model.py
========
Autoencoder architectures.

* build_conv_autoencoder()  - convolutional denoising autoencoder made of an
                              Encoder model and a Decoder model (recommended)
* build_basic_autoencoder() - fully connected autoencoder, kept as the simple
                              baseline for comparison
* build_autoencoder()       - factory that picks one of the two from config
* compile_model()           - Adam optimiser + Charbonnier (smooth L1) or MSE loss

Only standard Keras layers are used, so the saved `model.keras` file loads
again with a plain keras.models.load_model() call (no custom objects).
"""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, ops

import config


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def _double_conv(x, filters, name):
    """Conv -> ReLU -> Conv -> ReLU, image size unchanged."""
    for index in (1, 2):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu",
                          kernel_initializer="he_normal",
                          name="%s_conv%d" % (name, index))(x)
    return x


# --------------------------------------------------------------------------
# Convolutional denoising autoencoder
# --------------------------------------------------------------------------
def build_conv_autoencoder(input_shape=None, filters=None, bottleneck_filters=None,
                           any_size=True):
    """Convolutional denoising autoencoder with skip connections.

    With the defaults and a 32x32x3 input:

        Encoder: 32x32x3 -> [64 filters] -> skip 1 (32x32x64)  -> pool
                 16x16   -> [128 filters] -> skip 2 (16x16x128) -> pool
                 8x8     -> bottleneck 8x8x256            (the latent code)
        Decoder: 8x8x256 -> upsample, join skip 2 -> [128 filters] 16x16
                         -> upsample, join skip 1 -> [64 filters]  32x32
                         -> 3x3 conv -> noise estimate 32x32x3
        Output : denoised = noisy input - noise estimate

    Three ideas make this far more accurate than a plain autoencoder:

    1. Skip connections. Pooling throws fine detail away; the bottleneck
       alone cannot bring it back, which is why a plain autoencoder gives
       blurry pictures. The decoder therefore also receives the encoder
       feature maps of the same resolution (as in a U-Net).
    2. Residual learning. The network does not have to redraw the picture.
       It only estimates the NOISE n in  y = x + n  and the last layer
       computes  x^ = y - n^. Noise is a much simpler target than a whole
       image, and an already clean picture just needs n^ = 0.
    3. No dense layers, only convolutions. The same weights therefore work
       on a picture of ANY size (any_size=True leaves height and width open;
       they only have to be divisible by 2 ** number_of_blocks).

    Returns the full autoencoder. Its two parts can be reached with
    autoencoder.get_layer("encoder") and autoencoder.get_layer("decoder").
    """
    if input_shape is None:
        input_shape = config.INPUT_SHAPE
    if filters is None:
        filters = config.CONV_FILTERS
    if bottleneck_filters is None:
        bottleneck_filters = config.BOTTLENECK_FILTERS

    input_shape = tuple(int(v) for v in input_shape)
    filters = tuple(int(f) for f in filters)
    height, width, channels = input_shape

    factor = 2 ** len(filters)
    if height % factor != 0 or width % factor != 0:
        raise ValueError(
            "Image height and width must be divisible by %d for %d encoder "
            "blocks, got %dx%d." % (factor, len(filters), height, width)
        )
    if any_size:
        height = width = None
    image_shape = (height, width, channels)

    def scaled(level):
        """Height / width after `level` poolings (None stays None)."""
        return (None if height is None else height // 2 ** level,
                None if width is None else width // 2 ** level)

    # ----- Encoder: image -> [latent code, skip features] ------------------
    encoder_input = keras.Input(shape=image_shape, name="noisy_image")
    x = encoder_input
    skips = []
    for index, block_filters in enumerate(filters, start=1):
        x = _double_conv(x, block_filters, "enc%d" % index)
        skips.append(x)
        x = layers.MaxPooling2D(pool_size=2, name="enc%d_pool" % index)(x)
    latent = _double_conv(x, int(bottleneck_filters), "bottleneck")
    encoder = keras.Model(encoder_input, [latent] + skips[::-1], name="encoder")

    # ----- Decoder: [latent code, skip features] -> noise estimate ---------
    levels = len(filters)
    decoder_inputs = [keras.Input(shape=scaled(levels) + (int(bottleneck_filters),),
                                  name="latent_code")]
    for index, block_filters in enumerate(reversed(filters), start=1):
        decoder_inputs.append(keras.Input(
            shape=scaled(levels - index) + (block_filters,), name="skip%d" % index))

    x = decoder_inputs[0]
    for index, block_filters in enumerate(reversed(filters), start=1):
        x = layers.UpSampling2D(size=2, interpolation="bilinear",
                                name="dec%d_upsample" % index)(x)
        x = layers.Concatenate(name="dec%d_join" % index)([x, decoder_inputs[index]])
        x = _double_conv(x, block_filters, "dec%d" % index)
    # Zero start: the untrained network predicts "no noise" (output = input),
    # so training begins from a sensible picture instead of random colours.
    noise = layers.Conv2D(channels, 3, padding="same", kernel_initializer="zeros",
                          name="noise_estimate")(x)
    decoder = keras.Model(decoder_inputs, noise, name="decoder")

    # ----- Autoencoder: denoised = input - Decoder(Encoder(input)) ---------
    autoencoder_input = keras.Input(shape=image_shape, name="input_image")
    noise_estimate = decoder(encoder(autoencoder_input))
    autoencoder_output = layers.Subtract(name="denoised_image")(
        [autoencoder_input, noise_estimate])
    return keras.Model(autoencoder_input, autoencoder_output,
                       name="conv_denoising_autoencoder")


# --------------------------------------------------------------------------
# Basic (dense) autoencoder
# --------------------------------------------------------------------------
def build_basic_autoencoder(input_shape=None, hidden_units=None, latent_dim=None):
    """Fully connected autoencoder: Flatten -> Dense -> latent -> Dense -> Reshape."""
    if input_shape is None:
        input_shape = config.INPUT_SHAPE
    if hidden_units is None:
        hidden_units = config.BASIC_HIDDEN_UNITS
    if latent_dim is None:
        latent_dim = config.BASIC_LATENT_DIM

    input_shape = tuple(int(v) for v in input_shape)
    flat_size = int(np.prod(input_shape))

    # ----- Encoder --------------------------------------------------------
    encoder_input = keras.Input(shape=input_shape, name="noisy_image")
    x = layers.Flatten(name="flatten")(encoder_input)
    x = layers.Dense(hidden_units, activation="relu", name="enc_dense")(x)
    latent = layers.Dense(latent_dim, activation="relu", name="bottleneck")(x)
    encoder = keras.Model(encoder_input, latent, name="encoder")

    # ----- Decoder --------------------------------------------------------
    decoder_input = keras.Input(shape=(int(latent_dim),), name="latent_code")
    x = layers.Dense(hidden_units, activation="relu", name="dec_dense")(decoder_input)
    x = layers.Dense(flat_size, activation="sigmoid", name="dec_output")(x)
    decoder_output = layers.Reshape(input_shape, name="denoised_image")(x)
    decoder = keras.Model(decoder_input, decoder_output, name="decoder")

    # ----- Autoencoder ----------------------------------------------------
    autoencoder_input = keras.Input(shape=input_shape, name="input_image")
    autoencoder_output = decoder(encoder(autoencoder_input))
    return keras.Model(autoencoder_input, autoencoder_output,
                       name="basic_autoencoder")


# --------------------------------------------------------------------------
# Factory + compile
# --------------------------------------------------------------------------
def build_autoencoder(model_type=None, input_shape=None, any_size=True):
    """Build the architecture selected by config.MODEL_TYPE ("conv" or "basic").

    any_size only matters for "conv": True builds it for pictures of any
    size, False for exactly input_shape (nicer layer shapes in summary()).
    The weights are identical either way.
    """
    if model_type is None:
        model_type = config.MODEL_TYPE
    if model_type == "conv":
        return build_conv_autoencoder(input_shape, any_size=any_size)
    if model_type == "basic":
        return build_basic_autoencoder(input_shape)
    raise ValueError(
        "model_type must be one of %s, got %r"
        % (config.SUPPORTED_MODEL_TYPES, model_type)
    )


@keras.utils.register_keras_serializable(package="denoising")
def charbonnier_loss(y_true, y_pred):
    """Smooth L1 ("Charbonnier") loss:  mean( sqrt((y - y^)^2 + eps^2) ).

    It behaves like the absolute error for normal errors and like a gentle
    squared error near zero. Compared with MSE it does not let a few large
    errors (edges, fine texture) dominate the training, so the model learns
    to keep detail sharp instead of averaging it away; restoration networks
    trained this way usually also end with a HIGHER PSNR than with MSE.
    """
    eps = 1e-3
    diff = ops.cast(y_true, y_pred.dtype) - y_pred
    return ops.mean(ops.sqrt(diff * diff + eps * eps))


def compile_model(model, learning_rate=None, loss=None):
    """Adam + config.LOSS: the network learns to map noisy pixels to clean pixels.

    loss "charbonnier" (smooth L1, see charbonnier_loss) or "mse".
    Minimising the mean squared error is the same as maximising PSNR,
    because PSNR = 10 * log10(1 / MSE) for pixels in [0, 1]; the MSE is
    therefore always reported as an extra metric.
    """
    if learning_rate is None:
        learning_rate = config.LEARNING_RATE
    if loss is None:
        loss = getattr(config, "LOSS", "mse")
    loss_function = charbonnier_loss if loss == "charbonnier" else "mse"
    # jit_compile=False: do not use the XLA compiler. On a GPU, XLA needs the
    # full CUDA toolkit and otherwise fails with
    # "libdevice not found at ./libdevice.10.bc".
    model.compile(
        # clipnorm: no single batch can change the weights by a huge step.
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss=loss_function,
        metrics=["mse"],
        jit_compile=False,
    )
    return model


# --------------------------------------------------------------------------
# Quick self-check:  python model.py
# --------------------------------------------------------------------------
if __name__ == "__main__":
    for kind in config.SUPPORTED_MODEL_TYPES:
        network = build_autoencoder(kind, any_size=False)
        print("")
        print("=" * 70)
        print("Model type: %s   (input %s)" % (kind, config.INPUT_SHAPE))
        print("=" * 70)
        network.get_layer("encoder").summary()
        network.get_layer("decoder").summary()
        print("Total trainable parameters: {:,}".format(network.count_params()))
