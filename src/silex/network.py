"""A Silex network: a Conv1D feature encoder feeding a Transformer
encoder-decoder that autoregressively emits the tokenized soil-profile
sequence. A typed port of transformer.py's Transformer.build_model, with
training, evaluation and plotting split out into their own modules (training.py,
evaluation.py), decoding and saving into sigpipe's SilexModel, instead of one
stateful class.

See silex/__init__.py for the KERAS_BACKEND fallback + tensorflow stub this
package sets up before any of that -- needed for `import keras_nlp` (used
below for TransformerEncoder/TransformerDecoder/etc.) to work at all on
Python versions TensorFlow doesn't ship wheels for.
"""

import keras
from keras import layers

# Verified working at runtime (build_network() below actually runs) --
# pyright just can't follow whatever lazy-submodule mechanism keras-hub's
# keras_nlp compat shim uses for `.layers`.
from keras_nlp.layers import (  # pyright: ignore[reportMissingImports]
    SinePositionEncoding,
    TokenAndPositionEmbedding,
    TransformerDecoder,
    TransformerEncoder,
)
from pydantic import PositiveFloat, PositiveInt
from sigpipe.objects.model import Model


class Architecture(Model):
    """A network's shape: its input a curve's `frequency_count` scaled velocities, its output
    a sentence of `sequence_length` words of `word_count` (a vocabulary's); its encoder's and
    decoder's embeddings, their feed-forward layers' size, their attention heads and layers;
    and its optimizer's learning rate, as it is compiled."""

    frequency_count: PositiveInt
    sequence_length: PositiveInt
    word_count: PositiveInt
    encoder_embedding_size: PositiveInt = 64
    decoder_embedding_size: PositiveInt = 64
    intermediate_size: PositiveInt = 256
    head_count: PositiveInt = 8
    encoder_layer_count: PositiveInt = 4
    decoder_layer_count: PositiveInt = 4
    learning_rate: PositiveFloat = 1e-3


def build_network(architecture: Architecture) -> keras.Model:
    """A network of `architecture`, compiled to learn a sentence's next word (its loss the
    sparse categorical cross-entropy)."""
    feature_encoder_inputs = keras.Input(shape=(architecture.frequency_count, 1))

    x = layers.Conv1D(16, 3, activation="relu", padding="same")(feature_encoder_inputs)
    x = layers.Conv1D(16, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(32, 3, activation="relu", padding="same")(x)
    x = layers.Conv1D(32, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(architecture.encoder_embedding_size, 3, activation="relu", padding="same")(x)
    feature_encoder_outputs = layers.Conv1D(
        architecture.encoder_embedding_size, 3, activation="relu", padding="same"
    )(x)

    position_encoding = SinePositionEncoding()(feature_encoder_outputs)
    encoder_hidden = feature_encoder_outputs + position_encoding
    for _ in range(architecture.encoder_layer_count):
        encoder_hidden = TransformerEncoder(
            intermediate_dim=architecture.intermediate_size, num_heads=architecture.head_count
        )(inputs=encoder_hidden)
    encoder_outputs = encoder_hidden

    decoder_inputs = keras.Input(shape=(None,))
    decoder_hidden = TokenAndPositionEmbedding(
        vocabulary_size=architecture.word_count,
        sequence_length=architecture.sequence_length,
        embedding_dim=architecture.decoder_embedding_size,
    )(decoder_inputs)
    for _ in range(architecture.decoder_layer_count):
        decoder_hidden = TransformerDecoder(
            intermediate_dim=architecture.intermediate_size, num_heads=architecture.head_count
        )(decoder_sequence=decoder_hidden, encoder_sequence=encoder_outputs)
    decoder_outputs = layers.Dense(architecture.word_count, activation="softmax")(decoder_hidden)

    model = keras.Model([feature_encoder_inputs, decoder_inputs], decoder_outputs, name="silex")
    model.compile(
        optimizer=keras.optimizers.RMSprop(learning_rate=architecture.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
