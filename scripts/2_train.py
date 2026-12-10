"""Train a Silex model from scratch on the site's training data (its training samples, validated
on its validation samples), and save it as sigpipe's SilexModel loads one (its network, card and
vocabulary).

Run from the repo root: python scripts/2_train.py
"""

import logging

from silex.device import choose_device

# Keras reads its device once, at its first import (sigpipe's Silex module, below): chosen first.
device = choose_device()

from sigpipe.algorithms.inversion.dispersion.petro.silex import SilexModel
from sigpipe.objects.inversion.silex import generation_vocabulary

from silex.config import SITE, Paths
from silex.data import load_dataset, training_card
from silex.generation import SPLIT_FILE, Split
from silex.network import Architecture, build_network
from silex.training import TRAINING_FILE, plot_history, train

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

model_name = "latest"
min_frequency_hz = 15.0
max_frequency_hz = 50.0
epoch_count = 100
batch_size = 64


def run() -> None:
    logger.info("Keras runs on %s (KERAS_TORCH_DEVICE chooses)", device)
    paths = Paths.from_env()
    folder = paths.training_data(SITE)
    logger.info("Loading dataset from %s", folder)
    card = training_card(folder, model_name, min_frequency_hz, max_frequency_hz)
    vocabulary = generation_vocabulary(card.generation)
    dataset = load_dataset(folder, card, vocabulary)
    split = Split.load(folder / SPLIT_FILE)
    training_data, validation_data, _ = dataset.parts(split)
    logger.info(
        "Split: %d train, %d validation, %d test (held out, unused here)",
        training_data.word_indices.shape[0],
        split.validation_sample_count,
        split.test_sample_count,
    )

    network = build_network(
        Architecture(
            frequency_count=card.frequencies_hz.size,
            sequence_length=vocabulary.sequence_length,
            word_count=len(vocabulary.words),
        )
    )
    network.summary()

    result = train(
        network, training_data, validation_data, epoch_count=epoch_count, batch_size=batch_size
    )

    folder = paths.models / model_name
    SilexModel(network=network, card=card, vocabulary=vocabulary).save(folder)
    result.save(folder / TRAINING_FILE)
    plot_history(result).savefig(folder / "training_history.png", bbox_inches="tight")
    logger.info("Saved the model to %s", folder)


if __name__ == "__main__":
    run()
