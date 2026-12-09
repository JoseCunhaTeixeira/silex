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
from sigpipe.objects.inversion.silex import Generation, SilexCard

from silex.config import SITE, Paths
from silex.data import load_dataset
from silex.generation import GENERATION_FILE, SPLIT_FILE, Split
from silex.network import Architecture, build_network
from silex.training import plot_history, train
from silex.vocab import build_vocabulary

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
    generation = Generation.load(folder / GENERATION_FILE)
    vocabulary = build_vocabulary(generation)

    logger.info("Loading dataset from %s", folder)
    dataset = load_dataset(folder, vocabulary, min_frequency_hz, max_frequency_hz)
    split = Split.load(folder / SPLIT_FILE)
    training_data, validation_data, _ = dataset.parts(split)
    logger.info(
        "Split: %d train, %d validation, %d test (held out, unused here)",
        training_data.word_indices.shape[0],
        split.validation_sample_count,
        split.test_sample_count,
    )

    card = SilexCard(
        name=model_name,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max_frequency_hz,
        frequency_step_hz=generation.frequency_step_hz,
        min_velocity_m_per_s=dataset.min_velocity_m_per_s,
        max_velocity_m_per_s=dataset.max_velocity_m_per_s,
        generation=generation,
    )
    network = build_network(
        Architecture(
            frequency_count=card.frequencies_hz.size,
            sequence_length=len(vocabulary.forbidden_indices) + 1,
            word_count=len(vocabulary.words),
        )
    )
    network.summary()

    result = train(
        network, training_data, validation_data, epoch_count=epoch_count, batch_size=batch_size
    )

    folder = paths.models / model_name
    SilexModel(network=network, card=card, vocabulary=vocabulary).save(folder)
    plot_history(result).savefig(folder / "training_history.png", bbox_inches="tight")
    logger.info("Saved the model to %s", folder)


if __name__ == "__main__":
    run()
