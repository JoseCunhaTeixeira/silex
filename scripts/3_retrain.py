"""Continue training a Silex model on its training data's training samples, and save the result
as a new model.

Run from the repo root: python scripts/3_retrain.py
"""

import logging

from silex.device import choose_device

# Keras reads its device once, at its first import (sigpipe's Silex module, below): chosen first.
device = choose_device()

from sigpipe.algorithms.inversion.dispersion.petro.silex import SilexModel

from silex.config import SITE, Paths
from silex.data import load_dataset
from silex.generation import SPLIT_FILE, Split
from silex.training import plot_history, train

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

source_model = "latest"
target_model = "retrained"

epoch_count = 5
batch_size = 64
add_noise = True
"""Retrain on curves with a little Gaussian noise (load_dataset's `noise`)."""


def run() -> None:
    logger.info("Keras runs on %s (KERAS_TORCH_DEVICE chooses)", device)
    paths = Paths.from_env()
    model = SilexModel.load(paths.models / source_model)
    card = model.card
    logger.info("Loaded model %s", source_model)

    folder = paths.training_data(SITE)
    dataset = load_dataset(
        folder,
        model.vocabulary,
        card.min_frequency_hz,
        card.max_frequency_hz,
        card.min_velocity_m_per_s,
        card.max_velocity_m_per_s,
        noise=add_noise,
    )
    split = Split.load(folder / SPLIT_FILE)
    training_data, _, _ = dataset.parts(split)
    logger.info(
        "Retraining on %d samples (%d validation and %d test held out)",
        training_data.word_indices.shape[0],
        split.validation_sample_count,
        split.test_sample_count,
    )

    result = train(model.network, training_data, epoch_count=epoch_count, batch_size=batch_size)

    folder = paths.models / target_model
    model.replace(card=card.replace(name=target_model)).save(folder)
    plot_history(result).savefig(folder / "training_history.png", bbox_inches="tight")
    logger.info("Saved the retrained model to %s", folder)


if __name__ == "__main__":
    run()
