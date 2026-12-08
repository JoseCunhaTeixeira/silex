"""Continue training a Silex model on its training data, and save the result as a new model.

Run from the repo root: python scripts/3_retrain.py
"""

import logging

from sigpipe.algorithms.inversion.dispersion.petro.silex import SilexModel

from silex.config import Paths
from silex.data import load_dataset
from silex.training import plot_history, train

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

site = "Grand_Est"
source_model = "latest"
target_model = "retrained"

test_sample_count = 50_000
epoch_count = 5
batch_size = 64
add_noise = True
"""The original retraining script added Gaussian noise to the input curves
-- kept, since retraining on noised data is presumably deliberate
robustness fine-tuning, not an oversight."""


def run() -> None:
    paths = Paths.from_env()
    model = SilexModel.load(paths.models / source_model)
    card = model.card
    logger.info("Loaded model %s", source_model)

    dataset = load_dataset(
        paths.input / "training_data" / site,
        model.vocabulary,
        card.min_frequency_hz,
        card.max_frequency_hz,
        card.min_velocity_m_per_s,
        card.max_velocity_m_per_s,
        noise=add_noise,
    )
    training_end = dataset.word_indices.shape[0] - test_sample_count
    logger.info("Retraining on %d samples (%d held out as test)", training_end, test_sample_count)

    result = train(
        model.network, dataset.part(0, training_end), epoch_count=epoch_count, batch_size=batch_size
    )

    folder = paths.models / target_model
    model.replace(card=card.replace(name=target_model)).save(folder)
    plot_history(result).savefig(folder / "training_history.png", bbox_inches="tight")
    logger.info("Saved the retrained model to %s", folder)


if __name__ == "__main__":
    run()
