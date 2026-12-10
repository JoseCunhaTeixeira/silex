"""Generate synthetic training data: soil columns drawn at random, each one's curve computed by
sigpipe's rock physics and dispersion forward, written to the site's training data folder
(Paths.training_data: silex.generation's files) with the samples its models never train on.

Run from the repo root: python scripts/1_generate_data.py
"""

import logging
from pathlib import Path

from sigpipe.algorithms.inversion.dispersion.petro.catalog import CARD_FILE
from sigpipe.objects.inversion.silex import SilexCard

from silex.config import SITE, Paths
from silex.generation import Split, generate_samples, save_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

# The site's whole ground, as the paper's model's training drew it: its card's generation
# (models/[202407170928]), 1_500_000 columns, of which the training kept 1_316_446, their curves
# unique; each layer's coordination number from 6 to 10, 30 % of its grains' contacts not
# slipping. A new site gives its own.
generation = SilexCard.load(
    Path(__file__).parents[1] / "models" / "[202407170928]" / CARD_FILE
).generation
# The last 150_000 samples never trained on: 100_000 to validate on, then 50_000 to test on.
split = Split(validation_sample_count=100_000, test_sample_count=50_000)

seed = 0


def run() -> None:
    save_dataset(
        generate_samples(generation, seed=seed),
        generation,
        split,
        Paths.from_env().training_data(SITE),
    )


if __name__ == "__main__":
    run()
