"""Generate synthetic training data: soil columns drawn at random, each one's curve computed by
sigpipe's rock physics and dispersion forward, written under
Paths.input/training_data/<site>/ (silex.generation's files).

Run from the repo root: python scripts/1_generate_data.py
"""

import logging
from pathlib import Path

from sigpipe.algorithms.inversion.dispersion.petro.catalog import CARD_FILE
from sigpipe.objects.inversion.silex import SilexCard

from silex.config import Paths
from silex.generation import generate_samples, save_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

site = "Grand_Est"

# The site's whole ground, as the bundled model's training drew it: its card's generation
# (models/[202407170928]), 1_500_000 columns, of which the training kept 1_316_446, their curves
# unique; each layer's coordination number from 6 to 10, 30 % of its grains' contacts not
# slipping. A new site gives its own.
generation = SilexCard.load(
    Path(__file__).parents[1] / "models" / "[202407170928]" / CARD_FILE
).generation

seed = 0


def run() -> None:
    paths = Paths.from_env()
    save_dataset(
        generate_samples(generation, seed=seed), generation, paths.input / "training_data" / site
    )


if __name__ == "__main__":
    run()
