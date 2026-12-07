"""Generate synthetic training data: soil columns drawn at random, each one's curve computed by
sigpipe's rock physics and dispersion forward, written under
Paths.input/training_data/<site>/ (silex.generation's files).

Run from the repo root: python scripts/1_generate_data.py
"""

import logging

from sigpipe.objects.silex import Generation

from silex.config import Paths
from silex.generation import generate_samples, save_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

site = "Grand_Est"

# silex's defaults. The bundled model's training (models/[202407170928]) kept 1_316_446 columns,
# their curves unique, of its card's generation (SilexCard.load(...).generation): draw well above
# that for a set of its size.
generation = Generation(model_count=1_500_000)

seed = 0


def run() -> None:
    paths = Paths.from_env()
    save_dataset(
        generate_samples(generation, seed=seed), generation, paths.input / "training_data" / site
    )


if __name__ == "__main__":
    run()
