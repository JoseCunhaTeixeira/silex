"""Evaluate a Silex model on its training data's test samples, never trained on: each word's
precision, recall and F1 score, each sample's accuracy and the confusion matrix.

Run from the repo root: python scripts/4_evaluate.py
"""

import logging

from silex.device import choose_device

# Keras reads its device once, at its first import (sigpipe's Silex module, below): chosen first.
device = choose_device()

from sigpipe.algorithms.inversion.dispersion.petro.silex import SilexModel

from silex.config import SITE, Paths
from silex.data import load_dataset
from silex.evaluation import evaluate, plot_accuracies, plot_confusion_matrix
from silex.generation import SPLIT_FILE, Split

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

model_name = "latest"


def run() -> None:
    logger.info("Keras runs on %s (KERAS_TORCH_DEVICE chooses)", device)
    paths = Paths.from_env()
    model = SilexModel.load(paths.models / model_name)
    card = model.card
    logger.info("Loaded model %s", model_name)

    folder = paths.training_data(SITE)
    dataset = load_dataset(folder, card, model.vocabulary)
    _, _, test_data = dataset.parts(Split.load(folder / SPLIT_FILE))
    logger.info("Evaluating on %d test samples", test_data.word_indices.shape[0])

    result = evaluate(model, test_data)

    logger.info(
        "Accuracy=%.4f Precision=%.4f Recall=%.4f F1 score=%.4f",
        result.accuracy,
        result.precision,
        result.recall,
        result.f1_score,
    )

    folder = paths.output / model_name
    folder.mkdir(parents=True, exist_ok=True)
    result.save(folder / "evaluation.json")
    plot_accuracies(result).savefig(folder / "accuracies.png", bbox_inches="tight")
    plot_confusion_matrix(result, model.vocabulary).savefig(
        folder / "confusion_matrix.png", bbox_inches="tight"
    )
    logger.info("Saved evaluation results to %s", folder)


if __name__ == "__main__":
    run()
