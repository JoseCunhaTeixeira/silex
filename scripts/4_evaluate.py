"""Evaluate a Silex model on its training data's test samples, never trained on: each word's
precision, recall and F1 score, each sample's accuracy and the confusion matrix.

Run from the repo root: python scripts/4_evaluate.py
"""

import logging

from silex.device import choose_device

# Keras reads its device once, at its first import (sigpipe's Silex module, below): chosen first.
device = choose_device()

import matplotlib.pyplot as plt
import numpy as np
from sigpipe.algorithms.inversion.dispersion.petro.silex import SilexModel

from silex.config import SITE, Paths
from silex.data import load_dataset
from silex.evaluation import evaluate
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
    dataset = load_dataset(
        folder,
        model.vocabulary,
        card.min_frequency_hz,
        card.max_frequency_hz,
        card.min_velocity_m_per_s,
        card.max_velocity_m_per_s,
    )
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

    out_dir = paths.output / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    result.save(out_dir / "evaluation.json")

    fig, ax = plt.subplots(dpi=200, figsize=(10, 6))
    ax.scatter(range(len(result.accuracies)), result.accuracies, s=4)
    ax.set_xlabel("Sample")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    fig.savefig(out_dir / "accuracies.png", bbox_inches="tight")

    vocab_words = list(model.vocabulary.words)
    fig, ax = plt.subplots(dpi=200, figsize=(12, 10))
    im = ax.imshow(np.log1p(result.confusion_matrix), cmap="Reds")
    ax.set_xticks(range(len(vocab_words)), vocab_words, rotation=90, fontsize=6)
    ax.set_yticks(range(len(vocab_words)), vocab_words, fontsize=6)
    ax.set_xlabel("Decoded")
    ax.set_ylabel("Target")
    fig.colorbar(im, ax=ax, label="log1p(count)")
    fig.savefig(out_dir / "confusion_matrix.png", bbox_inches="tight")

    logger.info("Saved evaluation results to %s", out_dir)


if __name__ == "__main__":
    run()
