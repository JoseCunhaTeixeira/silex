"""A Silex model's scores on a test set: each word's precision, recall and F1 score and their
means, each sample's accuracy and the confusion matrix, the model decoding as it decodes a field
curve (sigpipe's SilexModel.decode); and their figures."""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from sigpipe.algorithms.inversion.dispersion.petro.silex import SilexModel
from sigpipe.objects.inversion.silex import PAD, Vocabulary
from sigpipe.objects.model import Array, Model
from tqdm import tqdm

from silex.data import Dataset


class EvaluationResult(Model):
    """A model's scores on a test set: the means of its words' precisions, recalls and F1 scores
    (each word's by itself), the mean of its samples' accuracies (each sample's, the share of its
    words decoded right, in `accuracies`), and `confusion_matrix`: how often each word (a row, by
    its index) was decoded as each (a column). A word never written nor decoded scores NaN."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    precisions_by_word: dict[str, float]
    recalls_by_word: dict[str, float]
    f1_scores_by_word: dict[str, float]
    confusion_matrix: Array
    accuracies: Array


def _ratio(hits: int, misses: int) -> float:
    return math.nan if hits + misses == 0 else hits / (hits + misses)


def evaluate(model: SilexModel, test_data: Dataset) -> EvaluationResult:
    """`model` scored on `test_data`: each sample's sentence decoded from its curve, compared
    word by word with the one it was drawn with (START and the last PAD aside), a sentence
    decoded short padded with PAD."""
    words = model.vocabulary.words
    pad = model.vocabulary.indices[PAD]
    confusion_matrix = np.zeros((len(words), len(words)), dtype=np.int64)
    accuracies = np.zeros(test_data.word_indices.shape[0])
    for sample in tqdm(range(accuracies.size), desc="Evaluating"):
        target = test_data.word_indices[sample, 1:-1]
        written = model.decode(test_data.scaled_velocities[sample, :, 0])
        decoded = np.array([*written, *[pad] * (target.size - len(written))])
        accuracies[sample] = float(np.mean(decoded == target))
        np.add.at(confusion_matrix, (target, decoded), 1)
    hits = np.diag(confusion_matrix)
    precisions = [
        _ratio(int(hit), int(column - hit))
        for hit, column in zip(hits, confusion_matrix.sum(axis=0), strict=True)
    ]
    recalls = [
        _ratio(int(hit), int(row - hit))
        for hit, row in zip(hits, confusion_matrix.sum(axis=1), strict=True)
    ]
    # A word never decoded right (its hits 0, its precision and recall 0) scores NaN as well.
    f1_scores = [
        math.nan
        if math.isnan(precision) or math.isnan(recall) or hit == 0
        else 2 * precision * recall / (precision + recall)
        for hit, precision, recall in zip(hits, precisions, recalls, strict=True)
    ]
    return EvaluationResult(
        accuracy=float(np.nanmean(accuracies)),
        precision=float(np.nanmean(precisions)),
        recall=float(np.nanmean(recalls)),
        f1_score=float(np.nanmean(f1_scores)),
        precisions_by_word=dict(zip(words, precisions, strict=True)),
        recalls_by_word=dict(zip(words, recalls, strict=True)),
        f1_scores_by_word=dict(zip(words, f1_scores, strict=True)),
        confusion_matrix=confusion_matrix,
        accuracies=accuracies,
    )


def plot_accuracies(result: EvaluationResult) -> Figure:
    """Each test sample's accuracy."""
    figure, axes = plt.subplots(dpi=200, figsize=(10, 6))
    axes.scatter(range(len(result.accuracies)), result.accuracies, s=4)
    axes.set_xlabel("Sample")
    axes.set_ylabel("Accuracy")
    axes.set_ylim(0, 1)
    return figure


def plot_confusion_matrix(result: EvaluationResult, vocabulary: Vocabulary) -> Figure:
    """How often each word of `vocabulary` (a row) was decoded as each (a column), on a
    logarithmic scale."""
    words = list(vocabulary.words)
    figure, axes = plt.subplots(dpi=200, figsize=(12, 10))
    image = axes.imshow(np.log1p(result.confusion_matrix), cmap="Reds")
    axes.set_xticks(range(len(words)), words, rotation=90, fontsize=6)
    axes.set_yticks(range(len(words)), words, fontsize=6)
    axes.set_xlabel("Decoded")
    axes.set_ylabel("Target")
    figure.colorbar(image, ax=axes, label="log1p(count)")
    return figure
