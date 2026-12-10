"""Training loop: teacher-forced fit on (curve, tokenized-sequence) pairs,
with optional validation + early stopping; and the training's history
plotted. A model trained is saved as sigpipe's SilexModel, its training
(TrainingResult) beside it."""

import logging

import keras
import matplotlib.pyplot as plt
from keras.callbacks import EarlyStopping
from matplotlib.figure import Figure
from sigpipe.objects.model import Model

from silex.data import Dataset, Noise

logger = logging.getLogger(__name__)


# A model's training, in its folder beside the model (TrainingResult).
TRAINING_FILE = "training.json"


class TrainingResult(Model):
    """How a training went: each metric's value an epoch (loss, accuracy, and val_loss and
    val_accuracy when validated: keras's history), and the noise its curves were given, if any
    (the training repeated with it)."""

    history: dict[str, list[float]]
    noise: Noise | None

    @property
    def epoch_count(self) -> int:
        """How many epochs it ran."""
        return len(self.history["loss"])


def train(
    network: keras.Model,
    training_data: Dataset,
    validation_data: Dataset | None = None,
    epoch_count: int = 50,
    batch_size: int = 64,
    early_stopping_patience: int = 10,
    early_stopping_start_epoch: int = 10,
) -> TrainingResult:
    """`network` trained on `training_data`, teacher-forced: its decoder fed each sentence but
    its last word and scored against each but its first (the next word), as data.py writes them
    (START first, PAD last); stopped early when `validation_data`'s loss no longer falls."""
    callbacks = []
    validation = None
    if validation_data is not None:
        validation = (
            [validation_data.scaled_velocities, validation_data.word_indices[:, :-1]],
            validation_data.word_indices[:, 1:],
        )
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                start_from_epoch=early_stopping_start_epoch,
                patience=early_stopping_patience,
            )
        )

    logger.info(
        "Training on %d samples%s for up to %d epochs (batch_size=%d)",
        training_data.word_indices.shape[0],
        ""
        if validation_data is None
        else f", validating on {validation_data.word_indices.shape[0]}",
        epoch_count,
        batch_size,
    )

    history = network.fit(
        [training_data.scaled_velocities, training_data.word_indices[:, :-1]],
        training_data.word_indices[:, 1:],
        epochs=epoch_count,
        batch_size=batch_size,
        shuffle=True,
        validation_data=validation,
        callbacks=callbacks,
        verbose=1,  # pyright: ignore[reportArgumentType]  # keras has always accepted int 0/1/2 here; the stub is just narrower than the runtime API
    )

    result = TrainingResult(history=history.history, noise=training_data.noise)
    logger.info("Training finished after %d epochs", result.epoch_count)
    return result


def plot_history(result: TrainingResult) -> Figure:
    """Loss (solid) and accuracy (dashed) per epoch, train vs. validation
    if present."""
    fig, ax_loss = plt.subplots(figsize=(16, 10), dpi=150)

    ax_loss.plot(result.history["loss"], label="Training loss")
    if "val_loss" in result.history:
        ax_loss.plot(result.history["val_loss"], label="Validation loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Categorical crossentropy loss")

    ax_acc = ax_loss.twinx()
    ax_acc.plot(result.history["accuracy"], linestyle="--", label="Training accuracy")
    if "val_accuracy" in result.history:
        ax_acc.plot(result.history["val_accuracy"], linestyle="--", label="Validation accuracy")
    ax_acc.set_ylabel("Accuracy")

    lines = ax_loss.get_lines() + ax_acc.get_lines()
    labels = [str(line.get_label()) for line in lines]
    ax_loss.legend(lines, labels, loc="upper right")

    fig.tight_layout()
    return fig
