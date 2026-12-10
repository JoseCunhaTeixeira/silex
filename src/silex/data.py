"""A dataset as a model learns from it: each sample's curve scaled as the network's input, and
its column's sentence as the words' indices it learns to write, both as sigpipe states them once
for a model's training and its prediction (scaled_velocities, column_sentence), from
generation.py's files; the card of a model trained on it; its samples shared out to train,
validate and test on as its split says."""

from pathlib import Path
from typing import Self

import numpy as np
from pydantic import model_validator
from sigpipe.objects.dispersion.dispersion import AXIS_MARGIN_IN_STEPS
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType
from sigpipe.objects.inversion.silex import (
    Generation,
    SilexCard,
    Vocabulary,
    column_sentence,
    scaled_velocities,
)
from sigpipe.objects.model import Array, Float32Array, Model

from silex.generation import (
    COORDINATION_NUMBERS_FILE,
    CURVES_FILE,
    GENERATION_FILE,
    NONE,
    ORIGIN,
    SOILS_FILE,
    THICKNESSES_FILE,
    WATER_TABLE_DEPTHS_FILE,
    Split,
)


class Dataset(Model):
    """Samples as a model takes them: each curve's velocities at its card's frequencies, scaled
    as its network takes them (`scaled_velocities`: samples, frequencies, 1), and each column's
    sentence, its words' indices (`word_indices`: samples, words)."""

    scaled_velocities: Float32Array
    word_indices: Array

    @model_validator(mode="after")
    def _samples(self) -> Self:
        if self.scaled_velocities.shape[0] != self.word_indices.shape[0]:
            raise ValueError(
                f"a curve and a column a sample, got {self.scaled_velocities.shape[0]} curves "
                f"and {self.word_indices.shape[0]} columns"
            )
        return self

    def part(self, start: int, stop: int) -> Self:
        """Its samples from `start` to `stop`, scaled as they are."""
        return self.replace(
            scaled_velocities=self.scaled_velocities[start:stop],
            word_indices=self.word_indices[start:stop],
        )

    def parts(self, split: Split) -> tuple[Self, Self, Self]:
        """Its samples to train on, to validate on and to test on, in their order, as `split`
        shares them out. ValueError when it holds no more samples than `split` holds out."""
        sample_count = self.word_indices.shape[0]
        held_out_count = split.validation_sample_count + split.test_sample_count
        if sample_count <= held_out_count:
            raise ValueError(
                f"a dataset of {sample_count} samples, {held_out_count} held out "
                f"({split.validation_sample_count} to validate on, {split.test_sample_count} to "
                "test on): none left to train on"
            )
        training_end = sample_count - held_out_count
        validation_end = training_end + split.validation_sample_count
        return (
            self.part(0, training_end),
            self.part(training_end, validation_end),
            self.part(validation_end, sample_count),
        )


def _index(generation: Generation, frequency_hz: float) -> int:
    """The index of `frequency_hz` among `generation`'s frequencies, within AXIS_MARGIN_IN_STEPS
    of their step; ValueError when none of them is it."""
    margin_hz = AXIS_MARGIN_IN_STEPS * generation.frequency_step_hz
    found = np.flatnonzero(np.abs(generation.frequencies_hz - frequency_hz) <= margin_hz)
    if found.size == 0:
        raise ValueError(f"the dataset's frequencies hold no {frequency_hz:g} Hz")
    return int(found[0])


def _band_velocities(
    folder: Path, generation: Generation, min_frequency_hz: float, max_frequency_hz: float
) -> np.ndarray:
    """Each curve of the dataset in `folder`, drawn as `generation` says: its velocities from
    `min_frequency_hz` to `max_frequency_hz` (m/s; samples, frequencies)."""
    first = _index(generation, min_frequency_hz)
    last = _index(generation, max_frequency_hz)
    return np.loadtxt(folder / CURVES_FILE, ndmin=2)[:, first : last + 1]


def _columns(folder: Path, generation: Generation) -> list[PetroModel]:
    """Each column of the dataset in `folder` as it was drawn as `generation` says (draw_column):
    its layers those its files do not pad with NONE."""
    columns: list[PetroModel] = []
    for soils, thicknesses_m, coordination_numbers, depth_m in zip(
        np.loadtxt(folder / SOILS_FILE, dtype=str, ndmin=2),
        np.loadtxt(folder / THICKNESSES_FILE, dtype=str, ndmin=2),
        np.loadtxt(folder / COORDINATION_NUMBERS_FILE, dtype=str, ndmin=2),
        np.loadtxt(folder / WATER_TABLE_DEPTHS_FILE, ndmin=1),
        strict=True,
    ):
        layer_count = int(np.count_nonzero(soils != NONE))
        columns.append(
            PetroModel(
                thicknesses_m=thicknesses_m[:layer_count].astype(np.float64),
                soils=tuple(SoilType(soil) for soil in soils[:layer_count]),
                coordination_numbers=coordination_numbers[:layer_count].astype(np.float64),
                non_slipping_fractions=np.full(layer_count, generation.non_slipping_fraction),
                water_table_depth_m=float(depth_m),
                substratum=generation.substratum,
                position=ORIGIN,
            )
        )
    return columns


def training_card(
    folder: Path, name: str, min_frequency_hz: float, max_frequency_hz: float
) -> SilexCard:
    """The card of model `name` trained on the dataset in `folder` from `min_frequency_hz` to
    `max_frequency_hz` (Hz, by its frequencies' step): its curves there scaled from the slowest
    to the fastest of them (m/s), its columns drawn as its generation says."""
    generation = Generation.load(folder / GENERATION_FILE)
    velocities_m_per_s = _band_velocities(folder, generation, min_frequency_hz, max_frequency_hz)
    return SilexCard(
        name=name,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max_frequency_hz,
        frequency_step_hz=generation.frequency_step_hz,
        min_velocity_m_per_s=float(velocities_m_per_s.min()),
        max_velocity_m_per_s=float(velocities_m_per_s.max()),
        generation=generation,
    )


def load_dataset(
    folder: Path, card: SilexCard, vocabulary: Vocabulary, noise: bool = False
) -> Dataset:
    """The dataset in `folder` (generation.py's files) as the network of `card` and `vocabulary`
    takes it: its curves at the card's frequencies, scaled by it (sigpipe's scaled_velocities),
    with a little Gaussian noise (0.01) when `noise`; its columns as their sentences' word
    indices (sigpipe's column_sentence, which refuses a column the vocabulary cannot write)."""
    generation = Generation.load(folder / GENERATION_FILE)
    velocities_m_per_s = _band_velocities(
        folder, generation, card.min_frequency_hz, card.max_frequency_hz
    )
    scaled = scaled_velocities(card, velocities_m_per_s)[..., np.newaxis].astype(np.float32)
    if noise:
        scaled += np.random.default_rng().normal(0.0, 0.01, scaled.shape).astype(np.float32)
    return Dataset(
        scaled_velocities=scaled,
        word_indices=np.array(
            [column_sentence(column, vocabulary) for column in _columns(folder, generation)],
            dtype=np.int32,
        ),
    )
