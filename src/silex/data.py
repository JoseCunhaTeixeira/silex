"""A dataset as a model learns from it: each sample's curve scaled as the network's input, and
its column's sentence as the words' indices it learns to write (generation.py's files); its
samples shared out to train, validate and test on as its split says."""

from itertools import takewhile
from pathlib import Path
from typing import Self

import numpy as np
from pydantic import PositiveFloat, model_validator
from sigpipe.objects.inversion.silex import END, PAD, START, WATER_TABLE, Generation, Vocabulary
from sigpipe.objects.model import Array, Float32Array, Model

from silex.generation import (
    COORDINATION_NUMBERS_FILE,
    CURVES_FILE,
    GENERATION_FILE,
    NONE,
    SOILS_FILE,
    THICKNESSES_FILE,
    WATER_TABLE_DEPTHS_FILE,
    Split,
)
from silex.vocab import number_word


class Dataset(Model):
    """Samples as a model takes them: each curve's velocities at its frequencies, scaled from
    `min_velocity_m_per_s` to `max_velocity_m_per_s` (m/s) as 0 to 1 (`scaled_velocities`:
    samples, frequencies, 1), and each column's sentence as its words' indices, START first,
    padded with PAD to the longest a column may be and one more (`word_indices`: samples,
    words)."""

    scaled_velocities: Float32Array
    word_indices: Array
    min_velocity_m_per_s: PositiveFloat
    max_velocity_m_per_s: PositiveFloat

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


def _index(frequencies_hz: np.ndarray, frequency_hz: float) -> int:
    """The index of `frequency_hz` in `frequencies_hz`; ValueError when they do not hold it."""
    found = np.flatnonzero(np.isclose(frequencies_hz, frequency_hz))
    if found.size == 0:
        raise ValueError(f"the dataset's frequencies hold no {frequency_hz:g} Hz")
    return int(found[0])


def _word_indices(folder: Path, vocabulary: Vocabulary, max_layer_count: int) -> np.ndarray:
    """Each column of the dataset in `folder` as its sentence's word indices: START, WATER_TABLE
    and its depth, each layer's [SOILi] and soil, [THICKNESSi] and thickness, [Ni] and
    coordination number, END, then PAD."""
    indices = vocabulary.indices
    columns = zip(
        np.loadtxt(folder / SOILS_FILE, dtype=str, ndmin=2),
        np.loadtxt(folder / THICKNESSES_FILE, dtype=str, ndmin=2),
        np.loadtxt(folder / COORDINATION_NUMBERS_FILE, dtype=str, ndmin=2),
        np.loadtxt(folder / WATER_TABLE_DEPTHS_FILE, dtype=str, ndmin=1),
        strict=True,
    )
    sentences: list[list[int]] = []
    for soils, thicknesses_m, coordination_numbers, depth_m in columns:
        layers = list(
            takewhile(
                lambda layer: NONE not in layer[:2],
                zip(soils, thicknesses_m, coordination_numbers, strict=True),
            )
        )
        words = [START, WATER_TABLE, number_word(float(depth_m))]
        for n, (soil, thickness_m, coordination_number) in enumerate(layers, start=1):
            words += [f"[SOIL{n}]", soil, f"[THICKNESS{n}]", number_word(float(thickness_m))]
            words += [f"[N{n}]", number_word(float(coordination_number))]
        words += [END, *[PAD] * (6 * (max_layer_count - len(layers)) + 1)]
        sentences.append([indices[word] for word in words])
    return np.array(sentences, dtype=np.int32)


def load_dataset(
    folder: Path,
    vocabulary: Vocabulary,
    min_frequency_hz: float,
    max_frequency_hz: float,
    min_velocity_m_per_s: float | None = None,
    max_velocity_m_per_s: float | None = None,
    noise: bool = False,
) -> Dataset:
    """The dataset in `folder` (generation.py's files) as a model with `vocabulary` takes it:
    its curves from `min_frequency_hz` to `max_frequency_hz` (Hz), scaled from
    `min_velocity_m_per_s` to `max_velocity_m_per_s` (m/s; by default, the slowest and fastest of
    them), with a little Gaussian noise (0.01) when `noise`; its columns as their sentences' word
    indices."""
    generation = Generation.load(folder / GENERATION_FILE)
    first = _index(generation.frequencies_hz, min_frequency_hz)
    last = _index(generation.frequencies_hz, max_frequency_hz)
    velocities_m_per_s = np.loadtxt(folder / CURVES_FILE, ndmin=2)[:, first : last + 1]
    slowest_m_per_s = (
        float(velocities_m_per_s.min()) if min_velocity_m_per_s is None else min_velocity_m_per_s
    )
    fastest_m_per_s = (
        float(velocities_m_per_s.max()) if max_velocity_m_per_s is None else max_velocity_m_per_s
    )
    scaled = ((velocities_m_per_s - slowest_m_per_s) / (fastest_m_per_s - slowest_m_per_s))[
        ..., np.newaxis
    ].astype(np.float32)
    if noise:
        scaled += np.random.default_rng().normal(0.0, 0.01, scaled.shape).astype(np.float32)
    return Dataset(
        scaled_velocities=scaled,
        word_indices=_word_indices(folder, vocabulary, generation.max_layer_count),
        min_velocity_m_per_s=slowest_m_per_s,
        max_velocity_m_per_s=fastest_m_per_s,
    )
