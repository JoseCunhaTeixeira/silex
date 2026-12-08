"""A dataset as a model learns from it: each sample's curve scaled as the network's input, and
its column's sentence as the words' indices it learns to write (generation.py's files). A port
of misc.py's load_X and load_y."""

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
)
from silex.vocab import number_word


class Dataset(Model):
    """Samples as a model takes them: each curve's velocities at its frequencies, scaled from
    `min_velocity` to `max_velocity` (m/s) as 0 to 1 (`scaled_velocities`: samples, frequencies,
    1), and each column's sentence as its words' indices, START first, padded with PAD to the
    longest a column may be and one more (`word_indices`: samples, words)."""

    scaled_velocities: Float32Array
    word_indices: Array
    min_velocity: PositiveFloat
    max_velocity: PositiveFloat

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


def _index(frequencies: np.ndarray, frequency: float) -> int:
    """The index of `frequency` in `frequencies`; ValueError when they do not hold it."""
    found = np.flatnonzero(np.isclose(frequencies, frequency))
    if found.size == 0:
        raise ValueError(f"the dataset's frequencies hold no {frequency:g} Hz")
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
    for soils, thicknesses, coordination_numbers, depth in columns:
        layers = list(
            takewhile(
                lambda layer: NONE not in layer[:2],
                zip(soils, thicknesses, coordination_numbers, strict=True),
            )
        )
        words = [START, WATER_TABLE, number_word(float(depth))]
        for n, (soil, thickness, coordination_number) in enumerate(layers, start=1):
            words += [f"[SOIL{n}]", soil, f"[THICKNESS{n}]", number_word(float(thickness))]
            words += [f"[N{n}]", number_word(float(coordination_number))]
        words += [END, *[PAD] * (6 * (max_layer_count - len(layers)) + 1)]
        sentences.append([indices[word] for word in words])
    return np.array(sentences, dtype=np.int32)


def load_dataset(
    folder: Path,
    vocabulary: Vocabulary,
    min_frequency: float,
    max_frequency: float,
    min_velocity: float | None = None,
    max_velocity: float | None = None,
    noise: bool = False,
) -> Dataset:
    """The dataset in `folder` (generation.py's files) as a model with `vocabulary` takes it:
    its curves from `min_frequency` to `max_frequency` (Hz), scaled from `min_velocity` to
    `max_velocity` (m/s; by default, the slowest and fastest of them), with a little Gaussian
    noise (0.01) when `noise`; its columns as their sentences' word indices."""
    generation = Generation.load(folder / GENERATION_FILE)
    first = _index(generation.frequencies, min_frequency)
    last = _index(generation.frequencies, max_frequency)
    curves = np.loadtxt(folder / CURVES_FILE, ndmin=2)[:, first : last + 1]
    slowest = float(curves.min()) if min_velocity is None else min_velocity
    fastest = float(curves.max()) if max_velocity is None else max_velocity
    scaled = ((curves - slowest) / (fastest - slowest))[..., np.newaxis].astype(np.float32)
    if noise:
        scaled += np.random.default_rng().normal(0.0, 0.01, scaled.shape).astype(np.float32)
    return Dataset(
        scaled_velocities=scaled,
        word_indices=_word_indices(folder, vocabulary, generation.max_layer_count),
        min_velocity=slowest,
        max_velocity=fastest,
    )
