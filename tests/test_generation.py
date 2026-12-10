"""The training data's generation on sigpipe's rock physics and dispersion forward: its samples
and curves as the reference holds them (data/generation_reference.json: ten samples of
generate_samples(seed=0) and each soil alone, dry and wet, computed by santiludo 0.2.0 and pinned
at silex 7c39c4a), each column's thicknesses words of its vocabulary; a dataset written and read
back as a model's inputs and targets through what sigpipe states once for its training and its
prediction (a curve's scaling, a column's sentence, the column a sentence says), and split as
saved beside it."""

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sigpipe.objects.coordinate import POSITION_MARGIN_M
from sigpipe.objects.dispersion.dispersion import AXIS_MARGIN_IN_STEPS, DispersionCurve
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType, soil_name
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.silex import (
    Generation,
    column_sentence,
    generation_vocabulary,
    scaled_velocities,
    sentence_column,
)

from silex.data import Dataset, Noise, load_dataset, training_card
from silex.generation import (
    NONE,
    ORIGIN,
    SPLIT_FILE,
    Split,
    draw_column,
    generate_samples,
    save_dataset,
    training_curve,
)

REFERENCE: dict[str, Any] = json.loads(
    (Path(__file__).parent / "data" / "generation_reference.json").read_text(encoding="utf-8")
)
# The reference's ground: up to 4 layers of clay, loam, silt or sand, 0.5 m to 20 m thick in
# steps of 0.5 m, the water table 1 m to 10 m down in steps of 1 m, over 5 m at a Vs of 1_000 m/s
# on a half-space at 2_000 m/s; each layer's coordination number from 6 to 10, 30 % of its
# grains' contacts not slipping.
GENERATION = Generation(
    model_count=REFERENCE["n_models"],
    soils=(SoilType.CLAY, SoilType.LOAM, SoilType.SILT, SoilType.SAND),
    max_layer_count=4,
    layer_count_weights=(0.01, 0.05, 0.25, 0.69),
    min_thickness_m=0.5,
    thickness_step_m=0.5,
    max_depth_m=20.0,
    min_water_table_depth_m=1.0,
    max_water_table_depth_m=10.0,
    water_table_depth_step_m=1.0,
    coordination_numbers=(6, 7, 8, 9, 10),
    non_slipping_fraction=0.3,
    substratum=VelocityModel(
        thicknesses_m=np.array([5.0, 0.0]),
        shear_velocities_m_per_s=np.array([1_000.0, 2_000.0]),
        compressional_velocities_m_per_s=np.array([2_000.0, 4_000.0]),
        densities_kg_per_m3=np.array([2_000.0, 2_500.0]),
        position=ORIGIN,
    ),
)
# surf96 refines a root until its bracket is 1e-6 of it wide (sigpipe-core's TOLERANCE), the root
# inside it: the rock physics an ulp from the reference's (numpy's sums, not its C++'s; the
# core's arithmetic in SI) may land it in the next bracket, 2e-6 from the reference's at most;
# sigpipe's curves are float32 besides. Far finer than the millimetre per second the curves' file keeps.
ROOT = 2e-6 + float(np.finfo(np.float32).eps)
# The curves' file keeps each velocity to the millimetre per second: read back within half of it.
FILE_MARGIN_M_PER_S = 5e-4
# A thickness's or a depth's word holds it to the centimetre (two decimals): the column a
# sentence says is the one drawn within half of it.
WORD_MARGIN_M = 0.005
SPLIT = Split(validation_sample_count=3, test_sample_count=2)


@pytest.fixture(scope="module")
def samples() -> list[tuple[PetroModel, DispersionCurve]]:
    return list(generate_samples(GENERATION, seed=REFERENCE["seed"]))


def _dataset(folder: Path) -> Dataset:
    """The dataset in `folder` as a model trained on it from 15 to 50 Hz takes it."""
    card = training_card(folder, "trained", 15.0, 50.0)
    return load_dataset(folder, card, generation_vocabulary(card.generation))


def test_the_samples_are_the_references(samples: list[tuple[PetroModel, DispersionCurve]]) -> None:
    assert len(samples) == len(REFERENCE["samples"])
    for (column, curve), pinned in zip(samples, REFERENCE["samples"], strict=True):
        # Pinned as silex wrote them, padded to four layers.
        layers = [index for index, soil in enumerate(pinned["soils"]) if soil != NONE]
        assert [soil_name(soil) for soil in column.soils] == [pinned["soils"][i] for i in layers]
        np.testing.assert_allclose(
            column.thicknesses_m,
            [pinned["thicknesses_m"][i] for i in layers],
            rtol=0,
            atol=POSITION_MARGIN_M,
        )
        assert column.coordination_numbers.tolist() == [
            pinned["coordination_numbers"][i] for i in layers
        ]
        assert column.non_slipping_fractions.tolist() == [0.3] * len(layers)
        assert column.water_table_depth_m == pytest.approx(
            pinned["water_table_depth_m"], abs=POSITION_MARGIN_M
        )
        np.testing.assert_allclose(
            curve.frequencies_hz,
            GENERATION.frequencies_hz,
            rtol=0,
            atol=AXIS_MARGIN_IN_STEPS * GENERATION.frequency_step_hz,
        )
        np.testing.assert_allclose(
            curve.velocities_m_per_s, pinned["curve_velocities_m_per_s"], rtol=ROOT
        )


@pytest.mark.parametrize(
    "profile",
    REFERENCE["profiles"],
    ids=[
        f"{p['soils'][0]}, the table {p['water_table_depth_m']:g} m down"
        for p in REFERENCE["profiles"]
    ],
)
def test_each_soil_alone_is_the_references(profile: dict[str, Any]) -> None:
    column = PetroModel(
        thicknesses_m=np.array(profile["thicknesses_m"]),
        soils=tuple(SoilType(soil) for soil in profile["soils"]),
        coordination_numbers=np.array(profile["coordination_numbers"], dtype=np.float64),
        non_slipping_fractions=np.full(len(profile["soils"]), GENERATION.non_slipping_fraction),
        water_table_depth_m=profile["water_table_depth_m"],
        substratum=GENERATION.substratum,
        position=ORIGIN,
    )

    curve = training_curve(column, GENERATION)

    assert curve is not None
    np.testing.assert_allclose(
        curve.velocities_m_per_s, profile["curve_velocities_m_per_s"], rtol=ROOT
    )


def test_a_columns_last_layer_is_a_thickness_its_vocabulary_writes() -> None:
    # Layers 2 m thick at least, in steps of 1 m, down to 10 m: what the others leave of the
    # depth to the last may be 1 m, none of the generation's thicknesses.
    generation = GENERATION.replace(min_thickness_m=2.0, thickness_step_m=1.0, max_depth_m=10.0)
    vocabulary = generation_vocabulary(generation)
    rng = random.Random(0)

    for _ in range(100):
        # Refused, naming its word, were one of its thicknesses none the vocabulary writes.
        column_sentence(draw_column(generation, rng), vocabulary)


def test_a_dataset_is_read_back_as_a_models_inputs_and_targets(
    samples: list[tuple[PetroModel, DispersionCurve]], tmp_path: Path
) -> None:
    save_dataset([*samples, samples[0]], GENERATION, SPLIT, tmp_path)  # its first sample met twice
    card = training_card(tmp_path, "trained", 15.0, 50.0)
    vocabulary = generation_vocabulary(GENERATION)

    dataset = load_dataset(tmp_path, card, vocabulary)

    # The card's velocities, the curves' slowest and fastest from 15 to 50 Hz; each curve there
    # as the card's network takes it (sigpipe's scaling), to the file's millimetre per second.
    band_velocities_m_per_s = np.array([curve.velocities_m_per_s[10:46] for _, curve in samples])
    assert card.min_velocity_m_per_s == pytest.approx(
        band_velocities_m_per_s.min(), abs=FILE_MARGIN_M_PER_S
    )
    assert card.max_velocity_m_per_s == pytest.approx(
        band_velocities_m_per_s.max(), abs=FILE_MARGIN_M_PER_S
    )
    assert dataset.scaled_velocities.shape == (len(samples), card.frequencies_hz.size, 1)
    np.testing.assert_allclose(
        dataset.scaled_velocities[..., 0],
        scaled_velocities(card, band_velocities_m_per_s),
        rtol=0,
        atol=FILE_MARGIN_M_PER_S / (card.max_velocity_m_per_s - card.min_velocity_m_per_s)
        + float(np.finfo(np.float32).eps),
    )
    # Each drawn column's sentence, which sigpipe reads back as the column drawn.
    assert dataset.word_indices.shape == (len(samples), vocabulary.sequence_length + 1)
    for (column, _), sentence in zip(samples, dataset.word_indices, strict=True):
        read = sentence_column(sentence.tolist(), vocabulary, GENERATION, ORIGIN)
        assert (read.soils, read.coordination_numbers.tolist()) == (
            column.soils,
            column.coordination_numbers.tolist(),
        )
        np.testing.assert_allclose(
            read.thicknesses_m, column.thicknesses_m, rtol=0, atol=WORD_MARGIN_M
        )
        assert read.water_table_depth_m == pytest.approx(
            column.water_table_depth_m, abs=WORD_MARGIN_M
        )


def test_a_bands_edges_are_the_datasets_frequencies_within_a_hundredth_of_their_step(
    samples: list[tuple[PetroModel, DispersionCurve]], tmp_path: Path
) -> None:
    save_dataset(samples, GENERATION, SPLIT, tmp_path)

    # A thousandth of a hertz off 15 and 50 Hz, within a hundredth of the frequencies' 1 Hz step
    # (AXIS_MARGIN_IN_STEPS): the same band. 15.5 Hz, between two of them, is none of them.
    card = training_card(tmp_path, "trained", 15.001, 50.001)

    np.testing.assert_allclose(
        load_dataset(tmp_path, card, generation_vocabulary(GENERATION)).scaled_velocities,
        _dataset(tmp_path).scaled_velocities,
        rtol=0,
        atol=float(np.finfo(np.float32).eps),
    )
    with pytest.raises(ValueError, match=r"no 15\.5 Hz"):
        training_card(tmp_path, "trained", 15.5, 50.5)


def test_a_datasets_noise_is_drawn_again_from_its_seed_and_kept_with_it(
    samples: list[tuple[PetroModel, DispersionCurve]], tmp_path: Path
) -> None:
    save_dataset(samples, GENERATION, SPLIT, tmp_path)
    card = training_card(tmp_path, "trained", 15.0, 50.0)
    vocabulary = generation_vocabulary(GENERATION)
    noise = Noise(standard_deviation=0.01, seed=3)

    clean = load_dataset(tmp_path, card, vocabulary)
    noisy = load_dataset(tmp_path, card, vocabulary, noise)
    again = load_dataset(tmp_path, card, vocabulary, noise)

    assert (clean.noise, noisy.noise, noisy.parts(SPLIT)[0].noise) == (None, noise, noise)
    np.testing.assert_array_equal(noisy.scaled_velocities, again.scaled_velocities)
    # 360 draws (10 curves, 36 frequencies): their spread within a third of the one asked.
    added = noisy.scaled_velocities - clean.scaled_velocities
    assert float(np.std(added)) == pytest.approx(noise.standard_deviation, rel=0.3)


def test_a_dataset_is_split_as_saved_beside_it(
    samples: list[tuple[PetroModel, DispersionCurve]], tmp_path: Path
) -> None:
    save_dataset(samples, GENERATION, SPLIT, tmp_path)
    dataset = _dataset(tmp_path)

    parts = dataset.parts(Split.load(tmp_path / SPLIT_FILE))

    # Its first samples to train on, the next 3 to validate on, the last 2 to test on.
    assert [part.word_indices.shape[0] for part in parts] == [5, 3, 2]
    np.testing.assert_array_equal(
        np.concatenate([part.word_indices for part in parts]), dataset.word_indices
    )
    np.testing.assert_array_equal(
        np.concatenate([part.scaled_velocities for part in parts]), dataset.scaled_velocities
    )


@pytest.mark.parametrize("test_sample_count", [7, 8], ids=["all held out", "more than all"])
def test_a_dataset_no_larger_than_what_is_held_out_is_refused(
    samples: list[tuple[PetroModel, DispersionCurve]], tmp_path: Path, test_sample_count: int
) -> None:
    save_dataset(samples, GENERATION, SPLIT, tmp_path)
    dataset = _dataset(tmp_path)

    with pytest.raises(ValueError, match="10 samples"):
        dataset.parts(Split(validation_sample_count=3, test_sample_count=test_sample_count))
