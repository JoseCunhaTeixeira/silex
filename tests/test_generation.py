"""The training data's generation on sigpipe's rock physics and dispersion forward: its samples
and curves as santiludo 0.2.0 gave them (data/generation_reference.json, pinned from silex
7c39c4a before santiludo went: ten samples of generate_samples(seed=0) and each soil alone, dry
and wet); the bundled model's vocabulary rebuilt from the generation its card holds; a dataset
written and read back as a model's inputs and targets."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sigpipe.algorithms.inversion.dispersion.petro.catalog import CARD_FILE, VOCABULARY_FILE
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType, soil_name
from sigpipe.objects.grounds.velocity_model import VelocityModel
from sigpipe.objects.inversion.silex import (
    END,
    PAD,
    START,
    WATER_TABLE,
    Generation,
    SilexCard,
    Vocabulary,
)

from silex.data import load_dataset
from silex.generation import NONE, ORIGIN, generate_samples, save_dataset, training_curve
from silex.vocab import build_vocabulary

REFERENCE: dict[str, Any] = json.loads(
    (Path(__file__).parent / "data" / "generation_reference.json").read_text(encoding="utf-8")
)
# santiludo's samples, drawn on its own ground (silex's draws before a site gave its whole ground)
# with silex's grains: up to 4 layers of clay, loam, silt or sand, 0.5 m to 20 m thick in steps
# of 0.5 m, the water table 1 m to 10 m down in steps of 1 m, over 5 m at a Vs of 1_000 m/s on a
# half-space at 2_000 m/s; each layer's coordination number from 6 to 10, 30 % of its grains'
# contacts not slipping.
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
# inside it: the rock physics an ulp from santiludo's (numpy's sums, not its C++'s; the core's
# arithmetic in SI) may land it in the next bracket, 2e-6 from santiludo's at most; sigpipe's
# curves are float32 besides. Far finer than the millimetre per second DCs.txt keeps.
ROOT = 2e-6 + float(np.finfo(np.float32).eps)
MODEL = Path(__file__).parents[1] / "models" / "[202407170928]"


@pytest.fixture(scope="module")
def samples() -> list[tuple[PetroModel, DispersionCurve]]:
    return list(generate_samples(GENERATION, seed=REFERENCE["seed"]))


def test_the_samples_are_santiludos(samples: list[tuple[PetroModel, DispersionCurve]]) -> None:
    assert len(samples) == len(REFERENCE["samples"])
    for (column, curve), pinned in zip(samples, REFERENCE["samples"], strict=True):
        # Pinned as silex wrote them, padded to four layers.
        layers = [index for index, soil in enumerate(pinned["soils"]) if soil != NONE]
        assert [soil_name(soil) for soil in column.soils] == [pinned["soils"][i] for i in layers]
        assert column.thicknesses_m.tolist() == [pinned["thicknesses_m"][i] for i in layers]
        assert column.coordination_numbers.tolist() == [
            pinned["coordination_numbers"][i] for i in layers
        ]
        assert column.non_slipping_fractions.tolist() == [0.3] * len(layers)
        assert column.water_table_depth_m == pinned["water_table_depth_m"]
        np.testing.assert_array_equal(curve.frequencies_hz, GENERATION.frequencies_hz)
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
def test_each_soil_alone_is_santiludos(profile: dict[str, Any]) -> None:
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


def test_the_bundled_models_generation_gives_its_vocabulary() -> None:
    card = SilexCard.load(MODEL / CARD_FILE)

    assert build_vocabulary(card.generation) == Vocabulary.load(MODEL / VOCABULARY_FILE)


def test_a_dataset_is_read_back_as_a_models_inputs_and_targets(
    samples: list[tuple[PetroModel, DispersionCurve]], tmp_path: Path
) -> None:
    vocabulary = build_vocabulary(GENERATION)
    save_dataset([*samples, samples[0]], GENERATION, tmp_path)  # its first sample met twice

    dataset = load_dataset(tmp_path, vocabulary, 15.0, 50.0)

    # Each curve's velocities from 15 to 50 Hz, scaled from the slowest to the fastest of them
    # (to the millimetre per second its file keeps them).
    band_velocities_m_per_s = np.array([curve.velocities_m_per_s[10:46] for _, curve in samples])
    assert dataset.scaled_velocities.shape == (len(samples), 36, 1)
    assert dataset.min_velocity_m_per_s == pytest.approx(band_velocities_m_per_s.min(), abs=5e-4)
    assert dataset.max_velocity_m_per_s == pytest.approx(band_velocities_m_per_s.max(), abs=5e-4)
    np.testing.assert_allclose(
        dataset.scaled_velocities[..., 0],
        (band_velocities_m_per_s - dataset.min_velocity_m_per_s)
        / (dataset.max_velocity_m_per_s - dataset.min_velocity_m_per_s),
        atol=1e-5,
    )
    # Each column's sentence: START, its water table, its layers, END, then PAD.
    for (column, _), indices in zip(samples, dataset.word_indices, strict=True):
        sentence = [vocabulary.words[index] for index in indices]
        layers = [
            word
            for n, (soil, thickness_m, number) in enumerate(
                zip(column.soils, column.thicknesses_m, column.coordination_numbers, strict=True),
                start=1,
            )
            for word in (
                f"[SOIL{n}]",
                soil_name(soil),
                f"[THICKNESS{n}]",
                f"{thickness_m:.2f}",
                f"[N{n}]",
                f"{number:.2f}",
            )
        ]
        written = [START, WATER_TABLE, f"{column.water_table_depth_m:.2f}", *layers, END]
        assert sentence == [*written, *[PAD] * (6 * GENERATION.max_layer_count + 5 - len(written))]
