"""The training data's generation on sigpipe's rock physics and dispersion forward: its samples
and curves as santiludo 0.2.0 gave them (data/generation_reference.json, pinned from silex
7c39c4a before santiludo went: ten samples of generate_samples(seed=0) and each soil alone,
dry and wet), and the configs written through santiludo read again."""

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from silex.generation import GenerationConfig, forward_model, generate_samples
from silex.vocab import VocabParams, build_forbidden_tokens, build_index, build_vocab

REFERENCE: dict[str, Any] = json.loads(
    (Path(__file__).parent / "data" / "generation_reference.json").read_text(encoding="utf-8")
)
CONFIG = GenerationConfig(n_models=REFERENCE["n_models"])
# surf96 refines a root until its bracket is 1e-6 of it wide (sigpipe-core's TOLERANCE): the rock
# physics an ulp from santiludo's (numpy's sums, not its C++'s) may land a root elsewhere in its
# bracket; sigpipe's curves are float32 besides. Far finer than the millimetre per second DCs.txt
# keeps.
ROOT = 1e-6 + float(np.finfo(np.float32).eps)
# The bundled checkpoint's card: its generation config written through santiludo.
CARD = Path(__file__).parents[1] / "models" / "[202407170928]" / "silex_params.json"


def test_the_samples_are_santiludos() -> None:
    samples = generate_samples(CONFIG, seed=REFERENCE["seed"])
    assert len(samples) == len(REFERENCE["samples"])
    for sample, pinned in zip(samples, REFERENCE["samples"], strict=True):
        assert (sample.soils, sample.thicknesses, sample.n_values, sample.water_table_depth) == (
            pinned["soils"],
            pinned["thicknesses"],
            pinned["n_values"],
            pinned["water_table_depth"],
        )
        np.testing.assert_allclose(sample.dispersion_curve, pinned["dispersion_curve"], rtol=ROOT)


@pytest.mark.parametrize(
    "profile",
    REFERENCE["profiles"],
    ids=[
        f"{p['soils'][0]}, the table {p['water_table_depth']:g} m down"
        for p in REFERENCE["profiles"]
    ],
)
def test_each_soil_alone_is_santiludos(profile: dict[str, Any]) -> None:
    curve = forward_model(
        profile["soils"],
        profile["thicknesses"],
        profile["n_values"],
        profile["water_table_depth"],
        CONFIG,
    )
    assert curve is not None
    np.testing.assert_allclose(curve, profile["dispersion_curve"], rtol=ROOT)


def test_a_config_written_through_santiludo_is_read_without_its_dispersion_options() -> None:
    raw = json.loads(CARD.read_text(encoding="utf-8"))["generation_config"]
    assert {"backend", "wave", "frequency_domain", "n_modes"} <= set(raw)
    # silex's defaults but its thicknesses and water tables, as its vocabulary gives them.
    assert GenerationConfig.from_dict(raw) == GenerationConfig(
        n_models=1_500_000,
        min_thickness=1.0,
        d_thickness=1.0,
        min_water_table=0.5,
        d_water_table=0.5,
    )


def test_the_bundled_cards_generation_gives_its_vocabulary() -> None:
    raw = json.loads(CARD.read_text(encoding="utf-8"))
    config = GenerationConfig.from_dict(raw["generation_config"])
    params = VocabParams(
        soils=config.soils,
        max_n_layers=config.max_n_layers,
        water_table_depths=tuple(
            np.arange(
                config.min_water_table,
                config.max_water_table + config.d_water_table,
                config.d_water_table,
            ).tolist()
        ),
        n_values=config.n_values,
        thicknesses=tuple(
            np.arange(
                config.min_thickness, config.max_depth + config.d_thickness, config.d_thickness
            ).tolist()
        ),
    )
    word_to_index, _ = build_index(build_vocab(params))
    vocab = json.loads((CARD.parent / "vocab.json").read_text(encoding="utf-8"))

    assert word_to_index == vocab["word_to_index"]
    forbidden = build_forbidden_tokens(params, word_to_index, raw["output_seq_length"])
    assert forbidden == vocab["forbidden_tokens"]


def test_a_config_of_another_dispersion_is_read_and_said(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        found = GenerationConfig.from_dict(asdict(CONFIG) | {"backend": "gpdc", "wave": "L"})
    assert found == CONFIG
    assert "gpdc" in caplog.text and "'L'" in caplog.text
