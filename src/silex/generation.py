"""Synthetic training-data generation: sample random soil profiles,
forward-model them (sigpipe's rock physics and dispersion forward), and
write the (dispersion curve, tokenized profile) pairs data.py/vocab.py read.

The forward model is sigpipe's: each profile a `PetroModel`, its column's
rock physics (van Genuchten's saturation, Hertz-Mindlin's frame,
Biot-Gassmann's velocities, `config.frac` of every layer's contacts not
slipping) over the substratum `config.under_layers`, and the fundamental
Rayleigh mode's phase velocities at the config's frequencies, computed by
sigpipe-core (surf96).

Needs the optional `generation` extra (`uv sync --extra generation`), which
installs sigpipe. The sigpipe imports stay deferred to inside
`forward_model()` so that importing this module doesn't require the extra.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

logger = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class RockPhysicsConstants:
    """Grain/fluid mechanical properties the rock physics needs -- constant
    across all generated samples."""

    rho_water: float = 1000.0
    rho_air: float = 1.0
    k_water: float = 2.3e9
    k_air: float = 1.01e5
    gravity: float = 9.82

    mu_clay: float = 6.8
    mu_silt: float = 45.0
    mu_sand: float = 45.0
    k_clay: float = 25.0
    k_silt: float = 37.0
    k_sand: float = 37.0
    rho_clay: float = 2580.0
    rho_silt: float = 2600.0
    rho_sand: float = 2600.0

    pressure_model: int = 3
    """The effective pressure on the frame: 1=constant Pe, 2=Pe without
    suction, 3=Pe with suction (Solazzi et al. 2021) -- kept at the
    original's choice."""


# sigpipe's effective pressures by RockPhysicsConstants.pressure_model's number.
PRESSURES: dict[int, Literal["constant", "overburden", "suction"]] = {
    1: "constant",
    2: "overburden",
    3: "suction",
}


# santiludo's dispersion options as silex's curves are computed (the fundamental
# Rayleigh mode, by frequency, sigpipe-core's surf96), which configs written
# through santiludo name (GenerationConfig.from_dict).
SANTILUDO_DISPERSION: dict[str, str] = {
    "backend": "surf96",
    "wave": "R",
    "frequency_domain": "frequency",
}


@dataclass(slots=True, frozen=True)
class GenerationConfig:
    n_models: int
    """Required -- the original had `N_models = None`, which crashed on
    the very first loop iteration. No default here on purpose."""

    soils: tuple[str, ...] = ("clay", "loam", "silt", "sand")
    max_n_layers: int = 4
    layer_weights: tuple[float, ...] = (0.01, 0.05, 0.25, 0.69)
    """Probability of generating 1, 2, 3, 4 layers respectively."""

    min_thickness: float = 0.5
    d_thickness: float = 0.5
    max_depth: float = 20.0

    min_water_table: float = 1.0
    max_water_table: float = 10.0
    d_water_table: float = 1.0

    n_values: tuple[int, ...] = (6, 7, 8, 9, 10)
    frac: float = 0.3
    """Fraction of non-slipping grains per layer (Hertz-Mindlin)."""

    dz: float = 0.1
    """Depth sample interval [m]. Halved by 10x on repeated dispersion
    failures for a given sample, then reset for the next one."""
    min_dz: float = 0.001
    """Give up shrinking dz below this and skip the sample."""

    under_layers: str = "5 2000 1000 2000\n0 4000 2000 2500\n"
    """GPDC-format substratum layers under the generated soil column
    (thickness vp vs rho a line, the last one's thickness 0, the
    half-space), as params.json keeps them (read by invert_qc.py); read by
    sigpipe's text_column."""

    d_freq: float = 1.0
    min_freq: float = 5.0
    max_freq: float = 100.0

    rock_physics: RockPhysicsConstants = field(default_factory=RockPhysicsConstants)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GenerationConfig:
        """The config `raw` holds, as asdict writes one (a dataset's
        params.json, a checkpoint's silex_params.json). One written through
        santiludo also names its dispersion's backend, wave, sampling and
        modes: not read, silex's curves being the fundamental Rayleigh mode's
        (what its models learn from), by frequency, with surf96 (and they were
        that mode's however many santiludo computed); one naming another
        backend, wave or sampling is said in the log."""
        # JSON's lists, the config's tuples (soils, layer_weights, n_values).
        given: dict[str, Any] = {
            key: tuple(value) if isinstance(value, list) else value for key, value in raw.items()
        }
        given.pop("n_modes", None)
        for key, computed in SANTILUDO_DISPERSION.items():
            if (value := given.pop(key, computed)) != computed:
                logger.warning(
                    "The config names %s %r; silex generates its curves with %r",
                    key,
                    value,
                    computed,
                )
        rock_physics = RockPhysicsConstants(**given.pop("rock_physics"))
        return cls(**given, rock_physics=rock_physics)


@dataclass(slots=True, frozen=True)
class GeneratedSample:
    dispersion_curve: NDArray[np.float64]
    soils: list[str]
    """Padded with "None" out to max_n_layers, matching the on-disk format
    data.py's _load_sequences reads (a real soil is never named "None")."""
    thicknesses: list[float | None]
    n_values: list[float | None]
    water_table_depth: float


def _generate_layers(
    config: GenerationConfig, rng: random.Random
) -> tuple[list[str], list[float], list[int]]:
    """Sample layer count/soils/thicknesses/N, never repeating the same
    soil in two consecutive layers (matches the original's `tmp`-list
    remove/append dance)."""
    n_layers = rng.choices(range(1, config.max_n_layers + 1), weights=config.layer_weights, k=1)[0]

    thicknesses = _generate_thicknesses(n_layers, config, rng)

    soils: list[str] = []
    n_values: list[int] = []
    available = list(config.soils)
    previous_soil: str | None = None
    for _ in range(n_layers):
        n_values.append(rng.choice(config.n_values))
        if previous_soil is not None:
            available.remove(previous_soil)
        soil = rng.choice(available)
        soils.append(soil)
        if previous_soil is not None:
            available.append(previous_soil)
        previous_soil = soil

    return soils, thicknesses, n_values


def _generate_thicknesses(
    n_layers: int, config: GenerationConfig, rng: random.Random
) -> list[float]:
    """Faithful port of the original misc.generate_numbers: pick n_layers-1
    values independently from [min_thickness, max_depth] (step
    d_thickness, with replacement), set the last layer to whatever makes
    the sum exactly max_depth, retry (all n_layers values, not just the
    last) if that's <= 0 or > max_depth. Kept as the original's exact
    sampling distribution rather than a redesigned one, per José wanting
    the data-generation numerics unchanged."""
    possible_values = np.arange(
        config.min_thickness, config.max_depth + config.d_thickness, config.d_thickness
    ).tolist()
    while True:
        thicknesses = rng.choices(possible_values, k=n_layers - 1)
        last = config.max_depth - sum(thicknesses)
        if last <= 0 or last > config.max_depth:
            continue
        thicknesses.append(last)
        rng.shuffle(thicknesses)
        return thicknesses


def forward_model(
    soils: list[str],
    thicknesses: list[float],
    n_values: list[int],
    water_table_depth: float,
    dz: float,
    config: GenerationConfig,
) -> NDArray[np.float64]:
    """sigpipe's rock physics and dispersion forward for one soil profile at
    one dz: the fundamental Rayleigh mode's phase velocities at the config's
    frequencies. Raises RuntimeError if the curve can't be resolved at this
    dz (the caller retries at a finer dz)."""
    # Deferred: sigpipe is the optional `generation` extra (the module docstring).
    from sigpipe.algorithms.inversion.rayleigh.petro.forward import fwd_petro_phase
    from sigpipe.algorithms.inversion.rayleigh.petro.silex_catalog import text_column
    from sigpipe.objects.petro_model import PetroModel, SoilType
    from sigpipe.objects.rock_physics import RockPhysics
    from sigpipe_core import DispersionError

    rp = config.rock_physics
    profile = PetroModel(
        thickness=np.asarray(thicknesses, dtype=np.float64),
        soil=tuple(SoilType(soil) for soil in soils),
        n=np.asarray(n_values, dtype=np.float64),
        frac=np.full(len(soils), config.frac),
        water_table=water_table_depth,
        under=text_column(config.under_layers),
    )
    # The constants in sigpipe's SI units: the grains' moduli are in GPa here.
    constants = RockPhysics(
        clay_shear_modulus=rp.mu_clay * 1e9,
        silt_shear_modulus=rp.mu_silt * 1e9,
        sand_shear_modulus=rp.mu_sand * 1e9,
        clay_bulk_modulus=rp.k_clay * 1e9,
        silt_bulk_modulus=rp.k_silt * 1e9,
        sand_bulk_modulus=rp.k_sand * 1e9,
        clay_density=rp.rho_clay,
        silt_density=rp.rho_silt,
        sand_density=rp.rho_sand,
        water_density=rp.rho_water,
        air_density=rp.rho_air,
        water_bulk_modulus=rp.k_water,
        air_bulk_modulus=rp.k_air,
        gravity=rp.gravity,
        effective_pressure=PRESSURES[rp.pressure_model],
    )
    n_freqs = int((config.max_freq - config.min_freq) / config.d_freq) + 1
    try:
        curve = fwd_petro_phase(
            profile,
            0,
            config.min_freq + config.d_freq * np.arange(n_freqs),
            dz=dz,
            constants=constants,
        )
    except DispersionError as error:
        raise RuntimeError(f"no dispersion curve resolved at dz {dz}") from error
    velocities = np.asarray(curve.vs, dtype=np.float64)
    if not np.isfinite(velocities).all():
        raise RuntimeError(f"the fundamental mode not resolved at every frequency at dz {dz}")
    return velocities


def generate_samples(config: GenerationConfig, seed: int | None = None) -> list[GeneratedSample]:
    rng = random.Random(seed)
    samples: list[GeneratedSample] = []

    with tqdm(total=config.n_models, desc="Generating") as progress:
        while len(samples) < config.n_models:
            soils, thicknesses, n_values = _generate_layers(config, rng)
            water_table_depth = rng.choice(
                np.arange(
                    config.min_water_table,
                    config.max_water_table + config.d_water_table,
                    config.d_water_table,
                ).tolist()
            )

            dz = config.dz
            curve: NDArray[np.float64] | None = None
            while curve is None:
                try:
                    curve = forward_model(
                        soils, thicknesses, n_values, water_table_depth, dz, config
                    )
                except RuntimeError:
                    dz /= 10
                    if dz < config.min_dz:
                        logger.warning(
                            "Skipping sample (dispersion kept failing down to dz=%s): "
                            "soils=%s thicknesses=%s n=%s wt=%s",
                            dz,
                            soils,
                            thicknesses,
                            n_values,
                            water_table_depth,
                        )
                        break

            if curve is None:
                continue

            padding = config.max_n_layers - len(soils)
            samples.append(
                GeneratedSample(
                    dispersion_curve=curve,
                    soils=[*soils, *(["None"] * padding)],
                    thicknesses=[*thicknesses, *([None] * padding)],
                    n_values=[*n_values, *([None] * padding)],
                    water_table_depth=water_table_depth,
                )
            )
            progress.update(1)

    return samples


def save_dataset(samples: list[GeneratedSample], config: GenerationConfig, out_dir: Path) -> None:
    """Writes DCs.txt/GMs.txt/THKs.txt/WTs.txt/Ns.txt/params.json in the
    exact format data.py's load_dataset and vocab.py's VocabParams read.
    Drops exact-duplicate dispersion curves first, same as the original."""
    out_dir.mkdir(parents=True, exist_ok=True)

    curves = np.array([s.dispersion_curve for s in samples])
    _, unique_indices = np.unique(curves, axis=0, return_index=True)
    unique_indices = np.sort(unique_indices)
    if len(unique_indices) < len(samples):
        logger.info(
            "Dropping %d duplicate curves (%d -> %d)",
            len(samples) - len(unique_indices),
            len(samples),
            len(unique_indices),
        )
    unique_samples = [samples[i] for i in unique_indices]

    np.savetxt(
        out_dir / "DCs.txt", np.array([s.dispersion_curve for s in unique_samples]), fmt="%.3f"
    )
    np.savetxt(out_dir / "GMs.txt", np.array([s.soils for s in unique_samples]), fmt="%s")
    np.savetxt(out_dir / "THKs.txt", np.array([s.thicknesses for s in unique_samples]), fmt="%s")
    np.savetxt(
        out_dir / "WTs.txt", np.array([s.water_table_depth for s in unique_samples]), fmt="%s"
    )
    np.savetxt(out_dir / "Ns.txt", np.array([s.n_values for s in unique_samples]), fmt="%s")

    freqs = np.arange(config.min_freq, config.max_freq + config.d_freq, config.d_freq)
    np.savetxt(out_dir / "fs.txt", freqs, fmt="%s")

    all_curves = np.array([s.dispersion_curve for s in unique_samples])
    all_thicknesses = np.arange(
        config.min_thickness, config.max_depth + config.d_thickness, config.d_thickness
    )
    all_water_tables = np.arange(
        config.min_water_table, config.max_water_table + config.d_water_table, config.d_water_table
    )

    params = {
        "N_samples": len(unique_samples),
        "soils": list(config.soils),
        "max_N_layers": config.max_n_layers,
        "d_thickness": config.d_thickness,
        "min_thickness": config.min_thickness,
        "max_thickness": config.max_depth,
        "thicknesses": all_thicknesses.tolist(),
        "max_depth": config.max_depth,
        "d_WT": config.d_water_table,
        "min_WT": config.min_water_table,
        "max_WT": config.max_water_table,
        "WTs": all_water_tables.tolist(),
        "Ns": list(config.n_values),
        "frac": config.frac,
        "d_freq": config.d_freq,
        "min_freq": config.min_freq,
        "max_freq": config.max_freq,
        "freqs": freqs.tolist(),
        "N_freqs": all_curves.shape[1],
        "min_vel": float(all_curves.min()),
        "max_vel": float(all_curves.max()),
        "under_layers": config.under_layers,
        "N_under_layers": config.under_layers.count("\n"),
        "dz": config.dz,
        "top_surface_level": config.dz,
        # The raw GenerationConfig this dataset was generated from, in full --
        # the fields above are a hand-picked, differently-named subset kept for
        # backward compatibility with data.py/vocab.py's existing readers; this
        # is the authoritative copy for anything else (e.g. a training script
        # forwarding it into checkpoint.CheckpointParams.generation_config).
        "generation_config": asdict(config),
    }
    (out_dir / "params.json").write_text(json.dumps(params, indent=2))
