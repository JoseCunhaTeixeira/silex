"""Synthetic training data: soil columns drawn as a Generation says (sigpipe's PetroModel), each
one's curve computed as sigpipe computes a Silex model's columns (soil_dispersion: its rock
physics, its elastic column's fundamental Rayleigh mode), and the pairs written as a dataset's
files, which data.py reads, with the samples its models never train on (Split)."""

import logging
import random
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
from pydantic import PositiveInt
from sigpipe.algorithms.forward.dispersion.petro import soil_dispersion
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.dispersion.dispersion import DispersionCurve
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType, soil_name
from sigpipe.objects.inversion.silex import STEP_MARGIN_FRACTION, Generation
from sigpipe.objects.model import Model
from tqdm import tqdm

logger = logging.getLogger(__name__)

# A dataset's files: each sample's curve (its velocities at its generation's frequencies, m/s),
# its column's soils, thicknesses (m) and coordination numbers (its layers padded with NONE to
# its generation's most) and its water table's depth (m), a line each; its generation and its
# split.
CURVES_FILE = "velocities_m_per_s.txt"
SOILS_FILE = "soils.txt"
THICKNESSES_FILE = "thicknesses_m.txt"
COORDINATION_NUMBERS_FILE = "coordination_numbers.txt"
WATER_TABLE_DEPTHS_FILE = "water_table_depths_m.txt"
GENERATION_FILE = "generation.json"
SPLIT_FILE = "split.json"
NONE = "None"
# A column drawn for training stands nowhere: at the origin, its surface at elevation 0.
ORIGIN = Coordinate(x_m=0.0, y_m=0.0, z_m=0.0)


class Split(Model):
    """A dataset's samples shared out in their order: the first to train on, then the next
    `validation_sample_count` to validate on, then the last `test_sample_count` to test on, the
    samples held out never trained on (Dataset.parts)."""

    validation_sample_count: PositiveInt
    test_sample_count: PositiveInt


def _drawn_thicknesses(layer_count: int, generation: Generation, rng: random.Random) -> list[float]:
    """`layer_count` thicknesses reaching the generation's `max_depth_m`: all but the last drawn
    from its thicknesses (with replacement), the last what is left, all drawn again until it is
    one of them too, `min_thickness_m` at least (within STEP_MARGIN_FRACTION of a step: the
    generation's grids leave it whole steps from it); shuffled."""
    values_m = generation.thicknesses_m.tolist()
    least_m = generation.min_thickness_m - STEP_MARGIN_FRACTION * generation.thickness_step_m
    while True:
        thicknesses_m = rng.choices(values_m, k=layer_count - 1)
        last_m = generation.max_depth_m - sum(thicknesses_m)
        if last_m >= least_m:
            thicknesses_m.append(last_m)
            rng.shuffle(thicknesses_m)
            return thicknesses_m


def draw_column(generation: Generation, rng: random.Random) -> PetroModel:
    """A soil column drawn as `generation` says, with `rng`: its layer count by the generation's
    weights, its thicknesses, each layer's coordination number and soil (never the soil above
    it), then its water table's depth."""
    layer_count = rng.choices(
        range(1, generation.max_layer_count + 1), weights=generation.layer_count_weights, k=1
    )[0]
    thicknesses_m = _drawn_thicknesses(layer_count, generation, rng)
    soils: list[SoilType] = []
    coordination_numbers: list[int] = []
    available = list(generation.soils)
    for _ in range(layer_count):
        coordination_numbers.append(rng.choice(generation.coordination_numbers))
        above = soils[-1] if soils else None
        if above is not None:
            available.remove(above)
        soils.append(rng.choice(available))
        if above is not None:
            available.append(above)
    return PetroModel(
        thicknesses_m=np.array(thicknesses_m),
        soils=tuple(soils),
        coordination_numbers=np.array(coordination_numbers, dtype=np.float64),
        non_slipping_fractions=np.full(layer_count, generation.non_slipping_fraction),
        water_table_depth_m=rng.choice(generation.water_table_depths_m.tolist()),
        substratum=generation.substratum,
        position=ORIGIN,
    )


def training_curve(column: PetroModel, generation: Generation) -> DispersionCurve | None:
    """`column`'s curve as `generation`'s are computed: sigpipe's soil_dispersion at its
    frequencies, with its rock physics and depth steps; None unless it holds every frequency."""
    frequencies_hz = generation.frequencies_hz
    curve = soil_dispersion(
        column,
        frequencies_hz,
        depth_step_m=generation.depth_step_m,
        min_depth_step_m=generation.min_depth_step_m,
        constants=generation.rock_physics,
    )
    return curve if curve is not None and curve.frequencies_hz.size == frequencies_hz.size else None


def generate_samples(
    generation: Generation, seed: int | None = None
) -> Iterator[tuple[PetroModel, DispersionCurve]]:
    """`generation.model_count` soil columns drawn from `seed` (draw_column), each with its curve
    (training_curve); a column whose curve is not resolved at every frequency left out, said in
    the log, and another drawn."""
    rng = random.Random(seed)
    made = 0
    with tqdm(total=generation.model_count, desc="Generating") as progress:
        while made < generation.model_count:
            column = draw_column(generation, rng)
            curve = training_curve(column, generation)
            if curve is None:
                logger.warning(
                    "A column left out, its curve not resolved down to a depth step of %g m: "
                    "soils %s, thicknesses %s m, N %s, the water table %g m down",
                    generation.min_depth_step_m,
                    [soil_name(soil) for soil in column.soils],
                    column.thicknesses_m.tolist(),
                    column.coordination_numbers.tolist(),
                    column.water_table_depth_m,
                )
                continue
            made += 1
            progress.update(1)
            yield column, curve


def _padded(values: list[object], item_count: int) -> list[object]:
    """`values` padded with NONE to `item_count`: a column's layers to its generation's most."""
    return [*values, *[NONE] * (item_count - len(values))]


def save_dataset(
    samples: Iterable[tuple[PetroModel, DispersionCurve]],
    generation: Generation,
    split: Split,
    folder: Path,
) -> None:
    """`samples` of `generation` written to `folder` (made if needed) as a dataset's files (the
    module's), a curve met before left out with its column, with `split`."""
    layer_count = generation.max_layer_count
    velocities_m_per_s: list[np.ndarray] = []
    lines: list[tuple[list[object], list[object], list[object], float]] = []
    for column, curve in samples:
        velocities_m_per_s.append(curve.velocities_m_per_s)
        lines.append(
            (
                _padded([soil_name(soil) for soil in column.soils], layer_count),
                _padded(column.thicknesses_m.tolist(), layer_count),
                _padded(column.coordination_numbers.tolist(), layer_count),
                column.water_table_depth_m,
            )
        )
    stacked_velocities_m_per_s = np.array(velocities_m_per_s)
    _, firsts = np.unique(stacked_velocities_m_per_s, axis=0, return_index=True)
    kept = np.sort(firsts)
    if kept.size < len(lines):
        logger.info("%d curves met before left out (%d kept)", len(lines) - kept.size, kept.size)
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / CURVES_FILE, stacked_velocities_m_per_s[kept], fmt="%.3f")
    for part, name in enumerate((SOILS_FILE, THICKNESSES_FILE, COORDINATION_NUMBERS_FILE)):
        np.savetxt(folder / name, np.array([lines[i][part] for i in kept]), fmt="%s")
    np.savetxt(folder / WATER_TABLE_DEPTHS_FILE, np.array([lines[i][3] for i in kept]), fmt="%s")
    generation.save(folder / GENERATION_FILE)
    split.save(folder / SPLIT_FILE)
