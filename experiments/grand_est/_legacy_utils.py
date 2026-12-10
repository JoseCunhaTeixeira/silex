"""Small standalone helpers from the original misc.py that the Grand_Est
site scripts still need, but that don't belong in the core silex package
(sigpipe's Silex objects and data.py cover misc.py's other functions --
these three are QC/plotting-only). Light, typed port -- behavior unchanged."""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import interp1d


def resample_legacy(
    frequencies_hz: NDArray[np.floating],
    velocities_m_per_s: NDArray[np.floating],
    axis_resamp: NDArray[np.floating] | None = None,
    type: str = "wavelength",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Port of misc.py's resamp: resample onto a frequency or wavelength
    axis (linear or log-spaced), extrapolating outside the observed range."""
    if axis_resamp is None:
        axis_resamp = np.arange(min(frequencies_hz), max(frequencies_hz), 0.1)

    if "wavelength" in type:
        wavelengths_m = velocities_m_per_s / frequencies_hz
        func_v = interp1d(wavelengths_m, velocities_m_per_s, fill_value="extrapolate")  # pyright: ignore[reportArgumentType]
        resampled_wavelengths_m = (
            axis_resamp
            if type == "wavelength"
            else np.geomspace(min(wavelengths_m), max(wavelengths_m), len(frequencies_hz))
        )
        resampled_velocities_m_per_s = func_v(resampled_wavelengths_m)
        return np.asarray(resampled_wavelengths_m, dtype=np.float64), np.asarray(
            resampled_velocities_m_per_s, dtype=np.float64
        )

    func_v = interp1d(frequencies_hz, velocities_m_per_s, fill_value="extrapolate")  # pyright: ignore[reportArgumentType]
    resampled_frequencies_hz = (
        axis_resamp
        if type == "frequency"
        else np.geomspace(min(axis_resamp), max(axis_resamp), len(axis_resamp))
    )
    resampled_velocities_m_per_s = func_v(resampled_frequencies_hz)
    return np.asarray(resampled_frequencies_hz, dtype=np.float64), np.asarray(
        resampled_velocities_m_per_s, dtype=np.float64
    )


def mode_filter_count(values: NDArray[np.floating]) -> int:
    """generic_filter callback: the most common value in the window, tied
    to the middle element on a tie (used to declump categorical soil/N
    maps -- see plot_inversion.py)."""
    counts = np.bincount(values.astype(int))
    if np.all(counts <= 1):
        return int(values[len(values) // 2])
    return int(counts.argmax())


def mode_filter_mean(values: NDArray[np.floating]) -> float:
    """generic_filter callback: nanmean of the window, silencing the
    all-NaN warning (used to smooth continuous physical-property maps)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mode = np.nanmean(values)
    return float(mode)
