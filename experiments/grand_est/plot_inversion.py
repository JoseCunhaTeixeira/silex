"""Grand_Est site figures: per-profile depth sections (soil type, N, and
the rock-physics/seismic fields invert_qc.py derives -- h, Sw, Swe, Kf,
rhof, rhob, Km, mum, Vs, Vp, Vr), each also as a mode-filtered smoothed
variant.

Site-specific -- light cleanup only (folders.py/misc.py replaced by
config.py/_legacy_utils.py), not held to the same bar as the core
pipeline. Run from the repo root: python experiments/grand_est/plot_inversion.py

Author : Jose CUNHA TEIXEIRA
License : SNCF Reseau, UMR 7619 METIS, Sorbonne Universite
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _legacy_utils import mode_filter_count, mode_filter_mean
from matplotlib.colors import ListedColormap
from scipy.ndimage import generic_filter
from scipy.signal import savgol_filter
from sigpipe.algorithms.inversion.dispersion.petro.catalog import CARD_FILE
from sigpipe.objects.inversion.silex import SilexCard
from tqdm import tqdm

from silex.config import Paths

plt.rcParams.update({"font.size": 12})
INCHES_PER_M = 1 / 0.0254


### PARAMS ----------------------------------------------------------------------------------------
paths = Paths.from_env()
model_id = "[202407170928]"
site = "Grand_Est"
### -----------------------------------------------------------------------------------------------


### FORMATS ---------------------------------------------------------------------------------------
# How the model's training drew its columns: its card's generation.
generation = SilexCard.load(paths.models / model_id / CARD_FILE).generation
dz_soil_m = generation.thickness_step_m
Ns = list(generation.coordination_numbers)
soils = [soil.value for soil in generation.soils]
### -----------------------------------------------------------------------------------------------


### PROFILES TO DISPLAY ---------------------------------------------------------------------------
if not os.path.exists(f"{paths.output}/{model_id}/{site}/"):
    print(f"\033[1;31mERROR: Model {model_id} has no inversion data for site {site}.\033[0m")
    sys.exit()

dates = os.listdir(f"{paths.output}/{model_id}/{site}")
dates = sorted(dates)
if "results" in dates:
    dates.remove("results")
profiles = []
for date in dates:
    year, month, day = date.split("-")
    if year in ["2022", "2023"] and month in [
        "07"
    ]:  ### <- Change this line to select the desired dates
        list_profiles = os.listdir(f"{paths.output}/{model_id}/{site}/{date}/")
        list_profiles = sorted(list_profiles)
        profiles += [f"{site}/{date}/{profile}" for profile in list_profiles]
### -----------------------------------------------------------------------------------------------


for PROFILE in tqdm(profiles, total=len(profiles)):
    ### Load data ---------------------------------------------------------------------------------
    z_zx_m = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/z_zx.txt")
    zs_lengths_x = [len(zs_m) - np.isnan(zs_m).sum() for zs_m in z_zx_m.T]
    longest_col_index = np.argmax(zs_lengths_x)
    zs_m = z_zx_m[:, longest_col_index]

    max_z_m = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/max_z.txt")

    xs_m = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/xs.txt")
    x_min_m = np.min(xs_m)
    x_max_m = np.max(xs_m)

    fs_hz = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/fs.txt")

    soil_zx = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/soil_zx.txt", dtype=str)
    thick_zx_m = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/thick_zx.txt")
    N_zx = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/N_zx.txt")
    WT_x_m = -np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/WT_x.txt")

    h_zx_m = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/h_zx.txt")
    Sw_zx = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/Sw_zx.txt")
    Swe_zx = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/Swe_zx.txt")

    mus_zx_pa = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/mus_zx.txt")
    Ks_zx_pa = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/Ks_zx.txt")
    rhos_zx_kg_per_m3 = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/rhos_zx.txt")
    nus_zx = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/nus_zx.txt")

    Kf_zx_pa = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/Kf_zx.txt")
    rhof_zx_kg_per_m3 = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/rhof_zx.txt")
    rhob_zx_kg_per_m3 = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/rhob_zx.txt")

    Km_zx_pa = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/Km_zx.txt")
    mum_zx_pa = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/mum_zx.txt")

    Vs_zx_m_per_s = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/Vs_zx.txt")
    Vp_zx_m_per_s = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/Vp_zx.txt")
    Vr_fx_m_per_s = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/Vr_fx.txt")

    zs_m = zs_m[0 : np.where(zs_m == max_z_m)[0][0] + 1]
    h_zx_m = h_zx_m[: len(zs_m), :]
    Sw_zx = Sw_zx[: len(zs_m), :]
    Swe_zx = Swe_zx[: len(zs_m), :]
    mus_zx_pa = mus_zx_pa[: len(zs_m), :]
    Ks_zx_pa = Ks_zx_pa[: len(zs_m), :]
    rhos_zx_kg_per_m3 = rhos_zx_kg_per_m3[: len(zs_m), :]
    nus_zx = nus_zx[: len(zs_m), :]
    Kf_zx_pa = Kf_zx_pa[: len(zs_m), :]
    rhof_zx_kg_per_m3 = rhof_zx_kg_per_m3[: len(zs_m), :]
    rhob_zx_kg_per_m3 = rhob_zx_kg_per_m3[: len(zs_m), :]
    Km_zx_pa = Km_zx_pa[: len(zs_m), :]
    mum_zx_pa = mum_zx_pa[: len(zs_m), :]
    Vs_zx_m_per_s = Vs_zx_m_per_s[: len(zs_m), :]
    Vp_zx_m_per_s = Vp_zx_m_per_s[: len(zs_m), :]
    ### -------------------------------------------------------------------------------------------

    ### Smooth water table profile -----------------------------------------------------------------
    wl = len(WT_x_m) / 4 + 1 if (len(WT_x_m) / 4) % 2 == 0 else len(WT_x_m) / 4
    smoothed_WT_x_m = savgol_filter(WT_x_m, window_length=wl, polyorder=2, mode="nearest")
    ### -------------------------------------------------------------------------------------------

    ### SOILS -------------------------------------------------------------------------------------
    soil_to_int = {"None": 0}
    for i, soil in enumerate(soils):
        soil_to_int[soil] = i + 1
    int_to_soil = {val: key for key, val in soil_to_int.items()}

    soil_int_zx = []
    for i, (soil_z, thick_z_m) in enumerate(zip(soil_zx.T, thick_zx_m.T, strict=True)):
        log = []
        for soil, thick_m in zip(soil_z, thick_z_m, strict=True):
            if soil != "None":
                log.extend([soil_to_int[soil]] * int(thick_m / dz_soil_m))
        soil_int_zx.append(log)
    soil_int_zx = pd.DataFrame(soil_int_zx).to_numpy().T
    soil_int_zx = soil_int_zx[: int(abs(max_z_m) / dz_soil_m), :]

    zs_soil_m = np.linspace(0, max_z_m, len(soil_int_zx))

    cmap = ListedColormap(["mediumblue", "dodgerblue", "limegreen", "yellow"])

    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(
        xs_m, zs_soil_m, soil_int_zx, cmap=cmap, vmin=1, vmax=len(int_to_soil) - 1, alpha=0.5
    )
    ax.plot(xs_m, smoothed_WT_x_m, color="k", linewidth=1, linestyle="--")
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    colorbar = fig.colorbar(im, ax=ax, label="Soil type", aspect=10)
    colorbar.set_ticks(list(soil_to_int.values())[1:])
    colorbar.set_ticklabels(list(soil_to_int.keys())[1:])
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/soil_zx.png", bbox_inches="tight")

    # Cells with no decoded soil at this depth/xmid (profile shorter than
    # max_z) -- captured *before* zero-filling for the mode filter, since
    # the filter can vote a real value in from same-row neighbors (e.g. a
    # short log flanked by two longer ones sharing a soil type), which
    # would make a later `== 0` check miss that the cell was never real
    # data. Re-masked back to NaN after smoothing so missing depth stays
    # missing (NaN) rather than getting filled in from neighbors.
    soil_missing = np.isnan(soil_int_zx)
    soil_int_zx = np.where(soil_missing, 0, soil_int_zx)
    smoothed_soil_int_zx = generic_filter(soil_int_zx, mode_filter_count, size=(1, 3))
    smoothed_soil_int_zx = generic_filter(smoothed_soil_int_zx, mode_filter_count, size=(1, 3))
    soil_int_zx = np.where(soil_missing, np.nan, soil_int_zx)
    smoothed_soil_int_zx = np.where(soil_missing, np.nan, smoothed_soil_int_zx)

    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(
        xs_m,
        zs_soil_m,
        smoothed_soil_int_zx,
        cmap=cmap,
        vmin=1,
        vmax=len(int_to_soil) - 1,
        alpha=0.5,
    )
    ax.plot(xs_m, smoothed_WT_x_m, color="k", linewidth=1, linestyle="--")
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    colorbar = fig.colorbar(im, ax=ax, label="Soil type", aspect=10)
    colorbar.set_ticks(list(soil_to_int.values())[1:])
    colorbar.set_ticklabels(list(soil_to_int.keys())[1:])
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/soil-smoothed_zx.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### N -----------------------------------------------------------------------------------------
    if len(Ns) == 5:
        cmap = ListedColormap(["tab:blue", "tab:cyan", "tab:green", "tab:orange", "tab:red"])
        figsize = (0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M)
        cb_aspect = 10
        cb_loc = "right"
        cb_fontsize = 12
    else:
        cmap = "hot_r"
        figsize = (0.19 * INCHES_PER_M, 0.035 * INCHES_PER_M)
        cb_aspect = 51
        cb_loc = "bottom"
        cb_fontsize = 4

    N_int_zx = []
    for i, (N_z, thick_z_m) in enumerate(zip(N_zx.T, thick_zx_m.T, strict=True)):
        log = []
        for N, thick_m in zip(N_z, thick_z_m, strict=True):
            if ~np.isnan(N):
                log.extend([int(N)] * int(thick_m / dz_soil_m))
        N_int_zx.append(log)
    N_int_zx = pd.DataFrame(N_int_zx).to_numpy().T
    N_int_zx = N_int_zx[: int(abs(max_z_m) / dz_soil_m), :]

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    im = ax.pcolormesh(xs_m, zs_soil_m, N_int_zx, cmap=cmap, vmin=min(Ns), vmax=max(Ns))
    ax.plot(xs_m, smoothed_WT_x_m, color="k", linewidth=1, linestyle="--")
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    cb = fig.colorbar(im, ax=ax, label="N", aspect=cb_aspect, location=cb_loc)
    cb.set_ticks(Ns)
    cb.set_ticklabels(Ns, fontsize=cb_fontsize)
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/N_zx.png", bbox_inches="tight")

    # Same missing-depth handling as the soil section above.
    N_missing = np.isnan(N_int_zx)
    N_int_zx = np.where(N_missing, 0, N_int_zx)
    smoothed_N_int_zx = generic_filter(N_int_zx, mode_filter_count, size=(1, 3))
    smoothed_N_int_zx = generic_filter(smoothed_N_int_zx, mode_filter_count, size=(1, 3))
    N_int_zx = np.where(N_missing, np.nan, N_int_zx)
    smoothed_N_int_zx = np.where(N_missing, np.nan, smoothed_N_int_zx)

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    im = ax.pcolormesh(xs_m, zs_soil_m, smoothed_N_int_zx, cmap=cmap, vmin=min(Ns), vmax=max(Ns))
    ax.plot(xs_m, smoothed_WT_x_m, color="k", linewidth=1, linestyle="--")
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    cb = fig.colorbar(im, ax=ax, label="N", aspect=cb_aspect, location=cb_loc)
    cb.set_ticks(Ns)
    cb.set_ticklabels(Ns, fontsize=cb_fontsize)
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/N-smoothed_zx.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### h -----------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, h_zx_m, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    cb = fig.colorbar(im, ax=ax, label="${h}$ [m/s]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/h_zx.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### Sw ----------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, Sw_zx, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    cb = fig.colorbar(im, ax=ax, label="${Sw}$ [m/s]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/Sw_zx.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### Swe ---------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, Swe_zx, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    cb = fig.colorbar(im, ax=ax, label="${Swe}$ [m/s]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/Swe_zx.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### Kf ----------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, Kf_zx_pa, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    cb = fig.colorbar(im, ax=ax, label="${K_f}$ [m/s]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/Kf_zx.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### rhof --------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, rhof_zx_kg_per_m3, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    cb = fig.colorbar(im, ax=ax, label="${rho_f}$ [m/s]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/rhof_zx.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### rhob --------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, rhob_zx_kg_per_m3, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    cb = fig.colorbar(im, ax=ax, label="${rho_b}$ [m/s]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/rhob_zx.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### Km ----------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, Km_zx_pa / 1_000_000_000, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    cb = fig.colorbar(im, ax=ax, label="${K_m}$ [GPa]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/Km_zx.png", bbox_inches="tight")

    smoothed_Km_zx_pa = generic_filter(Km_zx_pa, mode_filter_mean, size=(3, 3))

    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, smoothed_Km_zx_pa / 1_000_000_000, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    ax.set_ylim([max_z_m, 0])
    cb = fig.colorbar(im, ax=ax, label="${K_m}$ [GPa]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/Km-smoothed_zx.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### mum ---------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, mum_zx_pa / 1_000_000_000, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    cb = fig.colorbar(im, ax=ax, label="${mu_m}$ [GPa]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/mum_zx.png", bbox_inches="tight")

    smoothed_mum_zx_pa = generic_filter(mum_zx_pa, mode_filter_mean, size=(3, 3))

    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, smoothed_mum_zx_pa / 1_000_000_000, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    ax.set_ylim([max_z_m, 0])
    cb = fig.colorbar(im, ax=ax, label="${mu_m}$ [GPa]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/mum-smoothed_zx.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### Vs ----------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, Vs_zx_m_per_s, cmap="terrain", vmin=200, vmax=600)
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    cb = fig.colorbar(im, ax=ax, label="${V_S}$ [m/s]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/Vs.png", bbox_inches="tight")

    smoothed_Vs_zx_m_per_s = generic_filter(Vs_zx_m_per_s, mode_filter_mean, size=(3, 3))

    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, smoothed_Vs_zx_m_per_s, cmap="terrain", vmin=200, vmax=600)
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    ax.set_ylim([max_z_m, 0])
    cb = fig.colorbar(im, ax=ax, label="${V_S}$ [m/s]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/Vs-smooth.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### Vp ----------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.025 * INCHES_PER_M), dpi=300)
    im = ax.pcolormesh(xs_m, zs_m, Vp_zx_m_per_s, cmap="terrain")
    ax.set_xlabel("Position [m]")
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Depth [m]")
    ax.set_ylim([max_z_m, 0])
    ax.tick_params(
        which="both",
        labelbottom=False,
        labeltop=True,
        labelleft=True,
        labelright=False,
        bottom=True,
        top=True,
        left=True,
        right=True,
    )
    cb = fig.colorbar(im, ax=ax, label="${V_P}$ [m/s]", aspect=10)
    cb.minorticks_on()
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/Vp.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    ### DISP --------------------------------------------------------------------------------------
    cmap = plt.get_cmap("nipy_spectral")
    colors = [cmap(i / (Vr_fx_m_per_s.shape[1] - 1)) for i in range(Vr_fx_m_per_s.shape[1])]

    fig, ax = plt.subplots(figsize=(0.19 * INCHES_PER_M, 0.06 * INCHES_PER_M), dpi=300)
    for i, Vr_f_m_per_s in enumerate(Vr_fx_m_per_s.T):
        ax.plot(fs_hz, Vr_f_m_per_s, color=colors[i])
    ax.set_ylim([100, 500])
    ax.set_xlim([fs_hz[0], fs_hz[-1]])
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("${V_R}$ [m/s]")
    ax.minorticks_on()
    fig.savefig(f"{paths.output}/{model_id}/{PROFILE}/Vr.png", bbox_inches="tight")
    ### -------------------------------------------------------------------------------------------

    plt.close("all")
