"""Grand_Est site figure: per-profile grid of observed vs. recomputed
dispersion curves (invert_qc.py's Vr_fx.txt against the raw field picks),
one subplot per xmid, annotated with RMS misfit.

Site-specific -- light cleanup only (folders.py/misc.py replaced by
config.py/_legacy_utils.py), not held to the same bar as the core
pipeline. Run from the repo root: python experiments/grand_est/plot_dispersion.py

Author : Jose CUNHA TEIXEIRA
License : SNCF Reseau, UMR 7619 METIS, Sorbonne Universite
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from _legacy_utils import resample_legacy as resamp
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
# What the model was trained on: its card (dz_soil/Ns/soils aren't needed here -- they were
# loaded but never used by this script even in the original).
card = SilexCard.load(paths.models / model_id / CARD_FILE)
min_frequency_hz = card.min_frequency_hz
max_frequency_hz = card.max_frequency_hz
min_velocity_m_per_s = card.min_velocity_m_per_s
max_velocity_m_per_s = card.max_velocity_m_per_s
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
    xs_m = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/xs.txt")
    x_min_m = np.min(xs_m)
    x_max_m = np.max(xs_m)

    fs_hz = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/fs.txt")

    Vr_fx_m_per_s = np.loadtxt(f"{paths.output}/{model_id}/{PROFILE}/Vr_fx.txt")
    ### -------------------------------------------------------------------------------------------

    ### FIELD DISPERSION DATA FILES ---------------------------------------------------------------
    PROFILE_NAME = PROFILE.split("/")[-1]

    files = os.listdir(f"{paths.input}/real_data/{PROFILE}/")
    files = sorted(files, key=lambda x: float(x.split("_")[0]))

    xmids_m = [float(x.split("_")[0]) for x in files]
    xmids_m = sorted(xmids_m)

    if not os.path.exists(f"{paths.output}/{model_id}/{PROFILE}/"):
        os.makedirs(f"{paths.output}/{model_id}/{PROFILE}/")
    ### -------------------------------------------------------------------------------------------

    ### DISP --------------------------------------------------------------------------------------
    num_plots = len(xmids_m)
    subplot_width = int(np.ceil(np.sqrt(num_plots)))
    subplot_height = int(np.ceil(num_plots / subplot_width))
    fig, ax = plt.subplots(
        subplot_height, subplot_width, figsize=(0.19 * INCHES_PER_M, 0.19 * INCHES_PER_M), dpi=600
    )
    plt_line = 0
    plt_col = 0

    for Vr_f_m_per_s, file, xmid_m in zip(Vr_fx_m_per_s.T, files, xmids_m, strict=True):
        db = np.loadtxt(f"{paths.input}/real_data/{PROFILE}/{file}")

        fs_obs_raw_hz, Vr_obs_raw_m_per_s = db[:, 0], db[:, 1]

        wl = (
            len(Vr_obs_raw_m_per_s) / 4 + 1
            if (len(Vr_obs_raw_m_per_s) / 4) % 2 == 0
            else len(Vr_obs_raw_m_per_s) / 4
        )
        Vr_obs_raw_m_per_s = savgol_filter(
            Vr_obs_raw_m_per_s, window_length=wl, polyorder=2, mode="nearest"
        )

        axis_resamp_hz = np.arange(min_frequency_hz, max_frequency_hz + 1, 1)
        fs_obs_comp_hz, Vr_obs_comp_m_per_s = resamp(
            fs_obs_raw_hz, Vr_obs_raw_m_per_s, axis_resamp=axis_resamp_hz, type="frequency"
        )
        rms_m_per_s = np.sqrt(np.mean((Vr_obs_comp_m_per_s - Vr_f_m_per_s) ** 2))
        nrms = rms_m_per_s / (np.max(Vr_obs_comp_m_per_s) - np.min(Vr_obs_comp_m_per_s))

        ax[plt_line, plt_col].plot(
            fs_obs_raw_hz, Vr_obs_raw_m_per_s, linestyle="dotted", color="black", linewidth=1
        )
        ax[plt_line, plt_col].plot(fs_obs_comp_hz, Vr_obs_comp_m_per_s, color="black", linewidth=1)
        ax[plt_line, plt_col].plot(fs_hz, Vr_f_m_per_s, color="blue", linestyle="--", linewidth=1)
        ax[plt_line, plt_col].set_ylim([200, 400])
        ax[plt_line, plt_col].set_xlim([5, 50])
        ax[plt_line, plt_col].set_xticks([10, 30, 50])
        ax[plt_line, plt_col].set_title(
            f"x={xmid_m:.0f} m\nRMS={rms_m_per_s:.0f} m/s",
            fontsize=5,
            y=0.65,
            loc="right",
            color=(0, 0, 0, 0.5),
        )

        if plt_line == subplot_height - 1:
            if plt_col == 0:
                ax[plt_line, plt_col].tick_params(
                    top=True,
                    labeltop=False,
                    bottom=True,
                    labelbottom=True,
                    left=True,
                    labelleft=True,
                    right=False,
                    labelright=False,
                )
                ax[plt_line, plt_col].set_xlabel("Frequency\n[Hz]")
                ax[plt_line, plt_col].set_ylabel("${V_R}$ [m/s]")
            else:
                ax[plt_line, plt_col].tick_params(
                    top=True,
                    labeltop=False,
                    bottom=True,
                    labelbottom=True,
                    left=True,
                    labelleft=False,
                    right=True,
                    labelright=False,
                )
                ax[plt_line, plt_col].set_xlabel("Frequency [Hz]")
                ax[plt_line, plt_col].set_ylabel("")
        else:
            if plt_col == 0:
                ax[plt_line, plt_col].tick_params(
                    top=True,
                    labeltop=False,
                    bottom=True,
                    labelbottom=False,
                    left=True,
                    labelleft=True,
                    right=True,
                    labelright=False,
                )
                ax[plt_line, plt_col].set_xlabel("")
                ax[plt_line, plt_col].set_ylabel("${V_R}$ [m/s]")
            else:
                ax[plt_line, plt_col].tick_params(
                    top=True,
                    labeltop=False,
                    bottom=True,
                    labelbottom=False,
                    left=True,
                    labelleft=False,
                    right=True,
                    labelright=False,
                )
                ax[plt_line, plt_col].set_xlabel("")
                ax[plt_line, plt_col].set_ylabel("")

        if plt_col == subplot_width - 1:
            plt_line += 1
            plt_col = 0
        else:
            plt_col += 1
    ### -------------------------------------------------------------------------------------------

    while plt_col < subplot_width and plt_line < subplot_height:
        ax[plt_line, plt_col].axis("off")
        plt_col += 1
    fig.legend(
        [
            "Observed not used as input",
            "Observed used as input",
            "Recomputed from inferred outputs",
        ],
        loc="lower center",
    )
    p = PROFILE.replace("/", "_")
    fig.savefig(
        f"{paths.output}/{model_id}/{PROFILE}/DCs-comp.svg", bbox_inches="tight", transparent=True
    )
    plt.close("all")
