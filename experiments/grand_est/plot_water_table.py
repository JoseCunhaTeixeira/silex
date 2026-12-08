"""Grand_Est site figure: observed piezometer levels vs. inferred water
table (from invert_qc.py's WT_x.txt outputs) alongside rainfall, smoothed
in time and across profile positions.

Site-specific (hardcoded piezometer files, profile names, date range) --
light cleanup only (folders.py/misc.py replaced by config.py, a dead
commented-out 3D plotting block removed), not held to the same bar as the
core pipeline. Run from the repo root: python experiments/grand_est/plot_water_table.py

Author : Jose CUNHA TEIXEIRA
License : SNCF Reseau, UMR 7619 METIS, Sorbonne Universite
"""

import csv
import datetime
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from silex.config import Paths

plt.rcParams.update({"font.size": 12})
INCHES_PER_M = 1 / 0.0254


### PARAMS ----------------------------------------------------------------------------------------
paths = Paths.from_env()
model_id = "[202407170928]"
site = "Grand_Est"
### -----------------------------------------------------------------------------------------------


### DAYS ------------------------------------------------------------------------------------------
date_start = datetime.datetime.strptime("2020-09-04 00:00:00", "%Y-%m-%d %H:%M:%S")
date_end = datetime.datetime.strptime("2023-09-03 00:00:00", "%Y-%m-%d %H:%M:%S")
days = []
day = datetime.timedelta(days=1)
date = date_start
i = 0
while date <= date_end:
    days.append(date)
    date += day
    i += 1
days = np.array(days)
N_samples = len(days)

print(f"\nFrom {date_start} to {date_end} -> {N_samples} days")
### -----------------------------------------------------------------------------------------------


### LOAD WATER TABLE DATA -------------------------------------------------------------------------
PZ1_m = np.full((N_samples), np.nan)
file_path = f"{paths.input}/water_table/{site}/PZ1.csv"
with open(file_path, newline="") as csvfile:
    spamreader = csv.reader(csvfile, delimiter=",", quotechar="|")
    for row in spamreader:
        if row[0] != "" and row[1] != "":
            date = datetime.datetime.strptime(f"{row[0]}", "%Y-%m-%d %H:%M:%S")
            if (
                date >= date_start
                and date <= date_end
                and date.hour == 0
                and date.minute == 0
                and date.second == 0
            ):
                i = np.where(days == date)[0][0] - 2
                PZ1_m[i] = float(row[1])
PZ1_m = abs(PZ1_m)

PZ2_m = np.full((N_samples), np.nan)
file_path = f"{paths.input}/water_table/{site}/PZ2.csv"
with open(file_path, newline="") as csvfile:
    spamreader = csv.reader(csvfile, delimiter=",", quotechar="|")
    for row in spamreader:
        if row[0] != "" and row[1] != "":
            date = datetime.datetime.strptime(f"{row[0]}", "%Y-%m-%d %H:%M:%S")
            if (
                date >= date_start
                and date <= date_end
                and date.hour == 0
                and date.minute == 0
                and date.second == 0
            ):
                i = np.where(days == date)[0][0]
                PZ2_m[i] = float(row[1])
PZ2_m = abs(PZ2_m)


pluvio_m = np.zeros((len(days)))
file_path = f"{paths.input}/rain/{site}/rain.csv"
with open(file_path, newline="") as csvfile:
    spamreader = csv.reader(csvfile, delimiter=",", quotechar="|")
    for row in spamreader:
        if row[0] != "" and row[1] != "":
            date = datetime.datetime.strptime(row[0], "%d/%m/%Y %H:%M:%S")
            if "00:00:00" in row[0] and date >= date_start and date <= date_end:
                i = np.where(days == date)[0][0]
                pluvio_m[i] = float(row[2]) / 1_000  # the file's rainfall is in mm
### -----------------------------------------------------------------------------------------------


### -----------------------------------------------------------------------------------------------
if not os.path.exists(f"{paths.output}/{model_id}/{site}/"):
    print(f"\033[1;31mERROR: Model {model_id} has no inversion data for site {site}.\033[0m")
    sys.exit()

if not os.path.exists(f"{paths.output}/{model_id}/{site}/results/water_table/"):
    os.makedirs(f"{paths.output}/{model_id}/{site}/results/water_table/")
### -----------------------------------------------------------------------------------------------


### -----------------------------------------------------------------------------------------------
dates = sorted(os.listdir(f"{paths.output}/{model_id}/{site}"))
if "results" in dates:
    dates.remove("results")


profiles = ["P1", "P2", "P3", "P4", "P5"]

xs_m = np.loadtxt(f"{paths.output}/{model_id}/{site}/{dates[-1]}/P1/xs.txt")
ys_m = np.arange(0, 23.75, 4.75)


piezo_db_m = np.full((len(days), len(profiles), len(xs_m)), np.nan)

start = None
for date in dates:
    day = datetime.datetime.strptime(date, "%Y-%m-%d")
    if day in days:
        i_date = np.where(days == day)[0][0]
        if start is None:
            start = i_date
        piezo_db_m[i_date, 0, :] = np.loadtxt(
            f"{paths.output}/{model_id}/{site}/{date}/P1/WT_x.txt"
        )
        piezo_db_m[i_date, 1, :] = np.loadtxt(
            f"{paths.output}/{model_id}/{site}/{date}/P2/WT_x.txt"
        )
        piezo_db_m[i_date, 2, :] = np.loadtxt(
            f"{paths.output}/{model_id}/{site}/{date}/P3/WT_x.txt"
        )
        piezo_db_m[i_date, 3, :] = np.loadtxt(
            f"{paths.output}/{model_id}/{site}/{date}/P4/WT_x.txt"
        )
        piezo_db_m[i_date, 4, :] = np.loadtxt(
            f"{paths.output}/{model_id}/{site}/{date}/P5/WT_x.txt"
        )
end = i_date


tmp_m = piezo_db_m[start : end + 1, :, :]
nans = np.isnan(tmp_m)

# Interpolate NaN values
for y in range(len(profiles)):
    for x in range(len(xs_m)):
        if np.any(nans[:, y, x]):
            df = pd.DataFrame({"days": days, "values": tmp_m[:, y, x]})
            df["values"] = df["values"].interpolate(method="linear")
            tmp_m[:, y, x] = df["values"].values


# Temporal smoothing
if (len(tmp_m[:, 0, 0]) / 8) % 2 == 0:
    wl = len(tmp_m[:, 0, 0]) / 8 + 1
else:
    wl = len(tmp_m[:, 0, 0]) / 8
for y in range(len(profiles)):
    for x in range(len(xs_m)):
        tmp_m[:, y, x] = savgol_filter(
            tmp_m[:, y, x], window_length=wl, polyorder=2, mode="nearest"
        )


# Spatial smoothing over x
if (len(xs_m) / 4) % 2 == 0:
    wl = len(xs_m) / 4 + 1
else:
    wl = len(xs_m) / 4
for i_date in range(len(days)):
    for y in range(len(profiles)):
        tmp_m[i_date, y, :] = savgol_filter(
            tmp_m[i_date, y, :], window_length=wl, polyorder=2, mode="nearest"
        )

tmp_m[nans] = np.nan
piezo_db_m[start : end + 1, :, :] = tmp_m


ticks = [day for day in days if day.day == 1]
labels = [tick.strftime("%Y") if tick.month == 7 else "" for tick in ticks]

plt.rcParams.update({"font.size": 8})

fig2, ax2 = plt.subplots(3, 1, figsize=(0.121 * INCHES_PER_M, 0.08 * INCHES_PER_M), dpi=600)

wd = 45
pluvio_smooth_m = np.zeros((len(pluvio_m)))
for i in range(wd // 2, len(pluvio_m) - wd // 2):
    pluvio_smooth_m[i] = np.nanmean(pluvio_m[i - wd // 2 : i + wd // 2])

ax2[2].vlines(
    [
        datetime.datetime.strptime("2021-01-01", "%Y-%m-%d"),
        datetime.datetime.strptime("2022-01-01", "%Y-%m-%d"),
        datetime.datetime.strptime("2023-01-01", "%Y-%m-%d"),
    ],
    0,
    50,
    colors="grey",
    linewidth=1,
    linestyle="--",
)
ax2[2].bar(days, pluvio_m * 1_000, color="grey", width=1.2)
ax2[2].plot(days, pluvio_smooth_m * 1_000, color="black", linewidth=1.2)
ax2[2].set_ylim([0, 20])
ax2[2].set_xticks(ticks)
ax2[2].set_xticklabels(list(labels), ha="center")
ax2[2].set_xlabel("Time")
ax2[2].set_ylabel("Rainfall [mm]")
ax2[2].tick_params(
    top=True,
    labeltop=False,
    bottom=True,
    labelbottom=True,
    left=True,
    labelleft=True,
    right=True,
    labelright=False,
)
ax2[2].grid(lw=0.2)

ax2[0].vlines(
    [
        datetime.datetime.strptime("2021-01-01", "%Y-%m-%d"),
        datetime.datetime.strptime("2022-01-01", "%Y-%m-%d"),
        datetime.datetime.strptime("2023-01-01", "%Y-%m-%d"),
    ],
    -5,
    -1,
    colors="grey",
    linewidth=1,
    linestyle="--",
)
ax2[0].plot(days, -PZ1_m, color="royalblue", linewidth=0.9)
ax2[0].plot(
    days,
    -piezo_db_m[:, 0, np.where(xs_m == 63.0)[0][0]],
    color="orange",
    linewidth=1.2,
    markersize=3,
)
ax2[0].set_ylim([-4, -1])
ax2[0].set_xticks(ticks)
ax2[0].set_xticklabels(list(labels), ha="center")
ax2[0].set_yticks([-1, -2, -3, -4])
ax2[0].set_xlabel("")
ax2[0].set_ylabel("WT level [m]")
ax2[0].tick_params(
    top=True,
    labeltop=False,
    bottom=True,
    labelbottom=False,
    left=True,
    labelleft=True,
    right=True,
    labelright=False,
)
ax2[0].grid(lw=0.2)

ax2[1].vlines(
    [
        datetime.datetime.strptime("2021-01-01", "%Y-%m-%d"),
        datetime.datetime.strptime("2022-01-01", "%Y-%m-%d"),
        datetime.datetime.strptime("2023-01-01", "%Y-%m-%d"),
    ],
    -5,
    -1,
    colors="grey",
    linewidth=1,
    linestyle="--",
)
ax2[1].plot(days, -PZ2_m, color="royalblue", linewidth=0.9)
ax2[1].plot(
    days,
    -piezo_db_m[:, 3, np.where(xs_m == 90.0)[0][0]],
    color="orange",
    linewidth=1.2,
    markersize=3,
)
ax2[1].set_ylim([-4, -1])
ax2[1].set_xticks(ticks)
ax2[1].set_xticklabels(list(labels), ha="center")
ax2[1].set_yticks([-1, -2, -3, -4])
ax2[1].set_xlabel("")
ax2[1].set_ylabel("WT level [m]")
ax2[1].tick_params(
    top=True,
    labeltop=False,
    bottom=True,
    labelbottom=False,
    left=True,
    labelleft=True,
    right=True,
    labelright=False,
)
ax2[1].grid(lw=0.2)

fig2.savefig(
    f"{paths.output}/{model_id}/{site}/results/water_table/PZ1_PZ2.svg",
    dpi=600,
    bbox_inches="tight",
)
