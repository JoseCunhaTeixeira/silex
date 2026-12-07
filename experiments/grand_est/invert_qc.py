"""Grand_Est site QC pipeline: run the trained model on real field
dispersion curves, then sigpipe's rock physics and dispersion forward re-model
the decoded soil profile to check how well it reproduces the observed curve
(RMS/NRMS), writing per-profile depth sections (soil, N, WT, h, Sw, Swe,
mus, Ks, rhos, nus, Kf, rhof, rhob, Km, mum, Vp, Vs, Vr) that
plot_inversion.py/plot_dispersion.py/plot_WT.py/print_rms.py read.

Was run_invertion.py. The AI-inference call itself is genuinely general
infrastructure and already lives in sigpipe's silex.py (SilexModel) for
production use -- this script's remaining job is Grand_Est-specific
rock-physics QC, so it stays here rather than in the core silex package,
light cleanup only (not held to the same bar). Concrete fixes made while
porting: the checkpoint is loaded via silex.checkpoint.load_checkpoint +
silex.decoding.decode instead of unpickling a `Transformer` instance
(pickle.load can't deserialize that class any more -- it doesn't exist in
this codebase; a checkpoint saved by scripts/2_train.py or migrated with
sigpipe's experiments/silex/export_legacy_model.py is required now); a missing `rhob_z =
rhob_z[::factor]` (every other per-depth array on either side of it in
the original was resliced, this one silently wasn't) and a bare `sys.exit`
(no parens -- a no-op, not an exit) are fixed; the TensorFlow-specific
"run on CPUs" block is dropped (this repo runs on a torch backend, and
TensorFlow isn't a dependency here at all -- see silex/__init__.py).

Later moved (alongside generation.py) onto sigpipe's rock physics and
dispersion forward (rock_physics, mode_curve of its elastic column): the fundamental Rayleigh
mode, by sigpipe-core's surf96, with no binary on PATH.

Run from the repo root: python experiments/grand_est/invert_qc.py

Author : Jose CUNHA TEIXEIRA
License : SNCF Reseau, UMR 7619 METIS, Sorbonne Universite
"""

import json
import sys

import numpy as np
import pandas as pd
from _legacy_utils import resample_legacy as resamp
from scipy.signal import savgol_filter
from sigpipe.algorithms.forward.dispersion import mode_curve
from sigpipe.algorithms.forward.rock_physics import elastic, rock_physics
from sigpipe.algorithms.inversion.petro.silex_catalog import text_column
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.petro_model import PetroModel, SoilType
from sigpipe.objects.rock_physics import RockPhysics
from tqdm import tqdm

from silex.checkpoint import load_checkpoint
from silex.config import Paths
from silex.decoding import decode

cm = 1 / 2.54


### PARAMS ----------------------------------------------------------------------------------------
paths = Paths.from_env()
model_id = "[202407170928]"
site = "Grand_Est"
dx = 3  # Distance between the dispersion curves [m]
### -----------------------------------------------------------------------------------------------


### LOAD MODEL ------------------------------------------------------------------------------------
print(f"\nLoading checkpoint: {paths.models}/{model_id}")
model, checkpoint_params, vocab = load_checkpoint(paths.models / model_id)
### -----------------------------------------------------------------------------------------------


### PROFILES TO INVERT ----------------------------------------------------------------------------
dates = [p.name for p in (paths.input / "real_data" / site).iterdir()]
dates = sorted(dates)
profiles = []
for date in dates:
    year, month, day = date.split("-")
    if year in ["2022", "2023"] and month in ["07"]:  ### <- Change this line to select the desired dates
        list_profiles = [p.name for p in (paths.input / "real_data" / site / date).iterdir()]
        list_profiles = sorted(list_profiles)
        profiles += [f"{site}/{date}/{profile}" for profile in list_profiles]
dxs = [dx] * len(profiles)
### -----------------------------------------------------------------------------------------------


### FORMATS ---------------------------------------------------------------------------------------
min_freq = checkpoint_params.min_freq
max_freq = checkpoint_params.max_freq
min_vel = checkpoint_params.min_vel
max_vel = checkpoint_params.max_vel
N_freqs = checkpoint_params.n_freqs
print(f"\n{min_freq = }, {max_freq = }, {min_vel = }, {max_vel = }")

word_to_index = vocab.word_to_index
index_to_word = vocab.index_to_word
len_output_seq = checkpoint_params.output_seq_length
start_id = word_to_index["[START]"]
end_id = word_to_index["[END]"]
pad_id = word_to_index["[PAD]"]

# Generation-time params (rock physics, substratum), not part of checkpoint.py's
# trimmed inference-only format -- read from the training data's own
# params.json instead (produced by generation.py's save_dataset).
with (paths.input / "training_data" / site / "params.json").open() as f:
    data_params = json.load(f)

# Under layers -- params.json stores these in GPDC-format string form;
# read once here, loop-invariant across all profiles/files below.
under = text_column(data_params["under_layers"])

# Geometry and discretisation of the medium
dz_origin = data_params["dz"]  # Depth sample interval [m]
dz = dz_origin
### -----------------------------------------------------------------------------------------------


### ROCK PHYSICS CONSTANTS ------------------------------------------------------------------------
# sigpipe's (Solazzi et al. 2021), in SI units: the grains' and fluids' moduli and densities, the
# gravity, and the effective pressure with suction.
constants = RockPhysics()
### -----------------------------------------------------------------------------------------------


### SEISMIC CONSTANTS -----------------------------------------------------------------------------
# The fundamental Rayleigh mode, at the checkpoint's frequencies
d_freq = (max_freq - min_freq) / (N_freqs - 1)  # [Hz]
fs = min_freq + d_freq * np.arange(N_freqs)
### -----------------------------------------------------------------------------------------------


for profile, _dx in tqdm(zip(profiles, dxs, strict=True), total=len(profiles), desc="Profiles", colour="green"):
    ### FIELD DISPERSION DATA FILES ---------------------------------------------------------------
    PROFILE_NAME = profile.split("/")[-1]

    files: list[str] = [p.name for p in (paths.input / "real_data" / profile).iterdir()]
    files = sorted(files, key=lambda x: float(x.split("_")[0]))

    xmids = [float(x.split("_")[0]) for x in files]
    xmids = sorted(xmids)

    (paths.output / model_id / profile).mkdir(parents=True, exist_ok=True)
    ### -------------------------------------------------------------------------------------------

    ### INVERSION ---------------------------------------------------------------------------------
    z_zx = []

    soil_zx = []
    thick_zx = []
    N_zx = []
    WT_x = []

    h_zx = []
    Sw_zx = []
    Swe_zx = []

    mus_zx = []
    Ks_zx = []
    rhos_zx = []
    nus_zx = []

    Kf_zx = []
    rhof_zx = []
    rhob_zx = []

    Km_zx = []
    mum_zx = []

    Vs_zx = []
    Vp_zx = []
    disp_db = []

    rms_x = []

    for file in tqdm(files, total=len(files), leave=False, desc="Xmids"):
        computed = False
        if dz != dz_origin:
            dz = dz_origin
            print(f"INFO : dz reset at {dz_origin}\n")

        while computed is False:
            ### OBSERVED DATA -------------------------------------------------------------------------
            db = np.loadtxt(f"{paths.input}/real_data/{profile}/{file}")
            fs_obs_raw, Vr_obs_raw = db[:, 0], db[:, 1]

            wl = len(Vr_obs_raw) / 4 + 1 if (len(Vr_obs_raw) / 4) % 2 == 0 else len(Vr_obs_raw) / 4
            Vr_obs_raw = np.asarray(
                savgol_filter(Vr_obs_raw, window_length=wl, polyorder=2, mode="nearest"), dtype=np.float64
            )

            axis_resamp = np.arange(min_freq, max_freq + 1, 1)
            fs_obs, Vr_obs = resamp(fs_obs_raw, Vr_obs_raw, axis_resamp=axis_resamp, type="frequency")

            Vr_obs_comp = np.copy(Vr_obs)

            Vr_obs = (Vr_obs - min_vel) / (max_vel - min_vel)

            Vr_obs = Vr_obs.reshape(1, Vr_obs.shape[0], 1).astype(np.float32)
            ### ---------------------------------------------------------------------------------------

            ### INFERENCE -----------------------------------------------------------------------------
            input_seq = Vr_obs

            decoded_ids = decode(
                model, input_seq, vocab.forbidden_tokens, start_id, end_id, pad_id, len_output_seq
            )

            decoded_GM = [index_to_word[idx] for idx in decoded_ids]

            soil_types = decoded_GM[3::6]
            soil_types = [soil for soil in soil_types if soil not in ["[PAD]", "[END]"]]

            GM_thicknesses = decoded_GM[5::6]
            GM_thicknesses = [float(thickness) for thickness in GM_thicknesses if thickness not in ["[PAD]", "[END]"]]

            Ns = decoded_GM[7::6]
            Ns = [float(N) for N in Ns if N not in ["[PAD]", "[END]"]]

            WT = float(decoded_GM[1])

            frac = 0.3

            for soil in soil_types:
                if soil not in data_params["soils"]:
                    print("Error: Soil type not in soil vocabulary.")
                    sys.exit()
            ### ---------------------------------------------------------------------------------------

            #### ROCK PHYSICS + SEISMIC FWD MODELING -------------------------------------------------
            petro_model = PetroModel(
                position=Coordinate(x=0.0, y=0.0, z=0.0),  # its profile alone: at the origin
                thicknesses=np.asarray(GM_thicknesses, dtype=np.float64),
                soils=tuple(SoilType(soil) for soil in soil_types),
                coordination_numbers=np.asarray(Ns, dtype=np.float64),
                non_slipping_fractions=np.full(len(soil_types), frac),
                water_table_depth=WT,
                substratum=under,
            )
            column = rock_physics(petro_model, depth_step=dz, constants=constants)

            curve = mode_curve(
                elastic(petro_model, depth_step=dz, constants=constants),
                fs,
                wave_type="rayleigh",
                velocity_type="phase",
                mode=0,
            )
            if curve is not None and curve.frequencies.size == np.size(fs):
                dispersion_data = [np.column_stack((curve.frequencies, curve.velocities))]
            else:
                print("\nERROR during dispersion computation: the fundamental mode not resolved at every frequency")
                print("Used parameters:")
                print(f"{soil_types = }")
                print(f"{GM_thicknesses = }")
                print(f"{Ns = }")
                print(f"{frac = }")
                print(f"{WT = }")
                print(f"{dz = }\n")
                dz /= 10
                print(f"INFO : dz reduced at {dz}\n")
                if dz > 0.001:
                    continue
                dispersion_data = disp_db[-1]
                rms = rms_x[-1]

            computed = True

            rms = np.sqrt(np.mean((Vr_obs_comp - dispersion_data[0][:, 1]) ** 2))
            nrms = rms / (np.max(Vr_obs_comp) - np.min(Vr_obs_comp))

            factor = int(dz_origin / dz)
            zs = -column.depths[::factor]  # elevations under the ground
            h_z = column.pressure_heads[::factor]
            Sw_z = column.saturations[::factor]
            Swe_z = column.effective_saturations[::factor]
            mus_z = column.grain_shear_moduli
            Ks_z = column.grain_bulk_moduli
            rhos_z = column.grain_densities
            nus_z = column.grain_poisson_ratios
            Kf_z = column.fluid_bulk_moduli[::factor]
            rhof_z = column.fluid_densities[::factor]
            rhob_z = column.bulk_densities[::factor]
            Km_z = column.frame_bulk_moduli[::factor]
            mum_z = column.frame_shear_moduli[::factor]
            Vp_z = column.compressional_velocities[::factor]
            Vs_z = column.shear_velocities[::factor]

            thick_zx.append(GM_thicknesses)
            soil_zx.append(soil_types)
            WT_x.append(WT)
            N_zx.append(Ns)
            z_zx.append(zs)
            h_zx.append(h_z)
            Sw_zx.append(Sw_z)
            Swe_zx.append(Swe_z)
            mus_zx.append(mus_z)
            Ks_zx.append(Ks_z)
            rhos_zx.append(rhos_z)
            nus_zx.append(nus_z)
            Kf_zx.append(Kf_z)
            rhof_zx.append(rhof_z)
            rhob_zx.append(rhob_z)
            Km_zx.append(Km_z)
            mum_zx.append(mum_z)
            Vp_zx.append(Vp_z)
            Vs_zx.append(Vs_z)
            disp_db.append(dispersion_data)
            rms_x.append(rms)
            ### ---------------------------------------------------------------------------------------

    ### SAVE DATA ---------------------------------------------------------------------------------
    z_zx = pd.DataFrame(z_zx).to_numpy().T
    xmids = np.array(xmids)
    xs = xmids

    soil_zx = pd.DataFrame(soil_zx).to_numpy().T
    if soil_zx.shape[0] < 4:
        soil_zx = np.pad(soil_zx, ((0, 4 - soil_zx.shape[0]), (0, 0)), "constant", constant_values="None")
    thick_zx = pd.DataFrame(thick_zx).to_numpy().T
    if thick_zx.shape[0] < 4:
        thick_zx = np.pad(thick_zx, ((0, 4 - thick_zx.shape[0]), (0, 0)), "constant", constant_values=np.nan)
    N_zx = pd.DataFrame(N_zx).to_numpy().T
    if N_zx.shape[0] < 4:
        N_zx = np.pad(N_zx, ((0, 4 - N_zx.shape[0]), (0, 0)), "constant", constant_values=np.nan)
    WT_x = np.array(WT_x)

    h_zx = pd.DataFrame(h_zx).to_numpy().T
    Sw_zx = pd.DataFrame(Sw_zx).to_numpy().T
    Swe_zx = pd.DataFrame(Swe_zx).to_numpy().T

    mus_zx = pd.DataFrame(mus_zx).to_numpy().T
    if mus_zx.shape[0] < 4:
        mus_zx = np.pad(mus_zx, ((0, 4 - mus_zx.shape[0]), (0, 0)), "constant", constant_values=np.nan)
    Ks_zx = pd.DataFrame(Ks_zx).to_numpy().T
    if Ks_zx.shape[0] < 4:
        Ks_zx = np.pad(Ks_zx, ((0, 4 - Ks_zx.shape[0]), (0, 0)), "constant", constant_values=np.nan)
    rhos_zx = pd.DataFrame(rhos_zx).to_numpy().T
    if rhos_zx.shape[0] < 4:
        rhos_zx = np.pad(rhos_zx, ((0, 4 - rhos_zx.shape[0]), (0, 0)), "constant", constant_values=np.nan)
    nus_zx = pd.DataFrame(nus_zx).to_numpy().T
    if nus_zx.shape[0] < 4:
        nus_zx = np.pad(nus_zx, ((0, 4 - nus_zx.shape[0]), (0, 0)), "constant", constant_values=np.nan)

    Kf_zx = pd.DataFrame(Kf_zx).to_numpy().T
    rhof_zx = pd.DataFrame(rhof_zx).to_numpy().T
    rhob_zx = pd.DataFrame(rhob_zx).to_numpy().T

    Km_zx = pd.DataFrame(Km_zx).to_numpy().T
    mum_zx = pd.DataFrame(mum_zx).to_numpy().T

    Vs_zx = pd.DataFrame(Vs_zx).to_numpy().T
    Vp_zx = pd.DataFrame(Vp_zx).to_numpy().T
    disp_db = pd.DataFrame(disp_db).to_numpy()

    # zs
    np.savetxt(f"{paths.output}/{model_id}/{profile}/z_zx.txt", z_zx, fmt="%.2f")

    # max_depth
    with (paths.output / model_id / profile / "max_z.txt").open("w") as f:
        f.write(f"{-data_params['max_depth']}")

    # xs
    np.savetxt(f"{paths.output}/{model_id}/{profile}/xs.txt", xs.reshape(1, len(xs)), fmt="%.3f")

    # xmids
    np.savetxt(f"{paths.output}/{model_id}/{profile}/xmids.txt", xmids.reshape(1, len(xmids)), fmt="%.3f")

    # freqs
    np.savetxt(f"{paths.output}/{model_id}/{profile}/fs.txt", disp_db[0][0][:, 0], fmt="%.2f")

    # GMs
    np.savetxt(f"{paths.output}/{model_id}/{profile}/soil_zx.txt", soil_zx, fmt="%s")

    # thicks
    np.savetxt(f"{paths.output}/{model_id}/{profile}/thick_zx.txt", thick_zx, fmt="%.2f")

    # Ns
    np.savetxt(f"{paths.output}/{model_id}/{profile}/N_zx.txt", N_zx, fmt="%.2f")

    # WT
    np.savetxt(f"{paths.output}/{model_id}/{profile}/WT_x.txt", WT_x, fmt="%.2f")

    # h
    np.savetxt(f"{paths.output}/{model_id}/{profile}/h_zx.txt", h_zx, fmt="%.2f")

    # Sw
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Sw_zx.txt", Sw_zx, fmt="%.2f")

    # Swe
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Swe_zx.txt", Swe_zx, fmt="%.2f")

    # mus
    np.savetxt(f"{paths.output}/{model_id}/{profile}/mus_zx.txt", mus_zx, fmt="%.2f")

    # Ks
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Ks_zx.txt", Ks_zx, fmt="%.2f")

    # rhos
    np.savetxt(f"{paths.output}/{model_id}/{profile}/rhos_zx.txt", rhos_zx, fmt="%.2f")

    # nus
    np.savetxt(f"{paths.output}/{model_id}/{profile}/nus_zx.txt", nus_zx, fmt="%.2f")

    # Kf
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Kf_zx.txt", Kf_zx, fmt="%.2f")

    # rhof
    np.savetxt(f"{paths.output}/{model_id}/{profile}/rhof_zx.txt", rhof_zx, fmt="%.2f")

    # rhob
    np.savetxt(f"{paths.output}/{model_id}/{profile}/rhob_zx.txt", rhob_zx, fmt="%.2f")

    # Km
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Km_zx.txt", Km_zx, fmt="%.2f")

    # mum
    np.savetxt(f"{paths.output}/{model_id}/{profile}/mum_zx.txt", mum_zx, fmt="%.2f")

    # Vs
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Vs_zx.txt", Vs_zx, fmt="%.2f")

    # Vp
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Vp_zx.txt", Vp_zx, fmt="%.2f")

    # disp
    Vr_fx = []
    for disp in disp_db:
        Vr_fx.append(disp[0][:, 1])
    Vr_fx = np.array(Vr_fx).T
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Vr_fx.txt", Vr_fx, fmt="%.2f")
    ### -------------------------------------------------------------------------------------------

    ### RMS ---------------------------------------------------------------------------------------
    with (paths.output / model_id / profile / "DCs-rms.txt").open("w") as f:
        f.write(f"Model ID: {model_id}\n\n")
        f.write(f"Profile: {profile}\n\n")
        f.write("Average root mean square error on the dispersion curves\n\n")
        f.write(f"RMS: {np.mean(rms_x)} m/s\n")
        f.write(f"NRMS: {np.mean(rms_x) / (np.nanmax(Vr_fx) - np.nanmin(Vr_fx)) * 100} %\n")
    ### -------------------------------------------------------------------------------------------
