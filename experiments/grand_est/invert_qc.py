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
porting: the model is loaded as sigpipe's SilexModel and decoded by it
instead of unpickling a `Transformer` instance (pickle.load can't
deserialize that class any more -- it doesn't exist in this codebase); its
card's generation gives the substratum, the depth step, the rock physics and
the soils its training used; a missing `rhob_z_kg_per_m3 =
rhob_z_kg_per_m3[::factor]` (every other per-depth array on either side of it in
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

import sys

import numpy as np
import pandas as pd
from _legacy_utils import resample_legacy as resamp
from scipy.signal import savgol_filter
from sigpipe.algorithms.forward.dispersion.seismic import mode_curve
from sigpipe.algorithms.grounds.rock_physics import elastic_column, rock_physics
from sigpipe.algorithms.inversion.dispersion.petro.silex import SilexModel
from sigpipe.objects.coordinate import Coordinate
from sigpipe.objects.grounds.petro_model import PetroModel, SoilType
from tqdm import tqdm

from silex.config import Paths

### PARAMS ----------------------------------------------------------------------------------------
paths = Paths.from_env()
model_id = "[202407170928]"
site = "Grand_Est"
dx_m = 3  # Distance between the dispersion curves [m]
### -----------------------------------------------------------------------------------------------


### LOAD MODEL ------------------------------------------------------------------------------------
print(f"\nLoading model: {paths.models}/{model_id}")
model = SilexModel.load(paths.models / model_id)
card = model.card
generation = card.generation  # how its training's columns were drawn and their curves computed
### -----------------------------------------------------------------------------------------------


### PROFILES TO INVERT ----------------------------------------------------------------------------
dates = [p.name for p in (paths.input / "real_data" / site).iterdir()]
dates = sorted(dates)
profiles = []
for date in dates:
    year, month, day = date.split("-")
    if year in ["2022", "2023"] and month in [
        "07"
    ]:  ### <- Change this line to select the desired dates
        list_profiles = [p.name for p in (paths.input / "real_data" / site / date).iterdir()]
        list_profiles = sorted(list_profiles)
        profiles += [f"{site}/{date}/{profile}" for profile in list_profiles]
dxs_m = [dx_m] * len(profiles)
### -----------------------------------------------------------------------------------------------


### FORMATS ---------------------------------------------------------------------------------------
min_frequency_hz = card.min_frequency_hz
max_frequency_hz = card.max_frequency_hz
min_velocity_m_per_s = card.min_velocity_m_per_s
max_velocity_m_per_s = card.max_velocity_m_per_s
print(
    f"\n{min_frequency_hz = }, {max_frequency_hz = }, "
    f"{min_velocity_m_per_s = }, {max_velocity_m_per_s = }"
)

words = model.vocabulary.words

# The substratum under every column its training drew.
under = generation.substratum

# Geometry and discretisation of the medium
dz_origin_m = generation.depth_step_m  # Depth sample interval [m]
dz_m = dz_origin_m
### -----------------------------------------------------------------------------------------------


### ROCK PHYSICS CONSTANTS ------------------------------------------------------------------------
# Its training's (Solazzi et al. 2021), in SI units: the grains' and fluids' moduli and
# densities, the gravity, and the effective pressure.
constants = generation.rock_physics
### -----------------------------------------------------------------------------------------------


### SEISMIC CONSTANTS -----------------------------------------------------------------------------
# The fundamental Rayleigh mode, at the model's frequencies
fs_hz = card.frequencies_hz
### -----------------------------------------------------------------------------------------------


for profile, _dx_m in tqdm(
    zip(profiles, dxs_m, strict=True), total=len(profiles), desc="Profiles", colour="green"
):
    ### FIELD DISPERSION DATA FILES ---------------------------------------------------------------
    PROFILE_NAME = profile.split("/")[-1]

    files: list[str] = [p.name for p in (paths.input / "real_data" / profile).iterdir()]
    files = sorted(files, key=lambda x: float(x.split("_")[0]))

    xmids_m = [float(x.split("_")[0]) for x in files]
    xmids_m = sorted(xmids_m)

    (paths.output / model_id / profile).mkdir(parents=True, exist_ok=True)
    ### -------------------------------------------------------------------------------------------

    ### INVERSION ---------------------------------------------------------------------------------
    z_zx_m = []

    soil_zx = []
    thick_zx_m = []
    N_zx = []
    WT_x_m = []

    h_zx_m = []
    Sw_zx = []
    Swe_zx = []

    mus_zx_pa = []
    Ks_zx_pa = []
    rhos_zx_kg_per_m3 = []
    nus_zx = []

    Kf_zx_pa = []
    rhof_zx_kg_per_m3 = []
    rhob_zx_kg_per_m3 = []

    Km_zx_pa = []
    mum_zx_pa = []

    Vs_zx_m_per_s = []
    Vp_zx_m_per_s = []
    disp_db = []

    rms_x_m_per_s = []

    for file in tqdm(files, total=len(files), leave=False, desc="Xmids"):
        computed = False
        if dz_m != dz_origin_m:
            dz_m = dz_origin_m
            print(f"INFO : dz reset at {dz_origin_m}\n")

        while computed is False:
            ### OBSERVED DATA -------------------------------------------------------------------------
            db = np.loadtxt(f"{paths.input}/real_data/{profile}/{file}")
            fs_obs_raw_hz, Vr_obs_raw_m_per_s = db[:, 0], db[:, 1]

            wl = (
                len(Vr_obs_raw_m_per_s) / 4 + 1
                if (len(Vr_obs_raw_m_per_s) / 4) % 2 == 0
                else len(Vr_obs_raw_m_per_s) / 4
            )
            Vr_obs_raw_m_per_s = np.asarray(
                savgol_filter(Vr_obs_raw_m_per_s, window_length=wl, polyorder=2, mode="nearest"),
                dtype=np.float64,
            )

            axis_resamp_hz = np.arange(min_frequency_hz, max_frequency_hz + 1, 1)
            fs_obs_hz, Vr_obs_m_per_s = resamp(
                fs_obs_raw_hz, Vr_obs_raw_m_per_s, axis_resamp=axis_resamp_hz, type="frequency"
            )

            Vr_obs_comp_m_per_s = np.copy(Vr_obs_m_per_s)

            Vr_obs_scaled = (Vr_obs_m_per_s - min_velocity_m_per_s) / (
                max_velocity_m_per_s - min_velocity_m_per_s
            )

            Vr_obs_scaled = Vr_obs_scaled.reshape(1, Vr_obs_scaled.shape[0], 1).astype(np.float32)
            ### ---------------------------------------------------------------------------------------

            ### INFERENCE -----------------------------------------------------------------------------
            input_seq = Vr_obs_scaled

            decoded_ids = model.decode(input_seq)

            decoded_GM = [words[idx] for idx in decoded_ids]

            soil_types = decoded_GM[3::6]
            soil_types = [soil for soil in soil_types if soil not in ["[PAD]", "[END]"]]

            GM_thickness_words = decoded_GM[5::6]
            GM_thicknesses_m = [
                float(thickness)
                for thickness in GM_thickness_words
                if thickness not in ["[PAD]", "[END]"]
            ]

            Ns = decoded_GM[7::6]
            Ns = [float(N) for N in Ns if N not in ["[PAD]", "[END]"]]

            WT_m = float(decoded_GM[1])

            frac = generation.non_slipping_fraction

            for soil in soil_types:
                if soil not in [known.value for known in generation.soils]:
                    print("Error: Soil type not in soil vocabulary.")
                    sys.exit()
            ### ---------------------------------------------------------------------------------------

            #### ROCK PHYSICS + SEISMIC FWD MODELING -------------------------------------------------
            petro_model = PetroModel(
                position=Coordinate(x_m=0.0, y_m=0.0, z_m=0.0),  # its profile alone: at the origin
                thicknesses_m=np.asarray(GM_thicknesses_m, dtype=np.float64),
                soils=tuple(SoilType(soil) for soil in soil_types),
                coordination_numbers=np.asarray(Ns, dtype=np.float64),
                non_slipping_fractions=np.full(len(soil_types), frac),
                water_table_depth_m=WT_m,
                substratum=under,
            )
            column = rock_physics(petro_model, depth_step_m=dz_m, constants=constants)

            curve = mode_curve(
                elastic_column(petro_model, depth_step_m=dz_m, constants=constants),
                fs_hz,
                wave_type="rayleigh",
                velocity_type="phase",
                mode=0,
            )
            if curve is not None and curve.frequencies_hz.size == np.size(fs_hz):
                dispersion_data = [
                    np.column_stack((curve.frequencies_hz, curve.velocities_m_per_s))
                ]
            else:
                print(
                    "\nERROR during dispersion computation: the fundamental mode not resolved at every frequency"
                )
                print("Used parameters:")
                print(f"{soil_types = }")
                print(f"{GM_thicknesses_m = }")
                print(f"{Ns = }")
                print(f"{frac = }")
                print(f"{WT_m = }")
                print(f"{dz_m = }\n")
                dz_m /= 10
                print(f"INFO : dz reduced at {dz_m}\n")
                if dz_m > 0.001:
                    continue
                dispersion_data = disp_db[-1]
                rms_m_per_s = rms_x_m_per_s[-1]

            computed = True

            rms_m_per_s = np.sqrt(np.mean((Vr_obs_comp_m_per_s - dispersion_data[0][:, 1]) ** 2))
            nrms = rms_m_per_s / (np.max(Vr_obs_comp_m_per_s) - np.min(Vr_obs_comp_m_per_s))

            factor = int(dz_origin_m / dz_m)
            zs_m = -column.depths_m[::factor]  # elevations under the ground
            h_z_m = column.pressure_heads_m[::factor]
            Sw_z = column.saturations[::factor]
            Swe_z = column.effective_saturations[::factor]
            mus_z_pa = column.grain_shear_moduli_pa
            Ks_z_pa = column.grain_bulk_moduli_pa
            rhos_z_kg_per_m3 = column.grain_densities_kg_per_m3
            nus_z = column.grain_poisson_ratios
            Kf_z_pa = column.fluid_bulk_moduli_pa[::factor]
            rhof_z_kg_per_m3 = column.fluid_densities_kg_per_m3[::factor]
            rhob_z_kg_per_m3 = column.bulk_densities_kg_per_m3[::factor]
            Km_z_pa = column.frame_bulk_moduli_pa[::factor]
            mum_z_pa = column.frame_shear_moduli_pa[::factor]
            Vp_z_m_per_s = column.compressional_velocities_m_per_s[::factor]
            Vs_z_m_per_s = column.shear_velocities_m_per_s[::factor]

            thick_zx_m.append(GM_thicknesses_m)
            soil_zx.append(soil_types)
            WT_x_m.append(WT_m)
            N_zx.append(Ns)
            z_zx_m.append(zs_m)
            h_zx_m.append(h_z_m)
            Sw_zx.append(Sw_z)
            Swe_zx.append(Swe_z)
            mus_zx_pa.append(mus_z_pa)
            Ks_zx_pa.append(Ks_z_pa)
            rhos_zx_kg_per_m3.append(rhos_z_kg_per_m3)
            nus_zx.append(nus_z)
            Kf_zx_pa.append(Kf_z_pa)
            rhof_zx_kg_per_m3.append(rhof_z_kg_per_m3)
            rhob_zx_kg_per_m3.append(rhob_z_kg_per_m3)
            Km_zx_pa.append(Km_z_pa)
            mum_zx_pa.append(mum_z_pa)
            Vp_zx_m_per_s.append(Vp_z_m_per_s)
            Vs_zx_m_per_s.append(Vs_z_m_per_s)
            disp_db.append(dispersion_data)
            rms_x_m_per_s.append(rms_m_per_s)
            ### ---------------------------------------------------------------------------------------

    ### SAVE DATA ---------------------------------------------------------------------------------
    z_zx_m = pd.DataFrame(z_zx_m).to_numpy().T
    xmids_m = np.array(xmids_m)
    xs_m = xmids_m

    soil_zx = pd.DataFrame(soil_zx).to_numpy().T
    if soil_zx.shape[0] < 4:
        soil_zx = np.pad(
            soil_zx, ((0, 4 - soil_zx.shape[0]), (0, 0)), "constant", constant_values="None"
        )
    thick_zx_m = pd.DataFrame(thick_zx_m).to_numpy().T
    if thick_zx_m.shape[0] < 4:
        thick_zx_m = np.pad(
            thick_zx_m, ((0, 4 - thick_zx_m.shape[0]), (0, 0)), "constant", constant_values=np.nan
        )
    N_zx = pd.DataFrame(N_zx).to_numpy().T
    if N_zx.shape[0] < 4:
        N_zx = np.pad(N_zx, ((0, 4 - N_zx.shape[0]), (0, 0)), "constant", constant_values=np.nan)
    WT_x_m = np.array(WT_x_m)

    h_zx_m = pd.DataFrame(h_zx_m).to_numpy().T
    Sw_zx = pd.DataFrame(Sw_zx).to_numpy().T
    Swe_zx = pd.DataFrame(Swe_zx).to_numpy().T

    mus_zx_pa = pd.DataFrame(mus_zx_pa).to_numpy().T
    if mus_zx_pa.shape[0] < 4:
        mus_zx_pa = np.pad(
            mus_zx_pa, ((0, 4 - mus_zx_pa.shape[0]), (0, 0)), "constant", constant_values=np.nan
        )
    Ks_zx_pa = pd.DataFrame(Ks_zx_pa).to_numpy().T
    if Ks_zx_pa.shape[0] < 4:
        Ks_zx_pa = np.pad(
            Ks_zx_pa, ((0, 4 - Ks_zx_pa.shape[0]), (0, 0)), "constant", constant_values=np.nan
        )
    rhos_zx_kg_per_m3 = pd.DataFrame(rhos_zx_kg_per_m3).to_numpy().T
    if rhos_zx_kg_per_m3.shape[0] < 4:
        rhos_zx_kg_per_m3 = np.pad(
            rhos_zx_kg_per_m3,
            ((0, 4 - rhos_zx_kg_per_m3.shape[0]), (0, 0)),
            "constant",
            constant_values=np.nan,
        )
    nus_zx = pd.DataFrame(nus_zx).to_numpy().T
    if nus_zx.shape[0] < 4:
        nus_zx = np.pad(
            nus_zx, ((0, 4 - nus_zx.shape[0]), (0, 0)), "constant", constant_values=np.nan
        )

    Kf_zx_pa = pd.DataFrame(Kf_zx_pa).to_numpy().T
    rhof_zx_kg_per_m3 = pd.DataFrame(rhof_zx_kg_per_m3).to_numpy().T
    rhob_zx_kg_per_m3 = pd.DataFrame(rhob_zx_kg_per_m3).to_numpy().T

    Km_zx_pa = pd.DataFrame(Km_zx_pa).to_numpy().T
    mum_zx_pa = pd.DataFrame(mum_zx_pa).to_numpy().T

    Vs_zx_m_per_s = pd.DataFrame(Vs_zx_m_per_s).to_numpy().T
    Vp_zx_m_per_s = pd.DataFrame(Vp_zx_m_per_s).to_numpy().T
    disp_db = pd.DataFrame(disp_db).to_numpy()

    # zs
    np.savetxt(f"{paths.output}/{model_id}/{profile}/z_zx.txt", z_zx_m, fmt="%.2f")

    # max_depth_m
    with (paths.output / model_id / profile / "max_z.txt").open("w") as f:
        f.write(f"{-generation.max_depth_m}")

    # xs
    np.savetxt(
        f"{paths.output}/{model_id}/{profile}/xs.txt", xs_m.reshape(1, len(xs_m)), fmt="%.3f"
    )

    # xmids
    np.savetxt(
        f"{paths.output}/{model_id}/{profile}/xmids.txt",
        xmids_m.reshape(1, len(xmids_m)),
        fmt="%.3f",
    )

    # freqs
    np.savetxt(f"{paths.output}/{model_id}/{profile}/fs.txt", disp_db[0][0][:, 0], fmt="%.2f")

    # GMs
    np.savetxt(f"{paths.output}/{model_id}/{profile}/soil_zx.txt", soil_zx, fmt="%s")

    # thicks
    np.savetxt(f"{paths.output}/{model_id}/{profile}/thick_zx.txt", thick_zx_m, fmt="%.2f")

    # Ns
    np.savetxt(f"{paths.output}/{model_id}/{profile}/N_zx.txt", N_zx, fmt="%.2f")

    # WT
    np.savetxt(f"{paths.output}/{model_id}/{profile}/WT_x.txt", WT_x_m, fmt="%.2f")

    # h
    np.savetxt(f"{paths.output}/{model_id}/{profile}/h_zx.txt", h_zx_m, fmt="%.2f")

    # Sw
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Sw_zx.txt", Sw_zx, fmt="%.2f")

    # Swe
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Swe_zx.txt", Swe_zx, fmt="%.2f")

    # mus
    np.savetxt(f"{paths.output}/{model_id}/{profile}/mus_zx.txt", mus_zx_pa, fmt="%.2f")

    # Ks
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Ks_zx.txt", Ks_zx_pa, fmt="%.2f")

    # rhos
    np.savetxt(f"{paths.output}/{model_id}/{profile}/rhos_zx.txt", rhos_zx_kg_per_m3, fmt="%.2f")

    # nus
    np.savetxt(f"{paths.output}/{model_id}/{profile}/nus_zx.txt", nus_zx, fmt="%.2f")

    # Kf
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Kf_zx.txt", Kf_zx_pa, fmt="%.2f")

    # rhof
    np.savetxt(f"{paths.output}/{model_id}/{profile}/rhof_zx.txt", rhof_zx_kg_per_m3, fmt="%.2f")

    # rhob
    np.savetxt(f"{paths.output}/{model_id}/{profile}/rhob_zx.txt", rhob_zx_kg_per_m3, fmt="%.2f")

    # Km
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Km_zx.txt", Km_zx_pa, fmt="%.2f")

    # mum
    np.savetxt(f"{paths.output}/{model_id}/{profile}/mum_zx.txt", mum_zx_pa, fmt="%.2f")

    # Vs
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Vs_zx.txt", Vs_zx_m_per_s, fmt="%.2f")

    # Vp
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Vp_zx.txt", Vp_zx_m_per_s, fmt="%.2f")

    # disp
    Vr_fx_m_per_s = []
    for disp in disp_db:
        Vr_fx_m_per_s.append(disp[0][:, 1])
    Vr_fx_m_per_s = np.array(Vr_fx_m_per_s).T
    np.savetxt(f"{paths.output}/{model_id}/{profile}/Vr_fx.txt", Vr_fx_m_per_s, fmt="%.2f")
    ### -------------------------------------------------------------------------------------------

    ### RMS ---------------------------------------------------------------------------------------
    with (paths.output / model_id / profile / "DCs-rms.txt").open("w") as f:
        f.write(f"Model ID: {model_id}\n\n")
        f.write(f"Profile: {profile}\n\n")
        f.write("Average root mean square error on the dispersion curves\n\n")
        f.write(f"RMS: {np.mean(rms_x_m_per_s)} m/s\n")
        nrms_fraction = np.mean(rms_x_m_per_s) / (
            np.nanmax(Vr_fx_m_per_s) - np.nanmin(Vr_fx_m_per_s)
        )
        f.write(f"NRMS: {nrms_fraction * 100} %\n")
    ### -------------------------------------------------------------------------------------------
