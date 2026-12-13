# silex — Surface wave Inversion Lexicon

[![DOI](https://img.shields.io/badge/DOI-10.1029%2F2025GL114852-blue)](https://doi.org/10.1029/2025GL114852)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue.svg)](pyproject.toml)

![Git_NLP_Passive](https://github.com/user-attachments/assets/a6935f75-98c6-4dba-aeee-8822e8e33ee0)

**silex** solves petrophysical inversion of surface-wave dispersion curves with a
Transformer inspired by neural machine translation and speech recognition: it infers
a textual sequence describing the propagating medium (soil layers, thicknesses,
compaction, water table) directly from an observed dispersion curve. 2D soil profiles
(lithofacies, petrophysical parameters, groundwater table height) are then built in
post-processing from the model's textual output.

This project is part of José Cunha Teixeira's PhD developments at SNCF Réseau,
Sorbonne Université and Mines Paris - PSL. Paper: [Cunha Teixeira et al.,
2025](https://doi.org/10.1029/2025GL114852).

## Citation

If you use this software, please cite the paper above (full metadata in
[CITATION.cff](CITATION.cff)):

> Cunha Teixeira, J., Bodet, L., Rivière, A., Solazzi, S. G., Hallier, A., Gesret, A.,
> El Janyani, S., Dangeard, M., Dhemaied, A., & Boisson Gaboriau, J. (2025). Neural
> Machine Translation of Seismic Ambient Noise for Soil Nature and Water Saturation
> Characterization. *Geophysical Research Letters*, *52*(13), e2025GL114852.
> https://doi.org/10.1029/2025GL114852

![Screenshot from 2024-07-08 15-18-04](https://github.com/JoseCunhaTeixeira/Trasnformer_SW_inversion/assets/148117375/074bd457-1acf-40c9-8ae7-ea47b9027de7)

![image](https://github.com/JoseCunhaTeixeira/Trasnformer_SW_inversion/assets/148117375/ba5a8a20-7c00-49be-9095-3487d9df0950)

![image](https://github.com/JoseCunhaTeixeira/Trasnformer_SW_inversion/assets/148117375/93cce05d-8dc7-4667-8e05-5a40477c80fa)

## Repository layout

```
src/silex/          Core package: config, device, generation, data, network,
                     training, evaluation
scripts/             Thin, directly-runnable entrypoints (data generation,
                     training, retraining, evaluation)
experiments/grand_est/  Site-specific QC and paper-figure scripts for the
                     Grand_Est field site, the paper's scripts as they ran
models/              Trained models, a folder each (tracked in git)
tests/               The generation's samples and curves against a pinned
                     reference, a dataset's columns read back from their
                     sentences (sigpipe's), split, trained on and evaluated,
                     the device chosen
input/, output/      Training data and run outputs (gitignored)
```

The paper's model, the Grand Est model, has its one home here, `models/[202407170928]/`:
its network (`network.keras`), its card (`card.json`: the band and velocities it was trained
on, and how its training columns were drawn and their curves computed) and its vocabulary
(`vocabulary.json`). sigpipe copies it once on a machine, into `~/.local/share/sigpipe/silex`
(or the folder `SIGPIPE_SILEX_MODELS` names), with `python -m sigpipe.silex bundle <silex's folder>`. A model is
[sigpipe](https://github.com/JoseCunhaTeixeira/sigpipe)'s `SilexModel`, saved and loaded as
that folder: one trained here is what sigpipe, and PAC, invert with; what its network takes and
writes (a curve scaled, a soil column's sentence) is stated once, in sigpipe, for its training
here and its prediction there.

## Setup

Requires Python 3.14, [uv](https://docs.astral.sh/uv/) and Git.

```bash
git clone https://github.com/JoseCunhaTeixeira/silex.git
cd silex
uv sync
```

This installs the package with its dev tools (pytest, ruff, pyright, pre-commit),
[sigpipe](https://github.com/JoseCunhaTeixeira/sigpipe) from GitHub
(a model's objects, its rock physics, Solazzi et al., 2021: van Genuchten's saturation,
Hertz-Mindlin's frame, Biot-Gassmann's velocities, and its dispersion forward, the
fundamental Rayleigh mode by sigpipe-core's surf96, from prebuilt wheels; with its `silex`
extra, the network's `keras`, `keras-nlp` and `torch`), `numpy`, `pydantic`, `tqdm` and
`matplotlib`: enough to generate data, train, retrain and evaluate.

One optional extra covers the paper's scripts as they ran (`experiments/grand_est`: `pandas`,
`scipy`, and the figures' `pyvista` and `cmcrameri`). `uv sync` installs exactly the extras it
is given, so this one replaces the command above:

```bash
uv sync --extra experiments   # experiments/grand_est
```

## Configuration

All filesystem locations are read from environment variables via `silex.config.Paths`,
each defaulting to a folder next to the repo root:

| Variable | Default | Contents |
|---|---|---|
| `SILEX_INPUT_DIR` | `./input` | Raw and generated training data |
| `SILEX_MODELS_DIR` | `./models` | Trained models |
| `SILEX_OUTPUT_DIR` | `./output` | Inversion/evaluation outputs |

The site the scripts work on, `silex.config.SITE`, names its training data's folder,
`input/training_data/<site>/`.

Training, retraining and evaluation run on the GPU when torch finds one (CUDA), else on
the CPU; each script logs its device as it starts. Keras's `KERAS_TORCH_DEVICE` chooses
another (`cpu`, `cuda`, `cuda:1`, `mps`), e.g.
`KERAS_TORCH_DEVICE=cpu uv run python scripts/2_train.py`. torch finds a GPU only in a
CUDA build of torch: `uv run python -c "import torch; print(torch.cuda.is_available())"`.

## Usage

Run everything from the repo root.

```bash
uv run python scripts/1_generate_data.py   # synthetic training data -> input/training_data/<site>/
uv run python scripts/2_train.py           # train from scratch -> models/<model>/
uv run python scripts/3_retrain.py         # continue training an existing model
uv run python scripts/4_evaluate.py        # accuracy/precision/recall/F1 + confusion matrix
```

A model is one site's: its training columns are drawn for that site's ground (the soils,
thicknesses, water tables and substratum of `1_generate_data.py`'s `Generation`), and it
holds there only. Every new site needs its own training data and model.

The data's last samples are never trained on: `1_generate_data.py`'s `Split` (100_000 to
validate on, then 50_000 to test on) is saved beside them (`split.json`), and training,
retraining and evaluation read it. Data made before 2026-12-10 hold their files under short
names: rename `DCs.txt`, `GMs.txt`, `THKs.txt`, `Ns.txt` and `WTs.txt` to
`velocities_m_per_s.txt`, `soils.txt`, `thicknesses_m.txt`, `coordination_numbers.txt` and
`water_table_depths_m.txt`.

A model's training is saved beside it (`training.json`: each epoch's loss and accuracy, and
the noise a retraining gave the curves, its seed with it) with its figure.

Each script is a thin entrypoint: open it and edit the module-level config (frequency
band, epochs, model names) before running -- there's no CLI argument parsing by design,
to keep run configuration visible and typed.

For inference on real field dispersion curves, see
[sigpipe](https://github.com/JoseCunhaTeixeira/sigpipe)'s `SilexModel` (`predict`), which
loads the models this repo trains.

### Grand_Est site scripts

`experiments/grand_est/` holds the QC and paper-figure scripts specific to the
Grand_Est field site (hardcoded piezometer files, profile names, date ranges, panel
layouts). Run them the same way, e.g. `uv run python experiments/grand_est/invert_qc.py`.

## Development

The dev tools come with `uv sync`:

```bash
uv run ruff check && uv run ruff format --check   # lint and format
uv run pyright                                    # strict type checking (src/, tests/, scripts/)
uv run pytest                                     # the generation's, the dataset's, a training's, the device's
uv run pre-commit install                         # ruff, pyright and hygiene checks on every commit
```

`experiments/grand_est/`, the paper's scripts as they ran, is left out of ruff and pyright.

## License

MIT — see [LICENSE](LICENSE).
