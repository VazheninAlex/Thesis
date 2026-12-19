# Code

This repository contains source code for our paper. The code includes data processing, model building, and visualization of results.

> [!IMPORTANT]
> We use jupyter notebooks for visualization purposes only. Please, keep your code in Python scripts.

## Installation

Clone the repo:
```bash
git clone https://github.com/VazheninAlex/Thesis
cd Thesis/code
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

TODO

## Phase trajectories of covariance matrices (versions 4.0 / 5.0 / 6.0)

This directory holds the modular phase-trajectory experiments (Riemannian geometry on SPD matrices).
The logic lives in Python scripts; the notebooks under `git/code/` are for visualisation only.

### Layout

- `src/` — reusable building blocks:
  - `src/geometry.py` — covariance windows, Whitaker regularisation, Riemannian mean, tangent (`log`) coordinates, Riemannian distance, `fix_nan`;
  - `src/signal.py` — bandpass, small Laplacians, epoch segmentation, smoothing;
  - `src/phase.py` — phase-trajectory construction (sliding covariances → Riemannian mean → log-map → recentring → PCA);
  - `src/data/` — data loaders / generators (also runnable as CLI entry points):
    - `download_physionet.py` — PhysioNet eegmmidb (4.0, two hands);
    - `download_moving.py` — MOVING EDF (5.0);
    - `synthetic.py` — synthetic MOVING-protocol signal (6.0).
- `datasets/` (ignored) — downloaded/generated data (`datasets/physionet`, `datasets/moving`, `datasets/synthetic`).
- `figures/` (ignored) — rendered PNGs.
- `experiment_physionet.py` (4.0), `experiment_moving.py` (5.0), `experiment_synthetic.py` (6.0) — run the analyses and save figures.

### Running

From `git/code/`:

```bash
# 1. Data (each module also runs as a CLI entry point)
python -m src.data.download_physionet   # PhysioNet eegmmidb -> datasets/physionet
python -m src.data.download_moving      # MOVING edf.rar -> datasets/moving
python -m src.data.synthetic            # synthetic signal -> datasets/synthetic

# 2. Experiments
python experiment_physionet.py          # 4.0: left/right hand on SPD(2)
python experiment_moving.py             # 5.0: MOVING real data
python experiment_synthetic.py          # 6.0: synthetic MOVING-protocol signal
```

The three visualisation notebooks (`visualise_4_physionet.ipynb`, `visualise_5_moving.ipynb`, `visualise_6_synthetic.ipynb`)
call the corresponding experiment scripts and display the saved figures.
