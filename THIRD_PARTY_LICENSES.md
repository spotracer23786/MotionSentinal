# Third-Party Licenses, Datasets, and Model Artifacts

The MIT `LICENSE` in the repository root applies **solely to original ROADWISE source code and scripts authored for this project** (`perception/`, `prediction/`, `planning/`, `safety/`, `control/`, `training/`, `evaluation/`, `visualization/`, `tests/`, `scripts/`, custom Webots C/Python controllers/worlds unless noted below).

## 1. Datasets (Excluded or Restricted Derived Artifacts)
- **Argoverse 2 Motion Forecasting Dataset** (`datasets/raw/`, processed splits in `datasets/processed/`):  
  Licensed by Argo AI under the **Argoverse Terms of Use** (non-commercial research / attribution). Raw `.parquet` files (~47 GB) and derived `roadwise_dataset_v2.npz` are excluded via `.gitignore` and must be obtained directly from Argoverse under their license terms. *(Note: `datasets/processed/roadwise_train.npz` remains tracked in repository history on `master` and should be untracked prior to public release.)*
- **Synthetic SUMO Highway Trajectory Data (`datasets/processed/roadwise_highway_v3*.npz`)**:  
  Generated deterministically via `training/generate_highway_dataset.py` using Eclipse SUMO (`EPL-2.0`). Large binary `.npz` arrays are excluded from GitHub; metadata JSON (`datasets/processed/roadwise_highway_v3_meta.json`) is included for reproduction.

## 2. Model Checkpoints (Distributed Separately from Source License)
- **`checkpoints/roadwise_lstm.pth` / `checkpoints/roadwise_lstm_v2.pth`**: Trained on Argoverse 2 processed training splits; subject to Argoverse Terms of Use regarding dataset-derived weights (excluded from Git and not covered by MIT).
- **`checkpoints/roadwise_v3_highway.pth`**: Trained on synthetic SUMO highway kinematics (`EPL-2.0`) combined with the Argoverse 2 **training** split (`training/train_v3.py`, avoiding Argoverse 2 val/test splits and live scenario seeds `42..48`); distributed separately rather than committed inside the MIT source tree due to Argoverse 2 Terms of Use.
- **`checkpoints/p7_conformal_calibration.json`**: Non-weight scalar conformal calibration table fitted on held-out validation splits (`training/calibrate_p7_conformal.py`).

## 3. Cyberbotics Webots Assets & Source Files (Apache License 2.0)
All Webots R2027a simulator components and Cyberbotics-derived files carry **Apache License 2.0** (`https://www.apache.org/licenses/LICENSE-2.0`):
- **Cyberbotics Ltd. Copyright Headers (`# Copyright 1996-2026 Cyberbotics Ltd.`):**
  - `simulation/webots/controllers/roadwise_controller/roadwise_controller.py` (Webots baseline controller adapted for shadow mode)
  - `simulation/webots/roadwise_controller.py` and `simulation/webots/roadwise_controller/roadwise_controller.py` (staged baseline reference copies)
  - `simulation/webots/worlds/roadwise_highway_net/generate_route.py`
  - `simulation/webots/worlds/highway_overtake_net/generate_route.py`
- **Webots R2027a World & External PROTO References (`simulation/webots/worlds/*.wbt`):**
  World definitions reference Cyberbotics official `EXTERNPROTO` / `IMPORTABLE EXTERNPROTO` assets (`https://raw.githubusercontent.com/cyberbotics/webots/R2027a/...`: `TexturedBackground`, `TexturedBackgroundLight`, `SumoInterface`, `StraightRoadSegment`, `RoadLine`, `LincolnMKZ`, `IbeoLux`, `TrafficCone`, `HighwayPole`, `HighwaySign`, `Extrusion`, `Forest`, and vehicle `Simple.proto` models).

## 4. Eclipse SUMO, Python Dependencies & External CLI Tools
- **Eclipse SUMO 1.29.0 (`EPL-2.0`)**: Required runtime traffic simulator; generated/paired SUMO scenario network and route configs reside under `simulation/webots/worlds/*_net/` and `simulation/webots/worlds/scenarios/`.
- **Python Packages (`requirements.txt`)**: NumPy (BSD-3), SciPy (BSD-3), Pandas (BSD-3), PyTorch (BSD-3), scikit-learn (BSD-3), Pillow (HPND), Matplotlib (PSF), Pygame (LGPL-2.1), pytest (MIT).
- **Optional External Tools (Not Bundled in Repository):**
  - `ffmpeg` (invoked via `PATH` by video export/clip scripts; license depends on the user's installed build).
  - `av2` (optional Argoverse 2 Python API commented out in `requirements.txt`, used only for raw `.parquet` preprocessing).
