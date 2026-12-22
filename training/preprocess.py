"""Preprocess Argoverse 2 motion forecasting scenarios into processed NPZ splits."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

from av2.datasets.motion_forecasting.scenario_serialization import (
    load_argoverse_scenario_parquet,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "datasets" / "raw" / "argoverse2" / "train"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "datasets" / "processed" / "roadwise_dataset_v2.npz"


def resolve_data_dir(cli_dir: Path | None) -> Path:
    env_dir = os.environ.get("ROADWISE_AV2_TRAIN_DIR", "").strip()
    data_dir = cli_dir if cli_dir is not None else (Path(env_dir) if env_dir else DEFAULT_DATA_DIR)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Argoverse 2 dataset directory not found: {data_dir}. "
            "Pass --data-dir <path> or set ROADWISE_AV2_TRAIN_DIR."
        )
    return data_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preprocess Argoverse 2 Parquet scenarios into roadwise_dataset_v2.npz.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=f"Directory containing Argoverse 2 scenario subfolders (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument("--output-file", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--max-scenarios", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    data_dir = resolve_data_dir(args.data_dir)
    output_file = args.output_file
    output_file.parent.mkdir(parents=True, exist_ok=True)

    all_files = sorted(data_dir.glob("*/*.parquet"))
    if not all_files:
        raise FileNotFoundError(f"No Parquet scenarios found under: {data_dir}")

    print("Total available scenarios:", len(all_files))

    rng = np.random.default_rng(args.seed)
    selected_indices = rng.choice(
        len(all_files),
        size=min(args.max_scenarios, len(all_files)),
        replace=False,
    )
    files = [all_files[i] for i in selected_indices]
    print("Selected scenarios:", len(files))

    inputs = []
    targets = []
    scenario_ids = []

    for file in tqdm(files, desc="Processing scenarios"):
        try:
            scenario = load_argoverse_scenario_parquet(file)
            track = next(
                (t for t in scenario.tracks if t.track_id == scenario.focal_track_id),
                None,
            )
            if track is None:
                continue

            observed = sorted([s for s in track.object_states if s.observed], key=lambda s: s.timestep)
            future = sorted([s for s in track.object_states if not s.observed], key=lambda s: s.timestep)
            if len(observed) != 50 or len(future) < 30:
                continue

            positions = np.array([s.position for s in observed], dtype=np.float32)
            velocities = np.array([s.velocity for s in observed], dtype=np.float32)
            future_positions = np.array([s.position for s in future[:30]], dtype=np.float32)

            origin = positions[-1].copy()
            positions -= origin
            future_positions -= origin

            features = np.concatenate([positions, velocities], axis=1)
            if not (np.isfinite(features).all() and np.isfinite(future_positions).all()):
                continue

            inputs.append(features)
            targets.append(future_positions)
            scenario_ids.append(file.parent.name)
        except Exception as error:
            print(f"\nSkipping {file.name}: {error}")

    if len(inputs) < 10:
        raise RuntimeError("Not enough valid trajectories extracted.")

    inputs_arr = np.stack(inputs)
    targets_arr = np.stack(targets)
    scenario_ids_arr = np.array(scenario_ids)

    split_rng = np.random.default_rng(args.seed)
    indices = split_rng.permutation(len(inputs_arr))
    train_end = int(0.70 * len(inputs_arr))
    val_end = train_end + int(0.15 * len(inputs_arr))

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    np.savez_compressed(
        output_file,
        inputs=inputs_arr,
        targets=targets_arr,
        scenario_ids=scenario_ids_arr,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
    )

    print("\nDataset preparation complete.")
    print("Valid scenarios:", len(inputs_arr))
    print("Input shape:", inputs_arr.shape)
    print("Target shape:", targets_arr.shape)
    print("\nDataset split:")
    print("Training:", len(train_indices))
    print("Validation:", len(val_indices))
    print("Testing:", len(test_indices))
    print("\nSaved at:", output_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
