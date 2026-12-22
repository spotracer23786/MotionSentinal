"""Inspect observed and future positions for a focal track in Argoverse 2."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from av2.datasets.motion_forecasting.scenario_serialization import (
    load_argoverse_scenario_parquet,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "datasets" / "raw" / "argoverse2" / "train"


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
    parser = argparse.ArgumentParser(description="Inspect focal track states in an Argoverse 2 Parquet scenario.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=f"Directory containing Argoverse 2 scenario subfolders (default: {DEFAULT_DATA_DIR}).",
    )
    args = parser.parse_args(argv)
    data_dir = resolve_data_dir(args.data_dir)

    scenario_file = next(data_dir.glob("*/*.parquet"), None)
    if scenario_file is None:
        raise FileNotFoundError(f"No Parquet scenario found under: {data_dir}")

    scenario = load_argoverse_scenario_parquet(scenario_file)

    focal_track = next(
        track for track in scenario.tracks
        if track.track_id == scenario.focal_track_id
    )

    print("SCENARIO:", scenario.scenario_id)
    print("FOCAL TRACK:", focal_track.track_id)
    print("OBJECT TYPE:", focal_track.object_type)
    print("TOTAL STATES:", len(focal_track.object_states))

    observed_states = [
        state for state in focal_track.object_states
        if state.observed
    ]

    future_states = [
        state for state in focal_track.object_states
        if not state.observed
    ]

    print("\nOBSERVED STATES:", len(observed_states))
    print("FUTURE STATES:", len(future_states))

    print("\nFIRST 5 OBSERVED POSITIONS:")
    for state in observed_states[:5]:
        print(
            "Timestep:", state.timestep,
            "Position:", state.position,
            "Velocity:", state.velocity,
        )

    print("\nFIRST 5 FUTURE POSITIONS:")
    for state in future_states[:5]:
        print(
            "Timestep:", state.timestep,
            "Position:", state.position,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
