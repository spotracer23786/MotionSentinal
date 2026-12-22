"""Inspect a sample Argoverse 2 scenario Parquet file."""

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
    parser = argparse.ArgumentParser(description="Inspect a sample Argoverse 2 Parquet scenario.")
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

    print("Loading scenario:", scenario_file.name)
    scenario = load_argoverse_scenario_parquet(scenario_file)

    print("\n========== SCENARIO DETAILS ==========")
    print("Scenario ID:", scenario.scenario_id)
    print("City:", scenario.city_name)
    print("Focal track ID:", scenario.focal_track_id)
    print("Number of timestamps:", len(scenario.timestamps_ns))
    print("Number of tracks:", len(scenario.tracks))

    print("\n========== FIRST FIVE TRACKS ==========")
    for track in scenario.tracks[:5]:
        print("\nTrack ID:", track.track_id)
        print("Object type:", track.object_type)
        print("Category:", track.category)
        print("States:", len(track.object_states))
        if track.object_states:
            state = track.object_states[0]
            print("Position:", state.position)
            print("Velocity:", state.velocity)
            print("Heading:", state.heading)
            print("Observed:", state.observed)
            print("Timestep:", state.timestep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
