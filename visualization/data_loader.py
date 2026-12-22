"""Experiment discovery, incremental JSONL tailing, and replay evaluation loader."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from visualization.frame_schema import SHADOW_FRAME_SCHEMA_VERSION

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


@dataclass
class ExperimentInfo:
    name: str
    path: Path
    has_frames: bool
    has_steps: bool
    has_eval: bool
    frame_bytes: int


def discover_experiments(
    experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR,
) -> list[ExperimentInfo]:
    """List recorded shadow_* experiment directories sorted newest-first."""
    base = Path(experiments_dir)
    if not base.is_dir():
        return []
    items: list[ExperimentInfo] = []
    for child in sorted(base.iterdir(), key=lambda p: p.name, reverse=True):
        if not child.is_dir() or not child.name.startswith("shadow_"):
            continue
        frames_p = child / "shadow_frames.jsonl"
        steps_p = child / "shadow_steps.csv"
        eval_p = child / "delayed_eval.csv"
        if not (frames_p.is_file() or steps_p.is_file()):
            continue
        items.append(
            ExperimentInfo(
                name=child.name,
                path=child,
                has_frames=frames_p.is_file(),
                has_steps=steps_p.is_file(),
                has_eval=eval_p.is_file() and eval_p.stat().st_size > 0,
                frame_bytes=frames_p.stat().st_size if frames_p.is_file() else 0,
            )
        )
    # Prioritize runs with rich JSONL frames while preserving newest-first order within each tier.
    items.sort(key=lambda info: info.has_frames, reverse=True)
    return items


class ShadowExperimentLoader:
    """Loads and incrementally tails roadwise.shadow_frame.v1 experiment logs."""

    def __init__(self, log_dir: Path, max_trail_points: int = 25) -> None:
        self.log_dir = Path(log_dir)
        self.frames_path = self.log_dir / "shadow_frames.jsonl"
        self.steps_path = self.log_dir / "shadow_steps.csv"
        self.eval_path = self.log_dir / "delayed_eval.csv"
        self.max_trail_points = int(max_trail_points)

        self.frames: list[dict] = []
        self._jsonl_offset: int = 0
        self._eval_size: int = 0
        self.eval_df: Optional[pd.DataFrame] = None
        self.total_interventions: int = 0
        self.cum_interventions: list[int] = []
        self.schema_warnings: int = 0

        # Track historical positions up to each frame lazily via fast per-track list
        self._track_history_by_id: dict[int, list[tuple[int, float, float]]] = {}

    def poll_new_data(self) -> int:
        """Read any newly flushed complete frames and updated delayed_eval rows."""
        added = 0
        if self.frames_path.is_file():
            try:
                # Seek to EOF on an open handle instead of relying on stat().st_size,
                # which can lag on Windows NTFS while the Webots controller is writing.
                with self.frames_path.open("rb") as fb:
                    fb.seek(0, 2)
                    end_pos = fb.tell()
                    if end_pos < self._jsonl_offset:
                        self.frames.clear()
                        self._jsonl_offset = 0
                        self.total_interventions = 0
                        self.cum_interventions.clear()
                        self._track_history_by_id.clear()
                    if end_pos > self._jsonl_offset:
                        fb.seek(self._jsonl_offset)
                        chunk = fb.read()
                    else:
                        chunk = b""
                if chunk:
                    last_nl = chunk.rfind(b"\n")
                    if last_nl != -1:
                        complete = chunk[: last_nl + 1]
                        self._jsonl_offset += len(complete)
                        for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                            line = raw_line.strip()
                            if not line:
                                continue
                            try:
                                frame = json.loads(line)
                            except json.JSONDecodeError:
                                self.schema_warnings += 1
                                continue
                            if frame.get("schema_version") != SHADOW_FRAME_SCHEMA_VERSION:
                                self.schema_warnings += 1
                            idx = len(self.frames)
                            self.frames.append(frame)
                            if bool((frame.get("supervisor") or {}).get("intervention", False)):
                                self.total_interventions += 1
                            self.cum_interventions.append(self.total_interventions)
                            for tr in frame.get("tracks") or ():
                                tid = tr.get("track_id")
                                if tid is not None:
                                    self._track_history_by_id.setdefault(int(tid), []).append(
                                        (idx, float(tr["x"]), float(tr["y"]))
                                    )
                            added += 1
            except OSError:
                pass

        if self.eval_path.is_file():
            try:
                with self.eval_path.open("rb") as ef:
                    ef.seek(0, 2)
                    eval_size = ef.tell()
                if eval_size > self._eval_size:
                    df = pd.read_csv(self.eval_path)
                    if len(df.columns) > 0:
                        self.eval_df = df
                        self._eval_size = eval_size
            except (OSError, pd.errors.EmptyDataError):
                pass

        return added

    def get_frame(self, index: int) -> Optional[dict]:
        if 0 <= index < len(self.frames):
            return self.frames[index]
        return None

    def get_trails_at_frame(self, frame_idx: int) -> dict[int, list[tuple[float, float]]]:
        """Return historical trails (up to max_trail_points) for tracks active at frame_idx."""
        frame = self.get_frame(frame_idx)
        if frame is None:
            return {}
        trails: dict[int, list[tuple[float, float]]] = {}
        min_idx = max(0, frame_idx - self.max_trail_points + 1)
        for tr in frame.get("tracks") or ():
            tid = tr.get("track_id")
            if tid is None:
                continue
            pts = [
                (x, y)
                for (f_i, x, y) in self._track_history_by_id.get(int(tid), ())
                if min_idx <= f_i <= frame_idx
            ]
            if pts:
                trails[int(tid)] = pts
        return trails

    def get_future_observed_trajectory(
        self, frame_idx: int, track_id: int, max_steps: int = 30
    ) -> list[tuple[float, float, float]]:
        """Return subsequent observed (t, x, y) positions in replay for vehicle inspection."""
        frame = self.get_frame(frame_idx)
        if frame is None:
            return []
        t0 = float(frame.get("sim_time_s", 0.0))
        history = self._track_history_by_id.get(int(track_id), ())
        future: list[tuple[float, float, float]] = []
        for f_i, x, y in history:
            if f_i <= frame_idx:
                continue
            if f_i > frame_idx + max_steps:
                break
            fut_frame = self.get_frame(f_i)
            if fut_frame is None:
                continue
            dt = float(fut_frame.get("sim_time_s", t0)) - t0
            if 0.0 < dt <= max_steps * 0.1 + 0.08:
                future.append((dt, x, y))
        return future

    def compute_track_replay_errors(self, frame_idx: int, track_id: int) -> dict[str, Any]:
        """Compare CV/LSTM/Adaptive predictions at frame_idx against subsequent observations."""
        frame = self.get_frame(frame_idx)
        if frame is None:
            return {"status": "unavailable"}
        target = None
        for tr in frame.get("tracks") or ():
            if int(tr.get("track_id", -999)) == int(track_id):
                target = tr
                break
        if target is None:
            return {"status": "unavailable"}

        future = self.get_future_observed_trajectory(frame_idx, int(track_id), max_steps=30)
        if not future:
            return {
                "status": "pending_future_frames",
                "matched_steps": 0,
                "cv": None,
                "lstm": None,
                "adaptive": None,
            }

        trajs = target.get("trajectories") or {}

        def _err(pred_pts: Optional[list[list[float]]]) -> Optional[dict[str, float]]:
            if not pred_pts:
                return None
            errs: list[float] = []
            for dt, gx, gy in future:
                idx = int(round(dt / 0.1)) - 1
                if 0 <= idx < len(pred_pts):
                    px, py = pred_pts[idx]
                    d = math.hypot(gx - float(px), gy - float(py))
                    if math.isfinite(d):
                        errs.append(d)
            if not errs:
                return None
            return {
                "ade_m": round(sum(errs) / len(errs), 3),
                "fde_m": round(errs[-1], 3),
                "steps": len(errs),
            }

        return {
            "status": "evaluated",
            "matched_steps": len(future),
            "cv": _err(trajs.get("cv")),
            "lstm": _err(trajs.get("lstm")),
            "adaptive": _err(trajs.get("adaptive")),
        }

    def get_delayed_eval_metrics(self, up_to_time_s: Optional[float] = None) -> dict[str, Any]:
        """Return cumulative delayed CV, LSTM, and Adaptive ADE/FDE metrics up to current time."""
        if self.eval_df is None or len(self.eval_df) == 0:
            return {"available": False, "count": 0}

        df = self.eval_df
        if up_to_time_s is not None and "t_eval_s" in df.columns:
            df = df[pd.to_numeric(df["t_eval_s"], errors="coerce") <= float(up_to_time_s) + 1e-6]

        if len(df) == 0:
            return {"available": False, "count": 0}

        def _mean_col(col: str) -> Optional[float]:
            if col not in df.columns:
                return None
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            return round(float(s.mean()), 3) if len(s) else None

        wins = 0
        if {"ade_m", "cv_ade_m"}.issubset(df.columns):
            a = pd.to_numeric(df["ade_m"], errors="coerce")
            c = pd.to_numeric(df["cv_ade_m"], errors="coerce")
            wins = int((a < c).sum())
        elif {"gru_v3_ade_m", "cv_ade_m"}.issubset(df.columns):
            g = pd.to_numeric(df["gru_v3_ade_m"], errors="coerce")
            c = pd.to_numeric(df["cv_ade_m"], errors="coerce")
            valid = g.notna() & c.notna()
            wins = int((g[valid] < c[valid]).sum())

        gru_ade = _mean_col("gru_v3_ade_m")
        gru_fde = _mean_col("gru_v3_fde_m")
        paired_cv_ade = None
        paired_cv_fde = None
        if {"gru_v3_ade_m", "cv_ade_m"}.issubset(df.columns):
            sub_p = df[df["gru_v3_ade_m"].notna()]
            if len(sub_p):
                s_ca = pd.to_numeric(sub_p["cv_ade_m"], errors="coerce").dropna()
                s_cf = pd.to_numeric(sub_p["cv_fde_m"], errors="coerce").dropna() if "cv_fde_m" in sub_p else pd.Series(dtype=float)
                paired_cv_ade = round(float(s_ca.mean()), 3) if len(s_ca) else None
                paired_cv_fde = round(float(s_cf.mean()), 3) if len(s_cf) else None

        return {
            "available": True,
            "count": int(len(df)),
            "cv_ade_m": _mean_col("cv_ade_m"),
            "cv_fde_m": _mean_col("cv_fde_m"),
            "paired_cv_ade_m": paired_cv_ade,
            "paired_cv_fde_m": paired_cv_fde,
            "lstm_ade_m": _mean_col("lstm_ade_m"),
            "lstm_fde_m": _mean_col("lstm_fde_m"),
            "adaptive_ade_m": _mean_col("ade_m"),
            "adaptive_fde_m": _mean_col("fde_m"),
            "gru_v3_ade_m": gru_ade,
            "gru_v3_fde_m": gru_fde,
            "adaptive_beats_cv_wins": wins,
        }
