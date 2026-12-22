"""Phase 3 Investigation: GRU v3 vs Constant Velocity across offline splits, live classes, horizons, and maneuvers."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prediction.adaptive_predictor import predict_constant_velocity
from prediction.predictor_v3 import CHECKPOINT_V3_PATH, load_v3_model, predict_with_v3_model_batch

EXP_DIR = PROJECT_ROOT / "experiments"
HW_NPZ = PROJECT_ROOT / "datasets" / "processed" / "roadwise_highway_v3.npz"
AV2_NPZ = PROJECT_ROOT / "datasets" / "processed" / "roadwise_dataset_v2.npz"
OUT_JSON = EXP_DIR / "p7_gru_vs_cv_analysis.json"


def _eval_offline_split(name: str, npz_path: Path, split_key: str) -> dict[str, Any]:
    d = np.load(npz_path)
    idxs = d[split_key]
    x = d["inputs"][idxs].astype(np.float32)
    y = d["targets"][idxs].astype(np.float32)
    outs = predict_with_v3_model_batch(x, CHECKPOINT_V3_PATH)

    cv_errs = []
    v3_errs = []
    ad_errs = []
    speeds = np.hypot(x[:, -1, 2], x[:, -1, 3])

    for i, o in enumerate(outs):
        cv = predict_constant_velocity(x[i], horizon=30, dt=0.1)
        cv_errs.append(np.linalg.norm(cv - y[i], axis=-1))
        v3_errs.append(np.linalg.norm(o["v3_prediction"] - y[i], axis=-1))
        ad_errs.append(np.linalg.norm(o["prediction"] - y[i], axis=-1))

    cv_e = np.asarray(cv_errs)
    v3_e = np.asarray(v3_errs)
    ad_e = np.asarray(ad_errs)

    low_mask = speeds < 12.5
    high_mask = speeds >= 12.5

    def _pack(sub_cv, sub_v3, sub_ad):
        if len(sub_cv) == 0:
            return {"count": 0}
        return {
            "count": int(len(sub_cv)),
            "cv_ade_m": round(float(sub_cv.mean()), 4),
            "cv_fde_m": round(float(sub_cv[:, -1].mean()), 4),
            "gru_v3_ade_m": round(float(sub_v3.mean()), 4),
            "gru_v3_fde_m": round(float(sub_v3[:, -1].mean()), 4),
            "adaptive_v3_ade_m": round(float(sub_ad.mean()), 4),
            "adaptive_v3_fde_m": round(float(sub_ad[:, -1].mean()), 4),
            "horizons": {
                "0.6s": {"cv": round(float(sub_cv[:, 5].mean()), 4), "gru_v3": round(float(sub_v3[:, 5].mean()), 4)},
                "1.0s": {"cv": round(float(sub_cv[:, 9].mean()), 4), "gru_v3": round(float(sub_v3[:, 9].mean()), 4)},
                "2.0s": {"cv": round(float(sub_cv[:, 19].mean()), 4), "gru_v3": round(float(sub_v3[:, 19].mean()), 4)},
                "3.0s": {"cv": round(float(sub_cv[:, 29].mean()), 4), "gru_v3": round(float(sub_v3[:, 29].mean()), 4)},
            },
        }

    return {
        "split": name,
        "mean_speed_mps": round(float(speeds.mean()), 3),
        "median_speed_mps": round(float(np.median(speeds)), 3),
        "all": _pack(cv_e, v3_e, ad_e),
        "speed_lt_12_5_mps": _pack(cv_e[low_mask], v3_e[low_mask], ad_e[low_mask]),
        "speed_ge_12_5_mps": _pack(cv_e[high_mask], v3_e[high_mask], ad_e[high_mask]),
    }


def _eval_live_frames_multistep(run_dir: Path) -> dict[str, Any]:
    fs = [json.loads(l) for l in (run_dir / "shadow_frames.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gt_map: dict[tuple[str, float], tuple[float, float]] = {}
    for f in fs:
        ts = round(float(f["sim_time_s"]), 1)
        for g in f.get("sumo_eval_ground_truth") or ():
            gt_map[(str(g["sumo_id"]), ts)] = (float(g["x"]), float(g["y"]))

    by_cls: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    all_paired: list[tuple[np.ndarray, np.ndarray]] = []
    for f in fs:
        t0 = float(f["sim_time_s"])
        for tr in f.get("tracks") or ():
            sid = tr.get("eval_sumo_id")
            v3 = (tr.get("trajectories") or {}).get("v3")
            cv = (tr.get("trajectories") or {}).get("cv")
            if not sid or not v3 or not cv:
                continue
            c_arr = np.full(15, np.nan, dtype=np.float64)
            v_arr = np.full(15, np.nan, dtype=np.float64)
            for k in range(min(15, len(cv), len(v3))):
                tk = round(t0 + 0.2 * (k + 1), 1)
                gt = gt_map.get((str(sid), tk))
                if gt is not None:
                    c_arr[k] = math.hypot(cv[k][0] - gt[0], cv[k][1] - gt[1])
                    v_arr[k] = math.hypot(v3[k][0] - gt[0], v3[k][1] - gt[1])
            if np.sum(np.isfinite(c_arr)) >= 12 and np.isfinite(c_arr[14]):
                cls = str(tr.get("vehicle_class", "unknown"))
                by_cls.setdefault(cls, []).append((c_arr, v_arr))
                all_paired.append((c_arr, v_arr))

    def _agg(pairs):
        if not pairs:
            return {"count": 0}
        cs = np.stack([p[0] for p in pairs], axis=0)
        vs = np.stack([p[1] for p in pairs], axis=0)
        return {
            "count": int(len(pairs)),
            "cv_ade_m": round(float(np.nanmean(cs)), 4),
            "cv_fde_m": round(float(np.nanmean(cs[:, 14])), 4),
            "gru_v3_ade_m": round(float(np.nanmean(vs)), 4),
            "gru_v3_fde_m": round(float(np.nanmean(vs[:, 14])), 4),
            "horizons": {
                "0.6s": {"cv": round(float(np.nanmean(cs[:, 2])), 4), "gru_v3": round(float(np.nanmean(vs[:, 2])), 4)},
                "1.0s": {"cv": round(float(np.nanmean(cs[:, 4])), 4), "gru_v3": round(float(np.nanmean(vs[:, 4])), 4)},
                "2.0s": {"cv": round(float(np.nanmean(cs[:, 9])), 4), "gru_v3": round(float(np.nanmean(vs[:, 9])), 4)},
                "3.0s": {"cv": round(float(np.nanmean(cs[:, 14])), 4), "gru_v3": round(float(np.nanmean(vs[:, 14])), 4)},
            },
        }

    return {
        "run_dir": run_dir.name,
        "paired_all": _agg(all_paired),
        "by_class": {k: _agg(v) for k, v in sorted(by_cls.items())},
    }


def main() -> None:
    load_v3_model(CHECKPOINT_V3_PATH)
    t_steps = np.arange(-49, 1, dtype=np.float32) * 0.1
    straight_probe = []
    for vx in (-5.0, -8.5, -11.5, -15.0, -20.0, -25.0, 11.5):
        h = np.zeros((50, 4), dtype=np.float32)
        h[:, 0] = vx * t_steps
        h[:, 2] = vx
        out = predict_with_v3_model_batch([h], CHECKPOINT_V3_PATH)[0]
        cv = h[-1, 2:4] * np.arange(1, 31)[:, None] * 0.1
        d = out["v3_prediction"] - cv
        straight_probe.append({
            "vx_mps": vx,
            "final_delta_mu_x_m": round(float(d[-1, 0]), 4),
            "final_delta_mu_y_m": round(float(d[-1, 1]), 4),
            "ade_vs_cv_m": round(float(np.linalg.norm(d, axis=1).mean()), 4),
            "fde_vs_cv_m": round(float(np.linalg.norm(d[-1])), 4),
        })

    live_runs = {
        "straight_c1": _eval_live_frames_multistep(EXP_DIR / "p7t_c1_constant_20261221_214431"),
        "cut_in_d1": _eval_live_frames_multistep(EXP_DIR / "p7t_d1_cutin_20261221_215310"),
        "braking_d2": _eval_live_frames_multistep(EXP_DIR / "p7t_d2_sudden_brake_20261221_214948"),
        "merging_d4": _eval_live_frames_multistep(EXP_DIR / "p7t_d4_merging_20261221_215444"),
        "mixed_e1_orig": _eval_live_frames_multistep(EXP_DIR / "p7t_e1_mixed_20261222_100153"),
    }

    out = {
        "offline_highway_test": _eval_offline_split("highway_v3_test", HW_NPZ, "test_indices"),
        "offline_av2_test": _eval_offline_split("av2_v2_test", AV2_NPZ, "test_indices"),
        "noiseless_straight_probe": straight_probe,
        "live_multistep_paired": live_runs,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
