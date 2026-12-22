"""Generate a reproducible SUMO-based mixed highway trajectory dataset (roadwise_highway_v3.npz).

Uses SUMO random seeds 1001..1012 completely disjoint from P5/P6 evaluation seeds (42..48).
Perturbs extracted 10 Hz world tracks with realistic Kalman radar-tracker position/velocity
noise and simulated short occlusion coasting intervals while keeping clean ground-truth
future trajectories ``(30, 2)``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prediction.adaptive_predictor import calculate_behavior
from simulation.webots.worlds.scenarios.generate_scenarios import (
    VTYPES_XML,
    _build_highway_net_xml,
    _pick_type,
)

OUT_NPZ = PROJECT_ROOT / "datasets" / "processed" / "roadwise_highway_v3.npz"
META_JSON = PROJECT_ROOT / "datasets" / "processed" / "roadwise_highway_v3_meta.json"

# Strictly disjoint seeds from P5/P6 evaluation (42..48)
TRAIN_SEEDS = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]
VAL_SEEDS = [1009, 1010]
TEST_SEEDS = [1011, 1012]

CLASS_WEIGHTS = [
    ("car", 0.55),
    ("motorcycle", 0.20),
    ("bus", 0.10),
    ("truck", 0.08),
    ("trailer", 0.07),
]


def _find_sumo() -> str:
    found = shutil.which("sumo")
    if found:
        return found
    fallback = Path(r"C:\Program Files\Webots\projects\default\resources\sumo\bin\sumo.exe")
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("SUMO executable not found in PATH or Webots resources.")


def _simulate_sumo_episode(
    sumo_exe: str,
    net_xml: str,
    seed: int,
    duration_s: float = 45.0,
) -> dict[str, dict]:
    """Run one randomized mixed-traffic + braking SUMO episode and return 10 Hz tracks."""
    rng = random.Random(seed)
    lines = [
        '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">',
        '  <route id="0" edges="1"/>',
        '  <route id="1" edges="0"/>',
        VTYPES_XML,
        '  <vType id="agile_car" accel="2.8" decel="6.0" sigma="0.4" length="4.8" minGap="2.2" maxSpeed="28.0" speedFactor="1.05" speedDev="0.15" lcStrategic="2.5" lcCooperative="0.3" lcSpeedGain="8.0"/>',
    ]
    vid = 0
    for route_id in ("1", "0"):
        for lane_idx in (1, 2, 3):
            for k in reversed(range(28)):
                pos = 60.0 + k * 85.0 + rng.uniform(-8.0, 8.0)
                vtype = "agile_car" if rng.random() < 0.22 else _pick_type(rng, CLASS_WEIGHTS)
                lines.append(
                    f'  <vehicle id="tr_{vid}" type="{vtype}" route="{route_id}" '
                    f'depart="0" departLane="{lane_idx}" departPos="{pos:.2f}" departSpeed="max"/>'
                )
                vid += 1
    lines.append("</routes>")
    routes_xml = "\n".join(lines) + "\n"

    # Inject reproducible braking + temporary lane closure pulses inside each episode
    t_b1 = rng.uniform(10.0, 16.0)
    t_b2 = rng.uniform(25.0, 32.0)
    t_lc = rng.uniform(16.0, 23.0)
    add_xml = (
        "<additional>\n"
        '  <variableSpeedSign id="ep_brake_02" lanes="0_2">\n'
        '    <step time="0.0" speed="28.0"/>\n'
        f'    <step time="{t_b1:.1f}" speed="{rng.uniform(4.0, 9.0):.1f}"/>\n'
        f'    <step time="{t_b1 + 5.5:.1f}" speed="25.0"/>\n'
        f'    <step time="{t_b2:.1f}" speed="{rng.uniform(3.5, 8.0):.1f}"/>\n'
        f'    <step time="{t_b2 + 5.5:.1f}" speed="26.0"/>\n'
        "  </variableSpeedSign>\n"
        '  <variableSpeedSign id="ep_brake_12" lanes="1_2">\n'
        '    <step time="0.0" speed="28.0"/>\n'
        f'    <step time="{t_b1 + 3.0:.1f}" speed="{rng.uniform(5.0, 10.0):.1f}"/>\n'
        f'    <step time="{t_b1 + 8.5:.1f}" speed="25.0"/>\n'
        "  </variableSpeedSign>\n"
        '  <rerouter id="ep_merge" edges="0">\n'
        f'    <interval begin="{t_lc:.1f}" end="{t_lc + 5.0:.1f}">\n'
        '      <closingLaneReroute id="0_3" disallow="all"/>\n'
        "    </interval>\n"
        "  </rerouter>\n"
        "</additional>\n"
    )
    cfg_xml = (
        "<?xml version='1.0' encoding='UTF-8'?>\n"
        "<configuration>\n"
        "  <input>\n"
        '    <net-file value="sumo.net.xml"/>\n'
        '    <route-files value="sumo.rou.xml"/>\n'
        '    <additional-files value="sumo.add.xml"/>\n'
        "  </input>\n"
        f'  <time><begin value="0"/><end value="{duration_s}"/><step-length value="0.1"/></time>\n'
        '  <processing><step-method.ballistic value="true"/></processing>\n'
        '  <report><no-step-log value="true"/></report>\n'
        "</configuration>\n"
    )

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / "sumo.net.xml").write_text(net_xml, encoding="utf-8")
        (td_path / "sumo.rou.xml").write_text(routes_xml, encoding="utf-8")
        (td_path / "sumo.add.xml").write_text(add_xml, encoding="utf-8")
        (td_path / "sumo.sumocfg").write_text(cfg_xml, encoding="utf-8")
        fcd_path = td_path / "fcd.xml"

        res = subprocess.run(
            [sumo_exe, "-c", str(td_path / "sumo.sumocfg"), "--seed", str(seed), "--fcd-output", str(fcd_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        _ = res

        tracks: dict[str, dict] = {}
        root = ET.parse(fcd_path).getroot()
        for ts in root.findall("timestep"):
            t = float(ts.attrib["time"])
            for veh in ts.findall("vehicle"):
                vid_s = veh.attrib["id"]
                x_w = float(veh.attrib["x"]) - 5000.0
                y_w = float(veh.attrib["y"]) - 8.75
                spd = float(veh.attrib["speed"])
                # SUMO angle: deg clockwise from +Y (North)
                ang_rad = float(veh.attrib["angle"]) * np.pi / 180.0
                vx_w = spd * np.sin(ang_rad)
                vy_w = spd * np.cos(ang_rad)
                vtype = veh.attrib.get("type", "car")
                cls = "car" if vtype == "agile_car" else vtype
                rec = tracks.setdefault(vid_s, {"class": cls, "samples": []})
                rec["samples"].append((t, x_w, y_w, vx_w, vy_w))
        return tracks


def _apply_radar_noise_and_occlusion(
    hist_clean: np.ndarray,
    rng: np.random.Generator,
    apply_noise: bool = True,
) -> tuple[np.ndarray, int]:
    """Perturb clean 50x4 world kinematics with realistic radar tracker noise & coasting."""
    if not apply_noise:
        return hist_clean.copy(), 0

    noisy = hist_clean.copy()
    # Small systematic radar position + Kalman velocity jitter
    pos_sigma = float(rng.uniform(0.08, 0.28))
    vel_sigma = float(rng.uniform(0.15, 0.55))
    noisy[:, :2] += rng.normal(0.0, pos_sigma, size=(50, 2)).astype(np.float32)
    noisy[:, 2:4] += rng.normal(0.0, vel_sigma, size=(50, 2)).astype(np.float32)

    had_coasting = 0
    if rng.random() < 0.35:
        had_coasting = 1
        gap_len = int(rng.integers(2, 8))  # 0.2s .. 0.7s coast
        start = int(rng.integers(10, 48 - gap_len))
        # Coast with constant velocity from start-1 (matching Kalman coast dynamics)
        v_hold = noisy[start - 1, 2:4].copy()
        p_cur = noisy[start - 1, :2].copy()
        for k in range(start, start + gap_len):
            p_cur = p_cur + v_hold * 0.1
            noisy[k, :2] = p_cur
            noisy[k, 2:4] = v_hold

    # Re-zero final observed position at origin as required by ROADWISE contract
    noisy[:, 0] -= noisy[-1, 0]
    noisy[:, 1] -= noisy[-1, 1]
    return noisy, had_coasting


def build_dataset(
    max_per_episode: int = 240,
    output_npz: Path = OUT_NPZ,
    meta_json: Path = META_JSON,
) -> dict:
    sumo_exe = _find_sumo()
    net_xml = _build_highway_net_xml()
    rng = np.random.default_rng(202606)

    inputs_list = []
    targets_list = []
    split_list = []
    beh_list = []
    cls_list = []
    occ_list = []
    seed_list = []

    all_splits = (
        [(s, "train") for s in TRAIN_SEEDS]
        + [(s, "val") for s in VAL_SEEDS]
        + [(s, "test") for s in TEST_SEEDS]
    )

    for seed, split_name in all_splits:
        ep_tracks = _simulate_sumo_episode(sumo_exe, net_xml, seed=seed, duration_s=45.0)
        cand_windows = []
        for vid_s, info in ep_tracks.items():
            arr = np.asarray(info["samples"], dtype=np.float32)
            if len(arr) < 82:
                continue
            # Sample non-trivial overlapping windows separated by 2.0 s
            for idx in range(49, len(arr) - 30, 20):
                hist = arr[idx - 49 : idx + 1, 1:5].copy()
                fut = arr[idx + 1 : idx + 31, 1:3].copy()
                origin = hist[-1, :2].copy()
                hist[:, :2] -= origin
                fut -= origin
                if not (np.isfinite(hist).all() and np.isfinite(fut).all()):
                    continue
                beh = calculate_behavior(hist)
                noisy_hist, had_coast = _apply_radar_noise_and_occlusion(hist, rng, apply_noise=True)
                cand_windows.append((noisy_hist, fut, beh, info["class"], had_coast))

        # Prioritize balance so turning/changing_speed aren't swamped by stable cruising
        non_stable = [w for w in cand_windows if w[2] != "stable"]
        stable = [w for w in cand_windows if w[2] == "stable"]
        rng.shuffle(non_stable)
        rng.shuffle(stable)
        n_non = min(len(non_stable), int(0.65 * max_per_episode))
        n_st = min(len(stable), max_per_episode - n_non)
        chosen = non_stable[:n_non] + stable[:n_st]
        for nh, fut, beh, vcls, hc in chosen:
            inputs_list.append(nh)
            targets_list.append(fut)
            split_list.append(split_name)
            beh_list.append(beh)
            cls_list.append(vcls)
            occ_list.append(hc)
            seed_list.append(seed)

    inputs = np.stack(inputs_list, axis=0).astype(np.float32)
    targets = np.stack(targets_list, axis=0).astype(np.float32)
    splits = np.array(split_list)
    train_idx = np.where(splits == "train")[0].astype(np.int64)
    val_idx = np.where(splits == "val")[0].astype(np.int64)
    test_idx = np.where(splits == "test")[0].astype(np.int64)

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        inputs=inputs,
        targets=targets,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        behaviors=np.array(beh_list),
        vehicle_classes=np.array(cls_list),
        had_coasting=np.array(occ_list, dtype=np.int64),
        episode_seeds=np.array(seed_list, dtype=np.int64),
        synthetic_radar_noise=np.array([1], dtype=np.int64),
    )

    try:
        rel_npz = output_npz.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        rel_npz = output_npz.as_posix()

    meta = {
        "dataset_path": rel_npz,
        "provenance": "SUMO 1.29 synthetic mixed highway episodes + simulated radar noise & coasting gaps",
        "disjoint_evaluation_guarantee": "SUMO seeds 1001..1012; completely disjoint from P5/P6 live seeds 42..48 and AV2 val/test",
        "total_samples": int(len(inputs)),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
        "behavior_counts": {b: int(np.sum(np.array(beh_list) == b)) for b in sorted(set(beh_list))},
        "class_counts": {c: int(np.sum(np.array(cls_list) == c)) for c in sorted(set(cls_list))},
        "coasting_samples": int(sum(occ_list)),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-episode", type=int, default=240)
    args = parser.parse_args()
    build_dataset(max_per_episode=args.max_per_episode)
