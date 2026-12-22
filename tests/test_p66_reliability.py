"""Unit & regression tests for P6.6 tracking reliability, async logging, and offline/safety checks."""

import json
import math
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from perception.radar_tracker import TRACK_REID_MAX_AGE_SECONDS, WorldRadarTracker
from simulation.webots.controllers.roadwise_controller.roadwise_controller import (
    ShadowModeLogger,
    ShadowModePipeline,
)
from vehicle.state import VehicleState
from tests.test_p42_dense_tracking_and_footprints import _make_detection


def test_p66_short_100hz_glint_expires_quickly_while_mature_track_coasts_full():
    tracker = WorldRadarTracker(max_age_seconds=1.20)
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, math.pi)

    # Young 100 Hz reflection seen for only 50 ms (hits=5 -> seen_duration=0.04 s)
    for k in range(5):
        t = (k + 1) * 0.01
        ego = VehicleState("EGO", -100.0 - 20.0 * t, 6.875, -20.0, 0.0, math.pi)
        tr_x = -130.0 - 15.0 * t
        tracker.update([_make_detection(ego, tr_x, 6.875, -15.0, 0.0)], ego, t)

    assert len(tracker.tracks) == 1
    # Should expire by t = 0.05 + 0.50 = 0.55 s rather than lingering for 1.20 s
    assert tracker.update([], ego, 0.60) == []
    # Short glints (< 0.40 s tenure) must NOT enter dormant Re-ID gallery
    assert len(tracker._dormant_tracks) == 0


def test_p66_redundant_coasting_duplicate_pruned_under_active_track():
    tracker = WorldRadarTracker(max_age_seconds=1.20)
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, math.pi)

    # Establish active confirmed track at -130 m
    for k in range(15):
        t = (k + 1) * 0.1
        ego = VehicleState("EGO", -100.0 - 20.0 * t, 6.875, -20.0, 0.0, math.pi)
        tx = -130.0 - 18.0 * t
        tracker.update([_make_detection(ego, tx, 6.875, -18.0, 0.0)], ego, t)

    # Also simulate a second detection arriving briefly, forming a young secondary track slightly offset,
    # then becoming unmatched next tick while main active track remains right on top of the vehicle
    t16 = 1.6
    ego = VehicleState("EGO", -100.0 - 20.0 * t16, 6.875, -20.0, 0.0, math.pi)
    tx = -130.0 - 18.0 * t16
    det_main = _make_detection(ego, tx, 6.875, -18.0, 0.0)
    # Place second track outside duplicate suppression initially (3.5 m lateral/lon) then walk close
    det_other = _make_detection(ego, tx - 3.6, 6.875, -28.0, 0.0)
    tracks = tracker.update([det_main, det_other], ego, t16)
    assert len(tracks) == 2

    # Move det_other track right next to active track velocity/position and miss it so it coasts redundantly
    for sid, tr in tracker.tracks.items():
        if tr.hits < 5:
            tr._state[0] = tracker.tracks[1]._state[0] + 1.0
            tr._state[1] = tracker.tracks[1]._state[1]
            tr._state[2] = tracker.tracks[1]._state[2]
            tr._state[3] = tracker.tracks[1]._state[3]

    t17 = 1.7
    ego = VehicleState("EGO", -100.0 - 20.0 * t17, 6.875, -20.0, 0.0, math.pi)
    tracks_after = tracker.update([_make_detection(ego, -130.0 - 18.0 * t17, 6.875, -18.0, 0.0)], ego, t17)
    assert len(tracks_after) == 1
    assert tracks_after[0].track_id == 1
    assert tracker.duplicates_suppressed >= 1


def test_p66_extended_dormant_reid_bridges_3700ms_lane_change_occlusion():
    assert TRACK_REID_MAX_AGE_SECONDS >= 4.0
    tracker = WorldRadarTracker(max_age_seconds=1.20, reid_max_age_seconds=TRACK_REID_MAX_AGE_SECONDS)
    ego = VehicleState("EGO", -100.0, 6.875, -20.0, 0.0, math.pi)

    # Establish real car over 12 steps at 10 Hz (tenure 1.1 s, hits=12)
    for k in range(12):
        t = (k + 1) * 0.1
        ego = VehicleState("EGO", -100.0 - 20.0 * t, 6.875, -20.0, 0.0, math.pi)
        tx = -135.0 - 17.5 * t
        tracks = tracker.update([_make_detection(ego, tx, 3.2, -17.5, 0.0)], ego, t)
    assert len(tracks) == 1
    orig_id = tracks[0].track_id

    # 3.70 s total occlusion (exceeded old 3.5 s gallery if combined with slow coast, now bridges cleanly)
    for step in range(1, 38):
        t_m = 1.2 + step * 0.1
        ego = VehicleState("EGO", -100.0 - 20.0 * t_m, 6.875, -20.0, 0.0, math.pi)
        tracker.update([], ego, t_m)
    assert len(tracker.tracks) == 0

    # Vehicle reappears at t=5.0 s having shifted laterally by ~2.5 m (lane change behind trailer)
    t_re = 5.0
    ego = VehicleState("EGO", -100.0 - 20.0 * t_re, 6.875, -20.0, 0.0, math.pi)
    tx_re = -135.0 - 17.5 * t_re
    tracks_re = tracker.update([_make_detection(ego, tx_re, 5.6, -17.5, 0.0)], ego, t_re)
    assert len(tracks_re) == 1
    assert tracks_re[0].track_id == orig_id
    assert tracker.reid_recoveries == 1
    assert len(tracks_re[0].history) == 1  # Safe history reset


def test_p66_async_logger_drains_all_frames_cleanly(tmp_path):
    logger = ShadowModeLogger(log_dir=tmp_path, max_rows=20, flush_every=10, enable_frame_log=True)
    pipe = ShadowModePipeline(logger=logger)
    ego = VehicleState("EGO", -120.0, 6.875, -20.0, 0.0, math.pi)
    for k in range(12):
        pipe.step(timestamp=0.1 * (k + 1), ego_state=ego, active_tracks=[])
    logger.close()

    assert logger.frame_rows_written == 12
    lines = logger.frames_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 12
    first = json.loads(lines[0])
    last = json.loads(lines[-1])
    assert first["sim_step"] == 1 and last["sim_step"] == 12
