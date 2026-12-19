"""Member 5 scientific tests: pitch mapping, workload, GT comparison, simulation, GUI cache/API.

All synthetic and small (no dataset, no network, no model). Hand-constructed expectations come from
tests/phase3/fixtures/member_cases.json['member5'] (read-only shared catalogue) plus cases built here.
Float geometry tolerance: 1e-6 m for exact algebraic cases, 0.05 m for the fitted synthetic fisheye camera.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
CASES = json.loads((ROOT / "tests/phase3/fixtures/member_cases.json").read_text(encoding="utf-8"))["member5"]
P = importlib.import_module("soccertrack.phase3.pitch")
W = importlib.import_module("soccertrack.phase3.workload")
NO_SMOOTH = {"smoothing": {"method": "none"}}


def pitch_df(frames, x, y, tid=1, quality=1):
    return pd.DataFrame({"frame": np.asarray(frames, dtype="int64"), "track_id": np.int64(tid),
                         "x_m": np.asarray(x, float), "y_m": np.asarray(y, float), "quality": np.int64(quality)})


# ---------------------------------------------------------------------------------------------------- import safety
def test_facades_import_without_opencv():
    code = ("import sys, soccertrack.phase3.pitch, soccertrack.phase3.workload; "
            "assert not ({'cv2','torch','ultralytics'} & set(sys.modules))")
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                       env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------------------------------------------- projection
def test_shared_case_projection_affine():
    c = CASES["projection"]
    m = P.fit_mapping({"image_to_pitch_matrix": c["affine_image_to_pitch"]})
    assert np.allclose(m.image_to_pitch(np.array([c["image_point"]])), [c["expected_pitch_m"]], atol=1e-9)
    assert np.allclose(m.pitch_to_image(np.array([c["expected_pitch_m"]])), [c["image_point"]], atol=1e-6)


def test_corner_to_canonical_direction_and_units():
    # far-left corner (0,0) -> (-52.5, +34): left of the camera view, far touchline = +y ("up")
    assert np.allclose(P.corner_to_canonical([[0, 0], [105, 68], [52.5, 34]]), [[-52.5, 34], [52.5, -34], [0, 0]])
    flipped = {"y0_touchline_at_image_top": False, "x0_goal_at_image_left": False}
    pts = np.array([[10.0, 5.0], [80.0, 60.0]])
    assert np.allclose(P.canonical_to_corner(P.corner_to_canonical(pts, flipped), flipped), pts)
    assert np.allclose(P.corner_to_canonical([[0, 0]], flipped), [[52.5, -34]])


def _camera():
    """Known fisheye camera 30 m behind / 20 m above the near touchline (pitch frame: z points down)."""
    import cv2

    C, T = np.array([52.5, 98.0, -20.0]), np.array([52.5, 30.0, 0.0])
    f = (T - C) / np.linalg.norm(T - C)
    r = np.cross([0, 0, 1.0], f)
    r /= np.linalg.norm(r)
    R = np.stack([r, np.cross(f, r), f])
    rvec, _ = cv2.Rodrigues(R)
    K = np.array([[1400.0, 0, 2048], [0, 1400.0, 540], [0, 0, 1]])
    D = np.array([[-0.05], [0.02], [0.0], [0.0]])
    return rvec, -R @ C.reshape(3, 1), K, D


def _project(points_xy):
    import cv2

    rvec, tvec, K, D = _camera()
    obj = np.c_[np.asarray(points_xy, float), np.zeros(len(points_xy))].reshape(-1, 1, 3)
    return cv2.fisheye.projectPoints(obj, rvec, tvec, K, D)[0].reshape(-1, 2)


def _synthetic_camera_keypoints(tmp_path: Path, flip_y=False):
    """Project a real-pitch landmark set through the known camera and write <match>_keypoints.json."""
    xs = [0, 5.5, 11, 16.5, 22, 33, 44, 52.5, 61, 72, 83, 88.5, 94, 99.5, 105]
    pts = [(x, y) for x in xs for y in (0.0, 68.0)] + [(x, y) for x in (0, 16.5, 88.5, 105) for y in (13.84, 54.16)] \
        + [(52.5, 24.85), (52.5, 43.15), (43.35, 34.0), (61.65, 34.0), (5.5, 24.84), (99.5, 43.16)]
    img = _project(pts)
    if flip_y:  # mirror the image vertically: the y=68 touchline is now at the top
        img[:, 1] = 1080 - img[:, 1]
    data = {f"({x:g},{y:g})": [float(u), float(v)] for (x, y), (u, v) in zip(pts, img)}
    (tmp_path / "999005_keypoints.json").write_text(json.dumps(data), encoding="utf-8")
    return np.array(pts), img


def test_fisheye_calibration_recovers_known_synthetic_camera(tmp_path):
    pitch, img = _synthetic_camera_keypoints(tmp_path)
    assert img[:, 0].min() > 0 and img[:, 0].max() < 4096 and img[:, 1].min() > 0 and img[:, 1].max() < 1080
    cal = P.load_calibration("999005", tmp_path, (4096, 1080))
    assert cal["orientation"] == {"y0_touchline_at_image_top": True, "x0_goal_at_image_left": True}
    assert set(cal["sha256"]) == {"keypoints"} and len(cal["sha256"]["keypoints"]) == 64
    spot = _project([[11.0, 34.0], [70.0, 10.0]])  # unseen points: penalty spot and an open-play position
    for method in ("fisheye_homography", "fisheye_homography_poly"):
        m = P.fit_mapping(cal, method)
        assert np.max(P.landmark_errors(m, cal)) < 0.05, method
        assert np.allclose(m.image_to_pitch(spot), [[-41.5, 0.0], [17.5, 24.0]], atol=0.05), method
        assert np.allclose(m.image_to_pitch(m.pitch_to_image(np.array([[10.0, -20.0]]))), [[10.0, -20.0]], atol=1e-3)
        assert P.mapping_regularity(m, cal)["fold_free"]
    loo = P.leave_one_out_error(cal, "fisheye_homography")
    assert np.nanmax(loo) < 0.1 and not np.isnan(loo).any()
    raw = P.fit_mapping(cal, "raw_homography")
    assert np.median(P.landmark_errors(raw, cal)) > 0.2  # ignoring the lens is measurably worse


def test_orientation_is_measured_not_assumed(tmp_path):
    _synthetic_camera_keypoints(tmp_path, flip_y=True)
    cal = P.load_calibration("999005", tmp_path, (4096, 1080))
    assert cal["orientation"]["y0_touchline_at_image_top"] is False
    m = P.fit_mapping(cal, "raw_homography")
    # the y=68 touchline is now at the image top, so it must still map to the far side (+34 m, "up")
    top = cal["image_px"][np.isclose(cal["pitch_corner_m"][:, 1], 68.0)]
    bottom = cal["image_px"][np.isclose(cal["pitch_corner_m"][:, 1], 0.0)]
    assert np.all(m.image_to_pitch(top)[:, 1] > 20) and np.all(m.image_to_pitch(bottom)[:, 1] < -20)


def test_calibration_missing_is_an_explicit_blocker(tmp_path):
    with pytest.raises(FileNotFoundError):
        P.load_calibration("999005", tmp_path, (4096, 1080))


def test_invalid_projection_omitted_and_recorded():
    c = CASES["invalid_projection"]
    m = P.fit_mapping({"image_to_pitch_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})  # pixels == metres (canonical)
    tracks = pd.DataFrame({"frame": [0, 0, 1], "track_id": [1, 2, 1], "x": [-1.0 + 0, c["x_m"] - 1.0, 9.0],
                           "y": [-10.0, c["y_m"] - 2.0, -10.0], "w": [2.0, 2.0, 2.0], "h": [2.0, 2.0, 2.0],
                           "score": [1.0, 1.0, 1.0]})
    pitch, rej = P.project_tracks(tracks, m, image_size=None, truncation_ratio=None)
    assert list(pitch.columns) == ["frame", "track_id", "x_m", "y_m", "quality"]
    assert len(pitch) == 2 and 2 not in set(pitch["track_id"])
    assert len(rej) == 1 and rej.iloc[0]["reason"] == "out_of_pitch" and rej.iloc[0]["x_m"] == pytest.approx(60)
    from soccertrack.contracts import validate_pitch_tracks
    validate_pitch_tracks(pitch)
    assert pitch["x_m"].abs().max() <= 52.5  # never clipped into apparently valid movement: row omitted instead
    df = P.to_pitch(tracks, m, (105.0, 68.0))
    assert len(df.attrs["rejections"]) == 1
    with pytest.raises(ValueError):
        P.project_tracks(tracks, m, (100.0, 64.0))


def test_nonfinite_projection_recorded():
    m = P.fit_mapping({"image_to_pitch_matrix": [[1, 0, 0], [0, 1, 0], [0, 1, 0.0001]]})  # w=0 on the line y=-1e-4
    tracks = pd.DataFrame({"frame": [0], "track_id": [1], "x": [5.0], "y": [-2.0], "w": [2.0], "h": [2.0 - 1e-4],
                           "score": [1.0]})
    pitch, rej = P.project_tracks(tracks, m, truncation_ratio=None)
    assert len(pitch) == 0 and rej.iloc[0]["reason"] in ("nonfinite_projection", "out_of_pitch")


def test_foot_point_quality_border_and_truncation():
    m = P.fit_mapping({"image_to_pitch_matrix": [[0.01, 0, -20], [0, 0.01, -5], [0, 0, 1]]})
    n = 30
    tracks = pd.DataFrame({"frame": np.arange(n), "track_id": 1, "x": 1000.0 + np.arange(n), "y": 400.0,
                           "w": 20.0, "h": 50.0, "score": 1.0})
    tracks.loc[15, "h"] = 20.0                    # truncated (occluded) box
    tracks.loc[20, ["y", "h"]] = [1030.0, 50.0]   # touches the bottom border of a 4096x1080 image
    pitch, _ = P.project_tracks(tracks, m, image_size=(4096, 1080))
    q = pitch.set_index("frame")["quality"]
    assert q[15] == 0 and q[20] == 0 and q.drop([15, 20]).eq(1).all()
    feet = P.foot_points(tracks.iloc[[0]])
    assert np.allclose(feet, [[1010.0, 450.0]])


# ---------------------------------------------------------------------------------------------------- workload
def test_shared_case_constant_velocity_distance_speed_acceleration():
    c = CASES["constant_velocity"]
    kin, wl = W.workload_pipeline(pitch_df(c["frames"], c["x_m"], c["y_m"]), "999005", "gt",
                                  {**NO_SMOOTH, "fps": c["fps"], "min_segment_frames": 1})
    assert wl["distance_m"].iloc[0] == pytest.approx(c["expected_distance_m"])
    assert np.allclose(kin["step_speed_mps"].iloc[1:], c["expected_interval_speed_mps"])
    assert np.allclose(kin["accel_mps2"], c["expected_interval_acceleration_mps2"])
    assert wl["mean_speed_mps"].iloc[0] == pytest.approx(1.0) and wl["duration_s"].iloc[0] == pytest.approx(0.08)


def test_shared_case_gap_policy_uses_real_elapsed_time():
    c = CASES["gap"]
    df = pitch_df(c["frames"], c["x_m"], c["y_m"])
    seg = W.segment_tracks(df, {"min_segment_frames": 1})
    assert seg["segment"].nunique() == 2 and seg["interpolated"].sum() == 0  # default: not bridged
    kin, wl = W.workload_pipeline(df, "999005", "gt", {**NO_SMOOTH, "fps": c["fps"], "min_segment_frames": 1})
    assert wl["distance_m"].iloc[0] == 0.0
    bridged = W.kinematics(W.smooth_positions(df, {**NO_SMOOTH, "gaps": {"max_interpolate_frames": 30},
                                                   "min_segment_frames": 1}), c["fps"])
    assert bridged["interpolated"].sum() == 24  # interpolated frames are flagged, never silent
    assert bridged["step_distance_m"].sum() == pytest.approx(1.0)
    assert bridged["t_s"].max() - bridged["t_s"].min() == pytest.approx(c["elapsed_seconds"])
    assert np.allclose(bridged["step_speed_mps"].iloc[1:], c["speed_if_same_valid_segment_mps"])


def test_missing_frames_short_gap_interpolated_long_gap_split():
    frames = [0, 1, 2, 4, 5, 6, 20, 21, 22]
    x = [0.0, 0.1, 0.2, 0.4, 0.5, 0.6, 2.0, 2.1, 2.2]
    seg = W.segment_tracks(pitch_df(frames, x, np.zeros(9)), {"min_segment_frames": 1})
    assert seg["segment"].nunique() == 2
    assert seg.loc[seg["frame"] == 3, "interpolated"].item() == 1
    assert seg.loc[seg["frame"] == 3, "x_m"].item() == pytest.approx(0.3)
    kin = W.kinematics(W.smooth_positions(pitch_df(frames, x, np.zeros(9)), {**NO_SMOOTH, "min_segment_frames": 1}),
                       25)
    assert kin["step_distance_m"].sum() == pytest.approx(0.6 + 0.2)  # the 2.0 m gap jump is never counted


def test_identity_breaks_never_merged():
    a = pitch_df([0, 1, 2, 3], [0, 0.1, 0.2, 0.3], [0] * 4, tid=1)
    b = pitch_df([4, 5, 6, 7], [10, 10.1, 10.2, 10.3], [0] * 4, tid=2)  # different ID: never joined to track 1
    kin, wl = W.workload_pipeline(pd.concat([a, b]), "999005", "pred", {**NO_SMOOTH, "min_segment_frames": 1})
    assert list(wl["track_id"]) == [1, 2]
    assert wl["distance_m"].sum() == pytest.approx(0.6)


def test_teleport_breaks_segment_but_jitter_does_not():
    rng = np.random.default_rng(0)
    n = 80
    x = 0.12 * np.arange(n) + rng.normal(0, 0.25, n)  # 3 m/s + 0.25 m jitter (single steps often > 12 m/s)
    x[40:] += 8.0                                      # persistent 8 m teleport (truncated-box artefact)
    seg = W.segment_tracks(pitch_df(np.arange(n), x, np.zeros(n)), {"min_segment_frames": 1})
    assert seg.attrs["breaks"]["implausible_step"] == 1
    assert seg[seg["frame"] == 40]["segment"].item() != seg[seg["frame"] == 39]["segment"].item()
    off = W.segment_tracks(pitch_df(np.arange(n), x, np.zeros(n)), {"min_segment_frames": 1,
                                                                     "max_step_speed_mps": None})
    assert off["segment"].nunique() == 1


def test_short_segments_excluded_and_counted():
    df = pitch_df(list(range(0, 30)) + list(range(40, 45)), np.linspace(0, 3, 35), np.zeros(35))
    seg = W.segment_tracks(df, {"min_segment_frames": 13})
    assert seg["frame"].max() == 29 and seg.attrs["breaks"]["short_segments_excluded"] == 1


def test_quality0_rows_become_gaps():
    df = pitch_df(range(10), np.arange(10) * 0.1, np.zeros(10))
    df.loc[5, "quality"] = 0
    seg = W.segment_tracks(df, {"min_segment_frames": 1})
    assert seg.loc[seg["frame"] == 5, "interpolated"].item() == 1


def test_savgol_matches_least_squares_definition():
    rng = np.random.default_rng(1)
    y = rng.normal(size=40)
    out = W.savgol_1d(y, 7, 2)
    for i in (0, 2, 3, 20, 36, 39):  # edges use the polynomial fit of the first / last window (scipy mode='interp')
        lo = min(max(i - 3, 0), len(y) - 7)
        p = np.polyfit(np.arange(lo, lo + 7), y[lo:lo + 7], 2)
        assert out[i] == pytest.approx(np.polyval(p, i))
    assert np.allclose(W.savgol_1d(0.5 * np.arange(30.0) ** 2, 13, 2), 0.5 * np.arange(30.0) ** 2)
    assert np.allclose(W.savgol_coefficients(5, 2), np.array([-3, 12, 17, 12, -3]) / 35)


def test_speed_bands_and_acceleration_events():
    fps = 25
    t = np.arange(0, 4, 1 / fps)
    v = np.where(t < 1, 2.0, np.where(t < 2, 6.0, np.where(t < 3, 8.0, 2.0)))  # m/s profile
    x = np.concatenate([[0], np.cumsum(v[1:] / fps)])
    cfg = {**NO_SMOOTH, "min_segment_frames": 1, "max_step_speed_mps": None, "min_event_s": 0.0}
    kin, wl = W.workload_pipeline(pitch_df(np.arange(len(t)), x, np.zeros(len(t))), "999005", "gt", cfg)
    row = wl.iloc[0]
    assert row["high_speed_distance_m"] == pytest.approx(6.0, abs=0.01)  # 1 s at 6 m/s in [5.5, 7)
    assert row["sprint_distance_m"] == pytest.approx(8.0, abs=0.01)      # 1 s at 8 m/s
    assert row["peak_speed_mps"] == pytest.approx(8.0)
    assert row["n_accel"] == 2 and row["n_decel"] == 1  # 2->6 and 6->8 steps up, 8->2 down (|a| >= 3 m/s^2)
    from soccertrack.contracts import WORKLOAD_COLUMNS
    assert tuple(wl.columns) == WORKLOAD_COLUMNS
    ext = W.extended_summary(kin, cfg)
    assert ext["share_0_5.5"].iloc[0] + ext["share_5.5_7"].iloc[0] + ext["share_7_max"].iloc[0] == pytest.approx(1.0)


def test_occupancy_grid_is_time_weighted():
    df = pitch_df(range(26), np.full(26, -50.0), np.full(26, 33.0))
    kin = W.kinematics(W.smooth_positions(df, {**NO_SMOOTH, "min_segment_frames": 1}), 25)
    H, xe, ye = W.occupancy_grid(kin)
    assert H.sum() == pytest.approx(1.0) and H[0, -1] == pytest.approx(1.0)  # 1 s in the far-left corner cell


# ---------------------------------------------------------------------------------------------------- comparison
def _tracks(rows):
    return pd.DataFrame(rows, columns=["frame", "track_id", "x", "y", "w", "h", "score"])


def test_match_tracks_to_gt_one_to_one():
    gt = _tracks([[0, 1, 0, 0, 10, 20, 1], [0, 2, 100, 0, 10, 20, 1]])
    pred = _tracks([[0, 7, 1, 0, 10, 20, .9], [0, 8, 2, 1, 10, 20, .8], [0, 9, 500, 0, 10, 20, .9]])
    m = W.match_tracks_to_gt(pred, gt, 0.5)
    assert len(m) == 1 and m.iloc[0][["pred_id", "gt_id"]].tolist() == [7, 1]


def test_player_view_new_identity_at_prediction_id_change():
    matches = pd.DataFrame({"frame": [0, 1, 2, 3], "pred_id": [7, 7, 9, 9], "gt_id": [1, 1, 1, 1], "iou": 0.9})
    pp = pd.DataFrame({"frame": [0, 1, 2, 3], "track_id": [7, 7, 9, 9], "x_m": [0, .1, 5.0, 5.1], "y_m": 0.0,
                       "quality": 1})
    pv = W.player_view_tracks(matches, pp)
    assert pv["track_id"].nunique() == 2  # the identity switch is not a 4.9 m jump inside one segment
    kin, wl = W.workload_pipeline(pv[["frame", "track_id", "x_m", "y_m", "quality"]], "999005", "pred",
                                  {**NO_SMOOTH, "min_segment_frames": 1})
    assert wl["distance_m"].sum() == pytest.approx(0.2)


def test_pair_tracks_purity_and_min_length():
    pred = _tracks([[f, 5, 0, 0, 1, 1, 1] for f in range(30)] + [[f, 6, 0, 0, 1, 1, 1] for f in range(5)])
    matches = pd.DataFrame({"frame": list(range(30)) + [0], "pred_id": [5] * 30 + [6],
                            "gt_id": [1] * 20 + [2] * 10 + [3], "iou": 0.9})
    p = W.pair_tracks(matches, pred, min_frames=25).set_index("track_id")
    assert p.loc[5, "gt_id"] == 1 and p.loc[5, "purity"] == pytest.approx(20 / 30)
    assert p.loc[6, "gt_id"] == 0  # too short to pair


def test_perturbations_are_declared_and_valid():
    gt = _tracks([[f, i, 100 * i + f, 50, 10, 20, 1] for f in range(250) for i in (1, 2, 3)])
    from soccertrack.contracts import validate_tracks
    for kind, level in (("jitter", 2), ("drop", 0.2), ("fragment", 2), ("swap", 10)):
        out = W.perturb_tracks(gt, kind, level, 25, seed=3)
        validate_tracks(out)
    assert len(W.perturb_tracks(gt, "drop", 0.2, 25)) < len(gt)
    assert W.perturb_tracks(gt, "fragment", 2, 25)["track_id"].nunique() == 3 * 5
    assert W.perturb_tracks(gt, "jitter", 2, 25, seed=1).equals(W.perturb_tracks(gt, "jitter", 2, 25, seed=1))
    with pytest.raises(ValueError):
        W.perturb_tracks(gt, "teleport", 1, 25)


# ---------------------------------------------------------------------------------------------------- GUI
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture()
def gui_run(tmp_path):
    run = tmp_path / "outputs/phase3/member5/synthetic_run"
    (run / "w3" / "frames").mkdir(parents=True)
    (run / "tables").mkdir()
    fps = CASES["sync"]["fps"]
    frames = list(range(0, 50, 5))
    sources = {"GT": {str(f): [[1, 100.0 + f, 50.0, 10.0, 20.0, -10.0 + f * 0.04, 0.0]] for f in frames},
               "T1b_stricter_births": {str(f): [[7, 101.0 + f, 50.0, 10.0, 20.0, None, None]] for f in frames}}
    cache = {"schema": "member5-gui-cache-1", "match": "999005", "fps": fps, "frames": frames, "frame_stride": 5,
             "frame_files": [f"frames/{f:05d}.jpg" for f in frames], "frame_scale": 0.5, "sources": sources,
             "gt_speed_series": {"1": [[f, 1.0] for f in frames]}, "pitch_lines": [[[0, 0], [1, 1]]],
             "metric_analytics_enabled": True}
    (run / "w3" / "gui_cache.json").write_text(json.dumps(cache))
    for f in frames:
        (run / "w3" / "frames" / f"{f:05d}.jpg").write_bytes(b"\xff\xd8synthetic")
    (run / "tables" / "workload__gt__117093__full.csv").write_text(
        "match,track_id,source,duration_s,distance_m,mean_speed_mps,peak_speed_mps,high_speed_distance_m,"
        "sprint_distance_m,n_accel,n_decel\n999005,1,gt,1.8,1.8,1.0,1.0,0,0,0,0\n")
    (run / "results.json").write_text(json.dumps({"w1": {"selected": "synthetic", "gate_pass": True}}))
    hashes = {str(p.relative_to(run)).replace("\\", "/"): _sha(p) for p in run.rglob("*")
              if p.is_file() and p.suffix in (".json", ".csv")}
    (run / "manifest.json").write_text(json.dumps({"run_id": "synthetic_run", "split": "synthetic",
                                                   "git_commit": "0" * 40, "output_hashes": hashes}))
    up = tmp_path / "outputs/phase3/member5/upstream"
    (up / "member4").mkdir(parents=True)
    (up / "member4" / "fig.png").write_bytes(b"\x89PNGsynthetic")
    (up / "upstream_manifest.json").write_text(json.dumps({"items": [
        {"id": "a", "owner": "Member 4", "path": "member4/fig.png", "sha256": _sha(up / "member4" / "fig.png")},
        {"id": "b", "owner": "Member 2", "path": None, "status": "not available", "reason": "not transferred"}]}))
    return tmp_path, run


def _app(root):
    sys.path.insert(0, str(ROOT / "demos" / "phase3"))
    app_mod = importlib.import_module("app")
    return app_mod.create_app({"member5_run": "outputs/phase3/member5/synthetic_run",
                               "upstream": "outputs/phase3/member5/upstream"}, {}, root)


def test_gui_tactical_board_synchronised_with_video_frame(gui_run):
    root, _ = gui_run
    app = _app(root)
    c = CASES["sync"]
    d = app.api("/api/frame", {"f": str(c["video_frame"])})
    assert d["frame"] == c["video_frame"] and d["t_s"] == pytest.approx(c["expected_tactical_time_s"])
    assert d["image"] == "files/w3/frames/00025.jpg"
    gt = d["sources"]["GT"]["boxes"][0]
    assert gt[0] == 1 and gt[5] == pytest.approx(-10 + 25 * 0.04)  # board position of the same frame
    assert d["sources"]["T1b_stricter_births"]["not_on_pitch"] == 1  # off-pitch shown explicitly, not drawn
    assert app.api("/api/frame", {"f": "27"})["frame"] == 25  # snaps to the nearest cached frame
    assert len(d["trails"]["GT"]["1"]) == 6


def test_gui_api_and_artifact_loading(gui_run):
    root, run = gui_run
    app = _app(root)
    s = app.api("/api/status")
    assert s["verified"]["ok"] == s["verified"]["total"] and not s["problems"]
    assert s["metric_analytics_enabled"] is True and s["frames"]["count"] == 10
    up = {i["id"]: i["status"] for i in s["upstream"]}
    assert up == {"a": "ok", "b": "not available"}
    assert app.api("/api/players")["rows"][0]["track_id"] == "1"
    p = app.api("/api/player", {"id": "1"})
    assert p["workload"]["distance_m"] == "1.8" and p["heatmap"] is None  # missing artifact stays missing
    assert app.file("files", "w3/frames/00000.jpg")[1] == "image/jpeg"
    assert app.file("files", "../../../../etc/passwd") is None
    assert app.file("upstream", "member4/fig.png") is not None
    assert app.api("/api/tables")["pred_vs_gt"] is None
    with pytest.raises(KeyError):
        app.api("/api/infer")  # there is no inference endpoint


def test_gui_refuses_tampered_artifacts(gui_run):
    root, run = gui_run
    (run / "w3" / "gui_cache.json").write_text("{}")
    app = _app(root)
    assert app.verified["w3/gui_cache.json"] == "hash mismatch"
    assert app.api("/api/frame", {"f": "0"})["available"] is False
    assert app.file("files", "w3/gui_cache.json") is None
    assert any("failed verification" in p for p in app.problems)


def test_gui_http_server_serves_cached_views(gui_run):
    import threading
    import urllib.request

    root, _ = gui_run
    server = _app(root).serve(port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "tactical board" in html.lower()
        frame = json.loads(urllib.request.urlopen(base + "/api/frame?f=25").read())
        assert frame["t_s"] == pytest.approx(1.0)
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/files/..%2F..%2Fmanifest.json")
    finally:
        server.shutdown()


def test_gui_without_run_reports_unavailable(tmp_path):
    app = _app(tmp_path)
    assert app.api("/api/frame", {"f": "0"})["available"] is False
    assert app.problems and app.api("/api/status")["upstream"] == []


# ---------------------------------------------------------------------------------------------------- CLI
def test_run_workload_cli_guards(tmp_path):
    script = ROOT / "scripts/phase3/run_workload.py"
    r = subprocess.run([sys.executable, "-B", str(script), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "validation" in r.stdout.lower()
    r = subprocess.run([sys.executable, "-B", str(script), "--config", "x.yaml", "--output", str(tmp_path / "o"),
                        "--split", "test"], capture_output=True, text=True)
    assert r.returncode != 0 and "invalid choice" in r.stderr
    r = subprocess.run([sys.executable, "-B", str(script), "--config", "x.yaml", "--output", str(tmp_path / "o"),
                        "--split", "train"], capture_output=True, text=True)
    assert r.returncode != 0 and "validation-only" in (r.stderr + r.stdout)
    (tmp_path / "exists").mkdir()
    r = subprocess.run([sys.executable, "-B", str(script), "--config", "x.yaml", "--output", str(tmp_path / "exists")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "never overwrite" in (r.stderr + r.stdout)
    assert not (tmp_path / "o").exists()


# ---------------------------------------------------------------------------------------------------- historical criteria
# tests/test_pitch_workload.py (historical, read-only) lists three skipped acceptance criteria; they are met here.
def test_historical_criterion_known_homography_and_exact_loo():
    import cv2

    rng = np.random.default_rng(5)
    pitch = np.c_[rng.uniform(0, 105, 30), rng.uniform(0, 68, 30)]
    pitch[:4] = [[0, 0], [105, 0], [105, 68], [0, 68]]
    H = np.array([[30.0, 4.0, 300.0], [1.0, -8.0, 900.0], [0.0, 0.004, 1.0]])  # pitch corner metres -> pixels
    img = cv2.perspectiveTransform(pitch.reshape(-1, 1, 2), H).reshape(-1, 2)
    cal = {"pitch_corner_m": pitch, "image_px": img, "calibration_id": "synthetic_h",
           "orientation": {"y0_touchline_at_image_top": True, "x0_goal_at_image_left": True}}
    m = P.fit_mapping(cal, "raw_homography")
    assert np.max(P.landmark_errors(m, cal)) < 1e-4  # 0.1 mm (float conditioning of the DLT)
    assert np.nanmax(P.leave_one_out_error(cal, "raw_homography")) < 1e-4


def test_historical_criterion_pitch_tracks_sample():
    from soccertrack.contracts import WORKLOAD_COLUMNS, read_table

    sample = read_table(ROOT / "tests/fixtures/pitch_tracks_sample.csv", "pitch_tracks")
    kin, wl = W.workload_pipeline(sample, "999001", "gt", {**NO_SMOOTH, "fps": 25})
    row = wl.iloc[0]
    assert row["distance_m"] == pytest.approx(4.8) and row["mean_speed_mps"] == pytest.approx(5.0)
    assert row["peak_speed_mps"] == pytest.approx(5.0) and row["sprint_distance_m"] == 0.0
    assert tuple(wl.columns) == WORKLOAD_COLUMNS
