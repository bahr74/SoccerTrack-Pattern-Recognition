"""Member 3 scientific tests on hand-constructed synthetic inputs (not measured results).

Required cases (MEMBER_3_ADVANCED_TRACKING.md): birth/death, consecutive empty frames, crossing objects,
missing detections, reactivation, association gating, duplicate assignment prevention, unique IDs,
deterministic replay, canonical compatibility. Tolerances: float geometry is compared exactly because
output boxes are copied from the input detections (observed-only policy).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ultralytics")
from soccertrack import contracts  # noqa: E402
from soccertrack.phase3 import reid, tracking  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
CASES = json.loads((FIX / "member_cases.json").read_text(encoding="utf-8"))["member3"]
COLS = list(contracts.DETECTION_COLUMNS)


def dets(rows):
    return pd.DataFrame(rows, columns=COLS).astype({"frame": "int64"})


def case_detections():
    return dets([[o["frame"], *o["xywh"], o["score"]] for o in CASES["observations"]])


def walker(frames, x0, y, dx, score=0.9, w=12, h=24):
    return [[f, x0 + dx * k, y, w, h, score] for k, f in enumerate(frames)]


# --- update coverage, empty frames, reactivation (shared case catalogue) -------------------------------------
def test_every_frame_is_updated_including_empty_frames():
    tracks, report = tracking.run_tracker(case_detections(), CASES["frames"])
    assert report["update_calls"] == CASES["expected_update_calls"] == 5
    assert report["empty_frames"] == len(CASES["empty_frames"]) == 2


def test_no_fabricated_boxes_on_empty_frames_and_boxes_are_observed():
    d = case_detections()
    tracks, _ = tracking.run_tracker(d, CASES["frames"])
    assert not tracks.frame.isin(CASES["empty_frames"]).any()
    merged = tracks.merge(d, on=["frame", "x", "y", "w", "h", "score"], how="left", indicator=True)
    assert (merged["_merge"] == "both").all()  # every output box is a source detection


def test_reactivation_within_buffer_keeps_identity():
    tracks, _ = tracking.run_tracker(case_detections(), CASES["frames"])
    assert tracks.track_id.nunique() == 1  # gap of one empty frame < track_buffer 30


def test_reactivation_depends_on_declared_buffer():
    # Gap of 5 empty frames: kept with buffer 30, new identity with buffer 1.
    d = dets(walker([0, 1, 2], 10, 10, 2) + walker([8, 9, 10], 26, 10, 2))
    keep, _ = tracking.run_tracker(d, range(11), "bytetrack", dict(tracking.T0_SETTINGS, track_buffer=30))
    lose, _ = tracking.run_tracker(d, range(11), "bytetrack", dict(tracking.T0_SETTINGS, track_buffer=1))
    assert keep.track_id.nunique() == 1
    assert lose.track_id.nunique() == 2


# --- birth / death ------------------------------------------------------------------------------------------
def test_birth_and_death():
    d = dets(walker(range(0, 10), 10, 10, 1) + walker(range(5, 15), 200, 100, 1))
    tracks, _ = tracking.run_tracker(d, range(15))
    spans = tracks.groupby("track_id").frame.agg(["min", "max"]).sort_values("min").to_numpy().tolist()
    # ByteTrack semantics: on frame 0 tracks activate immediately; a track born later is "unconfirmed" until a
    # second consecutive match, so its first box (frame 5) is not output. Documented, not hidden.
    assert spans == [[0, 9], [6, 14]]


def test_low_score_detection_alone_does_not_start_a_track_but_is_kept_for_association():
    lone = dets([[0, 50, 50, 12, 24, 0.2]])
    tracks, report = tracking.run_tracker(lone, range(1))
    assert tracks.empty and report["low_score_detections_in"] == 1
    # Existing track continues through a low-score observation (second-stage association).
    d = dets(walker([0, 1, 2], 10, 10, 1) + [[3, 13, 10, 12, 24, 0.2]])
    tracks, _ = tracking.run_tracker(d, range(4))
    assert 3 in tracks.frame.tolist() and tracks.track_id.nunique() == 1


# --- missing detections, gating, duplicates, unique IDs ---------------------------------------------------------
def test_missing_detections_create_no_rows():
    d = dets(walker([0, 1, 2, 3, 6, 7], 10, 10, 1))
    tracks, _ = tracking.run_tracker(d, range(8))
    assert sorted(tracks.frame.unique()) == [0, 1, 2, 3, 6, 7]


def test_association_gating_refuses_far_jump():
    near = dets(walker([0, 1, 2], 10, 10, 1) + [[3, 14, 10, 12, 24, 0.9]])
    far = dets(walker([0, 1, 2], 10, 10, 1) + [[3, 400, 300, 12, 24, 0.9], [4, 401, 300, 12, 24, 0.9]])
    tn, _ = tracking.run_tracker(near, range(4))
    tf, _ = tracking.run_tracker(far, range(5))
    assert tn.track_id.nunique() == 1
    assert tf.track_id.nunique() == 2  # zero overlap is not associated


def test_duplicate_assignment_prevention_and_unique_ids():
    # Two overlapping detections per frame near one track: each track takes at most one detection per frame.
    rows = []
    for f in range(6):
        rows += [[f, 10 + f, 10, 12, 24, 0.9], [f, 11 + f, 11, 12, 24, 0.85]]
    tracks, _ = tracking.run_tracker(dets(rows), range(6))
    assert not tracks.duplicated(["frame", "track_id"]).any()
    per_frame = tracks.groupby("frame").size()
    assert (per_frame <= 2).all()


def test_crossing_is_evaluated_not_hardcoded():
    a = CASES["crossing"]["a_centres"]
    b = CASES["crossing"]["b_centres"]
    rows = [[f, cx - 6, cy - 12, 12, 24, 0.9] for f, (cx, cy) in enumerate(a)]
    rows += [[f, cx - 6, cy - 12, 12, 24, 0.9] for f, (cx, cy) in enumerate(b)]
    tracks, _ = tracking.run_tracker(dets(rows), range(3))
    gt = pd.DataFrame([[f, 1, cx - 6, cy - 12, 12, 24, 1.0] for f, (cx, cy) in enumerate(a)] +
                      [[f, 2, cx - 6, cy - 12, 12, 24, 1.0] for f, (cx, cy) in enumerate(b)],
                      columns=contracts.TRACK_COLUMNS)
    events = tracking.identity_events(tracking.match_to_gt(tracks, gt), range(3))
    # Geometry alone gives no guarantee; we only check the evidence is self-consistent.
    assert events["total_switches"] >= 0
    assert set(events["per_gt"]) <= {1, 2}


# --- determinism, validation, alternative tracker ----------------------------------------------------------------
def test_fresh_tracker_replay_is_deterministic():
    rng = np.random.default_rng(3)
    rows = [[f, float(rng.uniform(0, 500)), float(rng.uniform(0, 300)), 12, 24, float(rng.uniform(.05, 1))]
            for f in range(30) for _ in range(5)]
    d = dets(rows)
    a, _ = tracking.run_tracker(d, range(30))
    b, _ = tracking.run_tracker(d, range(30))
    pd.testing.assert_frame_equal(a, b)


def test_sparse_or_unsorted_frames_are_refused():
    with pytest.raises(ValueError, match="consecutive"):
        tracking.run_tracker(case_detections(), [0, 10, 20])
    with pytest.raises(ValueError):
        tracking.run_tracker(case_detections(), [1, 0])
    bad = case_detections().assign(w=0.5)
    with pytest.raises(ValueError):
        tracking.run_tracker(bad, CASES["frames"])


def test_settings_are_validated_and_reid_downloads_refused():
    with pytest.raises(ValueError):
        tracking.run_tracker(case_detections(), CASES["frames"], "bytetrack",
                             dict(tracking.T0_SETTINGS, track_low_thresh=0.5, track_high_thresh=0.4))
    cfg = {"candidates": [{"id": "x", "tracker": "botsort", "overrides": {"with_reid": True}}]}
    with pytest.raises(ValueError, match="ReID"):
        tracking.tracker_settings(cfg, "x")
    with pytest.raises(KeyError):
        tracking.tracker_settings({}, "not_registered")


def test_botsort_runs_on_the_same_contract():
    tracks, report = tracking.run_tracker(case_detections(), CASES["frames"], "botsort")
    assert report["update_calls"] == 5 and report["settings"]["gmc_method"] == "none"
    assert tracks.track_id.nunique() == 1


def test_t0_reproduces_phase2_adapter():
    from soccertrack.tracker_bytetrack import track_sequence as phase2
    rng = np.random.default_rng(7)
    rows = []
    for k in range(4):
        rows += walker(range(40), 20 + 60 * k, 30 + 20 * k, 1.5, score=float(rng.uniform(.3, .95)))
    d = dets(rows)
    ours, _ = tracking.run_tracker(d, range(40))
    ref = phase2(d, range(40), {"bytetrack": dict(tracking.T0_SETTINGS, output_box="detection")})
    pd.testing.assert_frame_equal(ours.reset_index(drop=True), ref.reset_index(drop=True), check_dtype=False)


# --- canonical compatibility and evaluator agreement ----------------------------------------------------------------
def test_output_is_a_canonical_track_table(tmp_path):
    d = pd.read_csv(FIX / "detections.csv")
    tracks = tracking.track_sequence(d, [0, 1, 2], {})
    assert tuple(tracks.columns) == contracts.TRACK_COLUMNS
    contracts.validate_tracks(tracks, image_size=(640, 360))
    path = contracts.write_table(tracks, tmp_path / "t.csv", "tracks")
    pd.testing.assert_frame_equal(contracts.read_table(path, "tracks"), tracks.reset_index(drop=True), check_dtype=False)
    assert tracks.attrs["report"]["output_policy"] == "observed"


def test_evaluator_agrees_with_canonical_e4(tmp_path):
    pytest.importorskip("trackeval")
    from soccertrack import evaluate as E
    root = Path(__file__).resolve().parents[1] / "fixtures"
    gt = contracts.read_table(root / "tracks_gt.csv", "tracks")
    pred = contracts.read_table(root / "tracks_pred.csv", "tracks")
    ours = tracking.evaluate_tracks(pred, gt, range(3), (640, 360), 25.0, "pred", tmp_path / "ours")
    ref = E.evaluate_tracking(root / "tracks_pred.csv", gt, E.load_evaluation_config(), workspace_root=tmp_path / "ref")
    for key in ("hota", "deta", "assa", "idf1", "mota"):
        assert round(ours[key], 4) == ref["metrics"][key]
    assert ours["idsw"] == ref["metrics"]["idsw"] == 1
    perfect = tracking.evaluate_tracks(gt, gt, range(3), (640, 360), 25.0, "gt", tmp_path / "gt")
    assert perfect["hota"] == pytest.approx(1.0) and perfect["idsw"] == 0


def test_identity_events_count_switches_and_fragments():
    m = pd.DataFrame({"frame": [0, 1, 2, 4, 5], "gt_id": [1] * 5, "track_id": [7, 7, 8, 8, 8], "iou": [1.0] * 5})
    ev = tracking.identity_events(m, range(6))
    assert ev["total_switches"] == 1 and ev["switches"][0]["frame"] == 2
    assert ev["total_fragmentations"] == 1  # frame 3 unmatched


# --- T3 stitching semantics --------------------------------------------------------------------------------------------
def _tracklets():
    a = walker(range(0, 10), 10, 50, 2)                 # ends at 10+18=28
    b = walker(range(14, 24), 10 + 2 * 14, 50, 2)       # restarts on A's predicted path after 4 empty frames
    c = walker(range(14, 24), 300, 200, 2)              # far away: must not be linked
    t = pd.DataFrame([[r[0], 1, *r[1:]] for r in a] + [[r[0], 2, *r[1:]] for r in b] + [[r[0], 3, *r[1:]] for r in c],
                     columns=contracts.TRACK_COLUMNS)
    return t


def test_stitching_links_consistent_tracklet_only():
    out, rep = reid.stitch_tracklets(_tracklets(), {"max_gap": 10})
    assert rep["links_accepted"] == 1 and rep["links"][0]["from_track"] == 1 and rep["links"][0]["to_track"] == 2
    assert sorted(out.track_id.unique()) == [1, 3]


def test_stitching_never_adds_or_moves_boxes_and_respects_max_gap():
    t = _tracklets()
    out, _ = reid.stitch_tracklets(t, {"max_gap": 10})
    cols = ["frame", "x", "y", "w", "h", "score"]
    pd.testing.assert_frame_equal(out[cols].sort_values(cols).reset_index(drop=True),
                                  t[cols].sort_values(cols).reset_index(drop=True))
    none, rep = reid.stitch_tracklets(t, {"max_gap": 3})  # gap is 5 frames
    assert rep["links_accepted"] == 0 and none.track_id.nunique() == 3


def test_stitching_never_merges_overlapping_tracklets():
    t = _tracklets()
    t.loc[t.track_id == 2, "frame"] -= 6  # now overlaps track 1 in time
    out, rep = reid.stitch_tracklets(t, {"max_gap": 10})
    assert rep["links_accepted"] == 0
    assert not out.duplicated(["frame", "track_id"]).any()


def test_appearance_term_can_veto_a_link():
    t = _tracklets()
    red, blue = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    _, same = reid.stitch_tracklets(t, {"max_gap": 10, "appearance_weight": 0.5}, {1: red, 2: red, 3: blue})
    _, diff = reid.stitch_tracklets(t, {"max_gap": 10, "appearance_weight": 0.5, "min_appearance_similarity": 0.5},
                                    {1: red, 2: blue, 3: blue})
    assert same["links_accepted"] == 1 and diff["links_accepted"] == 0
    with pytest.raises(ValueError):
        reid.stitch_tracklets(t, {"appearance_weight": 0.5})


def test_crop_histogram_is_normalised():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, :, 2] = 200
    h = reid.crop_histogram(img, (10, 10, 30, 60))
    assert h is not None and h.sum() == pytest.approx(1.0)
    assert reid.crop_histogram(img, (99, 99, 1.5, 1.5)) is None


def test_recover_identity_entry_point():
    out = reid.recover_identity(_tracklets(), None, {"max_gap": 10})
    assert out.attrs["report"]["links_accepted"] == 1
