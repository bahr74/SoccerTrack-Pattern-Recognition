"""Member 3: Phase 3 tracking on fixed detections (T0 reference, T1 tuning, T2 BoT-SORT) and identity evidence.

Design rules (docs/phase3/members/MEMBER_3_ADVANCED_TRACKING.md):
- The tracker is reset per sequence and ``update`` is called on EVERY consecutive frame, including frames
  with no detections, so lost-track ageing and Kalman prediction advance correctly.
- Low-score detections are passed through unchanged (ByteTrack's second association stage uses them).
- Output policy is ``observed``: every output row is a detection matched in that frame; its box and score
  are the source detection's. No predicted or interpolated boxes are ever written as observations.
- Kalman prediction and two-stage association are baseline ByteTrack functionality, not new contributions.
- The canonical ultralytics trackers are reused through the Phase 2 adapter; nothing is re-implemented.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import pandas as pd

from soccertrack.contracts import DETECTION_COLUMNS, TRACK_COLUMNS

# Accepted Phase 2 reference (outputs/phase2_final/phase2_20261125_01/selected_tracker_settings.json).
T0_SETTINGS = {
    "track_high_thresh": 0.4, "track_low_thresh": 0.1, "new_track_thresh": 0.4,
    "track_buffer": 30, "match_thresh": 0.8, "fuse_score": True,
}
TRACKER_TYPES = ("bytetrack", "botsort")
BOTSORT_DEFAULTS = {"gmc_method": "none", "proximity_thresh": 0.5, "appearance_thresh": 0.8,
                    "with_reid": False, "model": "auto"}
OUTPUT_POLICY = "observed"


# ---------------------------------------------------------------------------------------------------------------
# Inputs and settings
# ---------------------------------------------------------------------------------------------------------------
def contiguous_frames(frame_indices: Iterable[int]) -> range:
    """Return the frames as a range; refuse gaps, duplicates, unsorted or negative indices (never sparse eval10)."""
    frames = list(frame_indices)
    if not frames:
        raise ValueError("tracking needs at least one frame")
    if any(isinstance(f, bool) or int(f) != f for f in frames) or frames[0] < 0:
        raise ValueError("frame indices must be nonnegative integers")
    if any(b != a + 1 for a, b in zip(frames, frames[1:])):
        raise ValueError("tracking requires consecutive frames with stride 1 (sparse framesets are refused)")
    return range(int(frames[0]), int(frames[-1]) + 1)


def validate_detections(detections: pd.DataFrame, frames: range) -> pd.DataFrame:
    """Detection-table checks needed before tracking (columns, finiteness, geometry, scores, frame membership)."""
    if tuple(detections.columns) != DETECTION_COLUMNS:
        raise ValueError(f"Detection columns must be {DETECTION_COLUMNS}")
    if len(detections) == 0:
        return detections
    values = detections.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("detections must be finite")
    if (values[:, 0] != np.floor(values[:, 0])).any() or (~detections.frame.isin(frames)).any():
        raise ValueError("every detection frame must be an integer inside the tracked frame range")
    if (values[:, 1:3] < 0).any() or (values[:, 3:5] <= 1).any():
        raise ValueError("boxes must have x, y >= 0 and w, h > 1")
    if (values[:, 5] < 0).any() or (values[:, 5] > 1).any():
        raise ValueError("scores must be in [0, 1]")
    return detections


def tracker_settings(config: dict | None, candidate: str | None = None) -> tuple[str, dict]:
    """Resolve (tracker_type, settings) from configs/phase3/tracking.yaml-style config.

    ``candidate`` selects a pre-registered entry of ``config['candidates']``; each candidate overrides the
    baseline. With no config the accepted T0 reference is returned.
    """
    config = config or {}
    settings = dict(T0_SETTINGS)
    settings.update({k: v for k, v in (config.get("baseline") or {}).items() if k != "output_box"})
    tracker_type = config.get("tracker_id", "bytetrack")
    if candidate is not None:
        entries = {c["id"]: c for c in config.get("candidates", [])}
        if candidate not in entries:
            raise KeyError(f"candidate {candidate!r} is not pre-registered in the tracking config")
        entry = entries[candidate]
        tracker_type = entry.get("tracker", tracker_type)
        settings.update(entry.get("overrides", {}))
    if tracker_type not in TRACKER_TYPES:
        raise ValueError(f"tracker must be one of {TRACKER_TYPES}")
    if tracker_type == "botsort":
        settings = {**BOTSORT_DEFAULTS, **settings}
        if settings.get("with_reid"):
            raise ValueError("with_reid would load/download external ReID weights; not authorised")
    _check_settings(settings)
    return tracker_type, settings


def _check_settings(s: dict) -> None:
    low, high, new = s["track_low_thresh"], s["track_high_thresh"], s["new_track_thresh"]
    if not (0 <= low < high <= 1 and high <= new <= 1):
        raise ValueError("thresholds must satisfy 0 <= low < high <= new <= 1")
    if not 0 < s["match_thresh"] <= 1:
        raise ValueError("match_thresh (association cost ceiling) must be in (0, 1]")
    if isinstance(s["track_buffer"], bool) or not isinstance(s["track_buffer"], int) or s["track_buffer"] < 0:
        raise ValueError("track_buffer must be a nonnegative integer number of frames")


def _new_tracker(tracker_type: str, settings: dict):
    from soccertrack.detector_yolo import _offline  # Phase 2 guard: no hub/network access
    _offline()
    if tracker_type == "bytetrack":
        from ultralytics.trackers.byte_tracker import BYTETracker as Tracker
    else:
        from ultralytics.trackers.bot_sort import BOTSORT as Tracker
    args = dict(settings, tracker_type=tracker_type)
    with contextlib.redirect_stdout(io.StringIO()):
        tracker = Tracker(SimpleNamespace(**args))
    # Older ultralytics versions share a class-level ID counter; reset it so a fresh run is deterministic.
    with contextlib.suppress(Exception):
        from ultralytics.trackers.basetrack import BaseTrack
        BaseTrack.reset_id()
    return tracker


# ---------------------------------------------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------------------------------------------
def run_tracker(detections: pd.DataFrame, frame_indices: Iterable[int], tracker_type: str = "bytetrack",
                settings: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Track one sequence. Returns (Track table, report).

    The report records update calls, empty frames, low-score inputs, association-only runtime and the
    observed-only output policy, so the caller can prove consecutive coverage.
    """
    from soccertrack.tracker_bytetrack import DetectionsForByteTrack  # canonical Phase 2 adapter

    frames = contiguous_frames(frame_indices)
    validate_detections(detections, frames)
    settings = dict(T0_SETTINGS if settings is None else settings)
    if tracker_type == "botsort":
        settings = {**BOTSORT_DEFAULTS, **settings}
    _check_settings(settings)
    tracker = _new_tracker(tracker_type, settings)
    detections = detections.reset_index(drop=True)
    groups = {int(f): g.reset_index(drop=True) for f, g in detections.groupby("frame", sort=False)}
    empty = detections.iloc[:0]
    rows, calls, empty_frames, assoc_seconds = [], 0, 0, 0.0
    for frame in frames:
        group = groups.get(frame, empty)
        if len(group) == 0:
            empty_frames += 1
        start = time.perf_counter()
        output = tracker.update(DetectionsForByteTrack(group))
        assoc_seconds += time.perf_counter() - start
        calls += 1
        seen = set()
        for row in output:
            if len(row) != 8:
                raise RuntimeError("unsupported tracker output, expected N x 8")
            index = int(row[7])
            if index != row[7] or not 0 <= index < len(group):
                raise RuntimeError("tracker returned an invalid source-detection index")
            if index in seen:
                raise RuntimeError("one detection was assigned to two tracks")
            seen.add(index)
            det = group.iloc[index]
            rows.append((frame, int(row[4]), float(det.x), float(det.y), float(det.w), float(det.h), float(det.score)))
    tracks = pd.DataFrame(rows, columns=TRACK_COLUMNS).astype({"frame": "int64", "track_id": "int64"})
    tracks = tracks.sort_values(["frame", "track_id"], ignore_index=True)
    if tracks.duplicated(["frame", "track_id"]).any():
        raise RuntimeError("duplicate (frame, track_id) in tracker output")
    report = {
        "tracker": tracker_type, "settings": settings, "output_policy": OUTPUT_POLICY,
        "frames": {"start": frames.start, "stop": frames.stop, "stride": 1}, "update_calls": calls,
        "empty_frames": empty_frames, "detections_in": int(len(detections)),
        "low_score_detections_in": int((detections.score < settings["track_high_thresh"]).sum()),
        "rows_out": int(len(tracks)), "unique_track_ids": int(tracks.track_id.nunique()),
        "association_seconds": round(assoc_seconds, 4),
        "association_ms_per_frame": round(1000 * assoc_seconds / max(calls, 1), 4),
        "runtime_scope": "association only: tracker.update() calls, excluding I/O and detection",
    }
    if calls != len(frames):
        raise RuntimeError("tracker was not updated on every frame")
    return tracks, report


def track_sequence(detections: Any, frame_indices: list[int], config: dict) -> pd.DataFrame:
    """Reuse baseline tracker; update all consecutive frames, preserving low-score observations.

    ``config`` is the tracking config (or {} for the accepted T0). ``config.get('candidate')`` may name a
    pre-registered candidate. The run report is attached as ``result.attrs['report']``.
    """
    tracker_type, settings = tracker_settings(config, config.get("candidate") if config else None)
    tracks, report = run_tracker(detections, frame_indices, tracker_type, settings)
    tracks.attrs["report"] = report
    return tracks


# ---------------------------------------------------------------------------------------------------------------
# Identity evidence (matching to GT) -- for timelines, switch cases and fragmentation, alongside TrackEval
# ---------------------------------------------------------------------------------------------------------------
def _iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0, None], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1, None], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match_to_gt(tracks: pd.DataFrame, gt: pd.DataFrame, iou_threshold: float = 0.5) -> pd.DataFrame:
    """Per-frame one-to-one Hungarian matching (max IoU, IoU >= threshold) -> rows (frame, gt_id, track_id, iou)."""
    from scipy.optimize import linear_sum_assignment
    out = []
    tg = dict(tuple(tracks.groupby("frame")))
    for frame, g in gt.groupby("frame"):
        t = tg.get(frame)
        if t is None or len(t) == 0:
            continue
        ious = _iou_xywh(g[["x", "y", "w", "h"]].to_numpy(float), t[["x", "y", "w", "h"]].to_numpy(float))
        r, c = linear_sum_assignment(-ious)
        for i, j in zip(r, c):
            if ious[i, j] >= iou_threshold:
                out.append((int(frame), int(g.track_id.iloc[i]), int(t.track_id.iloc[j]), float(ious[i, j])))
    return pd.DataFrame(out, columns=["frame", "gt_id", "track_id", "iou"])


def identity_events(matches: pd.DataFrame, frames: range) -> dict:
    """Switches (matched ID changes for a GT player) and fragmentations (matched -> unmatched -> matched).

    This is matching evidence for visual cases; official IDSW/Frag come from TrackEval CLEAR.
    """
    switches, per_gt = [], {}
    for gt_id, g in matches.sort_values("frame").groupby("gt_id"):
        prev_tid, prev_frame, frags = None, None, 0
        for frame, tid in zip(g.frame, g.track_id):
            if prev_tid is not None and tid != prev_tid:
                switches.append({"frame": int(frame), "gt_id": int(gt_id), "from_track": int(prev_tid),
                                 "to_track": int(tid), "gap_frames": int(frame - prev_frame - 1)})
            if prev_frame is not None and frame - prev_frame > 1:
                frags += 1
            prev_tid, prev_frame = tid, frame
        per_gt[int(gt_id)] = {"matched_frames": int(len(g)), "distinct_track_ids": int(g.track_id.nunique()),
                              "fragmentations": frags}
    return {"switches": switches, "per_gt": per_gt, "total_switches": len(switches),
            "total_fragmentations": int(sum(v["fragmentations"] for v in per_gt.values())),
            "frames": len(frames)}


# ---------------------------------------------------------------------------------------------------------------
# Evaluation with the canonical TrackEval protocol (same settings as soccertrack.evaluate.evaluate_tracking)
# ---------------------------------------------------------------------------------------------------------------
def _mot_lines(table: pd.DataFrame, start: int, tail) -> str:
    return "".join(f"{int(r.frame) - start + 1},{int(r.track_id)},{r.x:.2f},{r.y:.2f},{r.w:.2f},{r.h:.2f},{tail(r)}\n"
                   for r in table.itertuples(index=False))


def evaluate_tracks(tracks: pd.DataFrame, gt: pd.DataFrame, frames: range, image_size: tuple[int, int],
                    fps: float, label: str, workdir: Path, similarity_threshold: float = 0.5) -> dict:
    """Run TrackEval (HOTA, CLEAR, Identity) exactly as the canonical E4 evaluator does.

    The canonical ``evaluate.evaluate_tracking`` requires a registered pipeline ID; BoT-SORT/stitched
    variants are not registered in the shared contract yet, so the identical export and TrackEval
    configuration is reproduced here. test_member3 checks both paths agree on a fixture.
    """
    import trackeval

    gt = gt[(gt.frame >= frames.start) & (gt.frame < frames.stop)]
    seq, tracker_name = "seq", label
    ws = Path(workdir)
    (ws / "gt" / seq / "gt").mkdir(parents=True, exist_ok=True)
    (ws / "trackers" / tracker_name / "data").mkdir(parents=True, exist_ok=True)
    (ws / "gt" / seq / "gt" / "gt.txt").write_text(_mot_lines(gt, frames.start, lambda r: "1,1,1"))
    (ws / "gt" / seq / "seqinfo.ini").write_text(
        f"[Sequence]\nname={seq}\nimDir=img1\nframeRate={int(fps) if float(fps).is_integer() else fps}\n"
        f"seqLength={len(frames)}\nimWidth={image_size[0]}\nimHeight={image_size[1]}\nimExt=.jpg\n")
    (ws / "trackers" / tracker_name / "data" / f"{seq}.txt").write_text(
        _mot_lines(tracks, frames.start, lambda r: f"{r.score:.4f},-1,-1,-1"))
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_ONLY_COMBINED": False,
                        "PRINT_CONFIG": False, "TIME_PROGRESS": False, "DISPLAY_LESS_PROGRESS": True,
                        "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                        "LOG_ON_ERROR": None, "BREAK_ON_ERROR": True})
    ds = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds.update({"GT_FOLDER": str(ws / "gt"), "TRACKERS_FOLDER": str(ws / "trackers"),
               "OUTPUT_FOLDER": str(ws / "results"), "TRACKERS_TO_EVAL": [tracker_name],
               "CLASSES_TO_EVAL": ["pedestrian"], "BENCHMARK": "MOT17", "SPLIT_TO_EVAL": "train",
               "SEQ_INFO": {seq: len(frames)}, "SKIP_SPLIT_FOL": True, "DO_PREPROC": True,
               "PRINT_CONFIG": False, "TRACKER_SUB_FOLDER": "data"})
    metrics = [trackeval.metrics.HOTA(),
               trackeval.metrics.CLEAR({"THRESHOLD": similarity_threshold, "PRINT_CONFIG": False}),
               trackeval.metrics.Identity({"THRESHOLD": similarity_threshold, "PRINT_CONFIG": False})]
    with contextlib.redirect_stdout(io.StringIO()):
        results, _ = trackeval.Evaluator(eval_config).evaluate([trackeval.datasets.MotChallenge2DBox(ds)], metrics)
    res = results["MotChallenge2DBox"][tracker_name][seq]["pedestrian"]
    h, c, i = res["HOTA"], res["CLEAR"], res["Identity"]
    return {
        "hota": float(np.mean(h["HOTA"])), "deta": float(np.mean(h["DetA"])), "assa": float(np.mean(h["AssA"])),
        "loca": float(np.mean(h["LocA"])), "idf1": float(i["IDF1"]), "mota": float(c["MOTA"]),
        "idsw": int(c["IDSW"]), "frag": int(c["Frag"]), "mt": int(c["MT"]), "ml": int(c["ML"]),
        "tp": int(c["CLR_TP"]), "fn": int(c["CLR_FN"]), "fp": int(c["CLR_FP"]),
        "idtp": int(i["IDTP"]), "idfn": int(i["IDFN"]), "idfp": int(i["IDFP"]),
        "gt_ids": int(gt.track_id.nunique()), "pred_ids": int(tracks.track_id.nunique()),
        "gt_rows": int(len(gt)), "pred_rows": int(len(tracks)), "frames": len(frames),
    }


# ---------------------------------------------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
