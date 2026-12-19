"""Member 3 (T3, P2): identity recovery by tracklet stitching, with optional LOCAL appearance features.

Declared semantics (ablated in run_tracking.py):
- A tracklet = all rows of one track_id. Stitching only relabels IDs; it never adds, moves or interpolates
  boxes, so no observation is fabricated and detection metrics (DetA, MOTA's FP/FN) cannot change.
- Candidate link A -> B requires: A ends strictly before B starts (no temporal overlap), a gap of
  1..max_gap frames, B's first centre within a motion gate around A's constant-velocity prediction,
  and similar box height. Links are one-to-one (Hungarian on cost), so chains never overlap in time.
- Reactivation semantics: a stitched ID is the earliest tracklet's ID; gap frames stay empty.
- Appearance (optional): an HSV colour histogram of the upper body, averaged per tracklet, computed from
  the local video only. No external ReID network or downloaded weights are used.
"""
from __future__ import annotations

from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd

DEFAULTS = {
    "max_gap": 50,            # frames (2 s at 25 fps)
    "velocity_window": 10,    # last observations used for the constant-velocity estimate
    "gate_base": 0.75,        # allowed centre error at gap 1, in box heights
    "gate_per_frame": 0.05,   # extra allowance per gap frame, in box heights
    "gate_max": 3.0,          # cap, in box heights
    "max_height_ratio": 1.5,  # A/B box height ratio must be within [1/r, r]
    "appearance_weight": 0.0, # cost weight of (1 - cosine similarity); 0 = motion only
    "min_appearance_similarity": 0.0,
    "min_tracklet_length": 1,
}


def tracklet_summary(tracks: pd.DataFrame, velocity_window: int = 10) -> pd.DataFrame:
    """One row per track_id: start/end frame, length, first/last centre and height, velocity (px/frame)."""
    rows = []
    for tid, g in tracks.sort_values("frame").groupby("track_id"):
        cx = (g.x + g.w / 2).to_numpy()
        cy = (g.y + g.h / 2).to_numpy()
        f = g.frame.to_numpy()
        k = min(velocity_window, len(g))
        if k >= 2 and f[-1] != f[-k]:
            vx = np.polyfit(f[-k:], cx[-k:], 1)[0]
            vy = np.polyfit(f[-k:], cy[-k:], 1)[0]
        else:
            vx = vy = 0.0
        rows.append({"track_id": int(tid), "start": int(f[0]), "end": int(f[-1]), "length": int(len(g)),
                     "first_cx": cx[0], "first_cy": cy[0], "first_h": float(g.h.iloc[0]),
                     "last_cx": cx[-1], "last_cy": cy[-1], "last_h": float(g.h.iloc[-1]),
                     "vx": float(vx), "vy": float(vy)})
    return pd.DataFrame(rows)


def stitch_tracklets(tracks: pd.DataFrame, config: dict | None = None,
                     appearances: dict[int, np.ndarray] | None = None) -> tuple[pd.DataFrame, dict]:
    """Relabel track IDs by joining tracklets that end and restart nearby. Returns (tracks, report)."""
    import time
    from scipy.optimize import linear_sum_assignment

    t_start = time.perf_counter()
    cfg = {**DEFAULTS, **(config or {})}
    if cfg["appearance_weight"] > 0 and appearances is None:
        raise ValueError("appearance_weight > 0 needs appearance features")
    s = tracklet_summary(tracks, cfg["velocity_window"])
    report = {"settings": cfg, "tracklets_in": int(len(s)), "links": [], "uses_appearance": cfg["appearance_weight"] > 0}
    if len(s) < 2:
        report.update(tracklets_out=int(len(s)), links_accepted=0)
        return tracks.copy(), report
    s = s[s.length >= cfg["min_tracklet_length"]].reset_index(drop=True)
    ends, starts = s, s
    big = 1e6
    cost = np.full((len(ends), len(starts)), big)
    for i, a in ends.iterrows():
        for j, b in starts.iterrows():
            gap = b.start - a.end
            if a.track_id == b.track_id or gap < 1 or gap > cfg["max_gap"]:
                continue
            h = (a.last_h + b.first_h) / 2
            ratio = a.last_h / b.first_h
            if not (1 / cfg["max_height_ratio"] <= ratio <= cfg["max_height_ratio"]):
                continue
            px, py = a.last_cx + a.vx * gap, a.last_cy + a.vy * gap
            err = np.hypot(b.first_cx - px, b.first_cy - py) / h
            gate = min(cfg["gate_base"] + cfg["gate_per_frame"] * gap, cfg["gate_max"])
            if err > gate:
                continue
            c = err / gate
            if cfg["appearance_weight"] > 0:
                fa, fb = appearances.get(int(a.track_id)), appearances.get(int(b.track_id))
                if fa is None or fb is None:
                    continue
                sim = float(np.dot(fa, fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))
                if sim < cfg["min_appearance_similarity"]:
                    continue
                c += cfg["appearance_weight"] * (1 - sim)
            cost[i, j] = c
    rows, cols = linear_sum_assignment(cost)
    parent = {}
    for i, j in zip(rows, cols):
        if cost[i, j] >= big:
            continue
        a, b = int(ends.track_id[i]), int(starts.track_id[j])
        parent[b] = a
        report["links"].append({"from_track": a, "to_track": b, "gap_frames": int(starts.start[j] - ends.end[i]),
                                "cost": round(float(cost[i, j]), 4)})

    def root(t):
        seen = set()
        while t in parent and t not in seen:
            seen.add(t)
            t = parent[t]
        return t

    out = tracks.copy()
    out["track_id"] = out["track_id"].map(lambda t: root(int(t))).astype("int64")
    if out.duplicated(["frame", "track_id"]).any():  # cannot happen with non-overlapping one-to-one links
        raise RuntimeError("stitching produced overlapping tracklets")
    out = out.sort_values(["frame", "track_id"], ignore_index=True)
    seconds = time.perf_counter() - t_start
    report.update(tracklets_out=int(out.track_id.nunique()), links_accepted=len(report["links"]),
                  association_seconds=round(seconds, 4),
                  runtime_scope="offline stitching over the whole sequence (excludes tracking and I/O)")
    return out, report


def recover_identity(tracks: Any, appearances: Any, config: dict) -> Any:
    """Optional appearance recovery or tracklet stitching; no automatic external weights."""
    result, report = stitch_tracklets(tracks, config, appearances)
    result.attrs["report"] = report
    return result


# ---------------------------------------------------------------------------------------------------------------
# Local appearance (optional, needs the validation video on disk)
# ---------------------------------------------------------------------------------------------------------------
def crop_histogram(frame_bgr: np.ndarray, box: tuple[float, float, float, float], bins=(8, 4, 4)) -> np.ndarray | None:
    """L1-normalised HSV histogram of the box's upper body (top 15%..55% of height, central 60% of width)."""
    import cv2
    x, y, w, h = box
    x0, x1 = int(round(x + 0.2 * w)), int(round(x + 0.8 * w))
    y0, y1 = int(round(y + 0.15 * h)), int(round(y + 0.55 * h))
    H, W = frame_bgr.shape[:2]
    x0, x1, y0, y1 = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    hsv = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256]).ravel()
    total = hist.sum()
    return hist / total if total > 0 else None


def appearance_features(frames: Iterator[tuple[int, np.ndarray]], tracks: pd.DataFrame,
                        sample_every: int = 5) -> dict[int, np.ndarray]:
    """Average crop histogram per track_id over frames ``frame % sample_every == 0`` from (frame, image) pairs."""
    by_frame = dict(tuple(tracks.groupby("frame")))
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    for frame, image in frames:
        g = by_frame.get(frame)
        if g is None or frame % sample_every:
            continue
        for r in g.itertuples(index=False):
            hist = crop_histogram(image, (r.x, r.y, r.w, r.h))
            if hist is not None:
                sums[r.track_id] = sums.get(r.track_id, 0) + hist
                counts[r.track_id] = counts.get(r.track_id, 0) + 1
    return {int(t): sums[t] / counts[t] for t in sums}


def boundary_appearance(frames: Iterator[tuple[int, np.ndarray]], tracks: pd.DataFrame, k: int = 5) -> dict[int, np.ndarray]:
    """Per tracklet: mean histogram of its first k and last k observations (the frames stitching compares)."""
    wanted: dict[int, list[int]] = {}
    for tid, g in tracks.groupby("track_id"):
        fr = sorted(g.frame)
        for f in set(fr[:k] + fr[-k:]):
            wanted.setdefault(int(f), []).append(int(tid))
    by_frame = dict(tuple(tracks.groupby("frame")))
    sums, counts = {}, {}
    for frame, image in frames:
        if frame not in wanted:
            continue
        g = by_frame[frame]
        for r in g[g.track_id.isin(wanted[frame])].itertuples(index=False):
            hist = crop_histogram(image, (r.x, r.y, r.w, r.h))
            if hist is not None:
                sums[r.track_id] = sums.get(r.track_id, 0) + hist
                counts[r.track_id] = counts.get(r.track_id, 0) + 1
    return {int(t): sums[t] / counts[t] for t in sums}
