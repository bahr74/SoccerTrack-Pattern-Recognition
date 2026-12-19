"""Phase 3 (Member 5): external-workload indicators from PitchTrack tables.

These are EXTERNAL LOAD indicators (distance, speed, acceleration, speed bands, occupancy). They are estimates
derived from video annotations or video tracking. They are NOT physiological fatigue, injury-risk or clinical
measures and must never be reported as such.

Pipeline (all per track_id, never across identities)
----------------------------------------------------
1. ``segment_tracks``: split every track into contiguous segments. A missing run of at most
   ``gaps.max_interpolate_frames`` frames is linearly interpolated (flagged ``interpolated=1``); a longer gap starts a
   new segment, so movement is never bridged across long gaps or identity changes.
2. ``smooth_positions``: Savitzky-Golay smoothing of x/y inside each segment (numpy implementation; polynomial
   fit at the segment ends). Segments shorter than the window use the largest valid odd window or stay raw.
3. ``kinematics``: speed and tangential acceleration from the actual time stamps ``t = frame / fps`` (never an
   assumed constant dt), per-step distance and interval speed.
4. ``summarise``: the canonical workload table (Contracts section 12). Speed bands are exclusive:
   high-speed distance = step speed in [high_speed, sprint), sprint distance = step speed >= sprint. Acceleration
   (deceleration) events = maximal runs with a >= +thr (a <= -thr) lasting at least ``min_event_s``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

DEFAULTS: dict[str, Any] = {
    "fps": 25.0,
    "smoothing": {"method": "savgol", "window_frames": 13, "polyorder": 2},
    "gaps": {"max_interpolate_frames": 2, "split_on_identity_change": True},
    "use_quality0": False,
    "speed_bands_mps": [0.0, 5.5, 7.0],
    "acceleration_threshold_mps2": 3.0,
    "min_event_s": 0.5,
    "implausible_speed_mps": 12.0,
    # Robust teleport detector: a persistent level shift faster than max_step_speed_mps between the median position
    # of the previous and the next `jump_window_frames` observed rows breaks the segment (never bridged).
    "max_step_speed_mps": 12.0,
    "jump_window_frames": 5,
    # Segments shorter than this (frames) are too short to differentiate reliably: excluded (counted), not bridged.
    "min_segment_frames": 13,
}


def _jump_boundaries(f: "np.ndarray", x: "np.ndarray", y: "np.ndarray", fps: float, vmax: float, k: int
                     ) -> "np.ndarray":
    """Boolean per boundary i (between row i and i+1): robust level shift faster than vmax.

    score_i = |median(next k) - median(previous k)| / (time between the two window centres). A boundary is a jump
    when score_i > vmax and it is the local maximum within +-k boundaries (one break per shift). Medians make the
    detector insensitive to single-frame jitter, which on the far touchline alone exceeds vmax frame to frame.
    """
    import numpy as np

    n = len(f)
    out = np.zeros(max(n - 1, 0), dtype=bool)
    if n < 2 * k or vmax is None:
        return out
    from numpy.lib.stride_tricks import sliding_window_view

    score = np.zeros(n - 1)
    # window j covers rows j..j+k-1; boundary i uses windows (i-k+1) [previous] and (i+1) [next]
    mx = np.median(sliding_window_view(x, k), axis=1)
    my = np.median(sliding_window_view(y, k), axis=1)
    mf = np.median(sliding_window_view(f.astype(float), k), axis=1)
    i = np.arange(k - 1, n - k)
    d = np.hypot(mx[i + 1] - mx[i - k + 1], my[i + 1] - my[i - k + 1])
    dt = (mf[i + 1] - mf[i - k + 1]) / fps
    score[i] = np.where(dt > 0, d / np.where(dt > 0, dt, 1.0), 0.0)
    step = np.hypot(np.diff(x), np.diff(y))
    for i in np.where(score > vmax)[0]:
        lo, hi = max(0, i - k), min(n - 1, i + k + 1)
        if score[i] == score[lo:hi].max():
            # the median score plateaus over +-k boundaries: place the break at the largest single step there
            a, b = max(0, i - k + 1), min(n - 1, i + k)
            out[a + int(np.argmax(step[a:b]))] = True
    return out


def _cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for key, value in (cfg or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key].update(value)
        else:
            out[key] = value
    # accept the historical configs/project.yaml names as well
    if "high_speed_mps" in out and "sprint_mps" in out:
        out["speed_bands_mps"] = [0.0, float(out["high_speed_mps"]), float(out["sprint_mps"])]
    if "accel_event_mps2" in out:
        out["acceleration_threshold_mps2"] = float(out["accel_event_mps2"])
    return out


# ---- Savitzky-Golay (numpy) ----------------------------------------------------------------------------------------
def savgol_coefficients(window: int, polyorder: int) -> "np.ndarray":
    """Least-squares smoothing weights for the centre sample of an odd ``window``."""
    import numpy as np

    if window % 2 != 1 or window < 1:
        raise ValueError("window must be a positive odd integer")
    if polyorder >= window:
        raise ValueError("polyorder must be smaller than window")
    half = window // 2
    x = np.arange(-half, half + 1, dtype=float)
    A = np.vander(x, polyorder + 1, increasing=True)
    return np.linalg.pinv(A)[0]


def savgol_1d(values: "np.ndarray", window: int, polyorder: int) -> "np.ndarray":
    """Savitzky-Golay filter equivalent to scipy.signal.savgol_filter(mode='interp')."""
    import numpy as np

    y = np.asarray(values, dtype=float)
    n = len(y)
    if window <= 1 or n == 0:
        return y.copy()
    if n < window:
        window = n if n % 2 == 1 else n - 1
    if window <= polyorder or window < 3:
        return y.copy()
    half = window // 2
    coef = savgol_coefficients(window, polyorder)
    out = np.convolve(y, coef[::-1], mode="same")
    x = np.arange(window, dtype=float)
    for lo, idx in ((0, range(0, half)), (n - window, range(n - half, n))):
        p = np.polyfit(x, y[lo:lo + window], polyorder)
        for i in idx:
            out[i] = np.polyval(p, i - lo)
    return out


# ---- Segmentation ---------------------------------------------------------------------------------------------------
def segment_tracks(pitch_tracks: "pd.DataFrame", cfg: dict[str, Any] | None = None) -> "pd.DataFrame":
    """Contiguous identity segments with short-gap interpolation.

    Returns columns frame, track_id, segment, x_m, y_m, interpolated (0/1). Rows with quality 0 are dropped unless
    ``use_quality0`` (they then become gaps). ``segment`` is unique per (track_id, contiguous run).
    """
    import numpy as np
    import pandas as pd

    c = _cfg(cfg)
    cols = ["frame", "track_id", "segment", "x_m", "y_m", "interpolated"]
    if pitch_tracks is None or len(pitch_tracks) == 0:
        return pd.DataFrame({k: pd.Series(dtype="float64" if k in ("x_m", "y_m") else "int64") for k in cols})
    df = pitch_tracks
    if "quality" in df.columns and not c["use_quality0"]:
        df = df[df["quality"].astype(int) == 1]
    if df.duplicated(["frame", "track_id"]).any():
        raise ValueError("duplicate (frame, track_id) rows")
    max_gap = int(c["gaps"]["max_interpolate_frames"])
    vmax = c.get("max_step_speed_mps")
    fps = float(c["fps"])
    pieces = []
    seg_counter = 0
    n_gap_breaks = n_jump_breaks = 0
    for tid, g in df.sort_values(["track_id", "frame"]).groupby("track_id", sort=True):
        f = g["frame"].to_numpy(np.int64)
        x = g["x_m"].to_numpy(float)
        y = g["y_m"].to_numpy(float)
        gap = np.diff(f) > max_gap + 1
        jump = np.zeros_like(gap)
        if vmax is not None and len(f) > 1:
            jump = _jump_boundaries(f, x, y, fps, float(vmax), int(c["jump_window_frames"])) & ~gap
        n_gap_breaks += int(gap.sum())
        n_jump_breaks += int(jump.sum())
        breaks = np.where(gap | jump)[0] + 1
        for s, e in zip(np.r_[0, breaks], np.r_[breaks, len(f)]):
            fs, xs, ys = f[s:e], x[s:e], y[s:e]
            full = np.arange(fs[0], fs[-1] + 1, dtype=np.int64)
            seg_counter += 1
            pieces.append(pd.DataFrame({
                "frame": full, "track_id": np.int64(tid), "segment": np.int64(seg_counter),
                "x_m": np.interp(full, fs, xs), "y_m": np.interp(full, fs, ys),
                "interpolated": (~np.isin(full, fs)).astype(np.int64)}))
    out = pd.concat(pieces, ignore_index=True)[cols]
    min_len = int(c.get("min_segment_frames") or 1)
    sizes = out.groupby("segment")["frame"].transform("size")
    short = sizes < min_len
    n_short_segments = int(out.loc[short, "segment"].nunique())
    n_short_rows = int(short.sum())
    out = out[~short].reset_index(drop=True)
    out.attrs["breaks"] = {"gap": n_gap_breaks, "implausible_step": n_jump_breaks,
                           "max_step_speed_mps": None if vmax is None else float(vmax),
                           "short_segments_excluded": n_short_segments, "short_segment_rows_excluded": n_short_rows,
                           "min_segment_frames": min_len}
    return out


def smooth_positions(pitch_tracks: "pd.DataFrame", cfg: dict[str, Any]) -> "pd.DataFrame":
    """Savitzky-Golay smoothing per contiguous segment (quality==1 rows; no interpolation across long gaps).

    Output: frame, track_id, segment, x_m, y_m (smoothed), x_raw, y_raw, interpolated.
    ``cfg['smoothing']['method']`` may be 'savgol' or 'none'.
    """
    import numpy as np

    c = _cfg(cfg)
    seg = segment_tracks(pitch_tracks, c)
    breaks = dict(seg.attrs.get("breaks", {}))
    seg["x_raw"], seg["y_raw"] = seg["x_m"].to_numpy(float), seg["y_m"].to_numpy(float)
    method = c["smoothing"].get("method", "savgol")
    if method not in ("savgol", "none"):
        raise ValueError(f"unknown smoothing method {method!r}")
    if method == "savgol" and len(seg):
        window = int(c["smoothing"]["window_frames"])
        order = int(c["smoothing"]["polyorder"])
        xs, ys = seg["x_m"].to_numpy(float).copy(), seg["y_m"].to_numpy(float).copy()
        for _, idx in seg.groupby("segment", sort=False).indices.items():
            xs[idx] = savgol_1d(xs[idx], window, order)
            ys[idx] = savgol_1d(ys[idx], window, order)
        seg["x_m"], seg["y_m"] = xs, ys
    out = seg[["frame", "track_id", "segment", "x_m", "y_m", "x_raw", "y_raw", "interpolated"]].copy()
    out.attrs["breaks"] = breaks
    return out


def kinematics(pitch_tracks: "pd.DataFrame", fps: float) -> "pd.DataFrame":
    """Add t_s, speed_mps, accel_mps2, step_distance_m, step_dt_s, step_speed_mps per segment.

    Accepts the output of :func:`smooth_positions` (or any table with frame, track_id, x_m, y_m; a missing
    ``segment`` column means each track_id is one segment). Derivatives use the actual time stamps.
    ``step_*`` describe the interval from the previous row of the same segment (0 / NaN-free on the first row).
    """
    import numpy as np

    if fps is None or not fps > 0:
        raise ValueError("fps must be positive")
    df = pitch_tracks.copy()
    if "segment" not in df.columns:
        df["segment"] = df["track_id"]
    df = df.sort_values(["segment", "frame"], kind="mergesort").reset_index(drop=True)
    n = len(df)
    t = df["frame"].to_numpy(float) / float(fps)
    x, y = df["x_m"].to_numpy(float), df["y_m"].to_numpy(float)
    speed, accel = np.zeros(n), np.zeros(n)
    step_d, step_dt, step_v = np.zeros(n), np.zeros(n), np.zeros(n)
    for _, idx in df.groupby("segment", sort=False).indices.items():
        idx = np.sort(idx)
        if len(idx) < 2:
            continue
        ts = t[idx]
        if np.any(np.diff(ts) <= 0):
            raise ValueError("frames must be strictly increasing within a segment")
        vx, vy = np.gradient(x[idx], ts), np.gradient(y[idx], ts)
        speed[idx] = np.hypot(vx, vy)
        accel[idx] = np.gradient(speed[idx], ts)
        d = np.hypot(np.diff(x[idx]), np.diff(y[idx]))
        dt = np.diff(ts)
        step_d[idx[1:]], step_dt[idx[1:]], step_v[idx[1:]] = d, dt, d / dt
    df["t_s"] = t
    df["speed_mps"], df["accel_mps2"] = speed, accel
    df["step_distance_m"], df["step_dt_s"], df["step_speed_mps"] = step_d, step_dt, step_v
    return df


def _count_events(mask: "np.ndarray", dt: "np.ndarray", min_s: float) -> int:
    import numpy as np

    count, run = 0, 0.0
    for flag, step in zip(np.r_[mask, False], np.r_[dt, 0.0]):
        if flag:
            run += step
        else:
            if run >= min_s - 1e-9:
                count += 1 if run > 0 else 0
            run = 0.0
    return count


def summarise(kin: "pd.DataFrame", match_id: str, source: str, cfg: dict[str, Any]) -> "pd.DataFrame":
    """Workload summary table (Contracts section 12) per track."""
    import numpy as np
    import pandas as pd

    from soccertrack.contracts import WORKLOAD_COLUMNS

    c = _cfg(cfg)
    bands = [float(b) for b in c["speed_bands_mps"]]
    high, sprint = bands[1], bands[2]
    thr, min_s = float(c["acceleration_threshold_mps2"]), float(c["min_event_s"])
    rows = []
    if kin is None or len(kin) == 0:
        return pd.DataFrame({k: pd.Series(dtype="object" if k in ("match", "source") else "float64")
                             for k in WORKLOAD_COLUMNS})
    for tid, g in kin.groupby("track_id", sort=True):
        duration = float(sum((s["t_s"].max() - s["t_s"].min()) for _, s in g.groupby("segment")))
        dist = float(g["step_distance_m"].sum())
        v = g["step_speed_mps"].to_numpy(float)
        d = g["step_distance_m"].to_numpy(float)
        n_acc = n_dec = 0
        for _, s in g.groupby("segment"):
            s = s.sort_values("frame")
            dt = np.r_[s["step_dt_s"].to_numpy(float)[1:], 0.0]  # duration each sample represents
            a = s["accel_mps2"].to_numpy(float)
            n_acc += _count_events(a >= thr, dt, min_s)
            n_dec += _count_events(a <= -thr, dt, min_s)
        rows.append({
            "match": str(match_id), "track_id": int(tid), "source": str(source),
            "duration_s": round(duration, 4), "distance_m": round(dist, 4),
            "mean_speed_mps": round(dist / duration, 4) if duration > 0 else 0.0,
            "peak_speed_mps": round(float(g["speed_mps"].max()), 4),
            "high_speed_distance_m": round(float(d[(v >= high) & (v < sprint)].sum()), 4),
            "sprint_distance_m": round(float(d[v >= sprint].sum()), 4),
            "n_accel": int(n_acc), "n_decel": int(n_dec)})
    out = pd.DataFrame(rows, columns=list(WORKLOAD_COLUMNS))
    return out.astype({"track_id": "int64", "n_accel": "int64", "n_decel": "int64"})


def extended_summary(kin: "pd.DataFrame", cfg: dict[str, Any] | None = None) -> "pd.DataFrame":
    """Sidecar per track: band time/occupancy, segments, interpolation, implausible speeds, extreme accelerations."""
    import numpy as np
    import pandas as pd

    c = _cfg(cfg)
    bands = [float(b) for b in c["speed_bands_mps"]] + [np.inf]
    rows = []
    for tid, g in kin.groupby("track_id", sort=True):
        dt = g["step_dt_s"].to_numpy(float)
        v = g["step_speed_mps"].to_numpy(float)
        total = dt.sum()
        row = {"track_id": int(tid), "n_rows": int(len(g)), "n_segments": int(g["segment"].nunique()),
               "first_frame": int(g["frame"].min()), "last_frame": int(g["frame"].max()),
               "n_interpolated": int(g["interpolated"].sum()) if "interpolated" in g else 0,
               "max_accel_mps2": float(g["accel_mps2"].max()), "min_accel_mps2": float(g["accel_mps2"].min()),
               "implausible_speed_fraction": float(dt[v > float(c["implausible_speed_mps"])].sum() / total)
               if total > 0 else 0.0}
        for lo, hi in zip(bands[:-1], bands[1:]):
            name = f"time_{lo:g}_{hi:g}_s".replace("inf", "max")
            sel = (v >= lo) & (v < hi)
            row[name] = float(dt[sel].sum())
            row[name.replace("time_", "share_").replace("_s", "")] = float(dt[sel].sum() / total) if total else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def occupancy_grid(kin: "pd.DataFrame", bins: tuple[int, int] = (35, 23),
                   pitch_size_m: tuple[float, float] = (105.0, 68.0)) -> tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """Time-weighted (seconds) 2-D histogram over the canonical pitch; returns (H[x, y], x_edges, y_edges)."""
    import numpy as np

    L, W = pitch_size_m
    xe = np.linspace(-L / 2, L / 2, bins[0] + 1)
    ye = np.linspace(-W / 2, W / 2, bins[1] + 1)
    if kin is None or len(kin) == 0:
        return np.zeros(bins), xe, ye
    weights = kin["step_dt_s"].to_numpy(float).copy()
    weights[weights == 0] = 0.0
    H, _, _ = np.histogram2d(kin["x_m"].to_numpy(float), kin["y_m"].to_numpy(float), bins=[xe, ye], weights=weights)
    return H, xe, ye


def workload_pipeline(pitch_tracks: "pd.DataFrame", match_id: str, source: str, cfg: dict[str, Any] | None = None
                      ) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """smooth -> kinematics -> summary; returns (kinematics table, canonical workload table)."""
    c = _cfg(cfg)
    smoothed = smooth_positions(pitch_tracks, c)
    kin = kinematics(smoothed, float(c["fps"]))
    kin.attrs["breaks"] = dict(smoothed.attrs.get("breaks", {}))
    return kin, summarise(kin, match_id, source, c)


# ---- Prediction <-> GT comparison (W2) ------------------------------------------------------------------------------
def _iou_matrix(a: "np.ndarray", b: "np.ndarray") -> "np.ndarray":
    import numpy as np

    ax0, ay0, ax1, ay1 = a[:, 0:1], a[:, 1:2], a[:, 0:1] + a[:, 2:3], a[:, 1:2] + a[:, 3:4]
    bx0, by0, bx1, by1 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    union = (a[:, 2:3] * a[:, 3:4]) + (b[:, 2] * b[:, 3]) - inter
    return inter / np.maximum(union, 1e-9)


def match_tracks_to_gt(pred: "pd.DataFrame", gt: "pd.DataFrame", iou_threshold: float = 0.5) -> "pd.DataFrame":
    """Per-frame one-to-one greedy IoU association (highest IoU first, IoU >= threshold).

    Inputs are Track tables (frame, track_id, x, y, w, h, ...). Returns frame, pred_id, gt_id, iou for every match.
    Greedy matching is declared (not Hungarian); for small, rarely overlapping player boxes the two coincide in
    almost every frame.
    """
    import numpy as np
    import pandas as pd

    rows = []
    gt_by_frame = {f: g for f, g in gt.groupby("frame")}
    for f, p in pred.groupby("frame"):
        g = gt_by_frame.get(f)
        if g is None or len(g) == 0:
            continue
        iou = _iou_matrix(p[["x", "y", "w", "h"]].to_numpy(float), g[["x", "y", "w", "h"]].to_numpy(float))
        pid, gid = p["track_id"].to_numpy(), g["track_id"].to_numpy()
        order = np.dstack(np.unravel_index(np.argsort(-iou, axis=None), iou.shape))[0]
        used_p, used_g = set(), set()
        for i, j in order:
            if iou[i, j] < iou_threshold:
                break
            if i in used_p or j in used_g:
                continue
            used_p.add(i)
            used_g.add(j)
            rows.append((int(f), int(pid[i]), int(gid[j]), float(iou[i, j])))
    return pd.DataFrame(rows, columns=["frame", "pred_id", "gt_id", "iou"])


def player_view_tracks(matches: "pd.DataFrame", pred_pitch: "pd.DataFrame") -> "pd.DataFrame":
    """For every GT player, the system's observations of that player as a PitchTrack-like table.

    Each row is the matched prediction's projected position. A NEW pseudo identity starts whenever the matched
    prediction ID changes, so an identity switch never becomes a fake jump inside one segment. Columns:
    frame, track_id (pseudo), gt_id, pred_id, x_m, y_m, quality.
    """
    import pandas as pd

    m = matches.merge(pred_pitch.rename(columns={"track_id": "pred_id"}), on=["frame", "pred_id"], how="inner")
    if len(m) == 0:
        return pd.DataFrame(columns=["frame", "track_id", "gt_id", "pred_id", "x_m", "y_m", "quality"])
    m = m.sort_values(["gt_id", "frame"]).reset_index(drop=True)
    change = (m["gt_id"] != m["gt_id"].shift()) | (m["pred_id"] != m["pred_id"].shift())
    m["track_id"] = change.cumsum().astype("int64")
    return m[["frame", "track_id", "gt_id", "pred_id", "x_m", "y_m", "quality"]]


def pair_tracks(matches: "pd.DataFrame", pred_tracks: "pd.DataFrame", min_frames: int = 25) -> "pd.DataFrame":
    """Majority GT identity and purity of every prediction track.

    purity = frames matched to the majority GT player / frames of the prediction track. Tracks shorter than
    ``min_frames`` or never matched get gt_id = 0 (unpaired).
    """
    import pandas as pd

    span = pred_tracks.groupby("track_id")["frame"].agg(["min", "max", "count"]).rename(
        columns={"min": "first_frame", "max": "last_frame", "count": "n_frames"})
    if len(matches):
        counts = matches.groupby(["pred_id", "gt_id"]).size().rename("n").reset_index()
        best = counts.sort_values(["pred_id", "n", "gt_id"], ascending=[True, False, True]).drop_duplicates("pred_id")
        best = best.set_index("pred_id")
    else:
        best = pd.DataFrame(columns=["gt_id", "n"])
    out = span.join(best, how="left").fillna({"gt_id": 0, "n": 0})
    out["gt_id"] = out["gt_id"].astype("int64")
    out["purity"] = out["n"] / out["n_frames"]
    out.loc[out["n_frames"] < min_frames, "gt_id"] = 0
    return out.drop(columns="n").reset_index().rename(columns={"index": "track_id"})


def window_distance(kin: "pd.DataFrame", track_id: int, first_frame: int, last_frame: int) -> float:
    """Distance travelled by ``track_id`` between two frames (steps whose end frame lies in (first, last])."""
    g = kin[(kin["track_id"] == track_id) & (kin["frame"] > first_frame) & (kin["frame"] <= last_frame)]
    return float(g["step_distance_m"].sum())


# ---- Controlled error simulation on GT tracks (W2 sensitivity) ------------------------------------------------------
def perturb_tracks(tracks: "pd.DataFrame", kind: str, level: float, fps: float, seed: int = 42) -> "pd.DataFrame":
    """Inject ONE declared error type into a GT Track table (image space, before projection).

    * jitter: add N(0, level px) to the box x/y (foot point moves by the same amount), independently per row.
    * drop: delete a random fraction ``level`` of rows (missed detections -> gaps).
    * fragment: give every player a new ID every ``level`` seconds (track fragmentation, no position change).
    * swap: ``level`` identity swaps per minute between the two closest players in a random frame; the IDs are
      exchanged from that frame on (identity switch -> a jump inside each affected trajectory).
    The output is a valid, sorted Track table. Simulated results must be labelled as simulated.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    df = tracks.copy().reset_index(drop=True)
    if kind == "jitter":
        df["x"] = df["x"] + rng.normal(0, level, len(df))
        df["y"] = df["y"] + rng.normal(0, level, len(df))
        df["x"] = df["x"].clip(lower=0)
        df["y"] = df["y"].clip(lower=0)
    elif kind == "drop":
        df = df[rng.random(len(df)) >= level]
    elif kind == "fragment":
        block = (df["frame"] // int(round(level * fps))).astype("int64")
        df["track_id"] = (df["track_id"].astype("int64") * 100000 + block + 1).astype("int64")
        uniq = {v: i + 1 for i, v in enumerate(sorted(df["track_id"].unique()))}
        df["track_id"] = df["track_id"].map(uniq).astype("int64")
    elif kind == "swap":
        frames = np.sort(df["frame"].unique())
        n_swaps = int(round(level * len(frames) / fps / 60.0))
        ids = df["track_id"].to_numpy().copy()
        fr = df["frame"].to_numpy()
        feet = np.c_[df["x"] + df["w"] / 2, df["y"] + df["h"]]
        for f in np.sort(rng.choice(frames, size=min(n_swaps, len(frames)), replace=False)):
            sel = np.where(fr == f)[0]
            if len(sel) < 2:
                continue
            d = np.linalg.norm(feet[sel][:, None] - feet[sel][None], axis=2) + np.eye(len(sel)) * 1e9
            i, j = np.unravel_index(np.argmin(d), d.shape)
            a, b = ids[sel[i]], ids[sel[j]]
            later = fr >= f
            ia, ib = later & (ids == a), later & (ids == b)
            ids[ia], ids[ib] = b, a
        df["track_id"] = ids
    else:
        raise ValueError(f"unknown perturbation {kind!r}")
    return df.sort_values(["frame", "track_id"], kind="mergesort").reset_index(drop=True)
