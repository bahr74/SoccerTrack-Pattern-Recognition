"""Member 3 Phase 3 tracking experiments on fixed validation detections (T0, T1, T2, T3).

Usage (PowerShell, repository root, approved environment):
  $env:PYTHONPATH = (Resolve-Path src).Path
  python scripts/phase3/run_tracking.py --config configs/phase3/tracking.yaml --split val `
      --registry configs/phase3/artifacts.local.json --output outputs/phase3/member3/<fresh_run_id>
or with explicit local files (same checks, hashes recorded):
  python scripts/phase3/run_tracking.py --config configs/phase3/tracking.yaml --split val `
      --detections <117093__win60s.csv> --gt <117093 gt.txt> [--video <117093 clip>] --output outputs/phase3/member3/<id>

Registry keys (configs/phase3/artifacts.local.json, paths relative to $env:SOCCERTRACK_ARTIFACT_ROOT):
  member3_detections_win60s, member3_gt_117093, member3_video_117093 (optional).
Only train/val matches are accepted; held-out matches are refused before any file is opened.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from soccertrack import contracts  # noqa: E402
from soccertrack.phase3 import reid, tracking  # noqa: E402

HELD_OUT = {"128057", "132831"}
ALLOWED = {"val": {"117093"}, "train": {"118575", "118576", "118577", "118578", "128058"}}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--output", required=True, help="fresh run directory under outputs/phase3/member3/")
    p.add_argument("--registry", help="artifacts.local.json (relative paths under SOCCERTRACK_ARTIFACT_ROOT)")
    p.add_argument("--artifact-root", default=os.environ.get("SOCCERTRACK_ARTIFACT_ROOT"))
    p.add_argument("--detections", help="Detection CSV (with .meta.json sidecar)")
    p.add_argument("--gt", help="MOT gt.txt of the same match")
    p.add_argument("--gt-format", choices=["mot", "trackeval"], default="mot",
                   help="mot: raw MOT gt.txt (0-based, 10 columns); trackeval: exported TrackEval gt.txt (1-based, 9 columns)")
    p.add_argument("--baseline-tracks", help="official Phase 2 Track table; T0 must reproduce it exactly")
    p.add_argument("--baseline-metrics", help="official Phase 2 E4 Metrics JSON; T0 metrics must match it")
    p.add_argument("--video", help="optional local clip of the same match (appearance + visuals)")
    p.add_argument("--skip-video-outputs", action="store_true")
    return p.parse_args(argv)


def resolve_inputs(args, cfg):
    if args.split == "test" or str(cfg.get("match")) in HELD_OUT:
        raise PermissionError("held-out evaluation is a separate lead gate; refused")
    match = str(cfg["match"])
    if match not in ALLOWED[args.split]:
        raise PermissionError(f"match {match} is not in the approved {args.split} split")
    paths = {}
    if args.registry:
        from soccertrack.phase3.contracts import resolve_artifact
        if not args.artifact_root:
            raise ValueError("--artifact-root or SOCCERTRACK_ARTIFACT_ROOT is required with --registry")
        registry = json.loads(Path(args.registry).read_text(encoding="utf-8"))
        registry = registry.get("artifacts", registry)
        for key, name in (("detections", "member3_detections_win60s"), ("gt", f"member3_gt_{match}"),
                          ("video", f"member3_video_{match}")):
            if name in registry:
                paths[key] = resolve_artifact(name, registry, args.artifact_root)
                if key == "detections":
                    meta_name = name + "_meta"
                    if meta_name in registry:
                        resolve_artifact(meta_name, registry, args.artifact_root)
    for key in ("detections", "gt", "video"):
        if getattr(args, key):
            paths[key] = Path(getattr(args, key)).resolve()
    for key in ("detections", "gt"):
        if key not in paths or not Path(paths[key]).is_file():
            raise FileNotFoundError(f"missing required input {key}; obtain it from its owner (never substitute)")
    if "video" in paths and not Path(paths["video"]).is_file():
        raise FileNotFoundError("video path given but missing")
    return paths


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


def environment():
    from importlib import metadata
    env = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("numpy", "pandas", "scipy", "ultralytics", "trackeval", "lap", "opencv-python", "opencv-python-headless", "matplotlib"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return env


def read_trackeval_gt(path, frames, image_size):
    """TrackEval-exported gt.txt: frame_te,id,x,y,w,h,conf,class,vis with frame_te = frame - start + 1."""
    raw = pd.read_csv(path, header=None)
    if raw.shape[1] != 9:
        raise ValueError(f"TrackEval gt.txt must have 9 columns, found {raw.shape[1]}")
    if raw[0].min() < 1 or raw[0].max() > len(frames):
        raise ValueError(f"TrackEval frames must lie in 1..{len(frames)}; found {raw[0].min()}..{raw[0].max()}")
    if not ((raw[6] == 1) & (raw[7] == 1)).all():
        raise ValueError("TrackEval GT rows must have conf=1 and class=1 (pedestrian)")
    gt = pd.DataFrame({"frame": raw[0].astype("int64") - 1 + frames.start, "track_id": raw[1].astype("int64"),
                       "x": raw[2].astype(float), "y": raw[3].astype(float), "w": raw[4].astype(float),
                       "h": raw[5].astype(float), "score": 1.0}).sort_values(["frame", "track_id"], ignore_index=True)
    contracts.validate_tracks(gt, image_size=image_size)
    return gt, {"format": "trackeval", "frame_conversion": "frame = frame_te - 1 + start", "rows": int(len(gt))}


def load_inputs(paths, cfg, gt_format="mot"):
    from soccertrack.data_io import mot_to_tracks, read_mot_raw
    det = contracts.read_table(paths["detections"], "detections")
    meta = contracts.read_run_meta(paths["detections"])
    if str(meta["match"]) != str(cfg["match"]):
        raise ValueError("detection match differs from config match")
    want = cfg["frames"]
    frames = range(want["start"], want["stop"], want["stride"])
    m = meta["frames"]
    if m["stride"] != 1 or m["start"] > frames.start or m["stop"] < frames.stop:
        raise ValueError(f"detections cover {m}, which does not contain consecutive {want}")
    det = det[(det.frame >= frames.start) & (det.frame < frames.stop)].reset_index(drop=True)
    size = (int(meta["image_width"]), int(meta["image_height"]))
    if gt_format == "trackeval":
        gt, issues = read_trackeval_gt(paths["gt"], frames, size)
    else:
        gt_all, issues = mot_to_tracks(read_mot_raw(paths["gt"]), size)
        gt = gt_all[(gt_all.frame >= frames.start) & (gt_all.frame < frames.stop)].reset_index(drop=True)
    return det, meta, gt, frames, size, issues


def write_tracks(tracks, out_dir, name, det_meta, tracker_label, runtime, notes):
    """Canonical Track table; canonical metadata only for registered tracker IDs (others: Phase 3 sidecar)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    contracts.validate_tracks(tracks, image_size=(det_meta["image_width"], det_meta["image_height"]))
    contracts.write_table(tracks, path, "tracks")
    sidecar = {"tracker_label": tracker_label, "output_policy": tracking.OUTPUT_POLICY, "notes": notes}
    if tracker_label in contracts.TRACKER_IDS:
        meta = dict(det_meta, kind="tracks", tracker=tracker_label,
                    created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    runtime_seconds=round(runtime, 4), frames_per_second=None, notes=notes,
                    frames=dict(det_meta["frames"]))
        contracts.write_run_meta(meta, path)
        sidecar["canonical_meta"] = path.with_suffix(".meta.json").name
    else:
        sidecar["canonical_meta"] = None
        sidecar["registration_request"] = f"tracker ID {tracker_label!r} is not in contracts.TRACKER_IDS; lead must register it"
    (out_dir / f"{name}.phase3.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return path


def select(results, ids, cfg):
    def key(r):
        m = r["metrics"]
        return (round(m["hota"], 4), round(m["idf1"], 4), -m["idsw"], -m["frag"])
    best = max((results[i] for i in ids), key=key)
    return best["id"]


def video_frames(path, frame_ids):
    from soccertrack.data_io import iter_frames
    yield from iter_frames(Path(path), sorted(set(frame_ids)))


def main(argv=None):
    args = parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; never overwrite a run, choose a fresh run id")
    paths = resolve_inputs(args, cfg)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    det, det_meta, gt, frames, size, gt_issues = load_inputs(paths, cfg, args.gt_format)
    fps = float(det_meta.get("fps") or 25.0)
    print(f"[inputs] detections={len(det)} rows, gt={len(gt)} rows / {gt.track_id.nunique()} ids, frames={frames}")
    sim = float(cfg.get("similarity_threshold", 0.5))
    results, tracks_by_id = {}, {}

    def record(run_id, tracks, report, label, kind, notes):
        metrics = tracking.evaluate_tracks(tracks, gt, frames, size, fps, run_id, out / "trackeval" / run_id, sim)
        events = tracking.identity_events(tracking.match_to_gt(tracks, gt, sim), frames)
        path = write_tracks(tracks, out / "tracks", run_id, det_meta, label,
                            report.get("association_seconds", 0.0), notes)
        results[run_id] = {"id": run_id, "kind": kind, "tracker_label": label, "metrics": metrics,
                           "report": report, "identity_evidence": {k: events[k] for k in ("total_switches", "total_fragmentations")},
                           "tracks_csv": str(path.relative_to(out)), "tracks_sha256": tracking.sha256_file(path)}
        (out / "identity").mkdir(exist_ok=True)
        (out / "identity" / f"{run_id}.json").write_text(json.dumps(events, indent=1), encoding="utf-8")
        tracks_by_id[run_id] = tracks
        m = metrics
        print(f"[{run_id}] HOTA={m['hota']:.4f} DetA={m['deta']:.4f} AssA={m['assa']:.4f} IDF1={m['idf1']:.4f} "
              f"MOTA={m['mota']:.4f} IDSW={m['idsw']} Frag={m['frag']} ids={m['pred_ids']} "
              f"assoc={report.get('association_ms_per_frame', 0)} ms/frame")

    # T0 reference and pre-registered candidates (identical cached detections)
    t_type, t_set = tracking.tracker_settings(cfg)
    tr, rep = tracking.run_tracker(det, frames, t_type, t_set)
    record("T0_reference", tr, rep, "bytetrack", "T0", "Phase 2 accepted conservative ByteTrack, fixed D0")
    reproduction = {}
    if args.baseline_tracks:
        ref = contracts.read_table(Path(args.baseline_tracks), "tracks").reset_index(drop=True)
        mine = tr.reset_index(drop=True)
        same = len(ref) == len(mine) and np.array_equal(ref[["frame", "track_id"]].to_numpy(), mine[["frame", "track_id"]].to_numpy()) \
            and np.allclose(ref[["x", "y", "w", "h", "score"]].to_numpy(), mine[["x", "y", "w", "h", "score"]].to_numpy(), atol=0.006)
        reproduction["tracks_identical"] = bool(same)
        reproduction["baseline_tracks_sha256"] = tracking.sha256_file(Path(args.baseline_tracks))
        print(f"[reproduction] T0 Track table identical to official baseline: {same}")
    if args.baseline_metrics:
        official = json.loads(Path(args.baseline_metrics).read_text(encoding="utf-8"))["metrics"]
        ours = results["T0_reference"]["metrics"]
        diffs = {k: (official[k], round(ours[k], 4) if isinstance(ours[k], float) else ours[k]) for k in official}
        reproduction["metrics_match"] = all(a == b for a, b in diffs.values())
        reproduction["metrics_official_vs_ours"] = diffs
        print(f"[reproduction] T0 metrics equal official E4: {reproduction['metrics_match']}")
    if (args.baseline_tracks or args.baseline_metrics) and not all(v for k, v in reproduction.items() if k in ("tracks_identical", "metrics_match")):
        raise RuntimeError(f"T0 does not reproduce the official baseline: {reproduction}")
    cands = cfg.get("candidates", [])
    if sum(c["id"].startswith("T1") for c in cands) > int(cfg.get("max_candidates", 3)):
        raise ValueError("more T1 candidates than pre-registered max_candidates")
    for c in cands:
        t_type, t_set = tracking.tracker_settings(cfg, c["id"])
        tr, rep = tracking.run_tracker(det, frames, t_type, t_set)
        label = "bytetrack_tuned" if t_type == "bytetrack" else "botsort"
        record(c["id"], tr, rep, label, c["id"][:2], c.get("rationale", ""))
    t01 = [r for r in results if r.startswith(("T0", "T1"))]
    best_t1 = select(results, t01, cfg)
    all_trackers = [r for r in results]
    best_tracker = select(results, all_trackers, cfg)

    # T3: tracklet stitching on the selected tracker output (motion-only; appearance variant if video)
    st = dict(cfg.get("stitching") or {})
    appearance_used = False
    if st.pop("enabled", False):
        variant_w = float(st.pop("appearance_variant_weight", 0.5))
        base = tracks_by_id[best_tracker]
        stitched, srep = reid.stitch_tracklets(base, {**st, "appearance_weight": 0.0})
        label = "bytetrack_tuned" if results[best_tracker]["tracker_label"].startswith("bytetrack") else "botsort"
        record("T3_stitch_motion", stitched, {**srep, "base": best_tracker}, label, "T3",
               f"tracklet stitching (motion only) on {best_tracker}; IDs relabelled, no boxes added")
        if "video" in paths:
            feats = reid.boundary_appearance(video_frames(paths["video"], base.frame.unique()), base)
            stitched_a, srep_a = reid.stitch_tracklets(base, {**st, "appearance_weight": variant_w}, feats)
            record("T3_stitch_appearance", stitched_a, {**srep_a, "base": best_tracker}, label, "T3",
                   f"tracklet stitching (motion + local HSV appearance) on {best_tracker}")
            appearance_used = True
    final = select(results, list(results), cfg)

    # Summary tables and manifest
    rows = []
    for r in results.values():
        m = r["metrics"]
        rows.append({"run": r["id"], "kind": r["kind"], "HOTA": m["hota"], "DetA": m["deta"], "AssA": m["assa"],
                     "LocA": m["loca"], "IDF1": m["idf1"], "MOTA": m["mota"], "IDSW": m["idsw"], "Frag": m["frag"],
                     "FP": m["fp"], "FN": m["fn"], "pred_ids": m["pred_ids"], "gt_ids": m["gt_ids"],
                     "assoc_ms_per_frame": r["report"].get("association_ms_per_frame",
                                                           round(1000 * r["report"].get("association_seconds", 0) / len(frames), 4))})
    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison.csv", index=False, float_format="%.4f")
    config_hash = tracking.sha256_json(cfg)
    manifest = {
        "schema_version": "phase3-1.0", "run_id": out.name, "experiment_id": "T0-T3", "owner": "member3",
        "split": args.split, "match_ids": [str(cfg["match"])], "frameset": cfg["frameset"],
        "frame_indices": list(frames), "model_id": det_meta["method"], "tracker_id": final,
        "config_hashes": {"tracking.yaml": config_hash},
        "input_hashes": {k: tracking.sha256_file(v) for k, v in paths.items() if k != "video"} |
                        {"detections_meta": tracking.sha256_file(Path(paths["detections"]).with_suffix(".meta.json"))} |
                        ({"video": tracking.sha256_file(paths["video"])} if "video" in paths and os.path.getsize(paths["video"]) < 4e9 else {}),
        "output_hashes": {r["id"]: r["tracks_sha256"] for r in results.values()},
        "runtime_scope": "association only (tracker.update), single CPU process; excludes detection and I/O",
        "seeds": {"none_used": 0}, "environment": environment(), "scientific_status": "validation",
        "git_commit": git_commit() or "0" * 40,
        "reproduction_commands": [" ".join([sys.executable] + sys.argv)],
        "selection": {"rule": "max HOTA; tie-break IDF1, fewer IDSW, fewer Frag (pre-registered)",
                      "best_T0_T1": best_t1, "best_tracker": best_tracker, "final": final},
        "appearance_used": appearance_used, "gt_cleaning_issues": gt_issues, "baseline_reproduction": reproduction,
        "detection_input_policy": "all detections in the table (score_floor 0.05); no extra confidence filter, as in Phase 2",
        "output_policy": tracking.OUTPUT_POLICY, "update_calls_per_run": len(frames),
        "wall_seconds": round(time.perf_counter() - started, 2),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    try:
        from soccertrack.phase3.contracts import validate_experiment_manifest
        validate_experiment_manifest(manifest)
    except Exception as exc:  # recorded, never hidden
        (out / "manifest_validation_error.txt").write_text(str(exc), encoding="utf-8")
        print(f"[manifest] validation issue: {exc}")
    make_figures(out, results, tracks_by_id, gt, frames, sim, "T0_reference", final, det_meta["method"], cfg["match"])
    if "video" in paths and not args.skip_video_outputs:
        make_video_outputs(out, paths["video"], tracks_by_id, gt, frames, sim, "T0_reference", final)
    print(table.to_string(index=False))
    print(f"[selected] T0/T1 best={best_t1}; tracker best={best_tracker}; final={final}")
    return 0


# -------------------------------------------------------------------------------------------------------------
# Figures
# -------------------------------------------------------------------------------------------------------------
def make_figures(out, results, tracks_by_id, gt, frames, sim, before, after, method="detections", match=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    ids = list(results)
    labels = [i.replace("_", "\n", 1) for i in ids]
    x = np.arange(len(ids))

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, (name, key) in enumerate([("HOTA", "hota"), ("DetA", "deta"), ("AssA", "assa"), ("IDF1", "idf1"), ("MOTA", "mota")]):
        vals = [results[i]["metrics"][key] for i in ids]
        ax.bar(x + (k - 2) * 0.16, vals, 0.16, label=name)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("score (fraction, higher is better)")
    ax.set_ylim(0, 1)
    ax.set_title(f"Tracking metrics on identical {method} detections ({match}, frames {frames.start}-{frames.stop - 1})")
    ax.legend(ncol=5, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "metrics_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (name, key, unit) in zip(axes, [("ID switches (TrackEval)", "idsw", "count"),
                                            ("Fragmentations (TrackEval)", "frag", "count"),
                                            ("Predicted track IDs", "pred_ids", "count")]):
        vals = [results[i]["metrics"][key] for i in ids]
        ax.bar(x, vals, color="#4c72b0")
        ax.set_xticks(x, labels, fontsize=7)
        ax.set_title(name, fontsize=10)
        ax.set_ylabel(f"{unit} (lower is better)" if key != "pred_ids" else f"{unit} (GT has {results[ids[0]]['metrics']['gt_ids']})")
        for xi, v in zip(x, vals):
            ax.text(xi, v, str(v), ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "identity_counts.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    vals = [results[i]["report"].get("association_ms_per_frame")
            or 1000 * results[i]["report"].get("association_seconds", 0) / len(frames) for i in ids]
    ax.bar(x, vals, color="#55a868")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("ms per frame")
    ax.set_title("Association-only runtime (tracker.update / stitching), CPU")
    fig.tight_layout()
    fig.savefig(fig_dir / "runtime.png", dpi=150)
    plt.close(fig)

    # ID timelines: GT players with most switches under the reference, before vs after
    mb = tracking.match_to_gt(tracks_by_id[before], gt, sim)
    ma = tracking.match_to_gt(tracks_by_id[after], gt, sim)
    eb = tracking.identity_events(mb, frames)
    worst = sorted(eb["per_gt"], key=lambda g: -eb["per_gt"][g]["distinct_track_ids"])[:6]
    fig, axes = plt.subplots(len(worst), 2, figsize=(12, 1.25 * len(worst) + 1), sharex=True, squeeze=False)
    for row, gid in enumerate(worst):
        for col, (m, name) in enumerate([(mb, before), (ma, after)]):
            ax = axes[row, col]
            g = m[m.gt_id == gid]
            codes = {t: k for k, t in enumerate(sorted(g.track_id.unique()))}
            ax.scatter(g.frame / 25.0, [codes[t] for t in g.track_id], c=[codes[t] for t in g.track_id],
                       cmap="tab10", s=2)
            ax.set_yticks(range(len(codes)), [str(t) for t in codes], fontsize=6)
            ax.set_ylabel(f"GT {gid}\npred ID", fontsize=7)
            if row == 0:
                ax.set_title(f"{name}: matched predicted ID over time (IoU>={sim})", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(fig_dir / "id_timelines_before_after.png", dpi=150)
    plt.close(fig)

    # Association diagram (schematic of the pipeline actually run)
    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.axis("off")
    steps = ["YOLO detections\n(fixed D0, all scores >= .05)", "Kalman predict\nall tracks", "1st association\nhigh-score dets (IoU cost)",
             "2nd association\nlow-score dets", "new tracks\n(score >= new_thresh)", "lost tracks kept\n<= track_buffer frames",
             "T3 stitching\n(relabel IDs only)"]
    for k, s in enumerate(steps):
        ax.text(k * 1.55, 0.5, s, ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.4", fc="#eef3fb" if k < 6 else "#fff4e8", ec="#4c72b0"))
        if k:
            ax.annotate("", xy=(k * 1.55 - 0.68, 0.5), xytext=((k - 1) * 1.55 + 0.68, 0.5),
                        arrowprops=dict(arrowstyle="->", color="#555"))
    ax.set_xlim(-0.8, 6 * 1.55 + 0.8)
    ax.set_ylim(0, 1)
    ax.set_title("Per-frame association (ByteTrack/BoT-SORT) followed by offline stitching", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "association_diagram.png", dpi=150)
    plt.close(fig)


def make_video_outputs(out, video, tracks_by_id, gt, frames, sim, before, after, window=250):
    """Side-by-side before/after clip for the window with most reference switches, plus switch-case crops."""
    import cv2
    from soccertrack.data_io import iter_frames

    events = tracking.identity_events(tracking.match_to_gt(tracks_by_id[before], gt, sim), frames)
    if not events["switches"]:
        return
    counts = pd.Series([s["frame"] for s in events["switches"]])
    centre = int(counts.median())
    start = max(frames.start, centre - window // 2)
    stop = min(frames.stop, start + window)
    tb = dict(tuple(tracks_by_id[before].groupby("frame")))
    ta = dict(tuple(tracks_by_id[after].groupby("frame")))
    vid_dir = out / "videos"
    vid_dir.mkdir(exist_ok=True)
    writer = None
    palette = [(int(c[2] * 255), int(c[1] * 255), int(c[0] * 255)) for c in __import__("matplotlib").colormaps["tab20"].colors]
    for frame, img in iter_frames(Path(video), range(start, stop)):
        panels = []
        for table, name in ((tb, before), (ta, after)):
            canvas = img.copy()
            for r in table.get(frame, pd.DataFrame(columns=["x"])).itertuples(index=False):
                color = palette[int(r.track_id) % len(palette)]
                p0, p1 = (int(r.x), int(r.y)), (int(r.x + r.w), int(r.y + r.h))
                cv2.rectangle(canvas, p0, p1, color, 2)
                cv2.putText(canvas, str(int(r.track_id)), (p0[0], p0[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(canvas, f"{name}  frame {frame}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
            panels.append(canvas)
        both = np.vstack(panels)
        scale = 1600 / both.shape[1]
        both = cv2.resize(both, (1600, int(both.shape[0] * scale) // 2 * 2), interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(str(vid_dir / "before_after.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0,
                                     (both.shape[1], both.shape[0]))
        writer.write(both)
    if writer is not None:
        writer.release()


if __name__ == "__main__":
    sys.exit(main())
