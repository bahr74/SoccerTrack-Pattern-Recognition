"""Phase 3 Member 5: calibration (W1), external-workload analytics (W2) and GUI cache (W3).

Validation-only. Every input is resolved through a hashed local registry (never downloaded, never the held-out
split) and every output is written into a fresh run directory under outputs/phase3/member5/<run_id>/.

Example (repository root, approved environment):
    $env:PYTHONPATH = (Resolve-Path src).Path
    .venv/Scripts/python.exe scripts/phase3/run_workload.py --config configs/phase3/workload.yaml --split val \
        --registry configs/phase3/artifacts.local.json --output outputs/phase3/member5/<fresh_run_id>

Registry format (git-ignored JSON): {"artifact_root": "<dir, relative to the registry's repo root or absolute>",
"artifacts": {"<id>": {"path": "<relative path>", "sha256": "<hex>"}}}. Required IDs: gt_117093, video_117093,
keypoints_117093. Optional: homography_117093, mapy_117093, m3_<run> Track tables, m3_manifest.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 3 Member 5 workload analytics (W1 calibration, W2 workload, "
                                                 "W3 GUI cache). Validation split only.")
    parser.add_argument("--config", required=True, help="configs/phase3/workload.yaml")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--registry", help="local ignored artifact registry JSON")
    parser.add_argument("--output", required=True, help="fresh outputs/phase3/member5/<run_id> directory")
    parser.add_argument("--stages", default="w1,w2,w3", help="comma list of w1,w2,w3 (w2/w3 need w1)")
    parser.add_argument("--no-video", action="store_true", help="skip GUI frame cache and demo video")
    return parser.parse_args(argv)


# ======================================================================================================================
def main(argv=None):  # noqa: C901 - linear experiment script
    args = parse_args(argv)
    if args.split != "val":
        raise SystemExit("Member 5 W1-W3 are validation-only experiments; use --split val")
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"{out} already exists: never overwrite a run, choose a fresh run id")
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise SystemExit(f"config {cfg_path} not found")
    if not args.registry or not Path(args.registry).is_file():
        raise SystemExit("--registry with hashed local artifacts is required for real validation work")

    import hashlib
    import json
    import os
    import platform
    import subprocess
    import time

    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import pandas as pd
    import yaml

    sys.path.insert(0, str(ROOT / "src"))
    from soccertrack import contracts, data_io
    from soccertrack import pitch as P
    from soccertrack import workload as W
    from soccertrack.phase3.contracts import config_digest, resolve_artifact, validate_experiment_manifest

    t_start = time.time()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    registry_doc = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    reg = registry_doc["artifacts"]
    root = Path(registry_doc.get("artifact_root") or os.environ.get("SOCCERTRACK_ARTIFACT_ROOT", "."))
    if not root.is_absolute():
        root = (ROOT / root).resolve()
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    match = str(cfg["w1"]["match"])
    if match != "117093":
        raise SystemExit("only the approved validation match 117093 is supported")

    def resolve(key, required=True):
        try:
            return resolve_artifact(key, reg, root)
        except FileNotFoundError:
            if required:
                raise
            return None

    def sha(path):
        h = hashlib.sha256()
        with open(path, "rb") as s:
            for b in iter(lambda: s.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()

    for d in ("w1", "w2", "w3", "figures", "pitch", "tables"):
        (out / d).mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(msg):
        line = f"[{time.time() - t_start:7.1f}s] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    def save_json(obj, rel):
        path = out / rel
        path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                        encoding="utf-8")
        return path

    # ---------------------------------------------------------------------------------------- inputs (hash-verified)
    gt_path, video_path, kp_path = resolve("gt_117093"), resolve("video_117093"), resolve("keypoints_117093")
    info = data_io.video_info(video_path)
    W_img, H_img, fps = int(info["width"]), int(info["height"]), float(info["fps"])
    if [W_img, H_img] != list(cfg["w1"]["expected_image_size"]) or abs(fps - float(cfg["fps"])) > 1e-6:
        raise SystemExit(f"video geometry {W_img}x{H_img}@{fps} differs from the declared configuration")
    gt = data_io.mot_to_tracks(data_io.read_mot_raw(gt_path), (W_img, H_img))[0]
    log(f"GT {len(gt)} rows, {gt['track_id'].nunique()} IDs, frames {gt['frame'].min()}..{gt['frame'].max()}")
    input_hashes = {"gt_117093": sha(gt_path), "keypoints_117093": sha(kp_path)}
    input_hashes["video_117093"] = reg["video_117093"]["sha256"]  # verified by resolve_artifact

    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                                "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
    INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 9, "axes.titlesize": 10, "lines.linewidth": 1.6})
    RUN_COLORS = {"GT": BLUE, "T0_reference": ORANGE, "T1b_stricter_births": AQUA}

    def pitch_lines_corner():
        """Polylines of the pitch markings in corner-origin metres."""
        L, Wd = 105.0, 68.0
        lines = [np.array([[0, 0], [L, 0], [L, Wd], [0, Wd], [0, 0]]), np.array([[L / 2, 0], [L / 2, Wd]])]
        th = np.linspace(0, 2 * np.pi, 120)
        lines.append(np.c_[L / 2 + 9.15 * np.cos(th), Wd / 2 + 9.15 * np.sin(th)])
        for x0, s in ((0, 1), (L, -1)):
            lines.append(np.array([[x0, 13.84], [x0 + s * 16.5, 13.84], [x0 + s * 16.5, 54.16], [x0, 54.16]]))
            lines.append(np.array([[x0, 24.84], [x0 + s * 5.5, 24.84], [x0 + s * 5.5, 43.16], [x0, 43.16]]))
            a = np.linspace(-0.927, 0.927, 40)
            lines.append(np.c_[x0 + s * (11 + 9.15 * np.cos(a)), Wd / 2 + 9.15 * np.sin(a)])
        return [np.vstack([np.linspace(seg[i], seg[i + 1], 25) for i in range(len(seg) - 1)]) for seg in lines]

    def draw_pitch(ax, color="#9aa5b1", face="#f4f7f4"):
        ax.set_facecolor(face)
        for seg in pitch_lines_corner():
            c = P.corner_to_canonical(seg)
            ax.plot(c[:, 0], c[:, 1], color=color, lw=0.9, zorder=1)
        ax.set_xlim(-56, 56)
        ax.set_ylim(-37, 37)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x (m) - right of camera view")
        ax.set_ylabel("y (m) - towards far touchline")

    def savefig(fig, name, caption):
        path = out / "figures" / name
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        captions[name] = caption
        return path

    captions = {}
    trunc = cfg.get("truncation_ratio")
    results = {"run_id": out.name, "match": match, "image_size": [W_img, H_img], "fps": fps}

    # ================================================================================================ W1 calibration
    if "w1" in stages:
        log("W1: calibration investigation")
        cal = P.load_calibration(match, kp_path.parent, (W_img, H_img))
        hom_path = resolve("homography_117093", required=False)
        mapy_path = resolve("mapy_117093", required=False)
        if hom_path is not None:
            input_hashes["homography_117093"] = sha(hom_path)
            cal["homography_pitch_to_undistorted"] = np.load(hom_path)
        fish = P.fit_fisheye(cal["pitch_corner_m"], cal["image_px"], (W_img, H_img))
        verify = {"fisheye_rms_px": fish["rms_px"], "official_rms_px_documented": 8.64}
        if mapy_path is not None:
            input_hashes["mapy_117093"] = sha(mapy_path)
            official = np.load(mapy_path)
            mine = P.undistortion_map_y(fish)
            verify["mapy_identical_to_release"] = bool(official.shape == mine.shape and np.array_equal(official, mine))
            verify["mapy_differing_entries"] = int((official != mine).sum()) if official.shape == mine.shape else None
        np.savez(out / "w1" / "regenerated_camera_intrinsics.npz", K=fish["K"], D=fish["D"], Knew=fish["Knew"],
                 rms=fish["rms_px"])
        log(f"  fisheye rms {fish['rms_px']:.3f}px; release map check {verify.get('mapy_identical_to_release')}")

        cand_rows, err_cols, mappings = [], {}, {}
        for c in cfg["w1"]["candidates"]:
            kw = {k: c[k] for k in ("poly_degree", "poly_ridge") if k in c}
            if c["method"] == "official_homography" and cal.get("homography_pitch_to_undistorted") is None:
                cand_rows.append({"id": c["id"], "method": c["method"], "status": "unavailable (no released H)"})
                continue
            m = P.fit_mapping(cal, c["method"], **kw)
            ein = P.landmark_errors(m, cal)
            loo = P.leave_one_out_error(cal, c["method"], **kw)
            reg_info = P.mapping_regularity(m, cal)
            mappings[c["id"]] = m
            err_cols[f"{c['id']}_in_m"], err_cols[f"{c['id']}_loo_m"] = ein, loo
            deg = int(kw.get("poly_degree", 0))  # raw H: 8; fisheye 6 (fx,fy,cx,cy,k1,k2) + H 8; poly: 2 outputs
            n_par = 8 if c["method"] == "raw_homography" else 14 + (
                (deg + 1) * (deg + 2) if c["method"] == "fisheye_homography_poly" else 0)
            cand_rows.append({"id": c["id"], "method": c["method"], "status": "ok", "parameters": n_par,
                              "in_median_m": np.median(ein), "in_p90_m": np.percentile(ein, 90), "in_max_m": ein.max(),
                              "loo_median_m": np.nanmedian(loo), "loo_p90_m": np.nanpercentile(loo, 90),
                              "loo_max_m": np.nanmax(loo), "loo_failed_folds": int(np.isnan(loo).sum()),
                              "fold_free": reg_info["fold_free"], "m_per_px_min": reg_info["metres_per_px_min"],
                              "m_per_px_median": reg_info["metres_per_px_median"],
                              "m_per_px_max": reg_info["metres_per_px_max"]})
            log(f"  {c['id']:24s} LOO median {np.nanmedian(loo):.2f} m p90 {np.nanpercentile(loo, 90):.2f} m "
                f"fold-free {reg_info['fold_free']}")
        cands = pd.DataFrame(cand_rows)
        cands.round(4).to_csv(out / "w1" / "calibration_candidates.csv", index=False)
        lm = pd.DataFrame({"label": cal["labels"], "x_corner_m": cal["pitch_corner_m"][:, 0],
                           "y_corner_m": cal["pitch_corner_m"][:, 1], "u_px": cal["image_px"][:, 0],
                           "v_px": cal["image_px"][:, 1], **err_cols})
        lm.round(4).to_csv(out / "w1" / "landmark_errors.csv", index=False)

        ok = cands[(cands["status"] == "ok") & cands["fold_free"]].copy()
        ok = ok.sort_values(["loo_median_m", "loo_p90_m", "parameters"]).reset_index(drop=True)
        best = ok.iloc[0]
        close = ok[(ok["loo_median_m"] - best["loo_median_m"]) <= 0.05]
        best = close.sort_values(["loo_p90_m", "parameters"]).iloc[0]
        selected_id = str(best["id"])
        gate = cfg["w1"]["gate"]
        gate_pass = bool(best["loo_median_m"] <= gate["loo_median_max_m"] and best["loo_p90_m"] <= gate["loo_p90_max_m"]
                         and (best["fold_free"] or not gate["require_fold_free"]))
        mapping = mappings[selected_id]
        w1 = {"selected": selected_id, "gate": gate, "gate_pass": gate_pass,
              "metric_analytics_enabled_for_run": gate_pass, "verification": verify,
              "orientation": cal["orientation"], "corrections": cal["corrections"],
              "calibration_files_sha256": cal["sha256"], "selected_mapping": mapping.describe(),
              "candidates": cands.round(4).to_dict(orient="records"),
              "note": "LOO is a sensitivity estimate on the 65 annotated landmarks (same painted lines), "
                      "not an independent validation; selection used these same landmarks."}
        save_json(w1, "w1/w1_result.json")
        results["w1"] = {k: w1[k] for k in ("selected", "gate_pass", "verification", "orientation")}
        results["w1"]["selected_loo_median_m"] = float(best["loo_median_m"])
        results["w1"]["selected_loo_p90_m"] = float(best["loo_p90_m"])
        log(f"  selected {selected_id}; gate pass {gate_pass}")

        # ---- W1 figures
        frame_idx = int(cfg["w1"]["overlay_frame"])
        frame0 = next(iter(data_io.iter_frames(video_path, [frame_idx])))[1]
        rgb = frame0[:, :, ::-1]
        fig, axes = plt.subplots(2, 1, figsize=(15, 8.6))
        for ax, (mid, title) in zip(axes, ((selected_id, "selected"), ("C0_raw_homography", "baseline: one raw homography"))):
            m = mappings[mid]
            ax.imshow(rgb)
            for seg in pitch_lines_corner():
                uv = m.pitch_to_image(P.corner_to_canonical(seg))
                ax.plot(uv[:, 0], uv[:, 1], color=YELLOW, lw=1.0)
            pred = m.pitch_to_image(P.corner_to_canonical(cal["pitch_corner_m"]))
            ax.scatter(cal["image_px"][:, 0], cal["image_px"][:, 1], s=26, facecolor="none", edgecolor=AQUA, lw=1.4,
                       label="annotated landmark")
            ax.scatter(pred[:, 0], pred[:, 1], s=9, color=RED, label="landmark re-projected by mapping")
            e = lm[f"{mid}_in_m"]
            ax.set_title(f"{mid} ({title}): projected pitch markings (yellow); in-sample landmark error median "
                         f"{np.median(e):.2f} m, max {e.max():.2f} m; frame {frame_idx}")
            ax.set_xlim(0, W_img)
            ax.set_ylim(H_img, 0)
            ax.grid(False)
            ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
        savefig(fig, "w1_calibration_overlay.png",
                "Validation 117093 frame 0. Pitch markings projected through the selected mapping (top) and a single "
                "raw-pixel homography (bottom). Circles: annotated landmarks; dots: their re-projection.")

        okc = cands[cands["status"] == "ok"]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        y = np.arange(len(okc))
        ax.barh(y + 0.2, okc["loo_median_m"], height=0.38, color=BLUE, label="LOO median")
        ax.barh(y - 0.2, okc["loo_p90_m"], height=0.38, color=ORANGE, label="LOO 90th percentile")
        for yy, a, b in zip(y, okc["loo_median_m"], okc["loo_p90_m"]):
            ax.text(a + 0.1, yy + 0.2, f"{a:.2f}", va="center", fontsize=8, color=INK)
            ax.text(b + 0.1, yy - 0.2, f"{b:.2f}", va="center", fontsize=8, color=INK)
        ax.axvline(gate["loo_median_max_m"], color=INK2, ls="--", lw=1)
        ax.set_yticks(y, okc["id"])
        ax.invert_yaxis()
        ax.set_xlabel("leave-one-out landmark error (m)")
        ax.set_title("W1 mapping candidates, 65 landmarks of 117093 (dashed: pre-registered median gate)")
        ax.legend(loc="lower right")
        savefig(fig, "w1_loo_comparison.png", "Leave-one-out landmark error per mapping candidate (lower is better).")

        fig, ax = plt.subplots(figsize=(9, 6))
        draw_pitch(ax)
        canon = P.corner_to_canonical(cal["pitch_corner_m"])
        loo_sel = lm[f"{selected_id}_loo_m"].to_numpy()
        sc = ax.scatter(canon[:, 0], canon[:, 1], c=loo_sel, s=30 + 25 * loo_sel, cmap="Blues", vmin=0,
                        edgecolor=INK2, lw=0.5, zorder=3)
        fig.colorbar(sc, ax=ax, shrink=0.7, label="LOO error (m)")
        ax.set_title(f"Per-landmark leave-one-out error of {selected_id} (canonical pitch; far touchline at top)")
        savefig(fig, "w1_landmark_error_map.png", "Leave-one-out error at each annotated landmark, selected mapping.")

        gx, gy = np.meshgrid(np.linspace(-52.5, 52.5, 106), np.linspace(-34, 34, 69))
        uv = mapping.pitch_to_image(np.c_[gx.ravel(), gy.ravel()])
        e = 0.5
        fx = (mapping.image_to_pitch(uv + [e, 0]) - mapping.image_to_pitch(uv - [e, 0])) / (2 * e)
        fy = (mapping.image_to_pitch(uv + [0, e]) - mapping.image_to_pitch(uv - [0, e])) / (2 * e)
        roundtrip = np.linalg.norm(mapping.image_to_pitch(uv) - np.c_[gx.ravel(), gy.ravel()], axis=1)
        mpp = np.sqrt(np.abs(fx[:, 0] * fy[:, 1] - fx[:, 1] * fy[:, 0]))
        mpp[~(roundtrip < 0.05)] = np.nan  # inverse did not converge: do not report a footprint there
        mpp = mpp.reshape(gx.shape)
        results.setdefault("w1", {})["footprint_inverse_failures"] = int((~(roundtrip < 0.05)).sum())
        fig, ax = plt.subplots(figsize=(9, 6))
        im = ax.pcolormesh(gx, gy, mpp * 100, cmap="Blues", shading="auto")
        draw_pitch(ax, face="none")
        fig.colorbar(im, ax=ax, shrink=0.7, label="ground size of one image pixel (cm)")
        ax.set_title("Local resolution of the panorama on the pitch (selected mapping)")
        savefig(fig, "w1_pixel_footprint.png",
                "Ground footprint (cm per pixel, square root of the Jacobian area) across the pitch: the far side and "
                "the ends are resolved more coarsely, so a 1-pixel foot-point error costs more metres there.")
        results["w1"]["footprint_cm_per_px"] = {"min": float(np.nanmin(mpp) * 100),
                                                "median": float(np.nanmedian(mpp) * 100),
                                                "max": float(np.nanmax(mpp) * 100)}

        # ---- project GT through the selected mapping
        gt_pitch, gt_rej = P.project_tracks(gt, mapping, (105.0, 68.0), (W_img, H_img), truncation_ratio=trunc)
        contracts.validate_pitch_tracks(gt_pitch)
        contracts.write_table(gt_pitch, out / "pitch" / f"gt__{match}__full.csv", "pitch_tracks")
        gt_rej.to_csv(out / "pitch" / f"gt__{match}__full.rejections.csv", index=False)
        results["w1"]["gt_projection"] = {"rows": int(len(gt)), "kept": int(len(gt_pitch)),
                                          "quality0": int((gt_pitch["quality"] == 0).sum()),
                                          "rejected": gt_rej["reason"].value_counts().to_dict()}
        log(f"  GT projected: kept {len(gt_pitch)}, rejected {len(gt_rej)}")
        metric_ok = gate_pass
    else:
        metric_ok = False

    # ================================================================================================ W2 workload
    run_tables = {}
    if "w2" in stages and "w1" in stages:
        if not metric_ok:
            log("W2 skipped: W1 gate failed -> metre/speed analytics disabled (image-plane only)")
            results["w2"] = {"status": "disabled: W1 calibration gate failed"}
        else:
            log("W2: external workload")
            wcfg = {k: cfg[k] for k in ("fps", "smoothing", "gaps", "use_quality0", "speed_bands_mps",
                                       "acceleration_threshold_mps2", "min_event_s", "implausible_speed_mps",
                                       "max_step_speed_mps", "jump_window_frames", "min_segment_frames")}
            gs, ge = cfg["w2"]["gt_frames"]["start"], cfg["w2"]["gt_frames"]["stop"]
            cs, ce = cfg["w2"]["comparison_frames"]["start"], cfg["w2"]["comparison_frames"]["stop"]
            gt_full = gt_pitch[(gt_pitch["frame"] >= gs) & (gt_pitch["frame"] < ge)]
            kin_gt, wl_gt = W.workload_pipeline(gt_full, match, "gt", wcfg)
            ext_gt = W.extended_summary(kin_gt, wcfg)
            contracts.write_table(wl_gt, out / "tables" / f"workload__gt__{match}__full.csv", "workload")
            ext_gt.round(4).to_csv(out / "tables" / f"workload_extended__gt__{match}__full.csv", index=False)
            kin_gt.round(4).to_csv(out / "tables" / f"kinematics__gt__{match}__full.csv", index=False)
            results["w2"] = {"gt_full": {
                "frames": [gs, ge], "players": int(wl_gt["track_id"].nunique()),
                "duration_s_median": float(wl_gt["duration_s"].median()),
                "distance_m_median": float(wl_gt["distance_m"].median()),
                "distance_m_range": [float(wl_gt["distance_m"].min()), float(wl_gt["distance_m"].max())],
                "peak_speed_mps_median": float(wl_gt["peak_speed_mps"].median()),
                "peak_speed_mps_max": float(wl_gt["peak_speed_mps"].max()),
                "high_speed_distance_m_total": float(wl_gt["high_speed_distance_m"].sum()),
                "sprint_distance_m_total": float(wl_gt["sprint_distance_m"].sum()),
                "interpolated_rows": int(kin_gt["interpolated"].sum()),
                "segments": int(kin_gt["segment"].nunique()),
                "breaks": kin_gt.attrs.get("breaks", {}),
                "quality0_rows_dropped": int((gt_full["quality"] == 0).sum())}}
            log(f"  GT full-clip: median distance {wl_gt['distance_m'].median():.1f} m over "
                f"{wl_gt['duration_s'].median():.1f} s")

            # ---- GT figures
            wl_sorted = wl_gt.sort_values("distance_m", ascending=False)
            fig, ax = plt.subplots(figsize=(10, 3.8))
            x = np.arange(len(wl_sorted))
            walk = wl_sorted["distance_m"] - wl_sorted["high_speed_distance_m"] - wl_sorted["sprint_distance_m"]
            ax.bar(x, walk, color=BLUE, width=0.75, label="< 5.5 m/s")
            ax.bar(x, wl_sorted["high_speed_distance_m"], bottom=walk, color=ORANGE, width=0.75,
                   label="5.5-7.0 m/s (high speed)")
            ax.bar(x, wl_sorted["sprint_distance_m"], bottom=walk + wl_sorted["high_speed_distance_m"], color=RED,
                   width=0.75, label=">= 7.0 m/s (sprint)")
            ax.set_xticks(x, [f"P{t}" for t in wl_sorted["track_id"]])
            ax.set_ylabel("distance (m)")
            ax.set_title(f"GT-derived distance per player by speed band, 117093 frames {gs}-{ge - 1} "
                         f"({(ge - gs) / fps:.0f} s)")
            ax.legend(ncol=3, loc="upper right")
            savefig(fig, "w2_gt_distance_by_band.png",
                    "Distance per annotated player (P = GT identity) split into exclusive speed bands; GT boxes "
                    "projected through the selected W1 mapping; Savitzky-Golay 13 frames.")

            ex_ids = list(wl_sorted["track_id"].iloc[[0, len(wl_sorted) // 2, -1]])
            fig, axes = plt.subplots(len(ex_ids), 1, figsize=(10, 6.4), sharex=True)
            for ax, tid in zip(axes, ex_ids):
                g = kin_gt[kin_gt["track_id"] == tid]
                for _, s in g.groupby("segment"):
                    ax.plot(s["t_s"], s["speed_mps"], color=BLUE, lw=1.0)
                ax.axhline(5.5, color=ORANGE, lw=0.8, ls="--")
                ax.axhline(7.0, color=RED, lw=0.8, ls="--")
                ax.set_ylabel(f"P{tid} speed (m/s)")
            axes[-1].set_xlabel("time from clip start (s)")
            axes[0].set_title("GT-derived speed: players with highest, median and lowest distance "
                              "(dashed: 5.5 and 7.0 m/s band limits)")
            savefig(fig, "w2_gt_speed_timelines.png", "Smoothed speed time series for three players.")

            fig, ax = plt.subplots(figsize=(10, 3.4))
            for tid in ex_ids:
                g = kin_gt[kin_gt["track_id"] == tid]
                ax.plot(g["t_s"], g["accel_mps2"], lw=0.7, label=f"P{tid}")
            ax.axhline(3, color=INK2, ls="--", lw=0.8)
            ax.axhline(-3, color=INK2, ls="--", lw=0.8)
            ax.set_ylabel("tangential acceleration (m/s²)")
            ax.set_xlabel("time (s)")
            ax.set_title("GT-derived acceleration (dashed: ±3 m/s² event threshold, ≥0.5 s)")
            ax.legend(ncol=3)
            savefig(fig, "w2_gt_acceleration.png", "Acceleration of the three example players.")

            fig, ax = plt.subplots(figsize=(10, 6.6))
            draw_pitch(ax)
            for tid, g in kin_gt.groupby("track_id"):
                ax.plot(g["x_m"], g["y_m"], lw=0.45, alpha=0.55, color=BLUE if tid <= 11 else ORANGE)
            ax.set_title("All GT trajectories, 117093 full clip (colour: GT IDs 1-11 vs 12-22, not verified teams)")
            savefig(fig, "w2_gt_trajectories.png", "Smoothed trajectories of all 22 annotated players.")

            fig, axes = plt.subplots(5, 5, figsize=(15, 7.6))
            ids = sorted(kin_gt["track_id"].unique())
            vmax = 0
            grids = {}
            for tid in ids:
                Hh, xe, ye = W.occupancy_grid(kin_gt[kin_gt["track_id"] == tid])
                grids[tid] = Hh
                vmax = max(vmax, Hh.max())
            for ax in axes.ravel():
                ax.axis("off")
            for ax, tid in zip(axes.ravel(), ids):
                ax.axis("on")
                ax.pcolormesh(xe, ye, grids[tid].T, cmap="Blues", norm=PowerNorm(0.5, vmin=0, vmax=vmax))
                for seg in pitch_lines_corner():
                    c = P.corner_to_canonical(seg)
                    ax.plot(c[:, 0], c[:, 1], color="#9aa5b1", lw=0.5)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                ax.set_title(f"P{tid}", fontsize=8)
            Hall, xe, ye = W.occupancy_grid(kin_gt)
            ax = axes.ravel()[len(ids)]
            ax.axis("on")
            ax.pcolormesh(xe, ye, Hall.T, cmap="Blues", norm=PowerNorm(0.5))
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title("all players", fontsize=8)
            fig.suptitle("Player occupancy heatmaps (seconds per 3 x 3 m cell, shared square-root colour scale; far touchline at top)")
            savefig(fig, "w2_player_heatmaps.png", "Time-weighted occupancy of each GT player.")
            heat_dir = out / "w3" / "heatmaps"
            heat_dir.mkdir(parents=True, exist_ok=True)
            for tid in ids:
                f2, a2 = plt.subplots(figsize=(5.2, 3.6))
                im2 = a2.pcolormesh(xe, ye, grids[tid].T, cmap="Blues", norm=PowerNorm(0.5, vmin=0, vmax=vmax))
                for seg in pitch_lines_corner():
                    c = P.corner_to_canonical(seg)
                    a2.plot(c[:, 0], c[:, 1], color="#9aa5b1", lw=0.6)
                a2.set_aspect("equal")
                a2.grid(False)
                f2.colorbar(im2, ax=a2, shrink=0.8, label="seconds (sqrt scale)")
                a2.set_title(f"GT player {tid}: occupancy (s per 3x3 m cell)")
                f2.savefig(heat_dir / f"gt_P{tid}.png", bbox_inches="tight", facecolor="white")
                plt.close(f2)

            # ---- smoothing sensitivity (GT full)
            rows = []
            for wdw in cfg["w2"]["smoothing_sensitivity_windows"]:
                c2 = dict(wcfg, smoothing={"method": "none"} if wdw <= 1 else
                          {"method": "savgol", "window_frames": int(wdw), "polyorder": 2})
                k2, s2 = W.workload_pipeline(gt_full, match, "gt", c2)
                rows.append({"window_frames": wdw, "distance_m_median": s2["distance_m"].median(),
                             "peak_speed_mps_p90": s2["peak_speed_mps"].quantile(0.9),
                             "peak_speed_mps_max": s2["peak_speed_mps"].max(),
                             "distance_m_total": s2["distance_m"].sum(),
                             "peak_speed_mps_median": s2["peak_speed_mps"].median(),
                             "high_speed_distance_m_total": s2["high_speed_distance_m"].sum(),
                             "sprint_distance_m_total": s2["sprint_distance_m"].sum(),
                             "n_accel_total": int(s2["n_accel"].sum()), "n_decel_total": int(s2["n_decel"].sum())})
            smooth_tab = pd.DataFrame(rows)
            rule = cfg["smoothing_selection"]
            smooth_tab["plausible"] = smooth_tab["peak_speed_mps_p90"] <= float(rule["plausible_peak_p90_max_mps"])
            passing = smooth_tab[smooth_tab["plausible"]]["window_frames"]
            results["w2"]["smoothing_rule"] = {
                "rule": rule["rule"], "preregistered_window": rule["preregistered_window_frames"],
                "preregistered_passes": bool(smooth_tab.set_index("window_frames").loc[
                    rule["preregistered_window_frames"], "plausible"]),
                "smallest_passing_window": int(passing.min()) if len(passing) else None,
                "configured_window": int(cfg["smoothing"]["window_frames"]),
                "configured_window_is_smallest_passing": bool(len(passing) and
                                                              int(passing.min()) == int(cfg["smoothing"]["window_frames"]))}
            log(f"  smoothing rule: {results['w2']['smoothing_rule']}")
            smooth_tab.round(3).to_csv(out / "w2" / "smoothing_sensitivity.csv", index=False)
            results["w2"]["smoothing_sensitivity"] = smooth_tab.round(3).to_dict(orient="records")
            fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
            for ax, col, lab in zip(axes, ("distance_m_total", "peak_speed_mps_p90", "n_accel_total"),
                                    ("team distance (m)", "90th pct of player peak speed (m/s)",
                                     "acceleration events (>=3 m/s², >=0.5 s)")):
                ax.plot(smooth_tab["window_frames"], smooth_tab[col], marker="o", color=BLUE)
                ax.axvline(int(cfg["smoothing"]["window_frames"]), color=AQUA, lw=1.2, label="selected window")
                ax.axvline(int(rule["preregistered_window_frames"]), color=ORANGE, lw=1.2, ls=":",
                           label="pre-registered")
                ax.set_xlabel("Savitzky-Golay window (frames; 1 = raw)")
                ax.set_title(lab)
            axes[1].axhline(float(rule["plausible_peak_p90_max_mps"]), color=INK2, ls="--", lw=1)
            axes[1].set_yscale("log")
            axes[0].legend(fontsize=7)
            fig.suptitle("Smoothing sensitivity, GT-derived, 117093 full clip")
            savefig(fig, "w2_smoothing_sensitivity.png",
                    "How the smoothing window changes distance, peak speed and event counts (GT tracks).")

            # ---- calibration sensitivity (GT full)
            rows = []
            for cid, m in mappings.items():
                if not bool(cands.set_index("id").loc[cid, "fold_free"]):
                    continue
                pp, _ = P.project_tracks(gt_full_tracks := gt[(gt["frame"] >= gs) & (gt["frame"] < ge)], m,
                                         (105.0, 68.0), (W_img, H_img), truncation_ratio=trunc)
                _, s2 = W.workload_pipeline(pp, match, "gt", wcfg)
                for _, r in s2.iterrows():
                    rows.append({"candidate": cid, "track_id": int(r["track_id"]), "distance_m": r["distance_m"],
                                 "peak_speed_mps": r["peak_speed_mps"]})
            cal_sens = pd.DataFrame(rows)
            cal_sens.round(3).to_csv(out / "w2" / "calibration_sensitivity.csv", index=False)
            piv = cal_sens.pivot(index="track_id", columns="candidate", values="distance_m")
            rel = (piv.sub(piv[selected_id], axis=0)).div(piv[selected_id], axis=0) * 100
            results["w2"]["calibration_sensitivity_pct_vs_selected"] = {
                c: {"median": float(rel[c].median()), "min": float(rel[c].min()), "max": float(rel[c].max())}
                for c in rel.columns if c != selected_id}
            fig, ax = plt.subplots(figsize=(8, 3.4))
            others = [c for c in rel.columns if c != selected_id]
            ax.boxplot([rel[c].dropna() for c in others], tick_labels=others, orientation="horizontal")
            ax.axvline(0, color=INK2, lw=0.8)
            ax.set_xlabel(f"per-player distance difference vs {selected_id} (%)")
            ax.set_title("Calibration sensitivity of GT-derived distance (fold-free candidates)")
            savefig(fig, "w2_calibration_sensitivity.png",
                    "Same GT boxes, different mappings: spread of per-player distance relative to the selection.")

            # ---- prediction vs GT (win60s)
            gt_win = gt[(gt["frame"] >= cs) & (gt["frame"] < ce)]
            gt_win_pitch = gt_pitch[(gt_pitch["frame"] >= cs) & (gt_pitch["frame"] < ce)]
            kin_gtw, wl_gtw = W.workload_pipeline(gt_win_pitch, match, "gt", wcfg)
            contracts.write_table(wl_gtw, out / "tables" / f"workload__gt__{match}__win60s.csv", "workload")
            run_tables["GT"] = {"tracks": gt_win, "pitch": gt_win_pitch, "kin": kin_gtw, "wl": wl_gtw}
            run_tables["GT_full_kin"] = kin_gt  # full-clip speed series for the player view
            m3_manifest = resolve("m3_manifest", required=False)
            if m3_manifest is not None:
                input_hashes["m3_manifest"] = sha(m3_manifest)
            summary_rows, player_rows, paired_rows = [], [], []
            for run in cfg["w2"]["primary_runs"] + cfg["w2"]["supplementary_runs"]:
                p_path = resolve(f"m3_{run}", required=False)
                if p_path is None:
                    log(f"  {run}: not available locally (status recorded)")
                    summary_rows.append({"run": run, "status": "artifact not available"})
                    continue
                input_hashes[f"m3_{run}"] = sha(p_path)
                pred = contracts.read_table(p_path, "tracks")
                pred = pred[(pred["frame"] >= cs) & (pred["frame"] < ce)]
                pp, prej = P.project_tracks(pred, mapping, (105.0, 68.0), (W_img, H_img), truncation_ratio=trunc)
                contracts.validate_pitch_tracks(pp)
                contracts.write_table(pp, out / "pitch" / f"{run}__{match}__win60s.csv", "pitch_tracks")
                prej.to_csv(out / "pitch" / f"{run}__{match}__win60s.rejections.csv", index=False)
                kin_p, wl_p = W.workload_pipeline(pp, match, "pred", wcfg)
                contracts.write_table(wl_p, out / "tables" / f"workload__{run}__{match}__win60s.csv", "workload")
                matches = W.match_tracks_to_gt(pred, gt_win, float(cfg["w2"]["match_iou"]))
                matches.to_csv(out / "w2" / f"matches__{run}.csv", index=False)
                # A: per GT player, system observations (pseudo IDs break at prediction-ID changes)
                pv = W.player_view_tracks(matches, pp)
                kin_pv, wl_pv = W.workload_pipeline(pv[["frame", "track_id", "x_m", "y_m", "quality"]], match,
                                                    "pred", wcfg)
                pv_map = pv.drop_duplicates("track_id").set_index("track_id")["gt_id"]
                kin_pv["gt_id"] = kin_pv["track_id"].map(pv_map)
                gtpos = gt_win_pitch.rename(columns={"track_id": "gt_id", "x_m": "gx", "y_m": "gy"})
                pos = pv.merge(gtpos[["frame", "gt_id", "gx", "gy"]], on=["frame", "gt_id"], how="inner")
                pos_err = np.hypot(pos["x_m"] - pos["gx"], pos["y_m"] - pos["gy"])
                for gid, g in wl_gtw.set_index("track_id").iterrows():
                    sub = kin_pv[kin_pv["gt_id"] == gid]
                    pe = pos_err[pos["gt_id"] == gid]
                    player_rows.append({
                        "run": run, "gt_id": int(gid), "gt_distance_m": g["distance_m"],
                        "system_distance_m": float(sub["step_distance_m"].sum()),
                        "coverage": float(matches[matches["gt_id"] == gid]["frame"].nunique()
                                          / max(1, gt_win[gt_win["track_id"] == gid]["frame"].nunique())),
                        "prediction_ids": int(pv[pv["gt_id"] == gid]["pred_id"].nunique()),
                        "position_error_median_m": float(np.median(pe)) if len(pe) else np.nan,
                        "gt_peak_speed_mps": g["peak_speed_mps"],
                        "system_peak_speed_mps": float(sub["speed_mps"].max()) if len(sub) else np.nan})
                # B: per prediction track, majority GT identity and paired distance
                pairs = W.pair_tracks(matches, pred, int(cfg["w2"]["min_track_frames"]))
                wl_pi = wl_p.set_index("track_id")
                for _, r in pairs.iterrows():
                    tid = int(r["track_id"])
                    ref = W.window_distance(kin_gtw, int(r["gt_id"]), int(r["first_frame"]), int(r["last_frame"])) \
                        if r["gt_id"] > 0 else np.nan
                    paired_rows.append({"run": run, "track_id": tid, "n_frames": int(r["n_frames"]),
                                        "gt_id": int(r["gt_id"]), "purity": float(r["purity"]),
                                        "pred_distance_m": float(wl_pi.loc[tid, "distance_m"]) if tid in wl_pi.index
                                        else 0.0, "gt_reference_distance_m": ref,
                                        "pred_peak_speed_mps": float(wl_pi.loc[tid, "peak_speed_mps"])
                                        if tid in wl_pi.index else np.nan})
                pr = pd.DataFrame([x for x in paired_rows if x["run"] == run])
                pl = pd.DataFrame([x for x in player_rows if x["run"] == run])
                paired = pr[pr["gt_id"] > 0]
                ext_p = W.extended_summary(kin_p, wcfg)
                rel_err = (pl["system_distance_m"] - pl["gt_distance_m"]) / pl["gt_distance_m"] * 100
                summary_rows.append({
                    "run": run, "status": "ok", "pred_rows": int(len(pred)), "projected_rows": int(len(pp)),
                    "rejected_rows": int(len(prej)), "pred_tracks": int(pred["track_id"].nunique()),
                    "paired_tracks": int(len(paired)),
                    "gt_team_distance_m": float(wl_gtw["distance_m"].sum()),
                    "pred_team_distance_all_tracks_m": float(wl_p["distance_m"].sum()),
                    "pred_distance_in_unpaired_tracks_m": float(pr[pr["gt_id"] == 0]["pred_distance_m"].sum()),
                    "team_distance_ratio": float(wl_p["distance_m"].sum() / wl_gtw["distance_m"].sum()),
                    "player_view_distance_error_pct_median": float(rel_err.median()),
                    "player_view_abs_distance_error_pct_median": float(rel_err.abs().median()),
                    "player_coverage_median": float(pl["coverage"].median()),
                    "position_error_median_m": float(np.median(pos_err)) if len(pos_err) else np.nan,
                    "position_error_p90_m": float(np.percentile(pos_err, 90)) if len(pos_err) else np.nan,
                    "paired_track_distance_error_pct_median": float(
                        ((paired["pred_distance_m"] - paired["gt_reference_distance_m"])
                         / paired["gt_reference_distance_m"].replace(0, np.nan) * 100).median()),
                    "paired_purity_median": float(paired["purity"].median()) if len(paired) else np.nan,
                    "pred_peak_speed_mps_max": float(wl_p["peak_speed_mps"].max()),
                    "gt_peak_speed_mps_max": float(wl_gtw["peak_speed_mps"].max()),
                    "pred_tracks_with_implausible_speed": int((ext_p["implausible_speed_fraction"] > 0).sum()),
                    "jump_breaks": int(kin_p.attrs.get("breaks", {}).get("implausible_step", 0)),
                    "short_segments_excluded": int(kin_p.attrs.get("breaks", {}).get("short_segments_excluded", 0)),
                    "quality0_rows": int((pp["quality"] == 0).sum())})
                run_tables[run] = {"tracks": pred, "pitch": pp, "kin": kin_p, "wl": wl_p, "matches": matches,
                                   "pv": kin_pv}
                log(f"  {run}: team distance ratio {summary_rows[-1]['team_distance_ratio']:.3f}; "
                    f"position error median {summary_rows[-1]['position_error_median_m']:.2f} m")
            summ = pd.DataFrame(summary_rows)
            summ.round(4).to_csv(out / "w2" / "pred_vs_gt_summary.csv", index=False)
            pd.DataFrame(player_rows).round(4).to_csv(out / "w2" / "pred_vs_gt_player.csv", index=False)
            pd.DataFrame(paired_rows).round(4).to_csv(out / "w2" / "pred_tracks_paired.csv", index=False)
            results["w2"]["pred_vs_gt"] = summ.round(4).to_dict(orient="records")
            results["w2"]["gt_win60s_team_distance_m"] = float(wl_gtw["distance_m"].sum())

            okr = summ[summ["status"] == "ok"]
            if len(okr):
                fig, ax = plt.subplots(figsize=(9, 3.6))
                y = np.arange(len(okr))
                ax.barh(y, okr["pred_team_distance_all_tracks_m"] - okr["pred_distance_in_unpaired_tracks_m"],
                        color=AQUA, height=0.6, label="tracks paired with a GT player")
                ax.barh(y, okr["pred_distance_in_unpaired_tracks_m"],
                        left=okr["pred_team_distance_all_tracks_m"] - okr["pred_distance_in_unpaired_tracks_m"],
                        color=ORANGE, height=0.6, label="unpaired tracks (false / short)")
                ax.axvline(okr["gt_team_distance_m"].iloc[0], color=BLUE, lw=2, label="GT-derived team distance")
                ax.set_yticks(y, okr["run"])
                ax.invert_yaxis()
                ax.set_xlabel("summed distance of all tracks, first 60 s (m)")
                ax.set_title("What a naive system would report: team distance from tracker output vs GT")
                ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
                savefig(fig, "w2_team_distance_by_run.png",
                        "Sum of distance over all prediction tracks (Member 3 runs, same projection) vs the GT-derived "
                        "total for the 22 players, 117093 frames 0-1499.")

                pl = pd.DataFrame(player_rows)
                fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
                for ax, run in zip(axes, cfg["w2"]["primary_runs"]):
                    s = pl[pl["run"] == run]
                    if len(s) == 0:
                        continue
                    ax.scatter(s["gt_distance_m"], s["system_distance_m"], s=40, color=RUN_COLORS.get(run, BLUE),
                               edgecolor="white", lw=1.5, zorder=3)
                    lim = [0, max(s["gt_distance_m"].max(), s["system_distance_m"].max()) * 1.08]
                    ax.plot(lim, lim, color=INK2, lw=0.8, ls="--")
                    ax.set_xlim(lim)
                    ax.set_ylim(lim)
                    ax.set_aspect("equal")
                    ax.set_xlabel("GT-derived distance (m)")
                    ax.set_ylabel("distance seen by tracker (m)")
                    ax.set_title(f"{run}: per GT player, first 60 s")
                fig.suptitle("Player view: tracker observations of each GT player (new segment at every ID change)")
                savefig(fig, "w2_player_distance_scatter.png",
                        "Each dot is one GT player; points below the diagonal lose distance through missed frames "
                        "and fragmented identities.")

                tid = int(wl_gtw.sort_values("distance_m").iloc[len(wl_gtw) // 2]["track_id"])
                fig, ax = plt.subplots(figsize=(10, 3.6))
                g = kin_gtw[kin_gtw["track_id"] == tid]
                ax.plot(g["t_s"], g["speed_mps"], color=BLUE, lw=1.6, label="GT")
                for run in cfg["w2"]["primary_runs"]:
                    if run in run_tables:
                        s = run_tables[run]["pv"]
                        s = s[s["gt_id"] == tid]
                        first = True
                        for _, seg in s.groupby("segment"):
                            ax.plot(seg["t_s"], seg["speed_mps"], color=RUN_COLORS[run], lw=1.0,
                                    label=run if first else None)
                            first = False
                ax.set_xlabel("time (s)")
                ax.set_ylabel("speed (m/s)")
                ax.set_title(f"GT player {tid}: speed from GT vs from tracker observations (gaps = no matched track)")
                ax.legend()
                savefig(fig, "w2_speed_gt_vs_pred.png", "Speed of one median-distance player, GT vs tracker.")

                fig, ax = plt.subplots(figsize=(8, 3.4))
                for run in cfg["w2"]["primary_runs"]:
                    if run not in run_tables:
                        continue
                    mm = run_tables[run]["matches"]
                    pv = W.player_view_tracks(mm, run_tables[run]["pitch"])
                    pos = pv.merge(gt_win_pitch.rename(columns={"track_id": "gt_id", "x_m": "gx", "y_m": "gy"})[
                        ["frame", "gt_id", "gx", "gy"]], on=["frame", "gt_id"])
                    err = np.hypot(pos["x_m"] - pos["gx"], pos["y_m"] - pos["gy"])
                    ax.hist(err, bins=np.linspace(0, 3, 61), histtype="step", lw=1.8, color=RUN_COLORS[run],
                            label=f"{run} (median {np.median(err):.2f} m)")
                ax.set_xlabel("distance between matched prediction and GT foot point on the pitch (m)")
                ax.set_ylabel("matched observations")
                ax.set_title("Localisation error in metres (IoU>=0.5 matches, frames 0-1499)")
                ax.legend()
                savefig(fig, "w2_position_error.png", "Pitch-space error of matched tracker boxes.")

            # ---- controlled error simulation (GT full clip, labelled SIMULATED)
            log("  simulation of declared error types on GT")
            sim = cfg["w2"]["simulation"]
            gt_clip = gt[(gt["frame"] >= gs) & (gt["frame"] < ge)]
            base_raw = W.workload_pipeline(gt_full, match, "gt", dict(wcfg, smoothing={"method": "none"}))[1]
            base_s = wl_gt
            rows = []
            plan = [("jitter", v) for v in sim["jitter_px"]] + [("drop", v) for v in sim["drop_rate"]] + \
                   [("fragment", v) for v in sim["fragment_every_s"]] + [("swap", v) for v in sim["id_swaps_per_min"]]
            for kind, level in plan:
                pt = W.perturb_tracks(gt_clip, kind, float(level), fps, int(sim["seed"]))
                pp, _ = P.project_tracks(pt, mapping, (105.0, 68.0), (W_img, H_img), truncation_ratio=trunc)
                for smooth_name, scfg, base in (("raw", {"method": "none"}, base_raw), ("selected_smoothing", wcfg["smoothing"],
                                                                                       base_s)):
                    _, s2 = W.workload_pipeline(pp, match, "sim", dict(wcfg, smoothing=scfg))
                    rows.append({"perturbation": kind, "level": level, "smoothing": smooth_name,
                                 "team_distance_bias_pct": (s2["distance_m"].sum() / base["distance_m"].sum() - 1) * 100,
                                 "max_peak_speed_mps": s2["peak_speed_mps"].max(),
                                 "baseline_max_peak_speed_mps": base["peak_speed_mps"].max(),
                                 "hsr_sprint_distance_bias_pct": ((s2["high_speed_distance_m"].sum()
                                                                   + s2["sprint_distance_m"].sum())
                                                                  / (base["high_speed_distance_m"].sum()
                                                                     + base["sprint_distance_m"].sum()) - 1) * 100,
                                 "accel_events_bias_pct": (s2["n_accel"].sum() / max(1, base["n_accel"].sum()) - 1) * 100,
                                 "n_tracks": int(s2["track_id"].nunique())})
            simt = pd.DataFrame(rows)
            simt.round(3).to_csv(out / "w2" / "simulated_error_sensitivity.csv", index=False)
            results["w2"]["simulation"] = simt.round(3).to_dict(orient="records")
            fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
            lab = simt["perturbation"] + " " + simt["level"].astype(str)
            for ax, col, title in zip(axes, ("team_distance_bias_pct", "hsr_sprint_distance_bias_pct"),
                                      ("team distance bias (%)", "high-speed + sprint distance bias (%)")):
                for k, (sm, colr) in enumerate((("raw", ORANGE), ("selected_smoothing", BLUE))):
                    s = simt[simt["smoothing"] == sm]
                    y = np.arange(len(s))
                    ax.barh(y + (0.2 if k else -0.2), s[col], height=0.38, color=colr, label=sm)
                ax.set_yticks(np.arange(len(s)), lab[simt["smoothing"] == "raw"])
                ax.invert_yaxis()
                ax.axvline(0, color=INK2, lw=0.8)
                ax.set_xscale("symlog", linthresh=10)
                ax.set_title(title + " - symmetric log axis")
                for yy, v in zip(np.arange(len(s)), s[col]):
                    ax.text(v, yy + 0.2, f" {v:+.1f}", va="center", fontsize=7, color=INK)
                ax.legend(fontsize=8, loc="lower right")
            fig.suptitle("SIMULATED: one injected error type at a time on GT tracks (jitter px, drop fraction, "
                         "fragment every s, swaps/min)")
            savefig(fig, "w2_simulated_error_sensitivity.png",
                    "Simulation, not measured tracker output: bias of workload indicators per error type.")

    # ================================================================================================ W3 GUI cache
    if "w3" in stages:
        log("W3: GUI cache")
        gui = out / "w3"
        cs, ce = cfg["w2"]["comparison_frames"]["start"], cfg["w2"]["comparison_frames"]["stop"]
        stride = int(cfg["w3"]["frame_stride"])
        sample = list(range(cs, ce, stride))
        sources = {}
        for name, t in run_tables.items():
            if name not in ("GT",) + tuple(cfg["w2"]["primary_runs"]):
                continue
            tr = t["tracks"]
            pp = t["pitch"].set_index(["frame", "track_id"])
            frames = {}
            for f, g in tr[tr["frame"].isin(sample)].groupby("frame"):
                items = []
                for r in g.itertuples():
                    key = (int(r.frame), int(r.track_id))
                    xy = pp.loc[key, ["x_m", "y_m"]].tolist() if key in pp.index else None
                    items.append([int(r.track_id), round(r.x, 1), round(r.y, 1), round(r.w, 1), round(r.h, 1),
                                  None if xy is None else round(xy[0], 2), None if xy is None else round(xy[1], 2)])
                frames[str(int(f))] = items
            sources[name] = frames
        speed_series = {}
        if "GT_full_kin" in run_tables:
            k = run_tables["GT_full_kin"]
            for tid, g in k.groupby("track_id"):
                g = g[g["frame"] % stride == 0]
                speed_series[str(int(tid))] = [[int(a), round(float(b), 2)] for a, b in zip(g["frame"], g["speed_mps"])]
        frame_files = []
        if not args.no_video:
            import cv2

            fdir = gui / "frames"
            fdir.mkdir(exist_ok=True)
            width = int(cfg["w3"]["frame_width"])
            scale = width / W_img
            dv = cfg["w3"]["demo_video"]
            need = sorted(set(sample) | set(range(dv["start"], dv["stop"])))
            writer = None
            vw = int(dv["width"])
            board_h = int(vw * 68 / 105) + 40
            vid_h = int(round(H_img * vw / W_img))
            t1 = run_tables.get(cfg["w2"]["primary_runs"][-1])
            t1_by_f = {f: g for f, g in t1["tracks"].groupby("frame")} if t1 else {}
            t1_pitch = {f: g for f, g in t1["pitch"].groupby("frame")} if t1 else {}
            gt_pitch_by_f = {f: g for f, g in run_tables["GT"]["pitch"].groupby("frame")} if "GT" in run_tables else {}

            def board(frame_id):
                img = np.full((board_h, vw, 3), (238, 244, 238), np.uint8)
                sx = (vw - 40) / 105
                ox, oy = 20, 20

                def to_px(xy):
                    return np.c_[ox + (xy[:, 0] + 52.5) * sx, oy + (34 - xy[:, 1]) * sx].astype(np.int32)
                for seg in pitch_lines_corner():
                    cv2.polylines(img, [to_px(P.corner_to_canonical(seg))], False, (170, 165, 154), 1, cv2.LINE_AA)
                for src, col in ((gt_pitch_by_f, (224, 125, 37)), (t1_pitch, (148, 184, 0))):
                    g = src.get(frame_id)
                    if g is None:
                        continue
                    for (px, py), tid in zip(to_px(g[["x_m", "y_m"]].to_numpy()), g["track_id"]):
                        if src is gt_pitch_by_f:
                            cv2.circle(img, (px, py), 6, col, -1, cv2.LINE_AA)
                        else:
                            cv2.circle(img, (px, py), 9, col, 2, cv2.LINE_AA)
                            cv2.putText(img, str(int(tid)), (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                                        (40, 40, 40), 1, cv2.LINE_AA)
                cv2.putText(img, f"frame {frame_id}  t = {frame_id / fps:5.2f} s   filled: GT   ring: "
                                 f"{cfg['w2']['primary_runs'][-1]} (tracker ID)", (20, board_h - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
                return img
            vid_path = gui / "demo_tactical_sync.mp4"
            for f, img in data_io.iter_frames(video_path, need):
                if f in sample:
                    small = cv2.resize(img, (width, int(round(H_img * scale))), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(fdir / f"{f:05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["w3"]["jpeg_quality"])])
                    frame_files.append(f"frames/{f:05d}.jpg")
                if dv["start"] <= f < dv["stop"]:
                    top = cv2.resize(img, (vw, vid_h), interpolation=cv2.INTER_AREA)
                    g = t1_by_f.get(f)
                    if g is not None:
                        s = vw / W_img
                        for r in g.itertuples():
                            cv2.rectangle(top, (int(r.x * s), int(r.y * s)), (int((r.x + r.w) * s), int((r.y + r.h) * s)),
                                          (148, 184, 0), 1)
                    frame_img = np.vstack([top, board(f)])
                    if writer is None:
                        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                                 (frame_img.shape[1], frame_img.shape[0]))
                    writer.write(frame_img)
                    if f == 375:
                        cv2.imwrite(str(out / "figures" / "w3_demo_frame_375.png"), frame_img)
                        captions["w3_demo_frame_375.png"] = ("Demo video frame 375 (t = 15 s): video with "
                                                             "tracker boxes above the synchronised tactical board.")
            if writer is not None:
                writer.release()
            results["w3"] = {"demo_video": str(vid_path.relative_to(out)), "demo_frames": [dv["start"], dv["stop"]],
                             "demo_fps": fps}
            log(f"  cached {len(frame_files)} frames; demo video {dv['stop'] - dv['start']} frames")
        cache = {"schema": "member5-gui-cache-1", "run_id": out.name, "match": match, "fps": fps,
                 "image_size": [W_img, H_img], "frame_stride": stride, "frames": sample,
                 "frame_files": frame_files, "frame_scale": (int(cfg["w3"]["frame_width"]) / W_img) if frame_files else None,
                 "sources": sources, "gt_speed_series": speed_series,
                 "row_format": ["track_id", "x", "y", "w", "h", "x_m", "y_m"],
                 "pitch_lines": [P.corner_to_canonical(s)[::3].round(2).tolist() for s in pitch_lines_corner()],
                 "metric_analytics_enabled": bool(metric_ok)}
        save_json(cache, "w3/gui_cache.json")
        results.setdefault("w3", {})["gui_cache"] = "w3/gui_cache.json"

    # ================================================================================================ provenance
    save_json(captions, "figures/captions.json")
    results["runtime_seconds"] = round(time.time() - t_start, 2)
    save_json(results, "results.json")
    (out / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
    except OSError:
        commit, dirty = "0" * 40, True
    owned = ["src/soccertrack/pitch.py", "src/soccertrack/workload.py", "scripts/phase3/run_workload.py",
             "configs/phase3/workload.yaml"]
    output_hashes = {str(p.relative_to(out)).replace("\\", "/"): sha(p) for p in sorted(out.rglob("*"))
                     if p.is_file() and p.suffix in (".csv", ".json", ".npz", ".mp4") and p.name != "manifest.json"}
    manifest = {
        "schema_version": "phase3-1.0", "run_id": out.name, "experiment_id": "W1+W2+W3", "owner": "member5",
        "split": "val", "match_ids": [match], "frameset": "full (GT analytics) + win60s (comparison, GUI)",
        "frame_indices": list(range(int(cfg["w2"]["gt_frames"]["start"]), int(cfg["w2"]["gt_frames"]["stop"]))),
        "model_id": "yolov8n_coco (Member 3 T0/T1b inputs); gt", "tracker_id": None,
        "config_hashes": {"workload.yaml": config_digest(cfg), "workload.yaml_bytes": sha(cfg_path)},
        "input_hashes": input_hashes, "output_hashes": output_hashes,
        "runtime_scope": "CPU; calibration fitting, projection, workload, plotting, frame decoding/caching",
        "seeds": {"simulation": int(cfg["w2"]["simulation"]["seed"]), "ransac": 0},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
                        "opencv": __import__("cv2").__version__},
        "scientific_status": "validation", "git_commit": commit if len(commit) == 40 else "0" * 40,
        "git_worktree_dirty": dirty,
        "source_sha256": {p: sha(ROOT / p) for p in owned},
        "reproduction_commands": [
            "$env:PYTHONPATH = (Resolve-Path src).Path",
            f".venv/Scripts/python.exe scripts/phase3/run_workload.py --config {cfg_path.as_posix()} --split val "
            f"--registry configs/phase3/artifacts.local.json --output outputs/phase3/member5/<fresh_run_id>"],
        "metric_analytics_enabled_for_run": bool(metric_ok),
        "frame_coverage": {"gt_analytics": cfg["w2"]["gt_frames"], "comparison_and_gui": cfg["w2"]["comparison_frames"]},
    }
    validate_experiment_manifest(manifest)
    save_json(manifest, "manifest.json")
    log(f"done in {time.time() - t_start:.1f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
