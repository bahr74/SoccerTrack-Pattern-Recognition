"""Member 4: certify serialized results and (when inputs exist) re-evaluate + stratify errors.

Modes
  certify   (default) verify hashes, recompute derived metrics from serialized counts/curves, check protocol
            comparability, check handoff claims; writes certification.json + figures. Needs only the registry.
  evaluate  canonical E3 via soccertrack.evaluate + error stratification for a registered Detection CSV. Needs the
            validation GT (configs/data_sources.yaml). Fails with an explicit blocker list when inputs are missing.

Never touches the test split: --split accepts train/val only.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import yaml  # noqa: E402

from soccertrack.phase3 import evaluation as EV  # noqa: E402
from soccertrack.phase3.contracts import resolve_artifact, config_digest, validate_model_manifest  # noqa: E402


def _git_revision() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


def _load_registry(path: Path) -> tuple[dict, Path]:
    import os
    data = json.loads(path.read_text(encoding="utf-8"))
    root = Path(os.environ.get("SOCCERTRACK_ARTIFACT_ROOT") or data.get("root") or "")
    if not str(root) or not root.is_dir():
        raise SystemExit("BLOCKER: set SOCCERTRACK_ARTIFACT_ROOT (or 'root' in the registry) to the artifact directory")
    return data.get("artifacts", data), root


def _figures(out: Path, name: str, base: dict, cand: dict, comp: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = []
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, doc, colour in (("D0 pretrained COCO", base, "#1f77b4"), ("D1 fine-tuned (epoch 18)", cand, "#d62728")):
        c = doc["curves"]["pr"]
        ax.plot(c["recall"], c["precision"], label=f"{label}  AP50={doc['metrics']['ap50']:.3f}", color=colour)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Detection PR curves, IoU 0.5\nval 117093, eval10 (598 frames)")
    ax.grid(alpha=.3); ax.legend(loc="lower left")
    fig.text(0.01, 0.005, "Curves are the stored (<=200-point) canonical curves; AP uses all detections >= 0.05.", fontsize=7)
    fig.tight_layout(rect=(0, .03, 1, 1)); p = out / f"{name}_pr_curves.png"; fig.savefig(p, dpi=150); plt.close(fig); figs.append(p.name)

    labels = list(comp["recall_by_height_px"])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    xs = range(len(labels))
    ax.bar([x - .2 for x in xs], [comp["recall_by_height_px"][k]["baseline"] for k in labels], .4, label="D0 pretrained", color="#1f77b4")
    ax.bar([x + .2 for x in xs], [comp["recall_by_height_px"][k]["candidate"] for k in labels], .4, label="D1 fine-tuned", color="#d62728")
    gt_counts = None
    ax.set(xticks=list(xs), xticklabels=[f"{k} px" for k in labels], ylabel="Recall at IoU 0.5, score >= 0.5",
           xlabel="Ground-truth box height (pixels)", ylim=(0, 1.05), title="Recall by player size (val 117093, eval10)")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=.3)
    fig.text(0.01, 0.005, "Smallest players (<30 px) gain the most: 0.385 -> 0.869 in the stored documents.", fontsize=7)
    fig.tight_layout(rect=(0, .03, 1, 1)); p = out / f"{name}_recall_by_size.png"; fig.savefig(p, dpi=150); plt.close(fig); figs.append(p.name)

    keys = ["precision", "recall", "f1", "ap50", "ap50_95"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar([i - .2 for i in range(5)], [base["metrics"][k] for k in keys], .4, label="D0 pretrained", color="#1f77b4")
    ax.bar([i + .2 for i in range(5)], [cand["metrics"][k] for k in keys], .4, label="D1 fine-tuned", color="#d62728")
    for i, k in enumerate(keys):
        ax.text(i + .2, cand["metrics"][k] + .01, f"{cand['metrics'][k]:.3f}", ha="center", fontsize=7)
        ax.text(i - .2, base["metrics"][k] + .01, f"{base['metrics'][k]:.3f}", ha="center", fontsize=7)
    ax.set(xticks=range(5), xticklabels=["Precision", "Recall", "F1", "AP50", "AP50:95"], ylim=(0, 1.1), ylabel="Score (0-1)",
           title="Detector comparison, identical protocol (val 117093, eval10)")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); p = out / f"{name}_metric_bars.png"; fig.savefig(p, dpi=150); plt.close(fig); figs.append(p.name)
    return figs


def certify(cfg: dict, registry: dict, root: Path, out: Path) -> dict:
    results = []
    for item in cfg["certify"]:
        path = resolve_artifact(item["artifact"], registry, root)          # hash verified
        doc = json.loads(path.read_text(encoding="utf-8"))
        base, cand = doc[item["baseline_key"]], doc[item["candidate_key"]]
        claims = {}
        for key, expected in item.get("reported_claims", {}).items():
            claims[key] = {"claimed": expected, "document": cand["metrics"][key], "match": abs(cand["metrics"][key] - expected) <= 5e-5}
        lineage = {}
        if item.get("model_manifest_artifact"):
            manifest = json.loads(resolve_artifact(item["model_manifest_artifact"], registry, root).read_text(encoding="utf-8"))
            ckpt = resolve_artifact(item["checkpoint_artifact"], registry, root)
            actual = EV.sha256_file(ckpt)
            lineage = {"manifest_checkpoint_sha256": manifest["checkpoint_sha256"], "file_sha256": actual,
                       "metrics_model_sha256": cand["params"]["model_sha256"],
                       "comparison_checkpoint_sha256": doc.get("checkpoint_sha256"),
                       "all_equal": len({manifest["checkpoint_sha256"], actual, cand["params"]["model_sha256"], doc.get("checkpoint_sha256")}) == 1,
                       "baseline_model_sha256": base["params"]["model_sha256"], "baseline_differs_from_candidate": base["params"]["model_sha256"] != cand["params"]["model_sha256"],
                       "best_epoch": manifest["best_epoch"], "selection_metric": manifest["selection_metric"],
                       "tile_validation_map50_95": manifest["validation_results"]["metrics"]["metrics/mAP50-95(B)"]}
        comparison = EV.compare_documents(base, cand)
        extra = {}
        if item.get("model_manifest_artifact"):
            extra["model_manifest_valid"] = bool(validate_model_manifest(manifest))      # Phase 3 contract
        if item.get("accepted_baseline"):
            extra["baseline_equals_accepted_phase2"] = EV.check_accepted_baseline(base, item["accepted_baseline"])
            extra["baseline_model_sha_equals_accepted"] = base["params"]["model_sha256"] == item["accepted_baseline_model_sha256"]
        if item.get("experiment_manifest_artifact"):
            exp = json.loads(resolve_artifact(item["experiment_manifest_artifact"], registry, root).read_text(encoding="utf-8"))
            reg_json = json.loads((REPO / cfg["experiment_registry"]).read_text(encoding="utf-8"))
            extra["experiment_manifest"] = {"id": exp["experiment_id"], "run_id": exp["run_id"], "model_id": exp["model_id"],
                                            "registry_frame_check": EV.verify_against_registry(exp, reg_json, kind=item["registry_kind"]),
                                            "hash_check": EV.verify_manifest_hashes(exp, {"checkpoint": ckpt, "canonical_comparison_json": path})}
            extra["experiment_manifest"]["declared_outputs"] = sorted(exp["output_hashes"])
        results.append({**extra, "id": item["id"], "baseline_recomputed": EV.recompute_document(base), "candidate_recomputed": EV.recompute_document(cand),
                        "comparison": comparison, "claims": claims, "lineage": lineage,
                        "validation_reuse_warning": (
                            "Match 117093 is BOTH the tile-validation set that selected epoch 18 and the full-frame comparison set: "
                            "the D1 numbers are optimistic development estimates, not independent generalisation evidence. "
                            "Only the frozen held-out clips can give an unbiased estimate."),
                        "metric_scope_warning": "tile val mAP50-95 is not official full-frame AP50:95 (different protocol); not comparable."})
        results[-1]["figures"] = _figures(out, item["id"], base, cand, comparison)
    return {"certifications": results}


def evaluate_mode(cfg, registry, root, out, args):
    """X2/X3 on registered validation Detection CSVs: canonical E3 + error strata + galleries + plots."""
    import numpy as np
    from soccertrack import config as C, contracts, data_io, evaluate as E
    from soccertrack.phase3 import error_analysis as EA, explainability as XA
    sources = C.load_data_sources()
    reg_json = json.loads((REPO / cfg["experiment_registry"]).read_text(encoding="utf-8"))
    ev_cfg = E.load_evaluation_config()
    gt_cache, reports, results = {}, {}, []
    for run in cfg["evaluate"]["runs"]:
        csv = resolve_artifact(run["detections_artifact"], registry, root)
        meta = contracts.read_run_meta(csv)
        match = meta["match"]
        if match not in gt_cache:
            gt_cache[match] = data_io.load_gt_tracks(match, sources)
        gt = gt_cache[match]
        if run.get("experiment_artifact"):
            exp = json.loads(resolve_artifact(run["experiment_artifact"], registry, root).read_text(encoding="utf-8"))
            reg_check = EV.verify_against_registry(exp, reg_json, kind=run["registry_kind"])
        else:   # no Phase 3 experiment manifest (Phase 2 cache): check the canonical sidecar's frames against the registry instead
            exp_frames = reg_json[run["registry_kind"]]["frame_indices"]
            f = meta["frames"]
            if list(range(f["start"], f["stop"], f["stride"])) != exp_frames or [meta["match"]] != [reg_json[run["registry_kind"]]["match"]]:
                raise EV.ProtocolMismatch(f"{run['id']}: sidecar frames/match differ from experiment_registry")
            reg_check = {"experiment_id": None, "kind": run["registry_kind"], "n_frames": len(exp_frames), "frame_indices_identical": True,
                         "note": "no experiment manifest supplied; frames verified from the canonical .meta.json sidecar"}
        doc = E.evaluate_detections(csv, gt, ev_cfg, ground_truth=f"soccertrack:{match}")
        det = contracts.read_table(csv, "detections")
        rep = EA.analyse_errors(det, gt, {**meta, "image_size": [meta["image_width"], meta["image_height"]]}, cfg["error_analysis"])
        recomputed = EV.recompute_document(doc)
        # errors recomputed by the independent per-prediction matcher must equal the canonical counts
        consistent = (rep["counts"]["tp"], rep["counts"]["fp"], rep["counts"]["fn"]) == (doc["counts"]["tp"], doc["counts"]["fp"], doc["counts"]["fn"])
        reports[run["id"]] = rep
        # gallery: deterministic selection (highest score TP/FP, then missed GT), real frames from the validation clip
        recs = rep["records"]
        errors = {"tp": [], "fp": [], "fn": []}
        for r in recs["predictions"].itertuples():
            errors["tp" if r.outcome == "tp" else "fp"].append({"frame": int(r.frame), "box_xywh": [r.x, r.y, r.w, r.h], "score": float(r.score)})
        for r in recs["ground_truth"].loc[~recs["ground_truth"]["found"]].itertuples():
            errors["fn"].append({"frame": int(r.frame), "box_xywh": [r.x, r.y, r.w, r.h], "score": None})
        per = int(cfg["evaluate"]["gallery_per_kind"])
        picked = []
        for kind in ("tp", "fp", "fn"):
            picked += XA.select_representative_cases({kind: errors[kind]}, per)
        clip = C.match_paths(match, sources).clip
        frames = {c["frame"] for c in picked}
        images = {f: bgr[:, :, ::-1].copy() for f, bgr in data_io.iter_frames(clip, sorted(frames))}
        gallery = XA.render_gallery([{**c, "image": images[c["frame"]]} for c in picked], out / f"{run['id']}_error_gallery.png")
        fn_sizes = [e["box_xywh"][3] for e in errors["fn"]]
        # why was each GT player missed? classify against ALL production candidates (score floor 0.05), IoU 0.5
        floor, thr = float(cfg["xai"]["conf_floor"]), float(cfg["error_analysis"]["threshold"])
        by_frame = {f: g for f, g in det.groupby("frame")}
        fn_kinds: dict[str, int] = {}
        below_scores = []
        for e in errors["fn"]:
            rows = by_frame.get(e["frame"])
            boxes = rows[["x", "y", "w", "h"]].to_numpy(float) if rows is not None else np.zeros((0, 4))
            sc = rows["score"].to_numpy(float) if rows is not None else np.zeros(0)
            m = XA.classify_miss(boxes, sc, e["box_xywh"], floor=floor, threshold=thr)
            fn_kinds[m["kind"]] = fn_kinds.get(m["kind"], 0) + 1
            if m["kind"] == "below_threshold":
                below_scores.append(m["best_score"])
        fn_taxonomy = {"counts": fn_kinds, "n_fn": len(errors["fn"]),
                       "below_threshold_score_quantiles": None if not below_scores else {q: float(np.quantile(below_scores, q)) for q in (0.1, 0.5, 0.9)}}
        results.append({"id": run["id"], "method": meta["method"], "registry_frame_check": reg_check, "metrics": doc["metrics"], "counts": doc["counts"],
                        "recomputed": recomputed, "matcher_consistent_with_canonical_counts": consistent,
                        "fp_taxonomy": rep["fp_taxonomy"], "fp_taxonomy_share": rep["fp_taxonomy_share"], "by_size": rep["by_size"],
                        "ap_by_size": rep["ap_by_size"], "by_crowding_iou": rep["by_crowding_iou"],
                        "by_neighbours_within_1_height": rep["by_neighbours_within_1_height"], "by_region": rep["by_region"],
                        "fn_median_height_px": float(np.median(fn_sizes)) if fn_sizes else None, "fn_taxonomy": fn_taxonomy,
                        "gallery": gallery.name, "gallery_cases": [{k: v for k, v in c.items()} for c in picked]})
        det_doc_path = out / f"{run['id']}_E3_metrics.json"
        det_doc_path.write_text(json.dumps(doc, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    EA.plot_strata(reports, out / "strata_recall_by_size_region.png", title="Recall by player size (val 117093, eval10)")
    return {"evaluations": results}


def recount_tracking(run: Path, handoff: Path, n_gt: int, workspace: Path) -> dict:
    """Hash-verify Member 3's Track tables and recount FP/FN/IDSW/MOTA independently (CLEAR-MOT; not HOTA/IDF1)."""
    import csv
    from collections import defaultdict
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    reported = {r["run"].split()[0]: r for r in EV.parse_tracking_table(handoff.read_text(encoding="utf-8"))}
    gt = defaultdict(list)
    gt_file = run / "trackeval" / "T0_reference" / "gt" / "seq" / "gt" / "gt.txt"
    for r in csv.reader(gt_file.open(encoding="utf-8")):
        gt[int(r[0]) - 1].append((int(r[1]), *map(float, r[2:6])))
    out = {"scope": "independent CLEAR-MOT recount from the Track tables; HOTA/IDF1/AssA are NOT recomputed (TrackEval is not installed)",
           "gt_sha256_matches_manifest": EV.sha256_file(gt_file) == manifest["input_hashes"]["gt"], "runs": {}}
    ok = out["gt_sha256_matches_manifest"]
    for name, digest in manifest["output_hashes"].items():
        path = run / "tracks" / f"{name}.csv"
        pred = defaultdict(list)
        for r in csv.DictReader(path.open(encoding="utf-8")):
            pred[int(r["frame"])].append((int(r["track_id"]), float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])))
        counts = EV.clear_mot_counts(gt, pred, 1500)
        rep = reported[name.split("_")[0]]
        diff = {k: int(counts[k] - rep[k]) for k in ("fp", "fn", "idsw")}
        entry = {"sha256_matches_manifest": EV.sha256_file(path) == digest, "recount": counts, "reported": {k: rep[k] for k in ("fp", "fn", "idsw", "mota")},
                 "difference": diff, "max_abs_difference": max(abs(v) for v in diff.values()), "duplicate_ids_in_a_frame": sum(len(v) - len({t[0] for t in v}) for v in pred.values())}
        entry["ok"] = entry["sha256_matches_manifest"] and entry["max_abs_difference"] <= 2 and entry["duplicate_ids_in_a_frame"] == 0 and abs(counts["n_gt"] - n_gt) == 0
        out["runs"][name] = entry
        ok &= entry["ok"]
    out["all_ok"] = bool(ok)
    out["canonical"] = canonical_tracking(run, manifest, reported, Path(workspace))
    out["all_ok"] = bool(out["all_ok"] and out["canonical"]["all_ok"])
    return out


def canonical_tracking(run: Path, manifest: dict, reported: dict, workspace: Path) -> dict:
    """Canonical E4 (soccertrack.evaluate.evaluate_tracking, TrackEval) on Member 3's Track tables vs the FULL official GT
    loaded by Member 4 (not Member 3's exported gt.txt). Runs without canonical metadata (T2 BoT-SORT) are listed, not evaluated."""
    from soccertrack import config as C, contracts, data_io, evaluate as E
    gt = data_io.load_gt_tracks("117093", C.load_data_sources())
    ev_cfg = E.load_evaluation_config()
    res = {"scope": "TrackEval HOTA/CLEAR/Identity via the canonical evaluator; GT = official 117093 annotations loaded independently", "runs": {}, "not_evaluated": {}}
    ok = True
    for name in manifest["output_hashes"]:
        csv = run / "tracks" / f"{name}.csv"
        if not csv.with_suffix(".meta.json").is_file():
            res["not_evaluated"][name] = "no canonical .meta.json (tracker id not registered in contracts.TRACKER_IDS); Member 3 documented this"
            continue
        doc = E.evaluate_tracking(csv, gt, ev_cfg, workspace_root=workspace / "trackeval", ground_truth="soccertrack:117093")
        m = doc["metrics"]; rep = reported[name.split("_")[0]]
        diffs = {k: round(float(m[k]) - float(rep[k]), 4) for k in ("hota", "deta", "assa", "idf1", "mota") if rep.get(k) is not None}
        entry = {"recomputed": {k: round(float(m[k]), 4) for k in ("hota", "deta", "assa", "loca", "idf1", "mota")} | {"idsw": int(m["idsw"])},
                 "reported": {k: rep.get(k) for k in ("hota", "deta", "assa", "idf1", "mota", "idsw")}, "difference": diffs,
                 "max_abs_difference": max(abs(v) for v in diffs.values()), "idsw_equal": int(m["idsw"]) == int(rep["idsw"])}
        entry["ok"] = entry["max_abs_difference"] <= 6e-4 and entry["idsw_equal"]
        res["runs"][name] = entry; ok &= entry["ok"]
    res["all_ok"] = bool(ok)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--registry", required=True, help="ignored local artifact registry JSON")
    parser.add_argument("--output", required=True, help="fresh outputs/phase3/member4/<run_id> directory")
    parser.add_argument("--mode", choices=("certify", "evaluate", "certify_tracking"), default="certify")
    parser.add_argument("--tracking-run", default=None, help="certify_tracking: extracted Member 3 run folder (manifest.json, tracks/, trackeval/); enables the independent CLEAR-MOT recount")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    EV.require_authorization(args.split)                      # development splits only
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    out.mkdir(parents=True)
    if args.mode == "certify_tracking":     # reported-number checks only; reads no tracks, no detections, no registry artifacts
        tcfg = cfg["tracking_certification"]
        tracking = yaml.safe_load(Path(tcfg["tracking_config"]).read_text(encoding="utf-8"))
        report = EV.certify_tracking_report(EV.parse_tracking_table(Path(tcfg["member3_handoff"]).read_text(encoding="utf-8")), n_gt=tcfg["n_gt"],
                                            accepted_t0=tcfg["accepted_phase2_t0"], candidates=[c["id"] for c in tracking["candidates"]])
        if args.tracking_run:
            report["recount_from_tracks"] = recount_tracking(Path(args.tracking_run), Path(tcfg["member3_handoff"]), tcfg["n_gt"], out)
            report["all_ok"] = bool(report["all_ok"] and report["recount_from_tracks"]["all_ok"])
        report["tracking_config"] = {"selection_metric": tracking["selection_metric"], "tie_break": tracking["tie_break"], "frames": tracking["frames"], "match": tracking["match"]}
        report["run"] = {"owner": "member4", "mode": args.mode, "split": args.split, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "git_commit": _git_revision(), "config_digest": config_digest(cfg), "inputs": {k: EV.sha256_file(Path(tcfg[k])) for k in ("member3_handoff", "tracking_config")}}
        (out / "tracking_certification.json").write_text(json.dumps(report, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
        print(json.dumps(report["checks"], indent=1)); print("all_ok:", report["all_ok"]); return
    registry, root = _load_registry(Path(args.registry))
    if args.mode == "certify":
        result = certify(cfg, registry, root, out)
    else:
        result = evaluate_mode(cfg, registry, root, out, args)
    result["run"] = {"owner": "member4", "mode": args.mode, "split": args.split, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "git_commit": _git_revision(), "config_digest": config_digest(cfg), "artifact_ids": sorted({c["artifact"] for c in cfg["certify"]}) if args.mode == "certify" else [r["detections_artifact"] for r in cfg["evaluate"]["runs"]]}
    (out / ("certification.json" if args.mode == "certify" else "evaluation.json")).write_text(json.dumps(result, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: ([(c["id"], c["candidate_recomputed"]["passed"], c["baseline_recomputed"]["passed"]) for c in v] if k == "certifications" else [(e["id"], e["metrics"]["ap50_95"], e["matcher_consistent_with_canonical_counts"]) for e in v] if k == "evaluations" else v) for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    main()
