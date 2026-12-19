"""Member 4: occlusion-sensitivity explanations for <=6 representative validation detections (TP/FP/FN).

Real execution needs ALL of: ultralytics, the verified fine-tuned checkpoint (registry 'member1_checkpoint'),
the validation clip + MOT GT (configs/data_sources.yaml) and a Detection CSV with its .meta.json (registry
'detections', Member 2 handoff or accepted Phase 2 cache). Missing pieces are reported as BLOCKERS; nothing is
downloaded or installed and held-out data is unreachable (--split accepts train/val only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml  # noqa: E402

from soccertrack.phase3 import evaluation as EV  # noqa: E402
from soccertrack.phase3 import explainability as XA  # noqa: E402
from soccertrack.phase3 import error_analysis as EA  # noqa: E402


def blockers(registry: dict, root: Path, detections_key: str = "detections") -> list[str]:
    found = []
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        found.append("python package 'ultralytics' is not installed (install requires team approval)")
    for key in ("member1_checkpoint", detections_key):
        if key not in registry:
            found.append(f"artifact '{key}' is not in the local registry")
    try:
        from soccertrack import config
        config.load_data_sources()
    except Exception as exc:
        found.append(f"validation clip / GT sources unavailable: {exc}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    EV.require_authorization(args.split)
    reg = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    import os
    root = Path(os.environ.get("SOCCERTRACK_ARTIFACT_ROOT") or reg.get("root", ""))
    registry = reg.get("artifacts", reg)
    det_key = cfg["xai"].get("detections_artifact", "detections")
    missing = blockers(registry, root, det_key)
    if missing:
        sys.exit("BLOCKED (no data accessed, no output written):\n- " + "\n- ".join(missing))
    out = Path(args.output)
    if out.exists():
        sys.exit(f"{out} exists; never overwritten")

    from soccertrack import config, contracts, data_io
    from soccertrack.phase3.contracts import resolve_artifact
    xai = cfg["xai"]
    sources = config.load_data_sources()
    match = xai["match"]
    det_path = resolve_artifact(det_key, registry, root)
    meta = contracts.read_run_meta(det_path)
    det = contracts.read_table(det_path, "detections")
    gt = data_io.load_gt_tracks(match, sources)
    report = EA.analyse_errors(det, gt, meta, {**cfg["error_analysis"], "image_size": [meta["image_width"], meta["image_height"]]})
    rec = report["records"]
    errors = {"tp": [], "fp": [], "fn": []}
    for r in rec["predictions"].itertuples():
        errors["tp" if r.outcome == "tp" else "fp"].append({"frame": int(r.frame), "box_xywh": [r.x, r.y, r.w, r.h], "score": float(r.score)})
    for r in rec["ground_truth"].loc[~rec["ground_truth"]["found"]].itertuples():
        errors["fn"].append({"frame": int(r.frame), "box_xywh": [r.x, r.y, r.w, r.h], "score": None})
    cases = XA.select_representative_cases(errors, int(xai["max_cases"]))

    manifest = json.loads(resolve_artifact("member1_model_manifest", registry, root).read_text(encoding="utf-8"))
    ckpt = resolve_artifact("member1_checkpoint", registry, root)
    predict = XA.load_yolo_predict_fn(ckpt, manifest["checkpoint_sha256"], imgsz=int(xai["imgsz"]), conf=float(xai["conf_floor"]))
    clip = config.match_paths(match, sources).clip
    out.mkdir(parents=True)
    results = []
    for i, case in enumerate(cases):
        _, bgr = next(data_io.iter_frames(clip, [case["frame"]]))
        rgb = bgr[:, :, ::-1].copy()
        record = XA.explain_detection(rgb, case, manifest, {"predict_fn": predict, "xai": xai})
        figure = XA.render_overlay(record, rgb, out / f"case{i}_{case['kind']}_f{case['frame']}.png")
        miss = None
        if case["kind"] == "fn":
            rows = det.loc[det["frame"] == case["frame"]]          # PRODUCTION tiled detections (all >= floor)
            miss = XA.classify_miss(rows[["x", "y", "w", "h"]].to_numpy(float), rows["score"].to_numpy(float), case["box_xywh"],
                                    floor=float(xai["conf_floor"]), threshold=float(xai["threshold"]))
            miss["source"] = "production tiled Detection CSV"
            miss["crop_single_pass_response"] = record["base_response"]   # differs from production: explanation is of the crop model
        results.append({**{k: v for k, v in record.items() if k != "heat"}, "figure": figure.name, "miss_classification": miss})
    (out / "explanations.json").write_text(json.dumps(results, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {len(results)} explanations to {out}")


if __name__ == "__main__":
    main()
