"""Member 5 demonstration CLI (artifact-backed; never runs a detector or tracker).

  summary  --run DIR                    re-verify every hashed output of a run and print the key results
  upstream --output DIR [--member3 DIR] build a hash-listed bundle of OTHER members' real artifacts for the app:
                                        Member 4 figures read from Git objects (read-only `git show`), Member 3
                                        figures/tables copied from their transferred run; Member 1/2 detection
                                        tables are recorded as NOT AVAILABLE when absent (never substituted)
  serve    --run DIR [--upstream DIR] [--port 8770]
                                        start the cached Phase 3 app (demos/phase3/app.py)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MEMBER4_REF = "origin/feature/phase3-evaluation-xai"
MEMBER4_FIGURES = {
    "xai_case0_tp_f2140.png": "XAI occlusion sensitivity, true positive, frame 2140 (fine-tuned D1)",
    "xai_case1_fp_f580.png": "XAI occlusion sensitivity, false positive, frame 580",
    "xai_case2_fn_f20.png": "XAI occlusion sensitivity, false negative, frame 20",
    "xai_case3_tp_f3590.png": "XAI occlusion sensitivity, true positive, frame 3590",
    "xai_case4_fp_f2740.png": "XAI occlusion sensitivity, false positive, frame 2740",
    "xai_case5_fn_f70.png": "XAI occlusion sensitivity, false negative, frame 70",
    "D0_vs_D1_member1_pr_curves.png": "Detection PR curves: pretrained D0 vs fine-tuned D1 (eval10)",
    "D0_vs_D1_member1_metric_bars.png": "Detection metrics D0 vs D1",
    "D0_vs_D1_member1_recall_by_size.png": "Recall by player size D0 vs D1",
    "strata_recall_by_size_region.png": "Recall by size and image region",
    "D0_pretrained_error_gallery.png": "Error gallery, pretrained D0",
    "D1_epoch18_error_gallery.png": "Error gallery, fine-tuned D1",
    "D4_imgsz960_error_gallery.png": "Error gallery, optimised D4 (Member 2 selection)",
}
MEMBER3_FILES = {
    "figures/metrics_comparison.png": "Tracking metrics T0-T3 (HOTA/IDF1/MOTA)",
    "figures/id_timelines_before_after.png": "Identity timelines before/after (T0 vs T1b)",
    "figures/identity_counts.png": "Identity counts per tracker",
    "figures/association_diagram.png": "Association diagram",
    "figures/runtime.png": "Association runtime",
    "comparison.csv": "Tracking comparison table (TrackEval, 1,500 frames)",
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as s:
        for b in iter(lambda: s.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_summary(args) -> int:
    run = Path(args.run)
    man = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    bad = [rel for rel, d in man["output_hashes"].items() if not (run / rel).is_file() or sha(run / rel) != d]
    print(f"run {man['run_id']}  git {man['git_commit'][:12]}  outputs verified "
          f"{len(man['output_hashes']) - len(bad)}/{len(man['output_hashes'])}")
    if bad:
        print("FAILED:", bad)
    r = json.loads((run / "results.json").read_text(encoding="utf-8"))
    w1 = r.get("w1", {})
    print(f"W1 selected {w1.get('selected')}  LOO median {w1.get('selected_loo_median_m', float('nan')):.2f} m  "
          f"p90 {w1.get('selected_loo_p90_m', float('nan')):.2f} m  gate {w1.get('gate_pass')}  "
          f"release map identical {w1.get('verification', {}).get('mapy_identical_to_release')}")
    g = r.get("w2", {}).get("gt_full")
    if g:
        print(f"W2 GT: median distance {g['distance_m_median']:.1f} m in {g['duration_s_median']:.1f} s; "
              f"peak speed median {g['peak_speed_mps_median']:.2f} m/s")
    for row in r.get("w2", {}).get("pred_vs_gt", []):
        if row.get("status") == "ok":
            print(f"  {row['run']:22s} team distance ratio {row['team_distance_ratio']:.3f}  position error "
                  f"median {row['position_error_median_m']:.2f} m  off-pitch rows {row['rejected_rows']}")
    return 1 if bad else 0


def cmd_upstream(args) -> int:
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"{out} exists: choose a fresh directory")
    out.mkdir(parents=True)
    items = []
    commit = subprocess.run(["git", "rev-parse", MEMBER4_REF], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for name, desc in MEMBER4_FIGURES.items():
        rel = f"member4/{name}"
        blob = subprocess.run(["git", "show", f"{MEMBER4_REF}:docs/phase3/members/member4_figures/{name}"], cwd=ROOT,
                              capture_output=True)
        if blob.returncode != 0 or not commit:
            items.append({"id": f"m4_{name}", "owner": "Member 4 - evaluation & XAI", "path": None,
                          "status": "not available", "description": desc,
                          "reason": f"not found at {MEMBER4_REF}"})
            continue
        (out / "member4").mkdir(exist_ok=True)
        (out / rel).write_bytes(blob.stdout)
        items.append({"id": f"m4_{name}", "owner": "Member 4 - evaluation & XAI", "path": rel,
                      "sha256": sha(out / rel), "description": desc,
                      "source": f"git {MEMBER4_REF} @ {commit[:12]} (unmerged branch, committed figure copy)"})
    m3 = Path(args.member3) if args.member3 else None
    for rel_src, desc in MEMBER3_FILES.items():
        src = (m3 / rel_src) if m3 else None
        if src is None or not src.is_file():
            items.append({"id": f"m3_{rel_src}", "owner": "Member 3 - advanced tracking", "path": None,
                          "status": "not available", "description": desc, "reason": "Member 3 run not provided"})
            continue
        rel = f"member3/{Path(rel_src).name}"
        (out / "member3").mkdir(exist_ok=True)
        shutil.copyfile(src, out / rel)
        items.append({"id": f"m3_{Path(rel_src).name}", "owner": "Member 3 - advanced tracking", "path": rel,
                      "sha256": sha(out / rel), "description": desc, "source": f"transferred run {m3.name}"})
    items += [
        {"id": "m1_D1_detections", "owner": "Member 1 - YOLO fine-tuning", "path": None, "status": "not available",
         "description": "Fine-tuned D1 detections / weights (yolov8n_ft, epoch 18)",
         "reason": "not transferred to this machine; metrics are in MEMBER_1_HANDOFF.md (AP50:95 0.6954)"},
        {"id": "m2_D4_detections", "owner": "Member 2 - detector optimisation", "path": None,
         "status": "not available", "description": "Selected D4_imgsz960 detections (eval10)",
         "reason": "not transferred; eval10 is sparse (every 10th frame) and cannot drive tracking/workload"},
        {"id": "dfinal_tracks", "owner": "Member 3 - advanced tracking", "path": None, "status": "not available",
         "description": "Tracks from the final detector (D-final + T1b) on win60s",
         "reason": "pending upstream: Member 2 has not produced win60s detections"},
    ]
    doc = {"schema": "member5-upstream-1", "items": items,
           "note": "Other members' real artifacts, copied byte-for-byte with SHA-256; missing items are listed."}
    (out / "upstream_manifest.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    ok = sum(1 for i in items if i.get("path"))
    print(f"upstream bundle {out}: {ok} artifacts copied, {len(items) - ok} recorded as not available")
    return 0


def cmd_serve(args) -> int:
    sys.path.insert(0, str(ROOT / "demos" / "phase3"))
    from app import create_app

    root = ROOT
    manifest = {"member5_run": str(Path(args.run).resolve().relative_to(root)),
                "upstream": str(Path(args.upstream).resolve().relative_to(root)) if args.upstream else None,
                "legacy_gui": {"note": "launch separately and unchanged: python demos/phase2/launch.py "
                                       "(historical Phase 2 GUI; requires its own model environment)"}}
    app = create_app(manifest, {}, root)
    server = app.serve(args.port)
    print(f"Phase 3 app on http://127.0.0.1:{args.port}/  (Ctrl+C to stop); problems: {app.problems or 'none'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("summary")
    a.add_argument("--run", required=True)
    a = sub.add_parser("upstream")
    a.add_argument("--output", required=True)
    a.add_argument("--member3")
    a = sub.add_parser("serve")
    a.add_argument("--run", required=True)
    a.add_argument("--upstream")
    a.add_argument("--port", type=int, default=8770)
    args = p.parse_args(argv)
    return {"summary": cmd_summary, "upstream": cmd_upstream, "serve": cmd_serve}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
