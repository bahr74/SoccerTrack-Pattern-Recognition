"""Member 4: protocol certification and verification around the canonical evaluator.

There is **no alternative metric implementation** here. Metrics are produced by ``soccertrack.evaluate``
(``evaluate_detections`` / ``evaluate_tracking``); this module (a) refuses incomparable comparisons,
(b) independently recomputes derived numbers from the serialized counts/curves, (c) hashes and
cross-checks artifacts, and (d) provides the fail-closed frozen-test authorisation gate.

The gate never touches the filesystem for a held-out split until a lead-approved freeze manifest,
a matching approval record and verified local file hashes have all been validated.  A YAML flag is
not an authorisation.  Nothing in this repository executes a test evaluation.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping

from soccertrack import metrics as M
from soccertrack.contracts import ContractError
from soccertrack.phase3.contracts import config_digest, validate_experiment_manifest

DEV_SPLITS = ("train", "val", "synthetic")
FREEZE_FIELDS = ("model_sha256", "config_hashes", "code_revision", "evaluator_hash", "protocol_hash",
                 "class_mapping", "seeds", "frame_coverage_policy", "files")
APPROVAL_FIELDS = ("approver", "approved_utc", "freeze_digest", "statement")
_SHA = "0123456789abcdef"


class ProtocolMismatch(ContractError):
    """Two results are not comparable (different match / frames / thresholds / evaluator settings)."""


class TestAccessDenied(PermissionError):
    """Held-out access was requested without a complete, verified authorisation."""
    __test__ = False  # not a pytest class


# ------------------------------------------------------------------------------------ hashing
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in _SHA for c in value)


# ------------------------------------------------------------------------------------ frozen-test gate
def require_authorization(split: str, freeze: Mapping | None = None, approval: Mapping | None = None, *,
                          artifact_root: Path | None = None) -> dict[str, Any]:
    """Return an authorisation record for ``split`` or raise ``TestAccessDenied``.

    train/val/synthetic need no approval. ``test`` (and any unknown split name) requires ALL of:
    a freeze manifest with every field of ``FREEZE_FIELDS`` (SHA-256 formatted hashes), an approval record
    naming an approver and the *digest of that exact freeze*, and ``files`` (relative path -> sha256) that
    verify against ``artifact_root``.  Only files listed in the freeze are hashed, never dataset paths.
    This function is called **before** any resolver/reader: callers must not touch held-out bytes first.
    """
    if split in DEV_SPLITS:
        return {"split": split, "authorized": True, "frozen": False}
    if split != "test":
        raise TestAccessDenied(f"unknown split {split!r}")
    if not freeze or not approval:
        raise TestAccessDenied("test split requires a freeze manifest and an explicit lead approval record")
    missing = [k for k in FREEZE_FIELDS if k not in freeze]
    if missing:
        raise TestAccessDenied(f"freeze manifest incomplete: {missing}")
    missing = [k for k in APPROVAL_FIELDS if not approval.get(k)]
    if missing:
        raise TestAccessDenied(f"approval record incomplete: {missing}")
    if not _is_sha(freeze["model_sha256"]) or not _is_sha(freeze["evaluator_hash"]) or not _is_sha(freeze["protocol_hash"]):
        raise TestAccessDenied("freeze hashes must be SHA-256")
    if not isinstance(freeze["files"], Mapping) or not freeze["files"] or not all(_is_sha(v) for v in freeze["files"].values()):
        raise TestAccessDenied("freeze must list immutable files with SHA-256")
    if approval["freeze_digest"] != config_digest(dict(freeze)):
        raise TestAccessDenied("approval does not match this freeze manifest")
    if artifact_root is None:
        raise TestAccessDenied("artifact root required to verify frozen files")
    root = Path(artifact_root).resolve()
    for rel, expected in freeze["files"].items():
        path = (root / rel).resolve()
        if Path(rel).is_absolute() or not path.is_relative_to(root) or not path.is_file():
            raise TestAccessDenied(f"frozen file missing or outside the artifact root: {rel}")
        if sha256_file(path) != expected:
            raise TestAccessDenied(f"frozen file hash mismatch: {rel}")
    return {"split": "test", "authorized": True, "frozen": True, "approver": approval["approver"],
            "approved_utc": approval["approved_utc"], "freeze_digest": approval["freeze_digest"]}


def guarded_read(split: str, reader: Callable[[], Any], freeze: Mapping | None = None,
                 approval: Mapping | None = None, *, artifact_root: Path | None = None) -> Any:
    """Invoke ``reader()`` only after ``require_authorization`` succeeds (reader is never called otherwise)."""
    require_authorization(split, freeze, approval, artifact_root=artifact_root)
    return reader()


# ------------------------------------------------------------------------------------ comparability
_SIGNATURE_PARAMS = ("iou_threshold", "score_threshold", "iou_thresholds", "score_floor", "matching",
                     "ap_interpolation", "ap_iou_range", "source_config_sha256", "frames")


def protocol_signature(doc: Mapping) -> dict[str, Any]:
    """Everything that must be identical for two Metrics documents to be compared."""
    params = doc.get("params", {})
    sig = {"eval_id": doc.get("eval_id"), "split": doc.get("split"), "match": doc.get("match"),
           "frameset": doc.get("frameset"), "ground_truth": doc.get("inputs", {}).get("ground_truth"),
           "n_frames": doc.get("counts", {}).get("frames"), "n_gt": doc.get("counts", {}).get("gt")}
    sig.update({k: params.get(k) for k in _SIGNATURE_PARAMS})
    return sig


def assert_comparable(a: Mapping, b: Mapping) -> dict[str, Any]:
    """Raise ``ProtocolMismatch`` listing every differing protocol field; else return the shared signature."""
    sa, sb = protocol_signature(a), protocol_signature(b)
    diff = {k: (sa[k], sb[k]) for k in sa if sa[k] != sb[k]}
    if diff:
        raise ProtocolMismatch(f"incomparable results, differing protocol fields: {diff}")
    if sa["split"] == "test":
        raise ProtocolMismatch("test-split documents are not handled by the development comparison path")
    return sa


# ------------------------------------------------------------------------------------ recomputation
def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for a proportion; ``None`` when the denominator is 0 (undefined, not 0)."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def ap_from_curve(curve: Mapping) -> float | None:
    """All-point AP from a stored PR curve (recall ascending). Approximate: curves are downsampled to <=200 points."""
    r, p = list(curve.get("recall", [])), list(curve.get("precision", []))
    if not r or len(r) != len(p):
        return None
    rr = [0.0] + r
    pp = [p[0]] + p
    env = pp[:]
    for i in range(len(env) - 2, -1, -1):
        env[i] = max(env[i], env[i + 1])
    return float(sum((rr[i + 1] - rr[i]) * env[i + 1] for i in range(len(r))))


def recompute_document(doc: Mapping, *, tol: float = 6e-5, ap_tol: float = 0.01) -> dict[str, Any]:
    """Independently recompute derived numbers of a detection Metrics document from its own counts/curve.

    Checks: tp+fn == gt; tp+fp == pred; precision/recall/f1/fp_per_frame vs ``soccertrack.metrics``;
    AP50 vs the stored (downsampled) PR curve.  Values are rounded to 4 dp in the document, so ``tol``
    is 0.6e-4; the curve is downsampled, hence the looser ``ap_tol`` (reported as a difference, not hidden).
    """
    c, m = doc["counts"], doc["metrics"]
    checks: dict[str, Any] = {}
    checks["tp_fn_equals_gt"] = (c["tp"] + c["fn"] == c["gt"])
    checks["tp_fp_equals_pred"] = (c["tp"] + c["fp"] == c["pred"])
    p, r, f1 = M.precision_recall_f1(c["tp"], c["fp"], c["fn"])
    for name, value in (("precision", p), ("recall", r), ("f1", f1)):
        checks[f"{name}_matches"] = abs(value - m[name]) <= tol
        checks[f"{name}_recomputed"] = float(value)
    fpf = c["fp"] / c["frames"]
    checks["fp_per_frame_matches"] = abs(fpf - m["fp_per_frame"]) <= 5e-4
    curve = doc.get("curves", {}).get("pr")
    ap = ap_from_curve(curve) if curve else None
    checks["ap50_from_curve"] = ap
    checks["ap50_curve_abs_diff"] = None if ap is None else abs(ap - m["ap50"])
    checks["ap50_curve_matches"] = None if ap is None else abs(ap - m["ap50"]) <= ap_tol
    checks["recall_ci95"] = wilson_interval(c["tp"], c["tp"] + c["fn"])
    checks["precision_ci95"] = wilson_interval(c["tp"], c["tp"] + c["fp"])
    checks["passed"] = all(v for k, v in checks.items() if k.endswith(("equals_gt", "equals_pred", "_matches")) and v is not None)
    return checks


def compare_documents(baseline: Mapping, candidate: Mapping) -> dict[str, Any]:
    """Fair paired-protocol comparison of two detection Metrics documents (raises when incomparable)."""
    signature = assert_comparable(baseline, candidate)
    rows = {}
    for key in sorted(set(baseline["metrics"]) & set(candidate["metrics"])):
        b, c = baseline["metrics"][key], candidate["metrics"][key]
        rows[key] = {"baseline": b, "candidate": c, "delta": None if b is None or c is None else round(c - b, 6),
                     "relative_change": None if not b else round((c - b) / b, 6)}
    height = {}
    for label, b in baseline.get("breakdown", {}).get("recall_by_height_px", {}).items():
        c = candidate.get("breakdown", {}).get("recall_by_height_px", {}).get(label)
        height[label] = {"baseline": b, "candidate": c, "delta": None if b is None or c is None else round(c - b, 6)}
    return {"signature": signature, "metrics": rows, "recall_by_height_px": height,
            "counts": {"baseline": baseline["counts"], "candidate": candidate["counts"]},
            "caveat": "aggregate counts only: no per-detection pairing, so no paired significance test is possible"}


# ------------------------------------------------------------------------------------ manifests
def validate_run_inputs(manifest: Mapping, registry: Mapping, artifact_root: Path) -> dict[str, Path]:
    """Resolve every ``input_hashes`` entry through the local registry (hash verified, never downloaded)."""
    from soccertrack.phase3.contracts import resolve_artifact
    resolved = {}
    for key, digest in manifest["input_hashes"].items():
        if key not in registry:
            raise FileNotFoundError(f"input {key!r} is not registered; request the handoff from its owner")
        if registry[key]["sha256"] != digest:
            raise ContractError(f"registry hash for {key!r} differs from the manifest")
        resolved[key] = resolve_artifact(key, registry, artifact_root)
    return resolved


def evaluate_run(experiment_manifest: dict, config: dict, output_root: Path, *, registry: Mapping | None = None,
                 artifact_root: Path | None = None, gt_loader: Callable[[str], Any] | None = None,
                 evaluator_cfg: dict | None = None, freeze: Mapping | None = None,
                 approval: Mapping | None = None) -> dict:
    """Evaluate one detection run via the canonical evaluator and write a fresh, hashed result directory.

    Order is fail-closed: validate manifest -> authorise split -> refuse existing output -> resolve inputs ->
    read GT (``gt_loader(match_id)``) -> ``soccertrack.evaluate.evaluate_detections``.  Never overwrites.
    """
    from soccertrack import evaluate as E
    manifest = validate_experiment_manifest(dict(experiment_manifest))
    require_authorization(manifest["split"], freeze, approval, artifact_root=artifact_root)  # before any read
    out = Path(output_root)
    if out.exists():
        raise FileExistsError(f"{out} exists; results are never overwritten, choose a fresh run directory")
    if registry is None or artifact_root is None or gt_loader is None:
        raise ValueError("registry, artifact_root and gt_loader are required (no implicit data discovery)")
    if len(manifest["match_ids"]) != 1:
        raise ValueError("evaluate_run handles one match per call; pool afterwards with soccertrack.evaluate.pool_metrics")
    inputs = validate_run_inputs(manifest, registry, Path(artifact_root))
    pred_key = config.get("prediction_input", "detections")
    if pred_key not in inputs:
        raise ValueError(f"manifest.input_hashes must contain {pred_key!r}")
    gt = gt_loader(manifest["match_ids"][0])
    cfg = evaluator_cfg if evaluator_cfg is not None else E.load_evaluation_config()
    doc = E.evaluate_detections(inputs[pred_key], gt, cfg, ground_truth=f"soccertrack:{manifest['match_ids'][0]}")
    recomputed = recompute_document(doc)
    out.mkdir(parents=True)
    path = out / "metrics.json"
    path.write_text(json.dumps({"metrics": doc, "recomputed": recomputed, "experiment": manifest}, indent=2,
                               allow_nan=False, default=_json_default) + "\n", encoding="utf-8")
    return {"metrics": doc, "recomputed": recomputed, "path": str(path), "sha256": sha256_file(path)}


def _json_default(value):
    try:
        import numpy as np
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:  # pragma: no cover
        pass
    raise TypeError(f"not JSON serialisable: {type(value)}")


# ------------------------------------------------------------------------------------ registry / lineage certification
def verify_against_registry(manifest: Mapping, registry_json: Mapping, *, kind: str = "validation_detection") -> dict[str, Any]:
    """Check a Phase 3 experiment manifest against ``experiment_registry.json`` controlled variables.

    Verifies the manifest contract, then match, frameset and the *exact* frame indices of ``kind``
    (``validation_detection`` = eval10 or ``validation_tracking`` = win60s).  Returns a report; raises
    ``ProtocolMismatch`` on any difference so a run cannot be certified on different frames.
    """
    validate_experiment_manifest(dict(manifest))
    expected = registry_json[kind]
    problems = []
    if manifest["match_ids"] != [expected["match"]]:
        problems.append(f"match_ids {manifest['match_ids']} != {[expected['match']]}")
    if manifest["frameset"] != expected["frameset"]:
        problems.append(f"frameset {manifest['frameset']} != {expected['frameset']}")
    if manifest["frame_indices"] != expected["frame_indices"]:
        a, b = set(manifest["frame_indices"]), set(expected["frame_indices"])
        problems.append(f"frame_indices differ: {len(a - b)} unexpected, {len(b - a)} missing")
    if problems:
        raise ProtocolMismatch("; ".join(problems))
    return {"experiment_id": manifest["experiment_id"], "kind": kind, "n_frames": len(expected["frame_indices"]),
            "frame_indices_identical": True, "match": expected["match"], "frameset": expected["frameset"]}


def verify_manifest_hashes(manifest: Mapping, files: Mapping[str, Path]) -> dict[str, Any]:
    """Compare declared ``input_hashes``/``output_hashes`` with locally available files (name -> path).

    Hashes whose file is not present locally are reported as ``unverifiable`` (never as verified)."""
    out: dict[str, Any] = {"verified": {}, "mismatch": {}, "unverifiable": []}
    for section in ("input_hashes", "output_hashes", "config_hashes"):
        for name, digest in manifest[section].items():
            key = f"{section}.{name}"
            path = files.get(name) or files.get(key)
            if path is None or not Path(path).is_file():
                out["unverifiable"].append(key)
            elif sha256_file(Path(path)) == digest:
                out["verified"][key] = digest
            else:
                out["mismatch"][key] = {"declared": digest, "actual": sha256_file(Path(path))}
    return out


def check_accepted_baseline(doc: Mapping, accepted: Mapping, *, tol: float = 5e-5) -> dict[str, Any]:
    """The baseline D0 document must equal the accepted Phase 2 numbers (PHASE2_BASELINE.md) to rounding."""
    rows = {k: {"accepted": v, "document": doc["metrics"].get(k), "match": doc["metrics"].get(k) is not None and abs(doc["metrics"][k] - v) <= tol}
            for k, v in accepted.items()}
    return {"rows": rows, "all_match": all(r["match"] for r in rows.values())}


def ablation_table(documents: list[tuple[str, Mapping]], metrics: tuple[str, ...] = ("precision", "recall", "f1", "ap50", "ap50_95", "fp_per_frame")) -> list[dict[str, Any]]:
    """Ordered ablation rows: every entry compared with the FIRST (reference) under the same protocol.

    Raises ``ProtocolMismatch`` if any entry is not comparable with the reference. Deltas are absolute
    differences; a metric missing in either document gives ``None``."""
    if not documents:
        raise ValueError("at least a reference document is required")
    ref_label, ref = documents[0]
    rows = []
    for label, doc in documents:
        assert_comparable(ref, doc)
        row: dict[str, Any] = {"label": label, "method": doc.get("method")}
        for m in metrics:
            v, r = doc["metrics"].get(m), ref["metrics"].get(m)
            row[m] = v
            row[f"d_{m}"] = None if v is None or r is None else round(v - r, 6)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------------
# Tracking certification from REPORTED numbers (no tracks are read here)
# --------------------------------------------------------------------------------------------------
def parse_tracking_table(markdown: str) -> list[dict[str, Any]]:
    """Parse the Member 3 results table (first markdown table whose header starts with ``Run | HOTA``)."""
    lines = markdown.splitlines()
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) > 8 and cells[0] == "Run" and cells[1] == "HOTA":
            header = [c.lower().rstrip("*") for c in cells]
            rows = []
            for row in lines[i + 2:]:
                if not row.strip().startswith("|"):
                    break
                vals = [c.strip().replace("*", "").replace(",", "") for c in row.strip().strip("|").split("|")]
                rec: dict[str, Any] = {"run": vals[0]}
                for key, val in zip(header[1:], vals[1:]):
                    try:
                        rec[key] = float(val.replace("+", ""))
                    except ValueError:
                        rec[key] = None
                rows.append(rec)
            return rows
    raise ValueError("tracking results table not found")


def certify_tracking_report(rows: list[Mapping], *, n_gt: int, accepted_t0: Mapping, candidates: list[str],
                            tie_break: tuple[str, ...] = ("idf1", "idsw", "frag"), tol: float = 6e-4) -> dict[str, Any]:
    """Checks that need no track files: MOTA identity, T0 == accepted Phase 2 row, pre-registered selection rule."""
    by_id = {r["run"].split()[0]: r for r in rows}
    out: dict[str, Any] = {"scope": "reported numbers only; no track file was read or recomputed", "n_gt": n_gt, "checks": {}}
    mota = {}
    for rid, r in by_id.items():
        if None in (r.get("fp"), r.get("fn"), r.get("idsw"), r.get("mota")):
            continue
        implied = 1.0 - (r["fp"] + r["fn"] + r["idsw"]) / n_gt
        mota[rid] = {"reported": r["mota"], "implied": round(implied, 4), "ok": abs(implied - r["mota"]) <= tol}
    out["checks"]["mota_identity"] = mota
    t0 = by_id["T0"]
    out["checks"]["t0_equals_accepted_phase2"] = {k: {"reported": t0[k], "accepted": accepted_t0[k], "ok": abs(t0[k] - accepted_t0[k]) <= tol}
                                                  for k in accepted_t0 if k in t0}
    pool = [by_id[c] for c in ("T1a", "T1b", "T1c", "T2") if c in by_id]
    best = max(pool, key=lambda r: (r["hota"], r["idf1"], -r["idsw"], -r["frag"]))
    out["checks"]["selected_by_rule"] = {"recomputed_selection": best["run"], "candidates_in_table": [r["run"] for r in pool]}
    out["checks"]["expected_candidates_present"] = {c: c.split("_")[0] in by_id for c in candidates}
    out["all_ok"] = (all(v["ok"] for v in mota.values()) and all(v["ok"] for v in out["checks"]["t0_equals_accepted_phase2"].values())
                     and all(out["checks"]["expected_candidates_present"].values()))
    return out


def _box_iou(a, b) -> float:
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter) if inter > 0 else 0.0


def clear_mot_counts(gt: Mapping[int, list], pred: Mapping[int, list], n_frames: int, iou_min: float = 0.5) -> dict[str, Any]:
    """Independent CLEAR-MOT counts (FP/FN/ID switches/MOTA). NOT the canonical evaluator (no HOTA/IDF1).

    ``gt``/``pred``: frame -> list of ``(id, x, y, w, h)``. Previous pairings are kept while IoU >= ``iou_min``,
    the rest is solved per frame with the Hungarian algorithm. Tie-breaking can differ from TrackEval by a box.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    fp = fn = idsw = n_gt = 0
    prev: dict[int, int] = {}
    last: dict[int, int] = {}
    for frame in range(n_frames):
        g, p = gt.get(frame, []), pred.get(frame, [])
        n_gt += len(g)
        cur: dict[int, int] = {}
        used: set[int] = set()
        for gi, gbox in enumerate(g):
            want = prev.get(gbox[0])
            for pj, pbox in enumerate(p):
                if pbox[0] == want and pj not in used and _box_iou(gbox[1:], pbox[1:]) >= iou_min:
                    cur[gi] = pj
                    used.add(pj)
                    break
        rg = [i for i in range(len(g)) if i not in cur]
        rp = [j for j in range(len(p)) if j not in used]
        if rg and rp:
            cost = np.array([[1.0 - _box_iou(g[i][1:], p[j][1:]) for j in rp] for i in rg])
            for x, y in zip(*linear_sum_assignment(cost)):
                if cost[x, y] <= 1.0 - iou_min:
                    cur[rg[x]] = rp[y]
                    used.add(rp[y])
        fn += len(g) - len(cur)
        fp += len(p) - len(cur)
        prev = {}
        for gi, pj in cur.items():
            gid, tid = g[gi][0], p[pj][0]
            prev[gid] = tid
            if gid in last and last[gid] != tid:
                idsw += 1
            last[gid] = tid
    return {"fp": fp, "fn": fn, "idsw": idsw, "n_gt": n_gt, "mota": round(1.0 - (fp + fn + idsw) / n_gt, 4) if n_gt else None}
