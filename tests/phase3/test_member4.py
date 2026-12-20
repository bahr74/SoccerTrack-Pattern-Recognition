"""Member 4 scientific tests: evaluation certification, error analysis, XAI, frozen-test gate.

Everything is synthetic/hand-constructed (shared case catalog ``member4`` + fixtures); none of it is a
measured scientific result. Float geometry tolerance: 1e-9. A toy detector stands in for YOLO.
"""
import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soccertrack import contracts as C
from soccertrack import evaluate as E
from soccertrack import metrics as M
from soccertrack.phase3 import error_analysis as EA
from soccertrack.phase3 import evaluation as EV
from soccertrack.phase3 import explainability as XA

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures"
CASES = json.loads((ROOT / "tests/phase3/fixtures/member_cases.json").read_text(encoding="utf-8"))["member4"]


def _xywh(rows):
    return np.asarray(rows, float).reshape(-1, 4)


# ----------------------------------------------------------------------------- matching / metric sanity
def test_matching_case_from_catalog():
    case = CASES["matching"]
    res = M.match_frame(_xywh(case["gt_xywh"]), _xywh(case["pred_xywh"]), np.array(case["scores"]), case["iou"])
    tp = int(res["tp_flags"].sum())
    assert (tp, len(res["tp_flags"]) - tp, res["fn"]) == (case["expected"]["tp"], case["expected"]["fp"], case["expected"]["fn"])


def test_empty_predictions_case():
    case = CASES["empty_predictions"]
    res = M.match_frame(_xywh([[10, 10, 12, 24]]), np.zeros((0, 4)), np.zeros(0), 0.5)
    assert (int(res["tp_flags"].sum()), 0, res["fn"]) == (case["expected"]["tp"], case["expected"]["fp"], case["expected"]["fn"])


@pytest.fixture()
def gt():
    return C.read_table(FIX / "tracks_gt.csv", "tracks")


@pytest.fixture(scope="module")
def cfg():
    return E.load_evaluation_config()


def test_perfect_predictions_give_unit_metrics(gt, cfg, tmp_path):
    det = gt.drop(columns="track_id")
    path = C.write_table(det, tmp_path / "perfect.csv", "detections")
    shutil.copy(FIX / "detections_sample.meta.json", tmp_path / "perfect.meta.json")
    m = E.evaluate_detections(path, gt, cfg)
    assert (m["metrics"]["precision"], m["metrics"]["recall"], m["metrics"]["ap50"]) == (1.0, 1.0, 1.0)
    assert EV.recompute_document(m)["passed"]


def test_known_fixture_counts_and_recomputation(gt, cfg):
    doc = E.evaluate_detections(FIX / "detections_sample.csv", gt, cfg)
    assert doc["counts"] == {"frames": 3, "gt": 9, "pred": 8, "tp": 7, "fp": 1, "fn": 2}
    checks = EV.recompute_document(doc)
    assert checks["passed"] and checks["precision_recomputed"] == pytest.approx(0.875)


def test_recompute_detects_tampered_numbers(gt, cfg):
    doc = copy.deepcopy(E.evaluate_detections(FIX / "detections_sample.csv", gt, cfg))
    doc["metrics"]["recall"] = 0.99  # a hand-edited table
    assert not EV.recompute_document(doc)["passed"]
    doc2 = copy.deepcopy(doc); doc2["counts"]["tp"] += 1
    assert EV.recompute_document(doc2)["tp_fn_equals_gt"] is False


def test_ap_from_curve_known_values():
    assert EV.ap_from_curve({"recall": [0.5, 1.0], "precision": [1.0, 1.0]}) == pytest.approx(1.0)
    assert EV.ap_from_curve({"recall": [0.5, 1.0], "precision": [1.0, 0.5]}) == pytest.approx(0.75)
    assert EV.ap_from_curve({"recall": [], "precision": []}) is None


def test_wilson_interval_undefined_is_none_and_bounds():
    assert EV.wilson_interval(0, 0) is None
    lo, hi = EV.wilson_interval(50, 100)
    assert 0.39 < lo < 0.5 < hi < 0.61


# ----------------------------------------------------------------------------- protocol rejection
def test_incompatible_protocol_rejected(gt, cfg):
    a = E.evaluate_detections(FIX / "detections_sample.csv", gt, cfg)
    b = copy.deepcopy(a)
    assert EV.assert_comparable(a, b)["match"] == "999001"
    for path, value in ((("params", "score_threshold"), 0.3), (("frameset",), "win60s"), (("counts", "gt"), 10),
                        (("params", "score_floor"), 0.01), (("match",), "999002")):
        c = copy.deepcopy(a)
        node = c
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with pytest.raises(EV.ProtocolMismatch):
            EV.compare_documents(a, c)


def test_compare_documents_reports_deltas(gt, cfg):
    a = E.evaluate_detections(FIX / "detections_sample.csv", gt, cfg)
    b = copy.deepcopy(a); b["metrics"]["recall"] = round(a["metrics"]["recall"] + 0.1, 4)
    out = EV.compare_documents(a, b)
    assert out["metrics"]["recall"]["delta"] == pytest.approx(0.1)
    assert "paired" in out["caveat"]


# ----------------------------------------------------------------------------- error analysis
def _frame_tables():
    gt = pd.DataFrame({"frame": [0, 0, 0, 1], "x": [10., 100, 130, 50], "y": [10., 10, 10, 50],
                       "w": [12., 20, 20, 12], "h": [24., 40, 40, 24]})
    pred = pd.DataFrame({"frame": [0, 0, 0, 0, 1], "x": [10., 100, 100, 300, 300], "y": [10., 10, 10, 200, 200],
                         "w": [12., 20, 20, 15, 15], "h": [24., 40, 40, 30, 30], "score": [.9, .9, .8, .7, .6]})
    return pred, gt


def test_error_taxonomy_and_denominators():
    pred, gt = _frame_tables()
    rep = EA.analyse_errors(pred, gt, {"frames": {"start": 0, "stop": 3, "stride": 1}, "image_size": [640, 360]}, {})
    assert rep["counts"] == {"gt": 4, "pred_above_threshold": 5, "tp": 2, "fp": 3, "fn": 2}
    # the 2nd box on the same player is a duplicate; the two far-away boxes are background (unannotated people)
    assert rep["fp_taxonomy"] == {"duplicate": 1, "localisation": 0, "background": 2}
    assert rep["by_size"]["0-30"]["gt"] == 2 and rep["by_size"]["30-45"]["gt"] == 2
    assert rep["metrics"]["recall"] == pytest.approx(0.5)
    # frame 2 has neither GT nor predictions: processed, contributes nothing, no error
    assert rep["protocol"]["n_frames"] == 3


def test_error_analysis_empty_predictions_and_undefined_bins():
    _, gt = _frame_tables()
    rep = EA.analyse_errors(pd.DataFrame(columns=["frame", "x", "y", "w", "h", "score"]), gt,
                            {"frames": {"start": 0, "stop": 2, "stride": 1}}, {})
    assert rep["counts"]["fn"] == 4 and rep["counts"]["tp"] == 0
    assert rep["metrics"]["precision"] == 0.0 or rep["metrics"]["precision"] is None
    assert rep["by_size"]["60+"]["recall"] is None            # empty bin => undefined, never 0
    assert rep["by_region"] is None                           # no image size supplied


def test_crowding_proxy_overlap():
    boxes = _xywh([[0, 0, 10, 20], [2, 0, 10, 20], [200, 200, 10, 20]])
    iou, neigh = EA.crowding_proxy(boxes)
    assert iou[0] > 0.5 and iou[2] == 0.0
    assert list(neigh) == [1, 1, 0]


def test_error_analysis_rejects_bad_input():
    with pytest.raises(TypeError):
        EA.analyse_errors([1], [2], {"frames": {"start": 0, "stop": 1, "stride": 1}}, {})
    with pytest.raises(ValueError):
        EA.analyse_errors(pd.DataFrame({"frame": [0]}), pd.DataFrame({"frame": [0]}), {"frames": {"start": 0, "stop": 1, "stride": 1}}, {})


# ----------------------------------------------------------------------------- XAI
def toy_detector(box=(40, 30, 20, 40)):
    """Translation-equivariant stand-in for YOLO: finds the dark 'player' blob; the score falls with its visible area."""
    full_area = float(box[2] * box[3])

    def predict(image):
        dark = np.asarray(image).astype(float).mean(axis=2) < 80
        if dark.sum() < 0.2 * full_area:
            return np.zeros((0, 4)), np.zeros(0)
        ys, xs = np.nonzero(dark)
        bbox = [xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1]
        return np.array([bbox], float), np.array([0.95 * min(1.0, dark.sum() / full_area)])
    return predict


def toy_frame(box=(40, 30, 20, 40), size=(160, 120)):
    img = np.full((size[1], size[0], 3), 140, np.uint8)
    x, y, w, h = box
    img[y:y + h, x:x + w] = 20
    return img


def test_xai_alignment_case_from_catalog():
    case = CASES["xai_alignment"]
    got = XA.crop_to_original(case["crop_pixel"], case["crop_origin"])
    assert got == tuple(case["expected_original_pixel"])
    assert XA.original_to_crop(got, case["crop_origin"]) == tuple(float(v) for v in case["crop_pixel"])
    assert XA.letterbox_to_original((60, 40), 0.5, (10, 20)) == (100.0, 40.0)
    assert XA.crop_to_original((10, 5), (40, 20), scale=2.0) == (45.0, 22.5)


def test_context_crop_clips_to_image():
    x0, y0, x1, y1 = XA.context_crop((160, 120), (150, 110, 20, 40))
    assert 0 <= x0 < x1 <= 160 and 0 <= y0 < y1 <= 120
    with pytest.raises(ValueError):
        XA.context_crop((160, 120), (500, 500, 10, 10))


def test_explain_detection_shape_finite_and_target_response():
    frame, box = toy_frame(), (40, 30, 20, 40)
    out = XA.explain_detection(frame, {"kind": "tp", "box_xywh": list(box), "frame": 0, "score": 0.95},
                               {"model_id": "toy", "checkpoint_sha256": "0" * 64},
                               {"predict_fn": toy_detector(box), "xai": {"patch": 16, "stride": 8}})
    x0, y0 = out["alignment"]["crop_origin_xy"]
    w, h = out["alignment"]["crop_size_wh"]
    heat = out["heat"]
    assert heat.shape == (h, w) and np.isfinite(heat).all()
    assert out["base_response"] == pytest.approx(0.95)
    assert out["selected_layer"] is None and out["attribution_claimed"] is True
    # peak attribution lies inside the player rectangle once mapped back to original pixels
    py, px = np.unravel_index(np.argmax(heat), heat.shape)
    ox, oy = XA.crop_to_original((px, py), (x0, y0))
    assert box[0] <= ox < box[0] + box[2] and box[1] <= oy < box[1] + box[3]
    s = out["sanity"]
    assert s["finite"] and s["shape_ok"] and s["deletion_passed"] is True and s["in_box_passed"] is True
    assert s["deletion_top"] > s["deletion_random_mean"]


def test_xai_no_response_makes_no_attribution_claim():
    frame = toy_frame()
    out = XA.explain_detection(frame, {"kind": "fn", "box_xywh": [100, 70, 20, 40]}, {"model_id": "toy"},
                               {"predict_fn": toy_detector((40, 30, 20, 40))})
    assert out["attribution_claimed"] is False and out["base_response"] == 0.0
    assert out["sanity"]["deletion_passed"] is None and "limitation" in out
    assert out["target"]["counterfactual"] is True


def test_xai_rejects_malformed_targets():
    f = toy_frame()
    with pytest.raises(ValueError):
        XA.explain_detection(f, {"kind": "tp", "box_xywh": [0, 0, 0, 10]}, {}, {"predict_fn": toy_detector()})
    with pytest.raises(ValueError):
        XA.explain_detection(f, {"kind": "xx", "box_xywh": [0, 0, 5, 10]}, {}, {"predict_fn": toy_detector()})
    with pytest.raises(ValueError):
        XA.explain_detection(f, {"kind": "tp", "box_xywh": [0, 0, 5, 10]}, {}, {})
    with pytest.raises(ValueError):
        XA.explain_detection(None, {"kind": "tp", "box_xywh": [0, 0, 5, 10]}, {}, {"predict_fn": toy_detector()})


def test_classify_miss_kinds():
    gt = [10, 10, 20, 40]
    assert XA.classify_miss(np.zeros((0, 4)), np.zeros(0), gt, floor=.05, threshold=.5)["kind"] == "no_candidate"
    assert XA.classify_miss(_xywh([gt]), np.array([.2]), gt, floor=.05, threshold=.5)["kind"] == "below_threshold"
    assert XA.classify_miss(_xywh([[20, 10, 20, 40]]), np.array([.9]), gt, floor=.05, threshold=.5)["kind"] == "localisation"


def test_select_representative_cases_bounded_and_deterministic():
    errors = {k: [{"frame": i, "box_xywh": [i, i, 5, 9], "score": 1 - i / 10} for i in range(5)] for k in ("tp", "fp", "fn")}
    a, b = XA.select_representative_cases(errors, 6), XA.select_representative_cases(errors, 6)
    assert a == b and len(a) == 6 and [c["kind"] for c in a[:3]] == ["tp", "fp", "fn"]
    assert XA.select_representative_cases({}, 6) == []


def test_load_yolo_predict_fn_verifies_hash_before_import(tmp_path):
    weights = tmp_path / "w.pt"; weights.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="hash mismatch"):
        XA.load_yolo_predict_fn(weights, "0" * 64)
    with pytest.raises(XA.MissingDependencyError):
        XA.load_yolo_predict_fn(tmp_path / "absent.pt", "0" * 64)


# ----------------------------------------------------------------------------- authorisation (frozen test)
def _freeze(root: Path):
    f = root / "w.bin"; f.write_bytes(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()
    freeze = {"model_sha256": sha, "config_hashes": {"a": sha}, "code_revision": "a" * 40, "evaluator_hash": sha,
              "protocol_hash": sha, "class_mapping": {"0": "player"}, "seeds": {"python": 1},
              "frame_coverage_policy": "full clip, stride 1", "files": {"w.bin": sha}}
    approval = {"approver": "lead", "approved_utc": "2026-12-19T00:00:00Z", "freeze_digest": EV.config_digest(freeze),
                "statement": "approved for single final evaluation"}
    return freeze, approval


def test_test_split_rejected_before_reader_invocation():
    calls = []

    def reader():
        calls.append(1)
        return "bytes"
    for freeze, approval in ((None, None), ({}, {}), ({"model_sha256": "0" * 64}, {"approver": "x"})):
        with pytest.raises(EV.TestAccessDenied):
            EV.guarded_read("test", reader, freeze, approval)
    assert calls == []                                         # the mock reader must never run
    assert EV.guarded_read("val", reader) == "bytes" and calls == [1]


def test_yaml_flag_is_not_authorisation(tmp_path):
    import yaml
    cfg = yaml.safe_load((ROOT / "configs/phase3/evaluation.yaml").read_text())
    assert cfg["held_out_enabled"] is False and cfg["freeze_manifest"] is None
    with pytest.raises(EV.TestAccessDenied):
        EV.require_authorization("test", {"held_out_enabled": True}, {"approver": "me"}, artifact_root=tmp_path)


def test_complete_freeze_verified_and_tamper_detected(tmp_path):
    freeze, approval = _freeze(tmp_path)
    assert EV.require_authorization("test", freeze, approval, artifact_root=tmp_path)["frozen"] is True
    (tmp_path / "w.bin").write_bytes(b"changed")                # weights altered after freeze
    with pytest.raises(EV.TestAccessDenied, match="hash mismatch"):
        EV.require_authorization("test", freeze, approval, artifact_root=tmp_path)
    (tmp_path / "w.bin").write_bytes(b"weights")
    bad = dict(approval, freeze_digest="1" * 64)
    with pytest.raises(EV.TestAccessDenied, match="does not match"):
        EV.require_authorization("test", freeze, bad, artifact_root=tmp_path)
    with pytest.raises(EV.TestAccessDenied):
        EV.require_authorization("test", dict(freeze, files={"../escape": freeze["model_sha256"]}),
                                 dict(approval, freeze_digest=EV.config_digest(dict(freeze, files={"../escape": freeze["model_sha256"]}))),
                                 artifact_root=tmp_path)
    with pytest.raises(EV.TestAccessDenied):
        EV.require_authorization("holdout", freeze, approval, artifact_root=tmp_path)


# ----------------------------------------------------------------------------- end-to-end evaluate_run
def _manifest(csv: Path, sha: str, split="synthetic"):
    return {"schema_version": "phase3-1.0", "run_id": "synthetic_eval", "experiment_id": "fixture", "owner": "member4",
            "split": split, "match_ids": ["999001"], "frameset": "fixture3", "frame_indices": [0, 1, 2],
            "model_id": "toy", "tracker_id": None, "config_hashes": {"c": sha}, "input_hashes": {"detections": sha},
            "output_hashes": {"o": sha}, "runtime_scope": "synthetic", "seeds": {"python": 42},
            "environment": {"device": "synthetic"}, "scientific_status": "synthetic", "git_commit": "a" * 40,
            "reproduction_commands": ["pytest tests/phase3/test_member4.py"]}


def test_evaluate_run_end_to_end_and_never_overwrites(tmp_path, cfg):
    root = tmp_path / "art"; root.mkdir()
    shutil.copy(FIX / "detections_sample.csv", root / "d.csv"); shutil.copy(FIX / "detections_sample.meta.json", root / "d.meta.json")
    sha = EV.sha256_file(root / "d.csv")
    registry = {"detections": {"path": "d.csv", "sha256": sha}}
    gt = C.read_table(FIX / "tracks_gt.csv", "tracks")
    out = tmp_path / "run1"
    res = EV.evaluate_run(_manifest(root / "d.csv", sha), {}, out, registry=registry, artifact_root=root,
                          gt_loader=lambda m: gt, evaluator_cfg=cfg)
    assert res["metrics"]["counts"]["tp"] == 7 and res["recomputed"]["passed"]
    assert json.loads((out / "metrics.json").read_text())["metrics"]["metrics"]["ap50"] == 0.8667
    with pytest.raises(FileExistsError):
        EV.evaluate_run(_manifest(root / "d.csv", sha), {}, out, registry=registry, artifact_root=root, gt_loader=lambda m: gt, evaluator_cfg=cfg)
    bad = {"detections": {"path": "d.csv", "sha256": "0" * 64}}
    with pytest.raises(C.ContractError):
        EV.evaluate_run(_manifest(root / "d.csv", sha), {}, tmp_path / "run2", registry=bad, artifact_root=root, gt_loader=lambda m: gt, evaluator_cfg=cfg)


def test_evaluate_run_rejects_test_split_before_any_read(tmp_path, cfg):
    def explode(match):
        raise AssertionError("ground truth reader must not be called")
    m = _manifest(tmp_path / "x.csv", "0" * 64, split="test")
    with pytest.raises((C.ContractError, EV.TestAccessDenied)):
        EV.evaluate_run(m, {}, tmp_path / "r", registry={}, artifact_root=tmp_path, gt_loader=explode, evaluator_cfg=cfg)
    assert not (tmp_path / "r").exists()


def test_historical_phase2_files_preserved():
    pres = json.loads((ROOT / "docs/phase3/preservation.json").read_text(encoding="utf-8"))
    assert pres  # inventory exists; byte-level check is in test_architecture


# ----------------------------------------------------------------------------- registry / ablation / strata / gallery (added after full doc audit)
REGISTRY = json.loads((ROOT / "docs/phase3/experiment_registry.json").read_text(encoding="utf-8"))


def _exp(frames, match="117093", frameset="eval10", split="val"):
    sha = "a" * 64
    return {"schema_version": "phase3-1.0", "run_id": "r", "experiment_id": "D1", "owner": "member1", "split": split,
            "match_ids": [match], "frameset": frameset, "frame_indices": frames, "model_id": "m", "tracker_id": None,
            "config_hashes": {"c": sha}, "input_hashes": {"i": sha}, "output_hashes": {"o": sha}, "runtime_scope": "x",
            "seeds": {"python": 1}, "environment": {"d": "x"}, "scientific_status": "validation", "git_commit": "b" * 40,
            "reproduction_commands": ["x"]}


def test_registry_frame_check_exact_eval10():
    frames = REGISTRY["validation_detection"]["frame_indices"]
    assert len(frames) == 598 and frames[:3] == [0, 10, 20] and frames[-1] == 5970
    assert EV.verify_against_registry(_exp(frames), REGISTRY)["frame_indices_identical"] is True
    for bad in (frames[:-1], frames[1:] + [5980], list(range(598))):
        with pytest.raises(EV.ProtocolMismatch):
            EV.verify_against_registry(_exp(bad), REGISTRY)
    with pytest.raises(EV.ProtocolMismatch):
        EV.verify_against_registry(_exp(frames, match="118575", split="train"), REGISTRY)


def test_manifest_hashes_verified_mismatch_and_unverifiable(tmp_path):
    f = tmp_path / "x.bin"; f.write_bytes(b"abc")
    m = _exp([0]); m["input_hashes"] = {"i": hashlib.sha256(b"abc").hexdigest(), "gone": "b" * 64, "wrong": "c" * 64}
    (tmp_path / "w.bin").write_bytes(b"zzz")
    out = EV.verify_manifest_hashes(m, {"i": f, "wrong": tmp_path / "w.bin"})
    assert "input_hashes.i" in out["verified"] and "input_hashes.wrong" in out["mismatch"]
    assert "input_hashes.gone" in out["unverifiable"]            # never reported as verified


def test_accepted_baseline_and_ablation(gt, cfg):
    a = E.evaluate_detections(FIX / "detections_sample.csv", gt, cfg)
    ok = EV.check_accepted_baseline(a, {"precision": 0.875, "recall": 0.7778})
    assert ok["all_match"]
    assert not EV.check_accepted_baseline(a, {"precision": 0.9})["all_match"]
    b = copy.deepcopy(a); b["metrics"]["recall"] = round(a["metrics"]["recall"] + 0.1, 4); b["method"] = "variant"
    rows = EV.ablation_table([("ref", a), ("variant", b)])
    assert rows[0]["d_recall"] == 0 and rows[1]["d_recall"] == pytest.approx(0.1)
    c = copy.deepcopy(a); c["params"]["score_threshold"] = 0.2
    with pytest.raises(EV.ProtocolMismatch):
        EV.ablation_table([("ref", a), ("bad", c)])
    with pytest.raises(ValueError):
        EV.ablation_table([])


def test_ap_by_size_known_values():
    gt = pd.DataFrame({"frame": [0, 0], "x": [0., 100], "y": [0., 0], "w": [10., 20], "h": [20., 80]})   # small, large
    pred = pd.DataFrame({"frame": [0, 0, 0], "x": [0., 100, 300], "y": [0., 0, 0], "w": [10., 20, 10], "h": [20., 80, 20],
                         "score": [.9, .9, .3]})
    rep = EA.analyse_errors(pred, gt, {"frames": {"start": 0, "stop": 1, "stride": 1}}, {})
    assert rep["ap_by_size"]["0-30"]["ap"] == pytest.approx(1.0)       # the low-score FP ranks after the TP
    assert rep["ap_by_size"]["60+"]["ap"] == pytest.approx(1.0)
    assert rep["ap_by_size"]["45-60"]["ap"] is None                    # no GT: undefined, not 0


def test_plot_strata_and_gallery_write_files(tmp_path):
    pred, gt_ = _frame_tables()
    rep = EA.analyse_errors(pred, gt_, {"frames": {"start": 0, "stop": 3, "stride": 1}, "image_size": [640, 360]}, {})
    assert EA.plot_strata({"toy": rep}, tmp_path / "s.png").stat().st_size > 1000
    img = np.zeros((360, 640, 3), np.uint8)
    cases = [{"kind": k, "frame": 0, "box_xywh": [100, 100, 20, 40], "score": None if k == "fn" else .8, "image": img} for k in ("tp", "fp", "fn")]
    assert XA.render_gallery(cases, tmp_path / "g.png").stat().st_size > 1000
    with pytest.raises(ValueError):
        XA.render_gallery([{"kind": "tp", "box_xywh": [1, 1, 5, 5]}], tmp_path / "h.png")
    with pytest.raises(ValueError):
        XA.render_gallery([], tmp_path / "i.png")


def test_classify_miss_above_threshold_unmatched():
    gt = [10, 10, 20, 40]
    assert XA.classify_miss(_xywh([gt]), np.array([.9]), gt, floor=.05, threshold=.5)["kind"] == "above_threshold_unmatched"


def test_real_scale_fix_input_side_never_upsamples_small_crop():
    """The model binding must not upscale a small crop to imgsz (found when real TP responses were 0)."""
    import inspect
    src = inspect.getsource(XA.load_yolo_predict_fn)
    assert "scale * max(image.shape[:2])" in src and "scale=None" in XA.load_yolo_predict_fn.__doc__


# --- tracking certification from reported numbers ------------------------------------------------
_TRACK_MD = """
| Run | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | FP | FN | IDs | ms/frame* |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T0 reference | 0.4321 | 0.4797 | 0.3903 | 0.4327 | 0.3255 | 172 | 289 | 18,374 | 3,711 | 240 | 2.27 |
| **T1b stricter births** | **0.4854** | 0.5681 | 0.4159 | 0.5107 | 0.5803 | 137 | **276** | **9,332** | 4,380 | 119 | 1.83 |
| T1c combined | 0.4820 | 0.5664 | 0.4112 | **0.5185** | 0.5767 | 138 | 292 | 9,611 | 4,220 | 102 | 1.91 |
"""
_ACCEPTED = {"hota": 0.4321, "deta": 0.4797, "assa": 0.3903, "idf1": 0.4327, "mota": 0.3255, "idsw": 172}


def test_tracking_report_certification_passes_and_detects_tampering():
    from soccertrack.phase3 import evaluation as EV
    rows = EV.parse_tracking_table(_TRACK_MD)
    assert [r["run"].split()[0] for r in rows] == ["T0", "T1b", "T1c"]
    ok = EV.certify_tracking_report(rows, n_gt=33000, accepted_t0=_ACCEPTED, candidates=["T1b_x", "T1c_y"])
    assert ok["all_ok"] and ok["checks"]["selected_by_rule"]["recomputed_selection"].startswith("T1b")
    bad = [dict(r) for r in rows]; bad[1]["fp"] = 5000.0          # break the MOTA identity
    assert not EV.certify_tracking_report(bad, n_gt=33000, accepted_t0=_ACCEPTED, candidates=["T1b_x"])["all_ok"]
    bad0 = [dict(r) for r in rows]; bad0[0]["hota"] = 0.50         # T0 no longer the accepted baseline
    assert not EV.certify_tracking_report(bad0, n_gt=33000, accepted_t0=_ACCEPTED, candidates=["T1b_x"])["all_ok"]


def test_clear_mot_counts_known_cases():
    from soccertrack.phase3 import evaluation as EV
    box = lambda i, x: (i, x, 0.0, 10.0, 20.0)
    gt = {f: [box(1, 0.0 + f), box(2, 100.0)] for f in range(4)}
    perfect = {f: [box(7, 0.0 + f), box(8, 100.0)] for f in range(4)}
    assert EV.clear_mot_counts(gt, perfect, 4) == {"fp": 0, "fn": 0, "idsw": 0, "n_gt": 8, "mota": 1.0}
    swap = {f: [box(7 if f < 2 else 9, 0.0 + f), box(8, 100.0)] for f in range(4)}       # identity of player 1 changes once
    assert EV.clear_mot_counts(gt, swap, 4)["idsw"] == 1
    extra = {f: perfect[f] + [box(50, 500.0)] for f in range(4)}                          # one false box per frame
    miss = {f: perfect[f][:1] for f in range(4)}                                          # second player never found
    assert EV.clear_mot_counts(gt, extra, 4)["fp"] == 4 and EV.clear_mot_counts(gt, miss, 4)["fn"] == 4
