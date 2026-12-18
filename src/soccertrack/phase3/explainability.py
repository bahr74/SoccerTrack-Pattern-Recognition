"""Member 4: detection-specific explainability for YOLO predictions.

Method: **occlusion sensitivity on the actual detection response** (a perturbation method, so no
network layer is involved: ``selected_layer`` is N/A). It needs only a black-box ``predict_fn`` that
returns the detector's boxes/scores, so it explains the *deployed pipeline* (tiling, NMS and all)
rather than a single forward pass, and works with any checkpoint.

Target definition
-----------------
* TP / FP: the target is one actual prediction box. The scalar response is
  ``max(score of any prediction with IoU >= iou_min with the target box)`` (0 if none).
* FN: no accepted prediction exists. The target is the *ground-truth box used as a counterfactual
  proposal*. If a sub-threshold candidate exists (score >= floor) its response can be attributed;
  otherwise the miss is only classified (``classify_miss``) and **no attribution is claimed**.

Heat value of a pixel = mean over occluding patches covering it of ``base_response - occluded_response``
(positive = evidence the detector relied on). Maps are in the coordinates of the analysed crop and
mapped back to the original image with ``crop_to_original``.

Sanity checks (``sanity_checks``): finite / correct shape, deletion test (masking the highest-heat
cells must reduce the response more than masking random cells of equal area) and the fraction of
positive attribution inside the target box compared with that box's area fraction.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

PredictFn = Callable[[np.ndarray], "tuple[np.ndarray, np.ndarray]"]


class MissingDependencyError(RuntimeError):
    """A required runtime component (package, weight file) is absent. Never auto-installed or downloaded."""


# ----------------------------------------------------------------------------- geometry helpers
def iou_xywh(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between one xywh box ``a`` and N xywh boxes ``b`` (top-left origin)."""
    a = np.asarray(a, float).reshape(4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(b) == 0:
        return np.zeros(0)
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[0] + a[2], b[:, 0] + b[:, 2]); y2 = np.minimum(a[1] + a[3], b[:, 1] + b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = a[2] * a[3] + b[:, 2] * b[:, 3] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def crop_to_original(point_xy: Iterable[float], crop_origin: Iterable[float], scale: float = 1.0) -> tuple[float, float]:
    """Crop pixel -> original-image pixel. ``scale`` = crop pixels per original pixel (1 for a plain crop)."""
    px, py = (float(v) for v in point_xy)
    ox, oy = (float(v) for v in crop_origin)
    return (ox + px / scale, oy + py / scale)


def original_to_crop(point_xy: Iterable[float], crop_origin: Iterable[float], scale: float = 1.0) -> tuple[float, float]:
    px, py = (float(v) for v in point_xy)
    ox, oy = (float(v) for v in crop_origin)
    return ((px - ox) * scale, (py - oy) * scale)


def letterbox_to_original(point_xy: Iterable[float], scale: float, pad_xy: Iterable[float]) -> tuple[float, float]:
    """Model-input (letterboxed) pixel -> original pixel: ``(p - pad) / scale``."""
    px, py = (float(v) for v in point_xy)
    dx, dy = (float(v) for v in pad_xy)
    return ((px - dx) / scale, (py - dy) / scale)


def context_crop(image_size: tuple[int, int], box_xywh: Iterable[float], margin: float = 1.0,
                 min_size: int = 96) -> tuple[int, int, int, int]:
    """Integer crop (x0, y0, x1, y1) around ``box`` with ``margin`` x box size of context, clipped to the image."""
    width, height = image_size
    x, y, w, h = (float(v) for v in box_xywh)
    cw, ch = max(w * (1 + 2 * margin), min_size), max(h * (1 + 2 * margin), min_size)
    cx, cy = x + w / 2, y + h / 2
    x0 = int(max(0, np.floor(cx - cw / 2))); y0 = int(max(0, np.floor(cy - ch / 2)))
    x1 = int(min(width, np.ceil(cx + cw / 2))); y1 = int(min(height, np.ceil(cy + ch / 2)))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("target box lies outside the image")
    return x0, y0, x1, y1


# ----------------------------------------------------------------------------- detector response
def target_response(boxes: np.ndarray, scores: np.ndarray, target_xywh: Iterable[float], iou_min: float) -> float:
    """Best score among predictions overlapping the target by IoU >= iou_min (0.0 when none)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    scores = np.asarray(scores, float).reshape(-1)
    if len(boxes) == 0:
        return 0.0
    keep = iou_xywh(np.asarray(list(target_xywh), float), boxes) >= iou_min
    return float(scores[keep].max()) if keep.any() else 0.0


def classify_miss(boxes: np.ndarray, scores: np.ndarray, gt_xywh: Iterable[float], *, floor: float,
                  threshold: float, iou_min: float = 0.5) -> dict[str, Any]:
    """Describe *why* a GT player is a false negative without claiming any attribution.

    ``below_threshold``: a candidate with score in [floor, threshold) overlaps the GT (a calibration miss). ``above_threshold_unmatched``: a candidate >= threshold overlaps it but the one-to-one matcher gave that box to another player (crowding).
    ``localisation``: only candidates with 0.1 <= IoU < iou_min exist.  ``no_candidate``: nothing overlaps.
    """
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    scores = np.asarray(scores, float).reshape(-1)
    ious = iou_xywh(np.asarray(list(gt_xywh), float), boxes)
    ok = (ious >= iou_min) & (scores >= floor)
    if ok.any():
        best = float(scores[ok].max())
        kind = "above_threshold_unmatched" if best >= threshold else "below_threshold"
        return {"kind": kind, "best_score": best, "best_iou": float(ious[ok][scores[ok].argmax()])}
    loose = (ious >= 0.1) & (scores >= floor)
    if loose.any():
        return {"kind": "localisation", "best_score": float(scores[loose].max()), "best_iou": float(ious[loose].max())}
    return {"kind": "no_candidate", "best_score": None, "best_iou": None}


# ----------------------------------------------------------------------------- occlusion sensitivity
def occlusion_sensitivity(predict_fn: PredictFn, image: np.ndarray, target_xywh: Iterable[float], *,
                          patch: int = 16, stride: int = 8, fill: float | str = "mean",
                          iou_min: float = 0.5) -> dict[str, Any]:
    """Sliding-patch occlusion map of the target response on ``image`` (H, W, 3 uint8/float).

    Returns ``{"heat": (H, W) float64, "base_response": float, "n_evaluations": int, ...}``. Cost is
    ``ceil((H-patch)/stride+1) * ceil((W-patch)/stride+1)`` predictor calls: pass a context crop, not the frame.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be (H, W, 3)")
    if patch <= 0 or stride <= 0:
        raise ValueError("patch and stride must be positive")
    height, width = image.shape[:2]
    target = tuple(float(v) for v in target_xywh)
    fill_value = image.reshape(-1, 3).mean(axis=0) if fill == "mean" else float(fill)

    base = target_response(*predict_fn(image), target, iou_min)
    ys = list(range(0, max(height - patch, 0) + 1, stride))
    xs = list(range(0, max(width - patch, 0) + 1, stride))
    if ys[-1] + patch < height: ys.append(max(height - patch, 0))
    if xs[-1] + patch < width: xs.append(max(width - patch, 0))
    total = np.zeros((height, width)); count = np.zeros((height, width))
    for y in ys:
        for x in xs:
            occluded = image.copy()
            occluded[y:y + patch, x:x + patch] = fill_value
            drop = base - target_response(*predict_fn(occluded), target, iou_min)
            total[y:y + patch, x:x + patch] += drop
            count[y:y + patch, x:x + patch] += 1
    heat = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return {"heat": heat, "base_response": float(base), "n_evaluations": len(ys) * len(xs) + 1,
            "patch": int(patch), "stride": int(stride), "fill": "mean" if fill == "mean" else float(fill)}


def _mask_response(predict_fn: PredictFn, image: np.ndarray, mask: np.ndarray, target, iou_min: float,
                   fill_value) -> float:
    occluded = image.copy()
    occluded[mask] = fill_value
    return target_response(*predict_fn(occluded), target, iou_min)


def sanity_checks(predict_fn: PredictFn, image: np.ndarray, heat: np.ndarray, target_xywh: Iterable[float], *,
                  base_response: float, iou_min: float = 0.5, area_fraction: float = 0.1,
                  random_trials: int = 5, seed: int = 0) -> dict[str, Any]:
    """Deletion test + in-box mass check. A map that fails these is reported, never silently shown."""
    image = np.asarray(image)
    target = tuple(float(v) for v in target_xywh)
    out: dict[str, Any] = {"finite": bool(np.isfinite(heat).all()), "shape_ok": heat.shape == image.shape[:2]}
    if not (out["finite"] and out["shape_ok"]) or base_response <= 0:
        out.update(deletion_top=None, deletion_random_mean=None, deletion_passed=None,
                   in_box_mass=None, box_area_fraction=None, in_box_passed=None,
                   note="response is zero or map invalid: perturbation checks undefined")
        return out
    n = max(1, int(round(area_fraction * heat.size)))
    fill_value = image.reshape(-1, 3).mean(axis=0)
    top = np.zeros(heat.size, bool); top[np.argsort(-heat.ravel(), kind="stable")[:n]] = True
    resp_top = _mask_response(predict_fn, image, top.reshape(heat.shape), target, iou_min, fill_value)
    rng = np.random.default_rng(seed)
    drops_rand = []
    for _ in range(random_trials):
        m = np.zeros(heat.size, bool); m[rng.choice(heat.size, n, replace=False)] = True
        drops_rand.append(base_response - _mask_response(predict_fn, image, m.reshape(heat.shape), target, iou_min, fill_value))
    drop_top = base_response - resp_top
    out.update(deletion_top=float(drop_top), deletion_random_mean=float(np.mean(drops_rand)),
               deletion_passed=bool(drop_top > np.mean(drops_rand)), deletion_area_fraction=float(area_fraction))
    x, y, w, h = target
    box = np.zeros(heat.shape, bool)
    box[max(int(y), 0):max(int(np.ceil(y + h)), 0), max(int(x), 0):max(int(np.ceil(x + w)), 0)] = True
    pos = np.clip(heat, 0, None)
    out["box_area_fraction"] = float(box.mean())
    out["in_box_mass"] = float(pos[box].sum() / pos.sum()) if pos.sum() > 0 else None
    out["in_box_passed"] = None if out["in_box_mass"] is None else bool(out["in_box_mass"] > out["box_area_fraction"])
    return out


def explain_detection(frame_rgb: Any, target: dict, model_manifest: dict, config: dict) -> dict:
    """Explain one actual detection (or a counterfactual FN target) with full provenance.

    ``target``: ``{"kind": "tp"|"fp"|"fn", "box_xywh": [x, y, w, h], "frame": int, "score": float|None}``.
    ``config`` must carry ``predict_fn`` (callable on a crop in original-pixel scale; the caller binds
    checkpoint, tiling and thresholds) plus optional ``xai`` settings. ``model_manifest`` is recorded verbatim
    (checkpoint hash etc.). Raises ValueError for malformed targets; never returns placeholder maps.
    """
    if frame_rgb is None:
        raise ValueError("frame_rgb is required")
    predict_fn = config.get("predict_fn")
    if not callable(predict_fn):
        raise ValueError("config['predict_fn'] must be a callable returning (boxes_xywh, scores)")
    kind = target.get("kind")
    if kind not in ("tp", "fp", "fn"):
        raise ValueError("target.kind must be 'tp', 'fp' or 'fn'")
    box = [float(v) for v in target["box_xywh"]]
    if len(box) != 4 or not np.isfinite(box).all() or box[2] <= 0 or box[3] <= 0:
        raise ValueError("target.box_xywh must be a finite positive xywh box")
    frame = np.asarray(frame_rgb)
    xai = config.get("xai", {})
    patch, stride = int(xai.get("patch", 16)), int(xai.get("stride", 8))
    iou_min = float(xai.get("iou_min_fn" if kind == "fn" else "iou_min", 0.3 if kind == "fn" else 0.5))
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = context_crop((width, height), box, float(xai.get("context_margin", 1.0)))
    crop = frame[y0:y1, x0:x1]
    crop_box = [box[0] - x0, box[1] - y0, box[2], box[3]]
    started = time.perf_counter()
    result = occlusion_sensitivity(predict_fn, crop, crop_box, patch=patch, stride=stride,
                                   fill=xai.get("fill", "mean"), iou_min=iou_min)
    base = result["base_response"]
    record = {
        "method": "detection_occlusion_sensitivity", "selected_layer": None,
        "target": {"kind": kind, "frame": target.get("frame"), "box_xywh": box, "score": target.get("score"),
                   "response_definition": f"max score of predictions with IoU>={iou_min} to the target box",
                   "counterfactual": kind == "fn"},
        "checkpoint": {"model_id": model_manifest.get("model_id"), "sha256": model_manifest.get("checkpoint_sha256")},
        "preprocessing": xai.get("preprocessing", "predict_fn-defined; recorded by caller"),
        "alignment": {"crop_origin_xy": [x0, y0], "crop_size_wh": [x1 - x0, y1 - y0], "scale": 1.0,
                      "maps_to": "original image pixels via crop_to_original"},
        "base_response": base, "patch": patch, "stride": stride, "n_evaluations": result["n_evaluations"],
        "heat": result["heat"], "crop_box_xywh": crop_box, "runtime_seconds": time.perf_counter() - started,
    }
    if base <= 0:
        record["attribution_claimed"] = False
        record["sanity"] = sanity_checks(predict_fn, crop, result["heat"], crop_box, base_response=base, iou_min=iou_min)
        record["limitation"] = "no detector response for the target: perturbation cannot attribute a missing prediction"
        return record
    record["attribution_claimed"] = True
    record["sanity"] = sanity_checks(predict_fn, crop, result["heat"], crop_box, base_response=base, iou_min=iou_min,
                                     seed=int(xai.get("seed", 0)))
    return record


# ----------------------------------------------------------------------------- real model binding (lazy)
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def load_yolo_predict_fn(checkpoint: Path, expected_sha256: str, *, imgsz: int = 960, conf: float = 0.05,
                         iou: float = 0.5, device: str | None = None, scale: float | None = 0.75) -> PredictFn:
    """Bind a verified YOLO checkpoint to a ``predict_fn``. Verifies the hash BEFORE unpickling.

    Single-pass inference on the supplied crop (RGB array); it is *not* the tiled production pipeline, a
    difference that must be stated wherever the maps are shown.  ``scale`` keeps players at the training scale
    (tiles were resized by imgsz/tile width = 0.75): the network input side is ``ceil(scale*max(H, W)/32)*32``
    so a small crop is NOT up-sampled to ``imgsz`` (that inflates players ~4x and the detector stops firing).
    ``scale=None`` uses the fixed ``imgsz``. Lazy import: absence of ``ultralytics``
    is reported as ``MissingDependencyError`` (we never install it).
    """
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise MissingDependencyError(f"checkpoint not found: {checkpoint}")
    actual = sha256_file(checkpoint)
    if actual != expected_sha256:
        raise ValueError(f"checkpoint hash mismatch: expected {expected_sha256}, got {actual}")
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise MissingDependencyError("ultralytics is not installed in this environment (install needs approval)") from exc
    model = YOLO(str(checkpoint))

    def predict(image: np.ndarray):
        side = imgsz if scale is None else max(32, int(np.ceil(scale * max(image.shape[:2]) / 32.0)) * 32)
        res = model.predict(np.ascontiguousarray(image[:, :, ::-1]), imgsz=side, conf=conf, iou=iou,
                            device=device, verbose=False)[0]  # ultralytics treats ndarray input as BGR
        xyxy = res.boxes.xyxy.cpu().numpy().astype(float)
        scores = res.boxes.conf.cpu().numpy().astype(float)
        wh = np.stack([xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], 1) if len(xyxy) else np.zeros((0, 4))
        return wh, scores

    return predict


def select_representative_cases(errors: dict[str, list[dict]], max_cases: int = 6) -> list[dict]:
    """Deterministic, bounded selection: highest-score TP, highest-score FP, then missed players, round-robin.

    ``errors`` maps ``tp``/``fp``/``fn`` to lists of dicts (``score`` optional, ``frame``, ``box_xywh``).
    Ordering is by (-score, frame, x, y) so the selection is reproducible; nothing is cherry-picked by eye.
    """
    def key(item):
        return (-(item.get("score") or 0.0), item.get("frame", 0), item["box_xywh"][0], item["box_xywh"][1])
    pools = {k: sorted(errors.get(k, []), key=key) for k in ("tp", "fp", "fn")}
    chosen: list[dict] = []
    while len(chosen) < max_cases and any(pools.values()):
        for kind in ("tp", "fp", "fn"):
            if pools[kind] and len(chosen) < max_cases:
                chosen.append({**pools[kind].pop(0), "kind": kind})
    return chosen


# ----------------------------------------------------------------------------- visual evidence
def render_overlay(record: dict, frame_rgb: np.ndarray, path: Path, *, title: str | None = None) -> Path:
    """Save original crop | heat overlay | heat only, aligned in original-image pixel coordinates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0, y0 = record["alignment"]["crop_origin_xy"]
    w, h = record["alignment"]["crop_size_wh"]
    crop = np.asarray(frame_rgb)[y0:y0 + h, x0:x0 + w]
    heat = record["heat"]
    vmax = max(float(np.abs(heat).max()), 1e-9)
    bx, by, bw, bh = record["target"]["box_xywh"]
    extent = (x0, x0 + w, y0 + h, y0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax in axes:
        ax.add_patch(plt.Rectangle((bx, by), bw, bh, fill=False, edgecolor="lime", lw=1.6,
                                   linestyle="--" if record["target"]["kind"] == "fn" else "-"))
        ax.set_xlabel("original image x (px)"); ax.set_ylabel("original image y (px)")
    axes[0].imshow(crop, extent=extent); axes[0].set_title("Original crop")
    axes[1].imshow(crop, extent=extent)
    im = axes[1].imshow(heat, extent=extent, cmap="inferno", alpha=.6, vmin=0, vmax=vmax); axes[1].set_title("Occlusion sensitivity overlay")
    axes[2].imshow(heat, extent=extent, cmap="RdBu_r", vmin=-vmax, vmax=vmax); axes[2].set_title("Response drop (red = evidence)")
    fig.colorbar(im, ax=axes, shrink=.8, label="score drop when occluded")
    s = record.get("sanity", {})
    fig.suptitle(title or f"{record['target']['kind'].upper()} frame {record['target'].get('frame')}  base response {record['base_response']:.3f}  "
                 f"deletion test {'pass' if s.get('deletion_passed') else 'fail/NA'}  in-box mass {s.get('in_box_mass') if s.get('in_box_mass') is None else round(s['in_box_mass'], 2)}", fontsize=9)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
    return path


def render_gallery(cases: list[dict], path: Path, *, columns: int = 3, pad: float = 1.0) -> Path:
    """TP/FP/FN gallery. Each case: ``{"kind", "frame", "box_xywh", "score", "image": RGB array of the full frame}``.

    Crops a context window around the box, draws the target (solid = prediction, dashed = missed ground truth)
    and labels kind/frame/score. Nothing is invented: cases without an image are rejected."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not cases:
        raise ValueError("no cases to render")
    rows = int(np.ceil(len(cases) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.6 * columns, 3.4 * rows), squeeze=False)
    colour = {"tp": "lime", "fp": "red", "fn": "yellow"}
    for ax in axes.ravel():
        ax.axis("off")
    for ax, case in zip(axes.ravel(), cases):
        image = case.get("image")
        if image is None:
            raise ValueError("every gallery case needs its source image")
        h, w = np.asarray(image).shape[:2]
        x0, y0, x1, y1 = context_crop((w, h), case["box_xywh"], pad)
        ax.imshow(np.asarray(image)[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
        bx, by, bw, bh = case["box_xywh"]
        ax.add_patch(plt.Rectangle((bx, by), bw, bh, fill=False, edgecolor=colour[case["kind"]], lw=1.6,
                                   linestyle="--" if case["kind"] == "fn" else "-"))
        score = case.get("score")
        ax.set_title(f"{case['kind'].upper()}  frame {case.get('frame')}" + ("" if score is None else f"  score {score:.2f}"), fontsize=8)
        ax.axis("on"); ax.tick_params(labelsize=6)
    fig.suptitle("Detection error gallery (green = TP, red = FP, dashed yellow = missed GT); axes are original pixels", fontsize=9)
    fig.tight_layout()
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130); plt.close(fig)
    return path
