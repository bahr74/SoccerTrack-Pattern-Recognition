"""Member 4: stratified detection error analysis built on the canonical matcher.

Matching is ``soccertrack.metrics.match_frame`` (greedy by descending score, one-to-one) exactly as in
``soccertrack.evaluate``; no alternative matcher exists here. Visibility/occlusion labels do not exist in
the data, so stratification uses **declared proxies**: GT box height (size), image region (grid cell of the
GT/prediction centre) and *crowding* = highest IoU of a GT box with any other GT box in the same frame
(overlap proxy) plus the number of other GT centres within one box-height. Undefined cells are ``None``.

False-positive taxonomy (each FP gets exactly one label, in this priority order):
``duplicate``      IoU >= iou with a GT box that another prediction already matched;
``localisation``   0.1 <= best IoU < iou with some GT box;
``background``     best IoU < 0.1 (includes unannotated people: the MOT labels cover players only).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from soccertrack import metrics as M

_BOX = ["x", "y", "w", "h"]
DEFAULTS = {"iou": 0.5, "threshold": 0.5, "height_bins_px": [0, 30, 45, 60, 100000],
            "crowding_iou_bins": [0.0, 0.1, 0.3, 1.01], "grid": [3, 3], "image_size": None}


def _rate(num: int, den: int) -> float | None:
    return None if den == 0 else float(num) / float(den)


def _bin_label(edges: list[float], i: int) -> str:
    last = i == len(edges) - 2
    return f"{edges[i]:g}+" if last and edges[i + 1] >= 1e4 else f"{edges[i]:g}-{edges[i + 1]:g}"


def crowding_proxy(gt_boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(max IoU with another GT box, count of other GT centres within one own box-height) per GT box."""
    gt = np.asarray(gt_boxes, float).reshape(-1, 4)
    if len(gt) == 0:
        return np.zeros(0), np.zeros(0, int)
    ious = M.iou_matrix(gt, gt).copy()
    np.fill_diagonal(ious, 0.0)
    centres = gt[:, :2] + gt[:, 2:] / 2
    dist = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    np.fill_diagonal(dist, np.inf)
    return ious.max(axis=1), (dist <= gt[:, 3:4]).sum(axis=1)


def _region(cx: np.ndarray, cy: np.ndarray, size: tuple[int, int], grid: tuple[int, int]) -> np.ndarray:
    cols, rows = grid
    col = np.clip((cx / size[0] * cols).astype(int), 0, cols - 1)
    row = np.clip((cy / size[1] * rows).astype(int), 0, rows - 1)
    return row * cols + col


def match_records(predictions: pd.DataFrame, ground_truth: pd.DataFrame, frames: list[int], *, iou: float,
                  threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-prediction and per-GT records over ``frames`` at the operating threshold.

    Prediction rows: frame, box, score, outcome in {tp, fp}, fp_kind, best_iou, gt_index.
    GT rows: frame, box, found, crowding_iou, neighbours.
    """
    kept = predictions.loc[predictions["score"] >= threshold]
    pred_by = dict(tuple(kept.groupby("frame")))
    gt_by = dict(tuple(ground_truth.groupby("frame")))
    prows, grows = [], []
    for frame in frames:
        p, g = pred_by.get(frame), gt_by.get(frame)
        pb = p[_BOX].to_numpy(float) if p is not None else np.zeros((0, 4))
        ps = p["score"].to_numpy(float) if p is not None else np.zeros(0)
        gb = g[_BOX].to_numpy(float) if g is not None else np.zeros((0, 4))
        res = M.match_frame(gb, pb, ps, iou)
        ious = M.iou_matrix(pb, gb) if len(pb) and len(gb) else np.zeros((len(pb), len(gb)))
        best = ious.max(axis=1) if ious.size else np.zeros(len(pb))
        crowd_iou, neigh = crowding_proxy(gb)
        for i in range(len(pb)):
            if res["tp_flags"][i]:
                kind = None
            elif best[i] >= iou:
                kind = "duplicate"
            elif best[i] >= 0.1:
                kind = "localisation"
            else:
                kind = "background"
            prows.append((frame, *pb[i], ps[i], "tp" if res["tp_flags"][i] else "fp", kind, float(best[i]),
                          int(res["matched_gt"][i])))
        for j in range(len(gb)):
            grows.append((frame, *gb[j], bool(res["gt_matched"][j]), float(crowd_iou[j]), int(neigh[j])))
    pdf = pd.DataFrame(prows, columns=["frame", *_BOX, "score", "outcome", "fp_kind", "best_iou", "gt_index"])
    gdf = pd.DataFrame(grows, columns=["frame", *_BOX, "found", "crowding_iou", "neighbours"])
    return pdf, gdf


def analyse_errors(predictions: Any, ground_truth: Any, metadata: dict, config: dict) -> dict:
    """Stratified TP/FP/FN analysis for one match/frameset.

    ``metadata`` must give ``frames`` ({start, stop, stride}) and may give ``image_size`` [W, H]. ``config``
    overrides ``DEFAULTS``. Returns counts with denominators; undefined rates are ``None``. Frames in the
    frameset without predictions are processed (they contribute FNs), as the protocol requires.
    """
    if not isinstance(predictions, pd.DataFrame) or not isinstance(ground_truth, pd.DataFrame):
        raise TypeError("predictions and ground_truth must be pandas DataFrames in canonical column layout")
    for name, table, cols in (("predictions", predictions, ("frame", *_BOX, "score")),
                              ("ground_truth", ground_truth, ("frame", *_BOX))):
        missing = [c for c in cols if c not in table.columns]
        if missing:
            raise ValueError(f"{name} missing columns {missing}")
    cfg = {**DEFAULTS, **{k: v for k, v in config.items() if k in DEFAULTS}}
    f = metadata["frames"]
    frames = list(range(f["start"], f["stop"], f["stride"]))
    gt = ground_truth.loc[ground_truth["frame"].isin(frames)]
    pr = predictions.loc[predictions["frame"].isin(frames)]
    iou, thr = float(cfg["iou"]), float(cfg["threshold"])
    pdf, gdf = match_records(pr, gt, frames, iou=iou, threshold=thr)

    tp = int((pdf["outcome"] == "tp").sum()) if len(pdf) else 0
    fp = int((pdf["outcome"] == "fp").sum()) if len(pdf) else 0
    fn = int((~gdf["found"]).sum()) if len(gdf) else 0
    p, r, f1 = (M.precision_recall_f1(tp, fp, fn)) if (tp + fp + fn) else (None, None, None)
    out: dict[str, Any] = {
        "protocol": {"iou": iou, "threshold": thr, "matching": "greedy_by_score (soccertrack.metrics.match_frame)",
                     "frames": dict(f), "n_frames": len(frames)},
        "counts": {"gt": int(len(gdf)), "pred_above_threshold": int(len(pdf)), "tp": tp, "fp": fp, "fn": fn},
        "metrics": {"precision": None if p is None else float(p), "recall": _rate(tp, tp + fn), "f1": None if f1 is None else float(f1)},
    }
    kinds = pdf.loc[pdf["outcome"] == "fp", "fp_kind"].value_counts().to_dict() if len(pdf) else {}
    out["fp_taxonomy"] = {k: int(kinds.get(k, 0)) for k in ("duplicate", "localisation", "background")}
    out["fp_taxonomy_share"] = {k: _rate(v, fp) for k, v in out["fp_taxonomy"].items()}

    edges = [float(b) for b in cfg["height_bins_px"]]
    sizes = np.digitize(gdf["h"].to_numpy(), edges[1:-1], right=True) if len(gdf) else np.zeros(0, int)
    out["by_size"] = {_bin_label(edges, i): {"gt": int((sizes == i).sum()), "fn": int((~gdf["found"].to_numpy()[sizes == i]).sum()),
                                             "recall": _rate(int(gdf["found"].to_numpy()[sizes == i].sum()), int((sizes == i).sum()))}
                      for i in range(len(edges) - 1)}
    psizes = np.digitize(pdf["h"].to_numpy(), edges[1:-1], right=True) if len(pdf) else np.zeros(0, int)
    for i in range(len(edges) - 1):
        sel = (psizes == i) if len(pdf) else np.zeros(0, bool)
        n_fp = int(((pdf["outcome"].to_numpy() == "fp") & sel).sum()) if len(pdf) else 0
        out["by_size"][_bin_label(edges, i)].update(pred=int(sel.sum()), fp=n_fp, precision=_rate(int(sel.sum()) - n_fp, int(sel.sum())))

    cb = [float(b) for b in cfg["crowding_iou_bins"]]
    if len(gdf):
        idx = np.digitize(gdf["crowding_iou"].to_numpy(), cb[1:-1], right=False)
        out["by_crowding_iou"] = {f"{cb[i]:g}-{min(cb[i + 1], 1.0):g}": {
            "gt": int((idx == i).sum()), "fn": int((~gdf["found"].to_numpy()[idx == i]).sum()),
            "recall": _rate(int(gdf["found"].to_numpy()[idx == i].sum()), int((idx == i).sum()))} for i in range(len(cb) - 1)}
        nb = np.minimum(gdf["neighbours"].to_numpy(), 3)
        out["by_neighbours_within_1_height"] = {("3+" if k == 3 else str(k)): {
            "gt": int((nb == k).sum()), "recall": _rate(int(gdf["found"].to_numpy()[nb == k].sum()), int((nb == k).sum()))} for k in range(4)}
    else:
        out["by_crowding_iou"], out["by_neighbours_within_1_height"] = {}, {}

    size = metadata.get("image_size") or cfg.get("image_size")
    if size is not None and len(gdf):
        grid = tuple(cfg["grid"])
        gr = _region((gdf["x"] + gdf["w"] / 2).to_numpy(), (gdf["y"] + gdf["h"] / 2).to_numpy(), tuple(size), grid)
        cells = {}
        for cell in range(grid[0] * grid[1]):
            m = gr == cell
            cells[f"row{cell // grid[0]}_col{cell % grid[0]}"] = {
                "gt": int(m.sum()), "recall": _rate(int(gdf["found"].to_numpy()[m].sum()), int(m.sum()))}
        if len(pdf):
            pr_cell = _region((pdf["x"] + pdf["w"] / 2).to_numpy(), (pdf["y"] + pdf["h"] / 2).to_numpy(), tuple(size), grid)
            for cell in range(grid[0] * grid[1]):
                m = pr_cell == cell
                n_fp = int(((pdf["outcome"].to_numpy() == "fp") & m).sum())
                cells[f"row{cell // grid[0]}_col{cell % grid[0]}"].update(fp=n_fp, pred=int(m.sum()))
        out["by_region"] = {"grid_cols_rows": list(grid), "cells": cells}
    else:
        out["by_region"] = None

    out["ap_by_size"] = _ap_by_size(predictions.loc[predictions["frame"].isin(frames)], gt, frames, edges, iou)
    out["records"] = {"predictions": pdf, "ground_truth": gdf}
    return out


def _ap_by_size(pred_all: pd.DataFrame, gt: pd.DataFrame, frames: list[int], edges: list[float], iou: float) -> dict[str, Any]:
    """Per-size-stratum AP at ``iou`` using the canonical all-point AP over ALL detections (>= floor).

    Within a stratum only GT of that height and predictions of that predicted height are kept (a prediction is
    assigned to the stratum of its own height, the only information available without GT).  Undefined (no GT) -> None.
    This is a stratified approximation, not the official AP; it is for ranking weaknesses, not for reporting."""
    out = {}
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        g = gt.loc[(gt["h"] > lo) & (gt["h"] <= hi)]
        p = pred_all.loc[(pred_all["h"] > lo) & (pred_all["h"] <= hi)]
        flags, scores = [], []
        g_by, p_by = dict(tuple(g.groupby("frame"))), dict(tuple(p.groupby("frame")))
        for f in frames:
            pf, gf = p_by.get(f), g_by.get(f)
            if pf is None:
                continue
            pb = pf[_BOX].to_numpy(float); ps = pf["score"].to_numpy(float)
            gb = gf[_BOX].to_numpy(float) if gf is not None else np.zeros((0, 4))
            flags.append(M.match_frame(gb, pb, ps, iou)["tp_flags"]); scores.append(ps)
        ap, _ = M.average_precision(np.concatenate(flags) if flags else np.zeros(0, bool),
                                    np.concatenate(scores) if scores else np.zeros(0), len(g))
        out[_bin_label(edges, i)] = {"gt": int(len(g)), "pred": int(len(p)), "ap": None if ap is None else float(ap), "iou": iou}
    return out


def plot_strata(reports: dict[str, dict], path, *, title: str = "Recall by player size") -> Any:
    """Grouped bar chart of per-size recall (and region heat-grid when available) for one or more labelled reports."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = list(next(iter(reports.values()))["by_size"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    n = len(reports); width = 0.8 / n
    for k, (name, rep) in enumerate(reports.items()):
        vals = [rep["by_size"][l]["recall"] for l in labels]
        axes[0].bar([i + (k - (n - 1) / 2) * width for i in range(len(labels))], [0 if v is None else v for v in vals], width, label=name)
        for i, l in enumerate(labels):
            axes[0].text(i + (k - (n - 1) / 2) * width, (vals[i] or 0) + .01, f"n={rep['by_size'][l]['gt']}", ha="center", fontsize=6)
    axes[0].set(xticks=range(len(labels)), xticklabels=[f"{l} px" for l in labels], ylim=(0, 1.1), ylabel="Recall (IoU 0.5)",
                xlabel="GT box height (pixels)", title=title); axes[0].legend(); axes[0].grid(axis="y", alpha=.3)
    rep = next(iter(reports.values())); reg = rep.get("by_region")
    if reg:
        cols, rows = reg["grid_cols_rows"]
        grid = np.full((rows, cols), np.nan)
        for key, cell in reg["cells"].items():
            r, c = int(key[3]), int(key.split("col")[1])
            grid[r, c] = np.nan if cell["recall"] is None else cell["recall"]
        im = axes[1].imshow(grid, vmin=0, vmax=1, cmap="viridis")
        for r in range(rows):
            for c in range(cols):
                axes[1].text(c, r, "n/a" if np.isnan(grid[r, c]) else f"{grid[r, c]:.2f}", ha="center", va="center", color="w", fontsize=8)
        axes[1].set(title=f"Recall by image region ({next(iter(reports))})", xlabel="image column (left to right)", ylabel="image row (top to bottom)")
        fig.colorbar(im, ax=axes[1], label="recall")
    else:
        axes[1].axis("off"); axes[1].text(.5, .5, "no image size supplied:\nregion grid undefined", ha="center")
    fig.tight_layout(); path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=140); plt.close(fig)
    return path


def serialisable(report: dict) -> dict:
    """Drop the DataFrame records so the report can be written as JSON."""
    return {k: v for k, v in report.items() if k != "records"}
