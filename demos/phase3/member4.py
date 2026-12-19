"""Member 4 demonstration on SYNTHETIC data only (toy detector, hand-built frame).

Shows the occlusion-sensitivity pipeline end to end: explanation of a TP, an FP-like background target and a
counterfactual FN, with the sanity checks. It is a mechanism demonstration, NOT a scientific result about YOLO.
Real YOLO explanations require scripts/phase3/run_explainability.py once its blockers are cleared.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from soccertrack.phase3 import explainability as XA  # noqa: E402


def toy_scene(size=(240, 160), players=((40, 40, 20, 40), (150, 80, 20, 40))):
    img = np.full((size[1], size[0], 3), 140, np.uint8)
    for x, y, w, h in players:
        img[y:y + h, x:x + w] = 20
    return img


def make_detector(players):
    """Detects dark blobs; score grows with visible blob area (translation-equivariant, like a real detector)."""
    area = float(players[0][2] * players[0][3])

    def predict(image):
        dark = np.asarray(image).astype(float).mean(axis=2) < 80
        from scipy import ndimage
        labels, n = ndimage.label(dark)
        boxes, scores = [], []
        for i in range(1, n + 1):
            ys, xs = np.nonzero(labels == i)
            if len(xs) >= 0.2 * area:
                boxes.append([xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1])
                scores.append(0.95 * min(1.0, len(xs) / area))
        return (np.array(boxes, float).reshape(-1, 4), np.array(scores))
    return predict


def main(output: Path) -> None:
    players = ((40, 40, 20, 40), (150, 80, 20, 40))
    frame, predict = toy_scene(players=players), make_detector(players)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"model_id": "toy_synthetic_detector", "checkpoint_sha256": None}
    cases = [{"kind": "tp", "box_xywh": list(players[0]), "frame": 0, "score": 0.95},
             {"kind": "fn", "box_xywh": [90, 100, 20, 40], "frame": 0, "score": None}]  # nobody there: no response
    summary = []
    for i, case in enumerate(cases):
        rec = XA.explain_detection(frame, case, manifest, {"predict_fn": predict, "xai": {"patch": 12, "stride": 6, "context_margin": 1.5}})
        fig = XA.render_overlay(rec, frame, output / f"synthetic_case{i}_{case['kind']}.png", title=f"SYNTHETIC toy detector - {case['kind'].upper()}  base response {rec['base_response']:.2f}")
        summary.append({"kind": case["kind"], "base_response": rec["base_response"], "attribution_claimed": rec["attribution_claimed"],
                        "sanity": rec["sanity"], "figure": fig.name})
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--output", required=True)
    main(Path(ap.parse_args().output))
