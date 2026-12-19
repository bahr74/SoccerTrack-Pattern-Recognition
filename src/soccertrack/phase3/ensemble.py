"""Deterministic, single-class weighted box fusion in original-frame xywh."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from soccertrack.contracts import DETECTION_COLUMNS, validate_detections


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    area_a = np.maximum(0.0, a[2:] - a[:2]).prod()
    area_b = np.maximum(0.0, b[2:] - b[:2]).prod()
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def fuse_detections(sources: list, config: dict) -> pd.DataFrame:
    """Fuse compatible source tables using score-weighted coordinates.

    Each source is ``{model_id, class_mapping, detections, coverage, weight}``.
    All sources must declare the same semantic class and exact frame coverage.
    Scores are treated as uncalibrated input weights; fused confidence is the
    arithmetic mean of matched source scores (model weights affect coordinates
    only). Boxes unmatched by other models remain in the result unchanged.
    """
    if not isinstance(sources, list) or not isinstance(config, dict):
        raise TypeError('sources must be a list and config a mapping')
    columns = list(DETECTION_COLUMNS)
    expected_models = config.get('model_ids', [])
    if not isinstance(expected_models, list) or len(set(expected_models)) != len(expected_models):
        raise ValueError('configured model_ids must be a unique list')
    if not sources:
        if expected_models:
            raise ValueError('configured ensemble source is missing; refusing partial fusion')
        return pd.DataFrame(columns=columns).astype({'frame': 'int64', 'x': 'float64', 'y': 'float64', 'w': 'float64', 'h': 'float64', 'score': 'float64'})
    threshold = float(config.get('iou_threshold', 0.55))
    if not 0.0 <= threshold <= 1.0:
        raise ValueError('iou_threshold must be in [0,1]')
    semantics = set()
    coverages = []
    normalized = []
    for source in sources:
        if not isinstance(source, dict) or not isinstance(source.get('detections'), pd.DataFrame):
            raise ValueError('each source needs model_id, class_mapping, detections DataFrame and coverage')
        mapping = source.get('class_mapping')
        if not isinstance(mapping, dict) or mapping.get('0') not in ('player', 'person'):
            raise ValueError('source class 0 must be explicitly mapped to player or person')
        semantics.add(mapping['0'])
        table = source['detections'].loc[:, columns].copy()
        validate_detections(table)
        if not table.empty and (table.score < 0.05).any():
            raise ValueError('ensemble inputs must honor the canonical source floor of .05')
        coverage = source.get('coverage')
        if not isinstance(coverage, (list, tuple)) or not coverage:
            raise ValueError('each source must declare nonempty frame coverage, including empty frames')
        coverage = tuple(int(frame) for frame in coverage)
        if list(coverage) != sorted(set(coverage)) or any(frame < 0 for frame in coverage):
            raise ValueError('coverage must be sorted unique nonnegative frame indices')
        if not set(table.frame.astype(int)) <= set(coverage):
            raise ValueError('source detections contain frames outside declared coverage')
        weight = float(source.get('weight', 1.0))
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError('source weight must be finite and positive')
        coverages.append(coverage)
        normalized.append((str(source['model_id']), table, weight))
    actual_models = [item[0] for item in normalized]
    if len(set(actual_models)) != len(actual_models):
        raise ValueError('each model may contribute at most once per frame/source table')
    if expected_models and set(expected_models) != set(actual_models):
        raise ValueError('configured ensemble source is missing or unexpected; refusing partial fusion')
    if len(semantics) != 1:
        raise ValueError('cannot fuse incompatible player/person class mappings')
    if any(coverage != coverages[0] for coverage in coverages[1:]):
        raise ValueError('all model sources must have identical original-frame coverage')

    rows: list[tuple] = []
    for frame in coverages[0]:
        candidates = []
        for source_index, (model_id, table, weight) in enumerate(normalized):
            frame_rows = table.loc[table.frame == frame].sort_values('score', ascending=False, kind='mergesort')
            for row in frame_rows.itertuples(index=False, name=None):
                _, x, y, w, h, score = row
                candidates.append({'box': np.array([x, y, x + w, y + h], dtype=float),
                                   'score': float(score), 'weight': weight,
                                   'source': source_index, 'model': model_id})
        candidates.sort(key=lambda c: (-c['score'], c['source'], *c['box'].tolist()))
        clusters: list[list[dict[str, Any]]] = []
        for candidate in candidates:
            eligible = [(max(_iou(candidate['box'], member['box']) for member in cluster), i)
                        for i, cluster in enumerate(clusters)
                        if all(member['source'] != candidate['source'] for member in cluster)]
            best = max(eligible, default=(0.0, -1))
            if best[0] >= threshold:
                clusters[best[1]].append(candidate)
            else:
                clusters.append([candidate])
        for cluster in clusters:
            coord_weights = np.array([item['weight'] * item['score'] for item in cluster])
            boxes = np.stack([item['box'] for item in cluster])
            fused = np.average(boxes, axis=0, weights=coord_weights)
            x1, y1, x2, y2 = fused.tolist()
            confidence = float(np.mean([item['score'] for item in cluster]))
            rows.append((int(frame), x1, y1, x2 - x1, y2 - y1, confidence))
    result = pd.DataFrame(rows, columns=columns)
    if result.empty:
        return pd.DataFrame(columns=columns).astype({'frame': 'int64', 'x': 'float64', 'y': 'float64', 'w': 'float64', 'h': 'float64', 'score': 'float64'})
    result = result.sort_values(['frame', 'score', 'x', 'y'], ascending=[True, False, True, True], kind='mergesort').reset_index(drop=True)
    result['frame'] = result['frame'].astype('int64')
    validate_detections(result)
    return result
