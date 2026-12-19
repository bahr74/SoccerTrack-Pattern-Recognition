"""Member 2 deterministic geometry, fusion, provenance and canonical handoff tests."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soccertrack import contracts
from soccertrack.config import config_sha256
from soccertrack.detector_yolo import make_tiles, tile_to_frame
from soccertrack.phase3 import detector, ensemble


FIXTURES = Path(__file__).parent / 'fixtures'


def test_tile_coverage_includes_right_bottom_edges():
    tiles = make_tiles(170, 130, 100, 80, 20)
    assert max(t[2] for t in tiles) == 170
    assert max(t[3] for t in tiles) == 130
    assert tiles[0] == (0, 0, 100, 80)
    assert tiles[-1] == (70, 50, 170, 130)


def test_catalog_coordinate_round_trip():
    case = json.loads((FIXTURES / 'member_cases.json').read_text())['member2']['coordinate_round_trip']
    actual = tile_to_frame(np.array([case['local_xyxy']]), tuple(case['tile_xyxy']))[0]
    assert actual.tolist() == case['expected_original_xyxy']


def test_adjacent_tile_duplicate_boxes_map_to_same_original_region():
    # The same object is seen at the edge of two overlapping tiles.
    from soccertrack.detector_yolo import tile_to_frame
    left = tile_to_frame(np.array([[80, 10, 100, 50]]), (0, 0, 100, 80))
    right = tile_to_frame(np.array([[0, 10, 20, 50]]), (80, 0, 180, 80))
    assert left.tolist() == right.tolist() == [[80, 10, 100, 50]]


def _table(rows):
    return pd.DataFrame(rows, columns=contracts.DETECTION_COLUMNS).astype(
        {'frame': 'int64', 'x': 'float64', 'y': 'float64', 'w': 'float64', 'h': 'float64', 'score': 'float64'})


def _source(model, rows, weight=1.0, semantic='player', coverage=(0, 1)):
    return {'model_id': model, 'class_mapping': {'0': semantic}, 'detections': _table(rows),
            'coverage': list(coverage), 'weight': weight}


def test_wbf_empty_sources_returns_canonical_empty_table():
    out = ensemble.fuse_detections([], {})
    assert tuple(out.columns) == contracts.DETECTION_COLUMNS
    assert out.empty


def test_wbf_single_source_preserves_box_geometry_and_empty_coverage():
    source = _source('model_a', [(0, 10, 10, 20, 40, .9)])
    out = ensemble.fuse_detections([source], {'iou_threshold': .55})
    assert out.loc[0, ['x', 'y', 'w', 'h']].tolist() == [10, 10, 20, 40]
    assert out.frame.tolist() == [0]
    contracts.validate_detections(out)


def test_wbf_duplicate_cluster_and_unmatched_retention():
    a = _source('a', [(0, 10, 10, 20, 40, .9), (0, 70, 10, 20, 40, .7)])
    b = _source('b', [(0, 11, 10, 20, 40, .8)])
    out = ensemble.fuse_detections([a, b], {'iou_threshold': .5})
    assert len(out) == 2
    merged = out.iloc[0]
    assert merged.x == pytest.approx((10*.9 + 11*.8) / 1.7)
    assert merged.score == pytest.approx(.85)  # mean score; calibration is not claimed
    assert out.iloc[1].x == 70


def test_wbf_rejects_semantic_class_mismatch():
    a = _source('player', [(0, 10, 10, 20, 40, .9)], semantic='player')
    b = _source('person', [(0, 10, 10, 20, 40, .9)], semantic='person')
    with pytest.raises(ValueError, match='incompatible'):
        ensemble.fuse_detections([a, b], {})


def test_wbf_requires_identical_declared_coverage():
    a = _source('a', [], coverage=(0, 1))
    b = _source('b', [], coverage=(0,))
    with pytest.raises(ValueError, match='identical'):
        ensemble.fuse_detections([a, b], {})


def test_wbf_rejects_missing_configured_source():
    with pytest.raises(ValueError, match='missing'):
        ensemble.fuse_detections([], {'model_ids': ['model_a']})


def test_wbf_order_is_deterministic():
    src = _source('a', [(1, 40, 10, 20, 40, .8), (0, 70, 10, 20, 40, .7),
                        (0, 10, 10, 20, 40, .7)])
    first = ensemble.fuse_detections([src], {})
    second = ensemble.fuse_detections([src], {})
    pd.testing.assert_frame_equal(first, second)
    assert list(first.frame) == [0, 0, 1]


def test_model_class_manifest_is_explicit(tmp_path):
    checkpoint = tmp_path / 'weights.pt'
    checkpoint.write_bytes(b'approved fixture bytes')
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    good = {'model_id': 'yolov8n_coco', 'architecture': 'YOLOv8n',
            'checkpoint_path': str(checkpoint), 'checkpoint_sha256': digest,
            'class_mapping': {'0': 'person'}}
    model_id, path, actual, _ = detector._model_settings(good, {}, tmp_path)
    assert model_id == 'yolov8n_coco' and path == checkpoint and actual == digest
    bad = dict(good, class_mapping={'0': 'vehicle'})
    with pytest.raises(ValueError, match='class 0'):
        detector._model_settings(bad, {}, tmp_path)
    bad = dict(good, checkpoint_sha256='0' * 64)
    with pytest.raises(ValueError, match='SHA-256'):
        detector._model_settings(bad, {}, tmp_path)


def test_detect_sequence_writes_valid_low_score_table_and_empty_frame_coverage(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'weights.pt'
    checkpoint.write_bytes(b'fixture weights')
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    class FakeDetector:
        device = 'cpu'
        model = type('Model', (), {'names': {0: 'person'}})()
        def __init__(self, cfg, weights):
            self.last_timing = {}
        def detect_frame(self, image, frame):
            self.last_timing = {'processing_seconds': .01}
            if frame == 0:
                return _table([(frame, 2, 3, 12, 20, .07)])
            return _table([])

    monkeypatch.setattr(detector, 'YoloTiledDetector', FakeDetector)
    model = {'model_id': 'yolov8n_coco', 'architecture': 'YOLOv8n',
             'checkpoint_path': str(checkpoint), 'checkpoint_sha256': digest,
             'class_mapping': {'0': 'person'}}
    cfg = {'split': 'val', 'match_id': '117093', 'frameset': 'fixture', 'seed': 42,
           'scientific_status': 'synthetic', 'fps': 25,
           'frame_range': {'start': 0, 'stop': 2, 'stride': 1}, 'source_num_frames': 2}
    outdir = tmp_path / 'run-a'
    result = detector.detect_sequence([(0, np.zeros((40, 30, 3), dtype=np.uint8)),
                                       (1, np.zeros((40, 30, 3), dtype=np.uint8))],
                                      model, cfg, outdir)
    assert result.score.tolist() == [.07]  # source floor is retained, no .50 prefilter
    canonical = contracts.read_table(outdir / 'predictions/detections.csv', 'detections')
    run_meta = contracts.read_run_meta(outdir / 'predictions/detections.csv')
    contracts.validate_detections(canonical, run_meta)
    assert run_meta['config_sha256'] == config_sha256()
    coverage = json.loads((outdir / 'predictions/coverage.json').read_text())
    assert coverage['frames'] == [0, 1]
    assert coverage['empty_detection_frames'] == [1]
    manifest = json.loads((outdir / 'manifests/experiment.json').read_text())
    assert manifest['frame_indices'] == [0, 1]
    assert contracts.read_run_meta(outdir / 'predictions/detections.csv')['frames'] == {'start': 0, 'stop': 2, 'stride': 1}
    assert manifest['scientific_status'] == 'synthetic'
    assert manifest['runtime_scope'].startswith('Phase 3; runtime is tiled')
    assert manifest['config_hashes']['shared_protocol'] == config_sha256()
    with pytest.raises(FileExistsError):
        detector.detect_sequence([], model, cfg, outdir)


def test_cache_provenance_is_content_sensitive(tmp_path):
    a = tmp_path / 'a'; b = tmp_path / 'b'
    a.write_bytes(b'a'); b.write_bytes(b'b')
    assert detector.sha256_file(a) != detector.sha256_file(b)
