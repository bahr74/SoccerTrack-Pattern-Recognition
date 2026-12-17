"""Phase 3 detection runner with explicit model and output provenance.

This module delegates all image inference and native-resolution tile geometry to
the Phase 2 ``YoloTiledDetector``. It never downloads weights or reads data on
import.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd

from soccertrack import contracts
from soccertrack.detector_yolo import YoloTiledDetector
from . import contracts as phase3_contracts


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _model_settings(manifest: dict, config: dict, output_root: Path):
    """Validate explicit model provenance and map model class 0 to player."""
    if not isinstance(manifest, dict):
        raise ValueError('model_manifest must be a mapping')
    model_id = manifest.get('model_id', manifest.get('identifier'))
    architecture = manifest.get('architecture')
    checkpoint = manifest.get('_local_checkpoint_path') or manifest.get('checkpoint_path') or manifest.get('weights_path')
    expected_hash = manifest.get('checkpoint_sha256')
    mapping = manifest.get('class_mapping')
    if model_id == 'yolov8n_coco':
        if mapping != {'0': 'person'}:
            raise ValueError('COCO model class 0 must be explicitly declared as person')
        if architecture not in ('YOLOv8n', 'yolov8n', 'yolov8n.pt', 'YOLOv8'):
            raise ValueError('unsupported COCO model architecture declaration')
    else:
        phase3_contracts.validate_model_manifest(manifest)
        if mapping != {'0': 'player'}:
            raise ValueError('fine-tuned model class 0 must be player')
    if not isinstance(checkpoint, str) or not checkpoint:
        raise ValueError('manifest must name a local checkpoint path')
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'checkpoint missing: {path}; obtain exact approved artifact from its owner')
    actual_hash = sha256_file(path)
    if expected_hash != actual_hash:
        raise ValueError('checkpoint SHA-256 does not match model manifest')
    if model_id == 'yolov8n_coco' and (manifest.get('class_mapping') != {'0': 'person'}):
        raise ValueError('COCO class mapping mismatch')
    cfg = dict(config)
    cfg.setdefault('classes', [0])
    cfg.setdefault('weights_key', model_id)
    cfg.setdefault('device', 'cpu')
    cfg.setdefault('half', False)
    cfg.setdefault('operating_threshold', 0.50)
    cfg.setdefault('tiling', {})
    cfg.setdefault('inference', {})
    cfg.setdefault('merge', {})
    cfg['inference'].setdefault('conf_floor', 0.05)
    if cfg['inference']['conf_floor'] < 0.05:
        raise ValueError('canonical Detection source floor must be >= 0.05')
    cfg['tiling'].setdefault('tile_width', 1280)
    cfg['tiling'].setdefault('tile_height', 1080)
    cfg['tiling'].setdefault('overlap_px', 128)
    cfg['tiling'].setdefault('imgsz', 1280)
    cfg['inference'].setdefault('iou_nms_in_tile', 0.5)
    cfg['inference'].setdefault('max_det_per_tile', 300)
    cfg['merge'].setdefault('global_nms_iou', 0.5)
    cfg['merge'].setdefault('pitch_filter', False)
    cfg['_class_name'] = mapping['0']
    cfg['_model_id'] = model_id
    # Phase 2 detector expects a nested yolo configuration.
    return model_id, path, actual_hash, {'yolo': cfg}


def _coverage_sidecar(frames: list[int], image_sizes: dict[int, tuple[int, int]]) -> dict:
    return {
        'schema_version': 'phase3-1.0',
        'frames': frames,
        'empty_detection_frames': [],
        'image_sizes': {str(frame): list(image_sizes[frame]) for frame in frames},
        'frame_count': len(frames),
    }


def detect_sequence(frames: Iterable, model_manifest: dict, config: dict,
                    output_root: Path) -> pd.DataFrame:
    """Run an explicit local YOLO checkpoint on ``(frame_index, BGR image)`` pairs.

    Writes canonical detections plus coverage, run metadata and hashes under a
    new run directory. Reusing an output directory fails closed. Every requested
    frame is recorded, including frames with no boxes.
    """
    output_root = Path(output_root).expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f'output run already exists; choose a unique run id: {output_root}')
    model_id, checkpoint, checkpoint_hash, legacy_cfg = _model_settings(
        model_manifest, config, output_root)
    split = config.get('split', 'val')
    if split not in ('train', 'val'):
        raise ValueError('development inference is limited to train or validation')
    if config.get('scientific_status', 'validation') not in ('synthetic', 'development', 'validation'):
        raise ValueError('invalid development scientific_status')
    fps = float(config.get('fps', 0.0))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('positive finite source video fps is required for canonical metadata')
    if split == 'val' and config.get('match_id', '117093') != '117093':
        raise ValueError('the approved validation match is 117093')
    if split == 'train' and config.get('match_id') not in ('118575', '118576', '118577', '118578', '128058'):
        raise ValueError('train inference requires an approved training match id')
    configured_model_id = config.get('model_id', model_id)
    if configured_model_id != model_id:
        raise ValueError('config model_id disagrees with manifest')
    detector = YoloTiledDetector(legacy_cfg, checkpoint)
    model_names = getattr(detector.model, 'names', None)
    if isinstance(model_names, dict):
        actual_class0 = model_names.get(0, model_names.get('0'))
    elif isinstance(model_names, (list, tuple)) and model_names:
        actual_class0 = model_names[0]
    else:
        actual_class0 = None
    if actual_class0 != legacy_cfg['yolo']['_class_name']:
        raise ValueError(f'checkpoint class 0 is {actual_class0!r}; manifest declares {legacy_cfg["yolo"]["_class_name"]!r}')
    tables: list[pd.DataFrame] = []
    indices: list[int] = []
    sizes: dict[int, tuple[int, int]] = {}
    frame_hash = hashlib.sha256()
    processing_seconds = 0.0
    for item in frames:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError('frames must yield (nonnegative_frame_index, BGR_image) pairs')
        frame_index, image = item
        if isinstance(frame_index, bool) or not isinstance(frame_index, (int, np.integer)) or frame_index < 0:
            raise ValueError('frame index must be a nonnegative integer')
        frame_index = int(frame_index)
        if indices and frame_index <= indices[-1]:
            raise ValueError('frame indices must be strictly increasing')
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError('each frame must be a nonempty BGR uint8 HxWx3 image')
        sizes[frame_index] = (int(image.shape[1]), int(image.shape[0]))
        frame_hash.update(frame_index.to_bytes(8, 'big'))
        frame_hash.update(np.ascontiguousarray(image).tobytes())
        table = detector.detect_frame(image, frame_index)
        processing_seconds += float(detector.last_timing['processing_seconds'])
        tables.append(table.loc[:, contracts.DETECTION_COLUMNS])
        indices.append(frame_index)
    if not indices:
        raise ValueError('at least one decoded frame is required')
    if len({sizes[i] for i in indices}) != 1:
        raise ValueError('all frames in one canonical sequence must have the same dimensions')
    if len(indices) > 1 and len(set(np.diff(indices).tolist())) != 1:
        raise ValueError('canonical frameset metadata requires regular frame stride')
    inferred_range = {'start': indices[0],
                      'stop': indices[-1] + 1,
                      'stride': (indices[1] - indices[0]) if len(indices) > 1 else 1}
    frame_range = config.get('frame_range', inferred_range)
    if not isinstance(frame_range, dict) or set(frame_range) != {'start', 'stop', 'stride'}:
        raise ValueError('frame_range must declare start, exclusive stop and stride')
    if any(isinstance(frame_range[key], bool) or not isinstance(frame_range[key], int)
           for key in ('start', 'stop', 'stride')) or frame_range['start'] < 0 \
            or frame_range['stop'] <= frame_range['start'] or frame_range['stride'] <= 0:
        raise ValueError('frame_range values must define a valid integer range')
    declared_indices = list(range(int(frame_range['start']), int(frame_range['stop']), int(frame_range['stride'])))
    if indices != declared_indices:
        raise ValueError('decoded frame IDs do not match the declared frame_range')
    source_num_frames = config.get('source_num_frames')
    if source_num_frames is not None and (isinstance(source_num_frames, bool) or not isinstance(source_num_frames, int)
                                          or source_num_frames <= 0 or frame_range['stop'] > source_num_frames):
        raise ValueError('source_num_frames is invalid or smaller than frame_range')
    result = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=contracts.DETECTION_COLUMNS)
    result['frame'] = result['frame'].astype('int64')
    result = result.loc[:, contracts.DETECTION_COLUMNS]
    first_width, first_height = sizes[indices[0]]
    created = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = '0' * 40
    config_hash = phase3_contracts.config_digest(config)
    from soccertrack.config import config_sha256 as shared_config_sha256
    shared_config_hash = shared_config_sha256()
    portable_model_manifest = dict(model_manifest)
    portable_model_manifest.pop('_local_checkpoint_path', None)
    verified_manifest_hash = portable_model_manifest.pop('_model_manifest_sha256', None)
    for path_key in ('checkpoint_path', 'weights_path'):
        declared_path = portable_model_manifest.get(path_key)
        if isinstance(declared_path, str) and Path(declared_path).is_absolute():
            portable_model_manifest[path_key] = Path(declared_path).name
    runtime = max(processing_seconds, 1e-12)
    meta = {
        'schema_version': contracts.SCHEMA_VERSION, 'kind': 'detections',
        'method': model_id, 'tracker': None,
        'split': config.get('split', 'val'), 'match': config.get('match_id', '999999'),
        'frameset': config.get('frameset', 'custom'),
        'frames': frame_range,
        'image_width': first_width, 'image_height': first_height,
        'fps': fps,
        'score_floor': float(legacy_cfg['yolo']['inference']['conf_floor']),
        'operating_threshold': float(config.get('operating_threshold', 0.50)),
        'frozen_test': False, 'config_sha256': shared_config_hash,
        'git_commit': revision, 'created_utc': created,
        'runtime_seconds': processing_seconds,
        'frames_per_second': len(indices) / runtime,
        'source_num_frames': source_num_frames,
        'device': str(detector.device),
        'notes': 'Phase 3; runtime is tiled preprocessing+model+NMS+restoration; excludes decode, model load, and writing; class0=' + legacy_cfg['yolo']['_class_name'],
    }
    contracts.validate_detections(result, meta)
    contracts.validate_run_meta(meta)
    # Publish only after all inference and validation succeeded.
    output_root.mkdir(parents=True, exist_ok=False)
    predictions = output_root / 'predictions'
    manifests = output_root / 'manifests'
    predictions.mkdir()
    manifests.mkdir()
    csv_path = predictions / 'detections.csv'
    contracts.write_table(result, csv_path, 'detections')
    contracts.write_run_meta(meta, csv_path)
    coverage = _coverage_sidecar(indices, sizes)
    coverage['empty_detection_frames'] = sorted(set(indices) - set(result.frame.astype(int)))
    (predictions / 'coverage.json').write_text(json.dumps(coverage, indent=2) + '\n', encoding='utf-8')
    outputs = {str(csv_path.relative_to(output_root).as_posix()): sha256_file(csv_path),
               'predictions/detections.meta.json': sha256_file(csv_path.with_suffix('.meta.json')),
               'predictions/coverage.json': sha256_file(predictions / 'coverage.json')}
    environment = {'python': platform.python_version(), 'platform': platform.platform(), 'device': str(detector.device)}
    manifest = {
        'schema_version': 'phase3-1.0', 'run_id': output_root.name,
        'experiment_id': config.get('experiment_id', 'D0'), 'owner': 'member2',
        'split': meta['split'], 'match_ids': [meta['match']], 'frameset': meta['frameset'],
        'frame_indices': indices, 'model_id': model_id, 'tracker_id': None,
        'config_hashes': {'detector': config_hash, 'shared_protocol': shared_config_hash},
        'input_hashes': {'checkpoint': checkpoint_hash,
                         'model_manifest': verified_manifest_hash or phase3_contracts.config_digest(portable_model_manifest),
                         'frame_stream': frame_hash.hexdigest()},
        'output_hashes': outputs,
        'runtime_scope': meta['notes'], 'seeds': {'python': int(config.get('seed', 42))},
        'environment': environment, 'scientific_status': config.get('scientific_status', 'validation'),
        'git_commit': revision,
        'reproduction_commands': config.get('reproduction_commands', ['python scripts/phase3/run_detection.py --help']),
    }
    phase3_contracts.validate_experiment_manifest(manifest)
    (manifests / 'experiment.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return result
