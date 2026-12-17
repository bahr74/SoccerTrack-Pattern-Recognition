"""Phase 3 handoff validation; canonical table behavior remains in Phase 2."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from soccertrack.contracts import (
    ContractError, DETECTION_COLUMNS, TRACK_COLUMNS, PITCH_TRACK_COLUMNS,
    validate_detections, validate_tracks, validate_pitch_tracks,
    read_table, write_table, read_run_meta, write_run_meta, validate_run_meta,
)

MODEL_FIELDS = (
    'schema_version', 'scientific_status', 'model_id', 'architecture',
    'checkpoint_path', 'checkpoint_sha256', 'initial_weight_provenance',
    'training_split', 'training_data_manifest', 'class_mapping',
    'training_config', 'training_image_size', 'augmentation_config',
    'best_epoch', 'selection_metric', 'validation_results', 'environment',
    'git_commit', 'reproduction_commands',
)
EXPERIMENT_FIELDS = (
    'schema_version', 'run_id', 'experiment_id', 'owner', 'split', 'match_ids',
    'frameset', 'frame_indices', 'model_id', 'tracker_id', 'config_hashes',
    'input_hashes', 'output_hashes', 'runtime_scope', 'seeds', 'environment',
    'scientific_status', 'git_commit', 'reproduction_commands',
)
STATUSES = {'synthetic', 'planned', 'development', 'validation', 'frozen'}

def _require(value, fields):
    if not isinstance(value, dict):
        raise ContractError('manifest must be an object')
    missing = [k for k in fields if k not in value]
    if missing:
        raise ContractError(f'missing manifest fields: {missing}')
    if value['schema_version'] != 'phase3-1.0':
        raise ContractError('unsupported Phase 3 manifest version')
    if value['scientific_status'] not in STATUSES:
        raise ContractError('invalid scientific status')
    if not isinstance(value['git_commit'], str) or not re.fullmatch(r'[0-9a-f]{40}', value['git_commit']):
        raise ContractError('git_commit must be a full revision')
    if not isinstance(value['environment'], dict) or not value['environment']:
        raise ContractError('environment must be recorded')
    if not isinstance(value['reproduction_commands'], list) or not value['reproduction_commands']:
        raise ContractError('reproduction commands required')
    if any(not isinstance(command, str) or not command.strip() for command in value['reproduction_commands']):
        raise ContractError('reproduction commands must be nonempty strings')

def _sha(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ContractError('expected lowercase SHA-256')

def validate_model_manifest(value):
    _require(value, MODEL_FIELDS)
    _sha(value['checkpoint_sha256'])
    if value['training_split'] != 'train':
        raise ContractError('training_split must be train')
    if value['class_mapping'] != {'0': 'player'}:
        raise ContractError('fine-tuned model must declare player class 0')
    for key in ('model_id', 'architecture', 'checkpoint_path', 'initial_weight_provenance',
                'training_data_manifest', 'selection_metric'):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ContractError(f'{key} must be a nonempty string')
    if type(value['best_epoch']) is not int or value['best_epoch'] < 0:
        raise ContractError('best_epoch must be a nonnegative integer')
    if type(value['training_image_size']) is not int or value['training_image_size'] <= 0:
        raise ContractError('training_image_size must be positive')
    for key in ('training_config', 'augmentation_config', 'validation_results'):
        if not isinstance(value[key], dict):
            raise ContractError(f'{key} must be an object')
    return value

def validate_experiment_manifest(value):
    _require(value, EXPERIMENT_FIELDS)
    if value['split'] not in ('train', 'val', 'synthetic'):
        raise ContractError('development manifest cannot authorize held-out access')
    frames = value['frame_indices']
    if not isinstance(frames, list) or not frames or any(type(f) is not int or f < 0 for f in frames):
        raise ContractError('frame_indices must contain nonnegative integers')
    if frames != sorted(set(frames)):
        raise ContractError('frame_indices must be sorted and unique')
    if value['tracker_id'] is not None and any(b != a + 1 for a, b in zip(frames, frames[1:])):
        raise ContractError('tracking requires consecutive updates, including empty frames')
    if not isinstance(value['match_ids'], list) or not value['match_ids']:
        raise ContractError('match_ids required')
    if any(not isinstance(m, str) or not re.fullmatch(r'[0-9]{6}', m) for m in value['match_ids']):
        raise ContractError('match IDs must be six ASCII digits')
    if len(set(value['match_ids'])) != len(value['match_ids']):
        raise ContractError('duplicate match IDs')
    allowed = {'train': {'118575','118576','118577','118578','128058'}, 'val': {'117093'}}
    if value['split'] in allowed and not set(value['match_ids']) <= allowed[value['split']]:
        raise ContractError('match IDs do not belong to the approved active split')
    if value['split'] == 'synthetic' and any(not str(m).startswith('999') for m in value['match_ids']):
        raise ContractError('synthetic match IDs must start with 999')
    for key in ('config_hashes', 'input_hashes', 'output_hashes'):
        if not isinstance(value[key], dict) or not value[key]:
            raise ContractError(f'{key} must declare hashes')
        for digest in value[key].values():
            _sha(digest)
    if not isinstance(value['runtime_scope'], str) or not value['runtime_scope'].strip():
        raise ContractError('runtime scope required')
    if not isinstance(value['seeds'], dict) or not value['seeds'] or any(type(seed) is not int for seed in value['seeds'].values()):
        raise ContractError('integer seeds must be recorded')
    for key in ('run_id', 'experiment_id', 'owner', 'frameset', 'model_id'):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ContractError(f'{key} must be a nonempty string')
    return value

def config_digest(value):
    """Phase 3 JSON canonical digest; distinct from historical four-file config hash."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()

def resolve_artifact(artifact_id, registry, root):
    """Resolve and verify an explicitly registered LOCAL artifact; never download.

    root must be a dedicated artifact-transfer directory, never a dataset root.
    Unknown IDs, traversal/symlink escape, missing files and hash mismatches fail.
    """
    if artifact_id not in registry:
        raise FileNotFoundError(f'artifact {artifact_id!r} not registered; request its handoff')
    entry = registry[artifact_id]
    _sha(entry['sha256'])
    root = Path(root).resolve()
    relative = Path(entry['path'])
    if relative.is_absolute() or relative.drive:
        raise ContractError('registry paths must be relative')
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ContractError('artifact escapes dedicated registry root')
    if not path.is_file():
        raise FileNotFoundError(f'missing {artifact_id}; obtain bytes from owner, never substitute')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != entry['sha256']:
        raise ContractError('artifact SHA-256 mismatch')
    return path
