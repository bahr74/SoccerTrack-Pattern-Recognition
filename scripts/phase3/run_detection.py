"""Run one explicitly registered Member 2 YOLO model on train/validation only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--split', choices=('train', 'val'), required=True)
    parser.add_argument('--registry', required=True, help='ignored local artifact registry JSON')
    parser.add_argument('--model-artifact', required=True, help='registry id for manifest JSON')
    parser.add_argument('--match', required=True, help='approved train/validation match id')
    parser.add_argument('--frameset', default='eval10')
    parser.add_argument('--candidate', default='D0', help='pre-registered detector candidate id from detector.yaml')
    parser.add_argument('--experiment-id', help='experiment identity (defaults to D1 for a fine-tuned model at D0 settings)')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError('PyYAML is required in the approved environment; do not install packages without approval') from exc
    from soccertrack import config as phase2_config, data_io
    from soccertrack.split import split_of
    from soccertrack.phase3 import contracts
    from soccertrack.phase3.detector import detect_sequence
    config_path = Path(args.config).resolve()
    output = Path(args.output).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    with config_path.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or config.get('owner') != 'member2':
        raise ValueError('detector config must be a Member 2 mapping')
    candidates = config.get('candidates', [])
    if len(candidates) > int(config.get('max_candidates', 4)):
        raise ValueError('candidate count exceeds the registered experiment budget')
    matches = [candidate for candidate in candidates if candidate.get('id') == args.candidate]
    if len(matches) != 1:
        raise ValueError(f'candidate {args.candidate!r} must occur exactly once in detector config')
    selected = matches[0]
    config.setdefault('tiling', {})['overlap_px'] = int(selected['overlap_px'])
    config['tiling']['imgsz'] = int(selected['imgsz'])
    config.setdefault('merge', {})['global_nms_iou'] = float(selected['global_nms_iou'])
    if split_of(args.match, phase2_config.load_config()) != args.split:
        raise ValueError(f'{args.match} is not an approved {args.split} match')
    registry_path = Path(args.registry).resolve()
    registry = json.loads(registry_path.read_text(encoding='utf-8'))
    artifact_root_value = os.environ.get('SOCCERTRACK_ARTIFACT_ROOT')
    if not artifact_root_value:
        raise EnvironmentError('set SOCCERTRACK_ARTIFACT_ROOT to a dedicated artifact-transfer directory')
    artifact_root = Path(artifact_root_value).resolve()
    manifest_path = contracts.resolve_artifact(args.model_artifact, registry, artifact_root)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['_model_manifest_sha256'] = registry[args.model_artifact]['sha256']
    checkpoint_entry = registry.get(manifest.get('checkpoint_artifact_id', ''))
    if checkpoint_entry is not None:
        checkpoint = contracts.resolve_artifact(manifest['checkpoint_artifact_id'], registry, artifact_root)
        manifest['_local_checkpoint_path'] = str(checkpoint)
    else:
        relative = manifest.get('checkpoint_path', '')
        declared = Path(relative)
        path = declared.resolve() if declared.is_absolute() else (artifact_root / declared).resolve()
        if not path.is_relative_to(artifact_root) or not path.is_file():
            raise FileNotFoundError('checkpoint must be registered or contained in the artifact root')
        manifest['_local_checkpoint_path'] = str(path)
    sources = phase2_config.load_data_sources()
    paths = phase2_config.match_paths(args.match, sources)
    base = phase2_config.load_config()
    video = data_io.video_info(paths.clip)
    frames = phase2_config.frameset_range(args.frameset, video['frame_count_header'], base)
    if not frames:
        raise ValueError('requested frameset is empty')
    config.update({'split': args.split, 'match_id': args.match, 'frameset': args.frameset,
                   'experiment_id': args.experiment_id or ('D1' if manifest.get('model_id') == 'yolov8n_ft' and args.candidate == 'D0' else args.candidate),
                   'fps': video['fps'], 'model_id': manifest.get('model_id'),
                   'scientific_status': 'validation' if args.split == 'val' else 'development',
                   'frame_range': {'start': frames.start, 'stop': frames.stop, 'stride': frames.step},
                   'source_num_frames': int(video['frame_count_header'])})
    iterator = data_io.iter_frames(paths.clip, frames)
    try:
        detect_sequence(iterator, manifest, config, output)
    finally:
        iterator.close()


if __name__ == '__main__':
    main()
