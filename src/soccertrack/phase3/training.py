"""Offline YOLO transfer learning, resumable progress and immutable model handoffs."""
from __future__ import annotations
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from .dataset_yolo import sha256, write_json, verify_dataset
from .augmentation import build_augmentation


ROOT=Path(__file__).resolve().parents[3]


@contextmanager
def offline_runtime(output_root):
    """Block network connections and optional integrations; use only installed local fonts.

    Patches are process-local and reverted afterward. No installed files/settings
    outside the output tree are edited. AMP is explicitly disabled on this GPU.
    """
    from unittest.mock import patch
    root=Path(output_root).resolve();root.mkdir(parents=True,exist_ok=True)
    settings={'YOLO_OFFLINE':'true','YOLO_AUTOINSTALL':'false','YOLO_CONFIG_DIR':str(root/'ultralytics_config'),
              'MPLCONFIGDIR':str(root/'mpl'),'MPLBACKEND':'Agg','WANDB_MODE':'disabled','COMET_MODE':'DISABLED',
              'YOLO_VERBOSE':'true','PYTHONDONTWRITEBYTECODE':'1'}
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ,settings))
        stack.enter_context(patch('socket.socket.connect',side_effect=RuntimeError('network disabled for Member 1 experiment')))
        stack.enter_context(patch('socket.create_connection',side_effect=RuntimeError('network disabled for Member 1 experiment')))
        import matplotlib
        font=Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'
        import ultralytics.data.utils
        import ultralytics.utils.checks
        import ultralytics.utils.callbacks.base
        stack.enter_context(patch('ultralytics.data.utils.check_font',return_value=font))
        stack.enter_context(patch('ultralytics.utils.checks.check_font',return_value=font))
        stack.enter_context(patch('ultralytics.utils.callbacks.base.add_integration_callbacks',return_value=None))
        yield


def runtime_environment():
    import importlib.metadata as metadata
    import sys
    import torch
    return {'python':sys.version,'packages':{p:metadata.version(p) for p in ['torch','ultralytics','numpy','pandas','opencv-python','PyYAML']},
            'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def source_provenance(output_root):
    paths=['src/soccertrack/phase3/dataset_yolo.py','src/soccertrack/phase3/augmentation.py','src/soccertrack/phase3/training.py',
           'scripts/phase3/train_yolo.py','scripts/phase3/prepare_yolo_dataset.py','configs/phase3/training.yaml',
           'src/soccertrack/data_io.py','src/soccertrack/detector_yolo.py','src/soccertrack/contracts.py',
           'src/soccertrack/phase3/contracts.py','src/soccertrack/config.py','src/soccertrack/split.py']
    hashes={p:sha256(ROOT/p) for p in paths}
    for path in paths:
        dest=Path(output_root)/'source_snapshot'/path;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/path,dest)
    return {'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'uncommitted_source_sha256':hashes}


def make_model_manifest(checkpoint, config, dataset_path, metrics, epoch, environment, provenance, output_root, early=False):
    from .contracts import validate_model_manifest
    checkpoint=Path(checkpoint)
    value={'schema_version':'phase3-1.0','scientific_status':'validation','model_id':'yolov8n_ft',
      'architecture':'YOLOv8n, C2f backbone/neck, anchor-free Detect, one player class',
      'checkpoint_path':checkpoint.resolve().relative_to(ROOT).as_posix(),'checkpoint_sha256':sha256(checkpoint),
      'initial_weight_provenance':'COCO-pretrained local yolov8n_coco; SHA-256 '+config['initial_weights_sha256'],
      'training_split':'train','training_data_manifest':Path(dataset_path).resolve().relative_to(ROOT).as_posix(),
      'training_data_manifest_sha256':sha256(dataset_path),'class_mapping':{'0':'player'},
      'training_config':config['train'],'training_image_size':config['train']['imgsz'],
      'training_stop_policy':{'scheduler_horizon_epochs':config['train']['epochs'],'explicit_prefix_stop':config.get('stop_after_epochs')},
      'augmentation_config':build_augmentation(config['augmentation'],config['train']['seed']),
      'best_epoch':int(epoch),'epoch_indexing':'one-based','selection_metric':'tile_validation_map50_95',
      'validation_results':{'scope':'tile-level validation; NOT official full-frame E3','metrics':{str(k):float(v) for k,v in metrics.items()}},
      'environment':environment,'git_commit':provenance['git_commit'],
      'uncommitted_source_sha256':provenance['uncommitted_source_sha256'],
      'handoff_stage':'early valid checkpoint; final selection may follow' if early else 'final tile-validation-selected checkpoint',
      'full_frame_evaluation_owner':'Member 2/4; use unchanged Phase 2 tiling and canonical E3',
      'reproduction_commands':['$env:PYTHONPATH = (Resolve-Path src).Path',
        f'.venv/Scripts/python.exe -B scripts/phase3/train_yolo.py --config configs/phase3/training.yaml --dataset {Path(dataset_path).parent.resolve().relative_to(ROOT).as_posix()} --output outputs/phase3/member1/NEW_REPRODUCTION_RUN --split train'],
      'checkpoint_bytes':checkpoint.stat().st_size}
    validate_model_manifest(value)
    write_json(Path(output_root)/('model_manifest_early.json' if early else 'model_manifest.json'),value)
    return value


def train_model(dataset_manifest: dict, config: dict, registry: dict, output_root: Path, *, dataset_root=None, smoke=False, resume=None) -> dict:
    """Train approved local weights; never download; preserve raw resume checkpoint each epoch."""
    from .dataset_yolo import assert_split_integrity
    assert_split_integrity(dataset_manifest['splits'])
    output=Path(output_root).resolve()
    if not output.is_relative_to(ROOT/'outputs/phase3/member1'):
        raise ValueError('Member 1 output root required')
    if resume:
        recovery=Path(resume).resolve()
        if not recovery.is_relative_to(output/'checkpoints'):
            raise PermissionError('resume must use this run\'s own recovery checkpoint')
        if not recovery.is_file():raise FileNotFoundError(recovery)
        if json.loads((output/'requested_config.json').read_text())!=config:
            raise ValueError('resume requires the original unchanged configuration')
        for archived in (output/'source_snapshot').rglob('*.py'):
            relative=archived.relative_to(output/'source_snapshot')
            if sha256(archived)!=sha256(ROOT/relative):
                raise ValueError('scientific source changed; review archived source before resuming')
    dataset=Path(dataset_root or config.get('dataset_root','')).resolve()
    if not dataset.is_relative_to(ROOT/'outputs/phase3/member1'):
        raise ValueError('prepared Member 1 dataset root required')
    verify_dataset(dataset_manifest,dataset)
    initial=Path(registry[config['initial_weights_id']]).resolve()
    if not initial.is_file() or sha256(initial)!=config['initial_weights_sha256']:
        raise ValueError('approved local initial checkpoint hash mismatch')
    if output.exists() and not resume:raise FileExistsError('fresh training output required; use explicit --resume after interruption')
    output.mkdir(parents=True,exist_ok=bool(resume))
    data_yaml=dataset/'dataset.yaml'
    # Explicit absolute path in runtime-only YAML avoids Ultralytics' global dataset-root fallback.
    import yaml
    data={'path':str(dataset),'train':str(dataset/'images/train'),'val':str(dataset/'images/val'),'names':{0:'player'},'nc':1}
    if smoke:
        for split in ('train','val'):
            selected=[]
            for match in dataset_manifest['splits'][split]:
                frame_ids=dataset_manifest['matches'][match]['sampled_frames'][:config['smoke']['max_source_frames_per_match']]
                selected.extend(str(dataset/t['image']) for t in dataset_manifest['tiles'] if t['match']==match and t['frame'] in frame_ids)
            list_path=output/f'{split}_smoke.txt';list_path.write_text('\n'.join(selected)+'\n')
            data[split]=str(list_path)
    data_yaml=output/'runtime_dataset.yaml';data_yaml.write_text(yaml.safe_dump(data,sort_keys=False))
    write_json(output/'requested_config.json',config)
    provenance=source_provenance(output)
    with offline_runtime(output):
        import torch
        from ultralytics import YOLO
        if not torch.cuda.is_available():raise RuntimeError('approved GPU required; no silent CPU training fallback')
        torch.set_num_threads(4)
        environment=runtime_environment()
        write_json(output/'environment.json',environment)
        model=YOLO(str(Path(resume).resolve() if resume else initial),task='detect')
        state={'epochs':[],'early_handoff':False,'best_epoch':0,'best_fitness':-1.0}
        if resume and (output/'progress.json').exists():state=json.loads((output/'progress.json').read_text())
        checkpoints=output/'checkpoints';checkpoints.mkdir(exist_ok=True)
        def on_save(trainer):
            torch.cuda.synchronize()
            metrics={k:float(v) for k,v in trainer.metrics.items()}
            entry={'epoch':trainer.epoch+1,'metrics':metrics,'fitness':float(trainer.fitness),
                   'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                   'learning_rates':{f'group{i}':g['lr'] for i,g in enumerate(trainer.optimizer.param_groups)}}
            state['epochs'].append(entry)
            if entry['fitness']>=state['best_fitness']:
                state['best_fitness']=entry['fitness'];state['best_epoch']=entry['epoch']
            # Preserve optimizer/scaler before Ultralytics strips final checkpoints.
            tmp=checkpoints/'resume_last.pt.tmp';shutil.copy2(trainer.last,tmp);tmp.replace(checkpoints/'resume_last.pt')
            if not smoke and not state['early_handoff'] and entry['fitness']>0:
                early=checkpoints/f'early_epoch_{entry["epoch"]:03d}.pt';shutil.copy2(trainer.best,early)
                make_model_manifest(early,config,dataset/'dataset_manifest.json',metrics,entry['epoch'],environment,provenance,output,early=True)
                state['early_handoff']=True
                print('EARLY_HANDOFF_READY '+str(output/'model_manifest_early.json'),flush=True)
            write_json(output/'progress.json',state)
        model.add_callback('on_model_save',on_save)
        stop_after=config.get('stop_after_epochs')
        if stop_after is not None:
            if type(stop_after) is not int or not 1<=stop_after<=config['train']['epochs']:
                raise ValueError('prefix stop must be within the configured scheduler horizon')
            def stop_prefix(trainer):
                if trainer.epoch+1>=stop_after:trainer.stop=True
            model.add_callback('on_fit_epoch_end',stop_prefix)
        args=dict(config['train'])
        args.update(build_augmentation(config['augmentation'],args['seed']))
        args.update(data=str(data_yaml),device=0,project=str(output),name='fit',exist_ok=bool(resume),
                    plots=True,save=True,val=True,verbose=False,pretrained=True,classes=[0],
                    max_det=300,conf=0.001,iou=0.7,save_json=False)
        if smoke:args.update(epochs=config['smoke']['epochs'],patience=0,save_period=-1)
        if resume:args.update(resume=str(Path(resume).resolve()))
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        try:
            model.train(**args)
        except BaseException as error:
            write_json(output/'interruption.json',{'type':type(error).__name__,'message':str(error),'resume_path':str(checkpoints/'resume_last.pt')})
            raise
        torch.cuda.synchronize()
        duration=time.perf_counter()-started
        best=Path(model.trainer.best)
        if not best.is_file() or not state['epochs']:raise RuntimeError('training completed without valid checkpoint/metrics')
        final=checkpoints/'best.pt';shutil.copy2(best,final)
        selected=[e for e in state['epochs'] if e['epoch']==state['best_epoch']][-1]
        result={'runtime_seconds':duration,'scope':'training setup, all epochs, validation and plots; excludes dataset preparation',
                'epochs_completed':len(state['epochs']),'best_epoch':state['best_epoch'],'selected_metrics':selected['metrics'],
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'checkpoint_sha256':sha256(final),'smoke':smoke,'effective_args':vars(model.trainer.args)}
        write_json(output/'training_summary.json',result)
        if not smoke:
            result['manifest']=make_model_manifest(final,config,dataset/'dataset_manifest.json',selected['metrics'],state['best_epoch'],environment,provenance,output)
        return result
