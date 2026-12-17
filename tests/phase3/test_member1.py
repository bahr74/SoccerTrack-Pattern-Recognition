"""Synthetic Member 1 geometry, integrity, augmentation and CLI tests; no real data."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from soccertrack.phase3 import dataset_yolo as d
from soccertrack.phase3.augmentation import build_augmentation,preview_augmentation

def test_boundary_conversion_from_shared_case():
    case=json.loads((Path(__file__).parent/'fixtures/member_cases.json').read_text())['member1']['boundary_box']
    value=d.box_to_tile(case['source_xywh'],[40,0,100,80],case['frame_size'])
    assert value['tile_xywh']==case['expected_tile_xywh']
    assert value['yolo_cxcywh']==pytest.approx(case['expected_yolo_cxcywh'])
    assert value['visible_fraction']==pytest.approx(2/3)
    assert d.box_to_tile([15,10,30,20],[40,0,100,80],[100,80]) is None

def test_tile_offset_and_edge_clamp():
    a=d.box_to_tile([45,25,10,20],[40,20,100,80],[100,80])
    assert a['tile_xywh']==[5,5,10,20]
    assert a['yolo_cxcywh']==pytest.approx([10/60,15/60,10/60,20/60])
    b=d.box_to_tile([-5,0,15,10],[0,0,100,80],[100,80])
    assert b['tile_xywh']==[0,0,10,10]

@pytest.mark.parametrize('box',[[0,0,0,3],[0,0,-2,3],[0,0,3,1],[101,0,4,4]])
def test_reject_degenerate(box):
    assert d.box_to_tile(box,[0,0,100,80],[100,80]) is None

@pytest.mark.parametrize('box',[[0,0,float('nan'),4],[float('inf'),0,4,4]])
def test_nonfinite_annotations(box):
    with pytest.raises(ValueError):d.box_to_tile(box,[0,0,100,80],[100,80])

def test_sampling_deterministic_and_spans_clip():
    assert d.sample_frames(21,10)==[0,10,20]
    assert d.sample_frames(101,10,3)==[0,50,100]
    assert d.sample_frames(101,10,3)==d.sample_frames(101,10,3)
    assert d.sample_frames(101,10,1)==[50]

@pytest.mark.parametrize('args',[(0,10,None),(100,0,None),(100,10,0),(True,10,None)])
def test_invalid_sampling(args):
    with pytest.raises(ValueError):d.sample_frames(*args)

def test_split_leakage_and_optional_forbidden():
    splits={k:list(v) for k,v in d.ACTIVE_SPLITS.items()}
    d.assert_split_integrity(splits)
    for match in ['118575','128057','117092']:
        wrong=copy.deepcopy(splits);wrong['val']=[match]
        with pytest.raises(ValueError):d.assert_split_integrity(wrong)

def test_flip_preserves_normalized_geometry():
    image=np.arange(3*8*3,dtype=np.uint8).reshape(3,8,3)
    labels=np.array([[0,.2,.4,.1,.3]])
    flipped,other=preview_augmentation(image,labels)
    assert np.array_equal(flipped[:,0],image[:,-1])
    assert other[0].tolist()==pytest.approx([0,.8,.4,.1,.3])
    assert labels[0,1]==.2
    assert preview_augmentation(image,[])[1].shape==(0,5)

def test_augmentation_explicit_defaults():
    a=build_augmentation({'fliplr':.5},42)
    assert a['fliplr']==.5 and a['mosaic']==0 and a['scale']==0 and a['translate']==0
    for c in [{'flipud':1},{'mosaic':float('nan')},{'unknown':1}]:
        with pytest.raises(ValueError):build_augmentation(c,42)

def test_end_to_end_synthetic_dataset(tmp_path,monkeypatch):
    import cv2
    import soccertrack.config
    monkeypatch.setattr(d,'OUTPUT_ROOT',tmp_path)
    sources={'matches':{},'read_only_roots':[]}
    # Only synthetic temporary files; approved IDs exercise the production split gate.
    for match in sum((list(v) for v in d.ACTIVE_SPLITS.values()),[]):
        video=tmp_path/f'{match}.avi';mot=tmp_path/f'{match}.txt'
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),25,(64,48))
        assert writer.isOpened()
        for f in range(3):writer.write(np.full((48,64,3),[20,100,20],np.uint8))
        writer.release()
        mot.write_text('0,1,10,10,12,24,-1,-1,-1,-1\n2,1,12,10,12,24,-1,-1,-1,-1\n')
        sources['matches'][match]={'clip':str(video),'mot':str(mot)}
    cfg={'sampling':{'stride':1,'max_frames_per_train_match':3,'max_frames_per_val_match':3},'tile':{'width':48,'height':48,'overlap_px':8},'partial_boxes':{'min_visible_fraction':.5,'min_side_px':2}}
    root=tmp_path/'prepared'
    result=d.prepare_dataset(sources,cfg,root)
    assert result['verification']['tiles_verified']==36
    assert result['verification']['empty_tiles']>=12
    assert result['matches']['117093']['sampled_frames']==[0,1,2]
    assert not result['verification']['split_leakage']
    d.verify_dataset(result,root)
    with pytest.raises(FileExistsError):d.prepare_dataset(sources,cfg,root)
    duplicate=copy.deepcopy(result);duplicate['tiles'].append(duplicate['tiles'][0])
    with pytest.raises(ValueError,match='duplicate'):d.verify_dataset(duplicate,root)
    label=root/result['tiles'][0]['label'];label.write_text('0 .1 .1 .2 .2\n')
    with pytest.raises(ValueError,match='SHA-256'):d.verify_dataset(result,root)

def test_readonly_output_gate_before_data_access(tmp_path,monkeypatch):
    monkeypatch.setattr(d,'OUTPUT_ROOT',tmp_path)
    with pytest.raises(PermissionError):d.prepare_dataset({'read_only_roots':[str(tmp_path)]},{},tmp_path/'out')

def test_train_split_gate_before_weights_or_backend():
    from soccertrack.phase3.training import train_model
    with pytest.raises(ValueError):train_model({'splits':{'test':['128057']}},{},{},Path('not-created'))


def test_resume_cannot_point_to_historical_weights():
    from soccertrack.phase3.training import train_model,ROOT
    splits={k:list(v) for k,v in d.ACTIVE_SPLITS.items()}
    with pytest.raises(PermissionError,match='own recovery'):
        train_model({'splits':splits},{},{},ROOT/'outputs/phase3/member1/nonexistent_guard_test',
                    resume=ROOT/'historical-model-must-not-be-opened.pt')
    assert not (ROOT/'outputs/phase3/member1/nonexistent_guard_test').exists()

@pytest.mark.parametrize('name',['prepare_yolo_dataset','train_yolo'])
def test_cli_help_and_test_rejection(name):
    root=Path(__file__).resolve().parents[2]
    script=root/f'scripts/phase3/{name}.py'
    result=subprocess.run([sys.executable,'-B',str(script),'--help'],capture_output=True,text=True)
    assert result.returncode==0
    result=subprocess.run([sys.executable,'-B',str(script),'--config','not-opened','--output','not-created','--split','test'],capture_output=True,text=True)
    assert result.returncode!=0
    assert not (root/'not-created').exists()


@pytest.mark.data
def test_saved_real_dataset_integrity():
    import os
    value=os.environ.get('SOCCERTRACK_MEMBER1_RUN')
    if not value:pytest.skip('set SOCCERTRACK_MEMBER1_RUN to an approved generated Member 1 run')
    run=Path(value).resolve()
    assert run.is_relative_to(d.OUTPUT_ROOT)
    m=json.loads((run/'dataset/dataset_manifest.json').read_text())
    actual=d.verify_dataset(m,run/'dataset')
    assert actual==m['verification']
    assert len(m['matches'])==6


@pytest.mark.data
def test_saved_training_selection_and_checkpoint():
    import os
    value=os.environ.get('SOCCERTRACK_MEMBER1_RUN')
    if not value:pytest.skip('set SOCCERTRACK_MEMBER1_RUN to an approved generated Member 1 run')
    run=Path(value).resolve()
    assert run.is_relative_to(d.OUTPUT_ROOT)
    import pandas as pd
    from soccertrack.phase3.contracts import validate_model_manifest
    manifest=json.loads((run/'primary/model_manifest.json').read_text())
    validate_model_manifest(manifest)
    root=Path(__file__).resolve().parents[2]
    assert d.sha256(root/manifest['checkpoint_path'])==manifest['checkpoint_sha256']
    assert d.sha256(root/manifest['training_data_manifest'])==manifest['training_data_manifest_sha256']
    progress=json.loads((run/'primary/progress.json').read_text())
    best=max(e['fitness'] for e in progress['epochs'])
    selected=[e for e in progress['epochs'] if e['epoch']==manifest['best_epoch']][0]
    assert selected['fitness']==best
    table=pd.read_csv(run/'primary/fit/results.csv')
    values=table.drop(columns=['epoch','time']).to_numpy(float)
    assert np.isfinite(values).all()
    assert float(table['metrics/mAP50-95(B)'].max())==pytest.approx(best,abs=1e-5)
    import torch
    checkpoint=torch.load(root/manifest['checkpoint_path'],map_location='cpu',weights_only=False)
    model=checkpoint.get('ema') or checkpoint.get('model')
    assert model.names=={0:'player'}
    assert all(torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point())
    recovery=torch.load(run/'primary/checkpoints/resume_last.pt',map_location='cpu',weights_only=False)
    assert recovery['optimizer'] is not None and recovery['epoch']>=0

