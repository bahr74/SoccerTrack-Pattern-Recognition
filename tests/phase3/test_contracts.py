"""Synthetic only: canonical compatibility and fail-closed handoffs."""
import copy
import json
from pathlib import Path
import pandas as pd
import pytest
from soccertrack import contracts as canonical
from soccertrack.phase3 import contracts as c
FIX = Path(__file__).parent / 'fixtures'

@pytest.mark.parametrize('kind,file', [('detections','detections.csv'),('tracks','tracks.csv'),('pitch_tracks','pitch_tracks.csv')])
def test_round_trip(kind, file, tmp_path):
    df = c.read_table(FIX/file, kind)
    target = tmp_path/file
    c.write_table(df, target, kind)
    assert target.read_bytes() == (FIX/file).read_bytes()
    assert df.frame.dtype == 'int64'
    assert (df.x.dtype if kind != 'pitch_tracks' else df.x_m.dtype) == 'float64'

def test_canonical_identity():
    assert c.validate_detections is canonical.validate_detections
    assert c.validate_tracks is canonical.validate_tracks
    assert c.validate_pitch_tracks is canonical.validate_pitch_tracks

@pytest.mark.parametrize('field,value',[('w',1),('score',1.1),('x',-1),('frame',-1),('h',float('nan'))])
def test_invalid_detection(field,value):
    df = c.read_table(FIX/'detections.csv','detections')
    df.loc[0,field]=value
    with pytest.raises(c.ContractError): c.validate_detections(df)

def test_duplicate_tracks_and_empty_tables():
    df=c.read_table(FIX/'tracks.csv','tracks')
    with pytest.raises(c.ContractError): c.validate_tracks(pd.concat([df.iloc[:1],df.iloc[:1]]))
    for file,kind in [('tracks.csv','tracks'),('detections.csv','detections'),('pitch_tracks.csv','pitch_tracks')]:
        assert c.read_table(FIX/file,kind).iloc[:0].empty
    assert c.validate_tracks(df.iloc[:0]).empty

def test_empty_frame_coverage():
    coverage=json.loads((FIX/'coverage.json').read_text())
    df=c.read_table(FIX/'detections.csv','detections')
    assert set(coverage['frames'])-set(df.frame)=={1}

@pytest.mark.parametrize('file,kind', [('detections.csv','detections'),('tracks.csv','tracks')])
def test_canonical_metadata(file,kind,tmp_path):
    meta=c.read_run_meta(FIX/file)
    assert c.validate_run_meta(meta) is meta
    df=c.read_table(FIX/file,kind)
    if kind=='detections':c.validate_detections(df,meta)
    c.write_table(df,tmp_path/file,kind)
    c.write_run_meta(meta,tmp_path/file)
    assert c.read_run_meta(tmp_path/file)==meta

def test_model_example_and_missing_field():
    m=json.loads((FIX/'model_manifest.json').read_text())
    assert c.validate_model_manifest(m) is m
    del m['training_data_manifest']
    with pytest.raises(c.ContractError): c.validate_model_manifest(m)

@pytest.mark.parametrize('key,value',[('checkpoint_sha256','bad'),('training_split','val'),('class_mapping',{'0':'person'}),('best_epoch',True)])
def test_invalid_model(key,value):
    m=json.loads((FIX/'model_manifest.json').read_text());m[key]=value
    with pytest.raises(c.ContractError): c.validate_model_manifest(m)

def test_experiment_example():
    e=json.loads((FIX/'experiment_manifest.json').read_text())
    assert c.validate_experiment_manifest(e) is e

@pytest.mark.parametrize('updates',[
    {'split':'test','match_ids':['128057']}, {'split':'val','match_ids':['132831']},
    {'frame_indices':[0,2]}, {'frame_indices':[0,0]}, {'frame_indices':[True]},
    {'input_hashes':{'fixture':'bad'}}, {'output_hashes':{}},
])
def test_rejected_experiment(updates):
    e=json.loads((FIX/'experiment_manifest.json').read_text());e.update(updates)
    with pytest.raises(c.ContractError):c.validate_experiment_manifest(e)

def test_local_registry(tmp_path):
    registry=json.loads((FIX/'registry.json').read_text())
    assert c.resolve_artifact('fixture',registry,FIX)==(FIX/'artifact.txt').resolve()
    with pytest.raises(FileNotFoundError):c.resolve_artifact('unknown',registry,FIX)
    with pytest.raises(FileNotFoundError):c.resolve_artifact('fixture',registry,tmp_path)
    registry['fixture']['sha256']='0'*64
    with pytest.raises(c.ContractError):c.resolve_artifact('fixture',registry,FIX)

@pytest.mark.parametrize('path',['../artifact.txt','C:/outside/artifact.txt'])
def test_registry_escape(path):
    registry=json.loads((FIX/'registry.json').read_text());registry['fixture']['path']=path
    with pytest.raises(c.ContractError):c.resolve_artifact('fixture',registry,FIX)

def test_config_hash():
    assert c.config_digest({'a':1,'b':2})==c.config_digest({'b':2,'a':1})
    assert c.config_digest({'a':1})!=c.config_digest({'a':2})
