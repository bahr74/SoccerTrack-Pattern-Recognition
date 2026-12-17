"""No dataset, network, model loading or scientific experiment execution."""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path
import pytest
import yaml
ROOT=Path(__file__).resolve().parents[2]

def test_all_configs_parse_and_test_disabled():
    for path in (ROOT/'configs/phase3').glob('*.yaml'):
        assert yaml.safe_load(path.read_text())['schema_version']=='phase3-1.0'
    for name in ('project','evaluation'):
        assert yaml.safe_load((ROOT/f'configs/phase3/{name}.yaml').read_text())['held_out_enabled'] is False
    assert yaml.safe_load((ROOT/'configs/phase3/workload.yaml').read_text())['metric_analytics_enabled'] is False

def test_ownership_unique_and_paths_exist():
    owners=json.loads((ROOT/'docs/phase3/ownership.json').read_text())['members']
    files=[p for paths in owners.values() for p in paths]
    assert len(files)==len(set(files))
    assert all((ROOT/p).is_file() for p in files)

def test_notebooks_are_unexecuted_scaffolds():
    paths=list((ROOT/'notebooks/phase3').glob('*.ipynb'))+[ROOT/'notebooks/phase3_final.ipynb']
    assert len(paths)==6
    for path in paths:
        notebook=json.loads(path.read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            assert cell.get('execution_count') is None
            assert not cell.get('outputs')

def test_syntax():
    for directory in ('src/soccertrack/phase3','scripts/phase3','demos/phase3','tests/phase3'):
        for path in (ROOT/directory).glob('*.py'):ast.parse(path.read_text(),filename=str(path))

def test_safe_imports_without_model_backends():
    names=[p.stem for p in (ROOT/'src/soccertrack/phase3').glob('*.py') if p.stem!='__init__']
    code="import importlib,sys; [importlib.import_module('soccertrack.phase3.'+name) for name in "+repr(names)+"]; assert not ({'torch','ultralytics','cv2'} & set(sys.modules))"
    result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr

def test_experiment_registry():
    r=json.loads((ROOT/'docs/phase3/experiment_registry.json').read_text())
    assert len(r['validation_detection']['frame_indices'])==598
    assert r['validation_tracking']['frame_indices']==list(range(1500))
    assert len({x['id'] for x in r['experiments']})==len(r['experiments'])
    assert all(x['status']=='planned' and x['priority'] in ('P0','P1','P2') for x in r['experiments'])

@pytest.mark.parametrize('script',sorted((ROOT/'scripts/phase3').glob('*.py')))
def test_help_and_explicit_failure(script):
    result=subprocess.run([sys.executable,'-B',str(script),'--help'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    result=subprocess.run([sys.executable,'-B',str(script),'--config','not-opened.yaml','--output','not-created'],capture_output=True,text=True)
    assert result.returncode!=0 and 'NotImplementedError' in result.stderr
    result=subprocess.run([sys.executable,'-B',str(script),'--config','not-opened.yaml','--output','not-created','--split','test'],capture_output=True,text=True)
    assert result.returncode!=0 and 'invalid choice' in result.stderr
    assert not (ROOT/'not-created').exists()

def test_local_markdown_links():
    for path in list((ROOT/'docs/phase3').rglob('*.md'))+[ROOT/'START_HERE.md']:
        for target in re.findall(r'(?<!!)\[[^\]]+\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if '://' in target or target.startswith('#'):continue
            assert (path.parent/target.split('#')[0]).exists(),(path,target)
