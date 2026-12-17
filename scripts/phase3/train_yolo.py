"""Offline resource-bounded YOLOv8n fine-tuning with explicit resume."""
import argparse
import json
from pathlib import Path
import yaml
from soccertrack.config import load_data_sources
from soccertrack.phase3.training import train_model

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--dataset',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--split',choices=['train'],default='train')
    p.add_argument('--registry',type=Path,help='reserved; initial local weights from approved data_sources.yaml')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',type=Path)
    p.add_argument('--imgsz',type=int)
    p.add_argument('--batch',type=int)
    p.add_argument('--epochs',type=int)
    p.add_argument('--lr0',type=float,help='bounded learning-rate comparison; recorded in requested config')
    p.add_argument('--stop-after',type=int,help='explicit prefix stop; keeps configured scheduler horizon')
    a=p.parse_args()
    config=yaml.safe_load(a.config.read_text())
    for name in ('imgsz','batch','epochs','lr0'):
        if getattr(a,name) is not None:config['train'][name]=getattr(a,name)
    if a.stop_after is not None:config['stop_after_epochs']=a.stop_after
    manifest=json.loads((a.dataset/'dataset_manifest.json').read_text())
    result=train_model(manifest,config,load_data_sources()['weights'],a.output,dataset_root=a.dataset,smoke=a.smoke,resume=a.resume)
    print(json.dumps({k:v for k,v in result.items() if k not in ('manifest','effective_args')},indent=2))

if __name__ == '__main__':
    main()
