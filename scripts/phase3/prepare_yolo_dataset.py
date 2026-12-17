"""Prepare native training/validation tiles without downloads or held-out access."""
import argparse
from pathlib import Path
import yaml
from soccertrack.config import load_data_sources
from soccertrack.phase3.dataset_yolo import prepare_dataset, verify_dataset
import json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--split',choices=['train'],default='train',help='prepares approved train and val as one leak-checked dataset')
    p.add_argument('--registry',type=Path,help='reserved artifact registry; source paths come from approved data_sources.yaml')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--verify-existing',action='store_true')
    a=p.parse_args()
    if a.verify_existing:
        m=json.loads((a.output/'dataset_manifest.json').read_text())
        print(json.dumps(verify_dataset(m,a.output),indent=2))
    else:
        m=prepare_dataset(load_data_sources(),yaml.safe_load(a.config.read_text()),a.output)
        print(json.dumps(m['verification'],indent=2))

if __name__ == '__main__':
    main()
