"""Generate explicitly synthetic Member 2 geometry and WBF evidence."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from soccertrack.detector_yolo import make_tiles
from soccertrack.phase3.ensemble import fuse_detections


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', help='fresh run directory; default outputs/phase3/member2/synthetic_<UTC>')
    args = parser.parse_args(argv)
    output = Path(args.output).resolve() if args.output else ROOT / 'outputs' / 'phase3' / 'member2' / ('synthetic_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    if output.exists():
        raise FileExistsError(f'choose a fresh output directory: {output}')
    output.mkdir(parents=True)
    # Geometry is deliberately hand-constructed and is not measured video evidence.
    width, height = 170, 130
    tiles = make_tiles(width, height, 100, 80, 20)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.set_aspect('equal')
    for index, (x0, y0, x1, y1) in enumerate(tiles):
        ax.add_patch(plt.Rectangle((x0, y0), x1-x0, y1-y0, fill=False, lw=2))
        ax.text(x0+2, y0+10, f'tile {index}', fontsize=8)
    ax.set(title='Synthetic native-frame tile coverage', xlabel='x (pixels)', ylabel='y (pixels)')
    fig.tight_layout(); fig.savefig(output / 'synthetic_tile_layout.png', dpi=150); plt.close(fig)

    columns = ['frame', 'x', 'y', 'w', 'h', 'score']
    def table(rows):
        return pd.DataFrame(rows, columns=columns).astype({'frame':'int64','x':'float64','y':'float64','w':'float64','h':'float64','score':'float64'})
    inputs = [
        {'model_id':'synthetic_a','class_mapping':{'0':'player'},
         'detections':table([(0, 20, 15, 12, 30, .90), (0, 90, 50, 10, 24, .60)]),
         'coverage':[0, 1], 'weight':1.0},
        {'model_id':'synthetic_b','class_mapping':{'0':'player'},
         'detections':table([(0, 21, 15, 12, 30, .80)]),
         'coverage':[0, 1], 'weight':1.0},
    ]
    fused = fuse_detections(inputs, {'iou_threshold': .55})
    fused.to_csv(output / 'synthetic_fusion.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    for _, row in inputs[0]['detections'].iterrows():
        ax.add_patch(plt.Rectangle((row.x,row.y),row.w,row.h,fill=False,edgecolor='tab:blue',lw=2,label='model A' if row.x == 20 else None))
    for _, row in inputs[1]['detections'].iterrows():
        ax.add_patch(plt.Rectangle((row.x,row.y),row.w,row.h,fill=False,edgecolor='tab:orange',lw=2,ls='--',label='model B' if row.x == 21 else None))
    for _, row in fused.iterrows():
        ax.add_patch(plt.Rectangle((row.x,row.y),row.w,row.h,fill=False,edgecolor='tab:green',lw=2,ls=':',label='WBF output' if row.x == fused.iloc[0].x else None))
    ax.set(xlim=(0,120),ylim=(100,0),xlabel='x (pixels)',ylabel='y (pixels)',title='Synthetic WBF geometry (not model predictions)')
    ax.legend(); fig.tight_layout(); fig.savefig(output / 'synthetic_wbf.png', dpi=150); plt.close(fig)
    output_names = ['synthetic_tile_layout.png','synthetic_wbf.png','synthetic_fusion.csv']
    hashes = {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in output_names}
    summary = {'scientific_status':'synthetic','frames':2,'coverage':[0,1],
               'empty_frame':[1],'input_detection_count':3,'fused_detection_count':len(fused),
               'fused_score_policy':'arithmetic mean of cluster member scores; no calibration claimed',
               'runtime_scope':'not benchmarked','outputs':output_names,'sha256':hashes}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
