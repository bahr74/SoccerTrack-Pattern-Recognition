"""Reproducible native-tile datasets, restricted to approved train/validation."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from numbers import Integral

ACTIVE_SPLITS = {'train': ('118575','118576','118577','118578','128058'), 'val': ('117093',)}
OUTPUT_ROOT = (Path(__file__).resolve().parents[3]/'outputs/phase3/member1').resolve()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    """Atomically publish manifests/progress inside the caller's output tree."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def assert_split_integrity(splits):
    if set(splits) != {'train','val'}:
        raise ValueError('only train and val permitted')
    seen = set()
    for split, ids in splits.items():
        if not ids or len(ids)!=len(set(ids)) or seen.intersection(ids):
            raise ValueError('duplicate IDs or match-level split leakage')
        if set(ids)!=set(ACTIVE_SPLITS[split]):
            raise ValueError('approved active match IDs required; optional/test forbidden')
        seen.update(ids)


def sample_frames(num_frames, stride=10, maximum=None):
    """Stable evenly distributed subset of the stride grid, without random seeking."""
    if any(isinstance(v,bool) or not isinstance(v,Integral) or v<=0 for v in (num_frames,stride)):
        raise ValueError('positive integer frame count/stride required')
    if maximum is not None and (type(maximum) is not int or maximum<=0):
        raise ValueError('positive integer maximum required')
    ids=list(range(0,num_frames,stride))
    if maximum is not None and len(ids)>maximum:
        return [ids[len(ids)//2]] if maximum==1 else [ids[i*(len(ids)-1)//(maximum-1)] for i in range(maximum)]
    return ids


def box_to_tile(box, tile, image_size, min_visible_fraction=0.5, min_side_px=2):
    """Clip xywh, intersect xyxy tile, normalize using actual individual crop size."""
    if len(box)!=4 or len(tile)!=4 or len(image_size)!=2:
        raise ValueError('expected xywh, xyxy tile and (width,height)')
    if not all(math.isfinite(float(v)) for v in (*box,*tile,*image_size)):
        raise ValueError('nonfinite annotation/geometry')
    width,height=image_size
    tx0,ty0,tx1,ty1=tile
    if not (width>1 and height>1 and 0<=tx0<tx1<=width and 0<=ty0<ty1<=height):
        raise ValueError('invalid tile/image bounds')
    if not 0<=min_visible_fraction<=1 or min_side_px<=1:
        raise ValueError('invalid partial-box thresholds')
    x,y,w,h=map(float,box)
    if w<=1 or h<=1:return None
    x0,y0,x1,y1=max(0.,x),max(0.,y),min(float(width),x+w),min(float(height),y+h)
    if x1-x0<=1 or y1-y0<=1:return None
    ix0,iy0,ix1,iy1=max(x0,tx0),max(y0,ty0),min(x1,tx1),min(y1,ty1)
    iw,ih=ix1-ix0,iy1-iy0
    visible=max(0.,iw)*max(0.,ih)/((x1-x0)*(y1-y0))
    if iw<min_side_px or ih<min_side_px or visible+1e-12<min_visible_fraction:return None
    local=[ix0-tx0,iy0-ty0,iw,ih]
    tw,th=tx1-tx0,ty1-ty0
    return {'tile_xywh':local,'yolo_cxcywh':[(local[0]+iw/2)/tw,(local[1]+ih/2)/th,iw/tw,ih/th], 'visible_fraction':visible}


def verify_dataset(manifest, root, verify_hashes=True):
    """Independently decode saved tiles and round-trip every serialized label."""
    import cv2
    import numpy as np
    assert_split_integrity(manifest['splits'])
    root=Path(root).resolve()
    seen=set();labels=empty=0
    for item in manifest['tiles']:
        identity=(item['match'],item['frame'],tuple(item['tile_xyxy']))
        if identity in seen:raise ValueError('duplicate source identifier')
        seen.add(identity)
        if item['match'] not in manifest['splits'][item['split']]:raise ValueError('tile split leakage')
        files=[(root/item[k]).resolve() for k in ('image','label')]
        if any(not p.is_relative_to(root) for p in files):raise ValueError('dataset path escape')
        if verify_hashes:
            for key,path in zip(('image_sha256','label_sha256'),files):
                if sha256(path)!=item[key]:raise ValueError('dataset SHA-256 mismatch')
        image=cv2.imread(str(files[0]))
        if image is None or list(image.shape[:2][::-1])!=item['size']:raise ValueError('image-label geometry mismatch')
        lines=files[1].read_text().splitlines()
        if len(lines)!=len(item['boxes']):raise ValueError('image-label row mismatch')
        empty+=not lines;labels+=len(lines)
        for line,record in zip(lines,item['boxes']):
            values=line.split()
            if len(values)!=5 or values[0]!='0':raise ValueError('invalid class/label')
            normalized=np.array(values[1:],dtype=float)
            if not np.isfinite(normalized).all() or (normalized<0).any() or (normalized>1).any():raise ValueError('invalid normalized label')
            if not np.allclose(normalized,record['yolo_cxcywh'],atol=5.1e-9,rtol=0):raise ValueError('serialized conversion mismatch')
            expected=box_to_tile(record['source_xywh'],item['tile_xyxy'],item['frame_size'],**manifest['partial_boxes'])
            if expected is None or not np.allclose(expected['tile_xywh'],record['tile_xywh']):raise ValueError('source round-trip mismatch')
    return {'tiles_verified':len(seen),'labels_verified':labels,'empty_tiles':empty,'hashes_verified':verify_hashes,'split_leakage':False}


def prepare_dataset(sources: dict, config: dict, output_root: Path) -> dict:
    import cv2
    import yaml
    import time
    from soccertrack import data_io
    from soccertrack.detector_yolo import make_tiles
    from soccertrack.config import load_config
    splits={k:list(v) for k,v in ACTIVE_SPLITS.items()}
    assert_split_integrity(splits)
    current=load_config()['project']['split']
    if current.get('use_train_optional') or current.get('use_val_optional'):raise ValueError('optional matches not authorized')
    for split in splits:
        if set(current[split])!=set(splits[split]):raise ValueError('project split changed')
    root=Path(output_root).resolve()
    if any(root.is_relative_to(Path(p).resolve()) for p in sources.get('read_only_roots',[])):
        raise PermissionError('cannot write beneath a read-only dataset root')
    if not root.is_relative_to(OUTPUT_ROOT):raise ValueError('output must be under outputs/phase3/member1')
    if root.exists():raise FileExistsError('fresh dataset destination required; reuse a verified existing manifest instead')
    for match in sum(splits.values(),[]):
        for key in ('clip','mot'):
            if not Path(sources['matches'][match][key]).is_file():raise FileNotFoundError(f'missing approved {match} {key}')
    root.mkdir(parents=True)
    start=time.perf_counter()
    manifest={'schema_version':'phase3-dataset-1.0','scientific_status':'development','splits':splits,
        'frame_indexing':'source and canonical zero-based','sampling':config['sampling'],
        'partial_boxes':config['partial_boxes'],'tile_config':config['tile'],
        'empty_tile_policy':'retain every sampled empty tile','annotation_protocol':'players only; no visibility or physiological labels','matches':{},'tiles':[]}
    for split,matches in splits.items():
        for folder in ('images','labels'):(root/folder/split).mkdir(parents=True)
        for match in matches:
            source=sources['matches'][match]
            info=data_io.video_info(Path(source['clip']))
            raw=data_io.read_mot_raw(Path(source['mot']))
            tracks,issues=data_io.mot_to_tracks(raw,(info['width'],info['height']))
            if raw.empty or raw.frame.min()!=0:raise ValueError('expected zero-based nonempty annotations')
            count=int(raw.frame.max())+1
            frame_ids=sample_frames(count,config['sampling']['stride'],config['sampling'][f'max_frames_per_{split}_match'])
            manifest['matches'][match]={'split':split,'video':info,'annotation_frames':count,'annotation_rows':len(raw),'clean_rows':len(tracks),'issues':issues,
                'mot_sha256':sha256(Path(source['mot'])),'clip_identity':{'filename':Path(source['clip']).name,'bytes':Path(source['clip']).stat().st_size},
                'sampled_frames':frame_ids,'decoded_frames':[]}
            groups={int(f):d for f,d in tracks.groupby('frame')}
            for frame_id,image in data_io.iter_frames(Path(source['clip']),frame_ids):
                if list(image.shape[:2][::-1])!=[info['width'],info['height']]:raise ValueError('header/decode mismatch')
                manifest['matches'][match]['decoded_frames'].append(frame_id)
                for tile in make_tiles(info['width'],info['height'],config['tile']['width'],config['tile']['height'],config['tile']['overlap_px']):
                    x0,y0,x1,y1=tile
                    identifier=f'{match}__f{frame_id:06d}__x{x0}_y{y0}'
                    image_rel=f'images/{split}/{identifier}.jpg';label_rel=f'labels/{split}/{identifier}.txt'
                    boxes=[]
                    for row in groups.get(frame_id,tracks.iloc[:0]).itertuples():
                        box=[row.x,row.y,row.w,row.h]
                        converted=box_to_tile(box,tile,(info['width'],info['height']),**config['partial_boxes'])
                        if converted is not None:boxes.append({'source_track_id':int(row.track_id),'source_xywh':box,**converted})
                    if not cv2.imwrite(str(root/image_rel),image[y0:y1,x0:x1],[cv2.IMWRITE_JPEG_QUALITY,95]):raise OSError('tile write failed')
                    (root/label_rel).write_text(''.join('0 '+' '.join(f'{v:.8f}' for v in b['yolo_cxcywh'])+'\n' for b in boxes))
                    manifest['tiles'].append({'id':identifier,'match':match,'split':split,'frame':frame_id,'tile_xyxy':list(tile),'frame_size':[info['width'],info['height']],
                        'size':[x1-x0,y1-y0],'image':image_rel,'label':label_rel,'image_sha256':sha256(root/image_rel),'label_sha256':sha256(root/label_rel),'boxes':boxes})
            if manifest['matches'][match]['decoded_frames']!=frame_ids:raise ValueError('requested frames missing from video')
            write_json(root/'preparation_progress.json',{'completed_matches':list(manifest['matches']),'tiles':len(manifest['tiles'])})
            print(f'Prepared {match} ({split}): {len(frame_ids)} source frames, cumulative {len(manifest["tiles"])} tiles',flush=True)
    (root/'dataset.yaml').write_text(yaml.safe_dump({'train':'images/train','val':'images/val','names':{0:'player'},'nc':1},sort_keys=False))
    manifest['verification']=verify_dataset(manifest,root)
    manifest['preparation_seconds']=time.perf_counter()-start
    write_json(root/'dataset_manifest.json',manifest)
    return manifest
