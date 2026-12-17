"""Member 1 evidence and cache-backed reproduction tools; train/validation only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from soccertrack.phase3.dataset_yolo import sha256,write_json,verify_dataset

ROOT=Path(__file__).resolve().parents[2]


def generate_figures(run):
    import os
    os.environ['MPLCONFIGDIR']=str(run/'mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cv2
    import numpy as np
    from soccertrack.phase3.augmentation import preview_augmentation
    dataset=run/'dataset';m=json.loads((dataset/'dataset_manifest.json').read_text())
    out=run/'figures';out.mkdir(exist_ok=True)
    def save(fig,name):fig.savefig(out/name,dpi=160,bbox_inches='tight');plt.close(fig)
    def draw(ax,item,flip=False):
        image=cv2.imread(str(dataset/item['image']))
        labels=np.array([[0,*b['yolo_cxcywh']] for b in item['boxes']]).reshape(-1,5)
        if flip:image,labels=preview_augmentation(image,labels)
        ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        h,w=image.shape[:2]
        for _,cx,cy,bw,bh in labels:
            ax.add_patch(plt.Rectangle(((cx-bw/2)*w,(cy-bh/2)*h),bw*w,bh*h,fill=False,color='yellow',linewidth=1))
        ax.set_title(f'{item["split"]} / {item["match"]} / frame {item["frame"]}'+(' / horizontal flip' if flip else ''),fontsize=9)
        ax.set_xlabel('tile x (pixels)');ax.set_ylabel('tile y (pixels)')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    matches=list(m['matches'])
    axes[0].bar(matches,[len(m['matches'][k]['sampled_frames']) for k in matches],color=['#2073b4']*5+['#e07825']);axes[0].set_ylabel('sampled source frames');axes[0].tick_params(axis='x',rotation=35)
    axes[0].set_title('Match-level sampling (five train, one validation)')
    for split,color in [('train','#2073b4'),('val','#e07825')]:
        vals=[b['source_xywh'][3] for t in m['tiles'] if t['split']==split for b in t['boxes']]
        axes[1].hist(vals,bins=20,alpha=.55,label=split,color=color)
    axes[1].set_xlabel('original player height (pixels)');axes[1].set_ylabel('tile-label count (overlap duplicates included)');axes[1].legend();axes[1].set_title('Player scale in retained tile labels')
    axes[2].bar(['train','val'],[sum(t['split']==s for t in m['tiles']) for s in ['train','val']]);axes[2].set_ylabel('tiles');axes[2].set_title(f'{len(m["tiles"])} tiles; {m["verification"]["empty_tiles"]} empty retained')
    save(fig,'dataset_distribution.png')
    selected=[next(t for t in m['tiles'] if t['match']==match and len(t['boxes'])>=3) for match in ['118575','118578','117093']]
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for ax,item in zip(axes,selected):draw(ax,item)
    save(fig,'label_alignment_examples.png')
    item=selected[0];fig,axes=plt.subplots(1,2,figsize=(12,5));draw(axes[0],item);draw(axes[1],item,True)
    fig.suptitle('Deterministic flip illustration; boxes transform with the image (not complete stochastic replay)')
    save(fig,'augmentation_flip.png')
    item=next(t for t in m['tiles'] if any(b['visible_fraction']<.999 for b in t['boxes']))
    partial=next(b for b in item['boxes'] if b['visible_fraction']<.999)
    fig,ax=plt.subplots(figsize=(10,6));draw(ax,item)
    fig.text(.02,.01,f'Tile xyxy: {item["tile_xyxy"]}; source xywh: {partial["source_xywh"]}\nVisible fraction={partial["visible_fraction"]:.3f}; normalized cx,cy,w,h='+str([round(v,5) for v in partial['yolo_cxcywh']]),fontsize=9)
    save(fig,'boundary_conversion.png')
    fig,ax=plt.subplots(figsize=(13,4));ax.axis('off')
    boxes=[('Local COCO YOLOv8n\n80 pretrained classes',.01),('Conv / C2f / SPPF\ntransfer backbone + neck',.25),('Multiscale P3/P4/P5\nanchor-free Detect',.50),('One player class\ntrain-only fine-tuning',.75)]
    for text,x in boxes:
        ax.add_patch(plt.Rectangle((x,.3),.22,.45,facecolor='#e5f1fc',edgecolor='#265d85'))
        ax.text(x+.11,.525,text,ha='center',va='center',fontsize=11)
        if x<.75:ax.annotate('',xy=(x+.24,.525),xytext=(x+.22,.525),arrowprops={'arrowstyle':'->'})
    ax.text(.5,.05,'Native 1280x1080 tiles â†’ letterboxed training input â†’ box / class / DFL losses â†’ validation mAP50:95 selection',ha='center',fontsize=10)
    save(fig,'transfer_learning_architecture.png')
    summaries=[]
    for path in run.glob('*/fit/results.csv'):
        import pandas as pd
        data=pd.read_csv(path);data.columns=data.columns.str.strip()
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for key in ['train/box_loss','train/cls_loss','train/dfl_loss']:axes[0].plot(data.epoch,data[key],label=key)
        for key in ['val/box_loss','val/cls_loss','val/dfl_loss']:axes[1].plot(data.epoch,data[key],label=key)
        for key in ['metrics/mAP50(B)','metrics/mAP50-95(B)']:axes[2].plot(data.epoch,data[key],label=key)
        for ax in axes:ax.set_xlabel('epoch (one-based)');ax.legend(fontsize=8);ax.grid(alpha=.2)
        axes[0].set_ylabel('training loss');axes[1].set_ylabel('validation loss');axes[2].set_ylabel('tile validation AP (fraction)')
        fig.suptitle(path.parents[1].name+' â€” real recorded training results')
        save(fig,f'{path.parents[1].name}_curves.png')
        summaries.append(str(path.relative_to(run)))
    write_json(run/'figure_inventory.json',{'figures':[str(p.relative_to(run)) for p in out.glob('*.png')],'training_tables':summaries})


def compare_tiles(run,training_name='primary'):
    from soccertrack.config import load_data_sources
    from soccertrack.phase3.training import offline_runtime
    out=run/'tile_comparison'
    config=json.loads((run/training_name/'requested_config.json').read_text())
    if (out/'comparison.json').is_file():
        cached=json.loads((out/'comparison.json').read_text())
        if cached['fine_tuned']['checkpoint_sha256']!=sha256(run/training_name/'checkpoints/best.pt'):
            raise ValueError('cached tile comparison belongs to a different checkpoint')
        original=Path(load_data_sources()['weights']['yolov8n_coco'])
        if cached['pretrained']['checkpoint_sha256']!=config['initial_weights_sha256'] or sha256(original)!=config['initial_weights_sha256']:
            raise ValueError('cached pretrained comparison provenance mismatch')
        return cached
    paths={'pretrained':Path(load_data_sources()['weights']['yolov8n_coco']),
           'fine_tuned':run/training_name/'checkpoints/best.pt'}
    if sha256(paths['pretrained'])!=config['initial_weights_sha256']:
        raise ValueError('pretrained comparison weights differ from approved provenance')
    values={}
    with offline_runtime(out):
        import torch
        from ultralytics import YOLO
        for name,path in paths.items():
            model=YOLO(str(path.resolve()),task='detect')
            write_json(out/f'{name}_architecture.json',{'names':model.names,
                'parameters':sum(p.numel() for p in model.model.parameters()),
                'module_counts':{kind:sum(type(m).__name__==kind for m in model.model.modules()) for kind in sorted({type(m).__name__ for m in model.model.modules()})},
                'strides':model.model.stride.tolist(),'model_yaml':model.model.yaml})
            start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
            metrics=model.val(data=str((run/training_name/'runtime_dataset.yaml').resolve()),
                imgsz=config['train']['imgsz'],batch=config['train']['batch'],device=0,workers=0,
                classes=[0],single_cls=True,conf=.001,iou=.7,max_det=300,half=False,plots=True,
                project=str(out.resolve()),name=name,verbose=False,save_json=False)
            torch.cuda.synchronize()
            values[name]={'scope':'Ultralytics sampled tile validation, not canonical full-frame E3',
                'metrics':{k:float(v) for k,v in metrics.results_dict.items()},'runtime_seconds':time.perf_counter()-start,
                'checkpoint_sha256':sha256(path),'imgsz':config['train']['imgsz'],'conf_floor':.001,'nms_iou':.7,
                'classes':[0],'single_cls':True,'speed_ms_per_tile':metrics.speed}
            del model;torch.cuda.empty_cache()
    write_json(out/'comparison.json',values)
    return values


def compare_full_frames(run,training_name='primary'):
    """Member 1 reference comparison delegates to existing detector and canonical E3.

    Member 2 retains inference optimization ownership; no detector code/config is changed.
    """
    from datetime import datetime,timezone
    import subprocess
    import pandas as pd
    from soccertrack import contracts,config,data_io,evaluate
    from soccertrack.detector_yolo import YoloTiledDetector
    from soccertrack.phase3.training import offline_runtime
    out=run/'full_frame_comparison';out.mkdir(exist_ok=True)
    # Preserve the precise producing script even when later evidence-only helpers evolve.
    source_snapshot=out/'source_snapshot/demos/phase3/member1.py'
    if not source_snapshot.exists():
        source_snapshot.parent.mkdir(parents=True,exist_ok=True)
        source_snapshot.write_bytes(Path(__file__).read_bytes())
    if (out/'comparison.json').is_file():
        cached=json.loads((out/'comparison.json').read_text())
        checks={'checkpoint_sha256':run/training_name/'checkpoints/best.pt',
                'baseline_prediction_sha256':ROOT/'outputs/detections/yolov8n_coco/val/117093__eval10.csv',
                'fine_tuned_prediction_sha256':out/'117093__eval10.csv',
                'fine_tuned_metadata_sha256':out/'117093__eval10.meta.json'}
        if any(cached.get(key)!=sha256(path) for key,path in checks.items()):
            raise ValueError('cached full-frame comparison provenance mismatch')
        if cached['fine_tuned']['params']['source_config_sha256']!=config.config_sha256():
            raise ValueError('cached comparison uses another canonical protocol/configuration')
        return cached
    cfg=config.load_config();sources=config.load_data_sources()
    # Literal validation match, checked against shared split before any access.
    from soccertrack.split import split_of
    if split_of('117093',cfg)!='val':raise PermissionError('validation match split changed')
    source=sources['matches']['117093'];gt=data_io.load_gt_tracks('117093',sources)
    count=int(gt.frame.max())+1
    frames=config.frameset_range('eval10',count,cfg)
    baseline=ROOT/'outputs/detections/yolov8n_coco/val/117093__eval10.csv'
    baseline_result=evaluate.evaluate_detections(baseline,gt,cfg)
    path=out/'117093__eval10.csv'
    checkpoint=run/training_name/'checkpoints/best.pt'
    if path.is_file() and contracts.read_run_meta(path).get('model_manifest_sha256')!=sha256(run/training_name/'model_manifest.json'):
        raise ValueError('existing prediction cache belongs to another model manifest')
    with offline_runtime(out):
        import torch
        if not path.is_file():
            detector=YoloTiledDetector(cfg,checkpoint.resolve())
            tables=[];seen=[];timings=[];images={}
            start=time.perf_counter()
            for frame,image in data_io.iter_frames(Path(source['clip']),frames):
                tables.append(detector.detect_frame(image,frame));seen.append(frame)
                timings.append(detector.last_timing)
                if frame in (0,500,1000):images[frame]=image.copy()
                if len(seen)%100==0:print(f'Full-frame validation: {len(seen)}/{len(frames)}',flush=True)
            if seen!=list(frames):raise ValueError('incomplete full-frame inference coverage')
            elapsed=time.perf_counter()-start
            detections=pd.concat(tables,ignore_index=True)
            info=data_io.video_info(Path(source['clip']))
            processing=sum(t['processing_seconds'] for t in timings)
            meta=dict(schema_version='1.0',kind='detections',method='yolov8n_ft',tracker=None,split='val',match='117093',frameset='eval10',
                frames={'start':frames.start,'stop':frames.stop,'stride':frames.step},image_width=info['width'],image_height=info['height'],fps=info['fps'],
                score_floor=.05,operating_threshold=.50,frozen_test=False,config_sha256=config.config_sha256(),
                git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                created_utc=datetime.now(timezone.utc).isoformat().replace('+00:00','Z'),runtime_seconds=processing,
                frames_per_second=len(frames)/processing,device='0',source_num_frames=count,processed_frame_ids=seen,
                notes=f'pitch_filter=off; weights_sha256={sha256(checkpoint)}; unchanged Phase 2 tiling; decode included seconds={elapsed}; processing includes tiled predict/NMS; model loading/writing excluded',
                model_manifest_sha256=sha256(run/training_name/'model_manifest.json'))
            meta['model_sha256']=sha256(checkpoint)
            meta['runtime_scope']='tiled detection processing includes tile preparation, predict and global NMS; excludes load/decode/writing/overlays'
            contracts.validate_detections(detections,meta);contracts.validate_run_meta(meta)
            contracts.write_table(detections,path,'detections');contracts.write_run_meta(meta,path)
            write_json(out/'coverage.json',{'frame_indices':seen,'processing_seconds':processing,'decode_included_seconds':elapsed,'per_frame_timings':timings})
            # Cache only three selected original validation frames for honest before/after galleries.
            import cv2
            for frame,image in images.items():cv2.imwrite(str(out/f'original_{frame}.jpg'),image)
            del detector;torch.cuda.empty_cache()
    final_result=evaluate.evaluate_detections(path,gt,cfg)
    write_json(out/'baseline_metrics.json',baseline_result);write_json(out/'fine_tuned_metrics.json',final_result)
    comparison={'scope':'canonical full-frame validation E3; identical eval10/GT/unchanged tiling; baseline cache reused',
        'baseline':baseline_result,'fine_tuned':final_result,'checkpoint_sha256':sha256(checkpoint),
        'baseline_prediction_sha256':sha256(baseline),'fine_tuned_prediction_sha256':sha256(path),
        'fine_tuned_metadata_sha256':sha256(path.with_suffix('.meta.json')),
        'evidence_source_sha256':sha256(source_snapshot)}
    write_json(out/'comparison.json',comparison)
    return comparison


def comparison_figures(run):
    import os
    os.environ['MPLCONFIGDIR']=str(run/'mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cv2
    import numpy as np
    from soccertrack import contracts,metrics,data_io,config
    out=run/'figures';out.mkdir(exist_ok=True)
    comparison=json.loads((run/'full_frame_comparison/comparison.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    keys=['precision','recall','f1','ap50','ap50_95'];x=np.arange(len(keys))
    for i,(label,name,color) in enumerate([('Pretrained D0','baseline','#337db5'),('Fine-tuned D1','fine_tuned','#e28530')]):
        values=comparison[name]
        axes[0].bar(x+(i-.5)*.35,[values['metrics'][k] for k in keys],.35,label=label,color=color)
        curve=values.get('curves',{}).get('pr',{})
        if curve:axes[1].plot(curve['recall'],curve['precision'],label=label,color=color)
    axes[0].set_xticks(x,keys);axes[0].set_ylim(0,1);axes[0].set_ylabel('fraction')
    axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2,fontsize=9)
    axes[0].set_title('Canonical E3 on 598 identical validation frames')
    axes[1].set_xlabel('recall');axes[1].set_ylabel('precision');axes[1].legend();axes[1].set_title('Canonical score-ranked PR at IoU .50')
    fig.suptitle('Validation 117093 | source floor .05 | P/R/F1 reporting threshold .50 | no held-out results')
    fig.savefig(out/'full_frame_comparison.png',dpi=160,bbox_inches='tight');plt.close(fig)
    source=config.load_data_sources()
    gt=data_io.load_gt_tracks('117093',source)
    tables={'baseline':contracts.read_table(ROOT/'outputs/detections/yolov8n_coco/val/117093__eval10.csv','detections'),
            'fine_tuned':contracts.read_table(run/'full_frame_comparison/117093__eval10.csv','detections')}
    cases=[];localization=[]
    fig,axes=plt.subplots(3,2,figsize=(17,10))
    for row,frame in enumerate([0,500,1000]):
        image=cv2.cvtColor(cv2.imread(str(run/f'full_frame_comparison/original_{frame}.jpg')),cv2.COLOR_BGR2RGB)
        g=gt[gt.frame==frame]
        for col,(name,table) in enumerate(tables.items()):
            det=table[(table.frame==frame)&(table.score>=.5)]
            matched=metrics.match_frame(g[['x','y','w','h']].to_numpy(),det[['x','y','w','h']].to_numpy(),det.score.to_numpy(),.5)
            if name=='fine_tuned' and frame==500 and len(det):
                ious=metrics.iou_matrix(det[['x','y','w','h']].to_numpy(),g[['x','y','w','h']].to_numpy())
                for j in np.flatnonzero(~matched['gt_matched']):
                    i=int(np.argmax(ious[:,j]))
                    localization.append({'frame':frame,'gt_track_id':int(g.iloc[j].track_id),
                        'nearest_detection_iou':float(ious[i,j]),'nearest_detection_is_tp':bool(matched['tp_flags'][i]),
                        'score':float(det.iloc[i].score)})
            ax=axes[row,col];ax.imshow(image)
            for j,item in enumerate(det.itertuples()):
                ax.add_patch(plt.Rectangle((item.x,item.y),item.w,item.h,fill=False,edgecolor='lime' if matched['tp_flags'][j] else 'red',linewidth=.9))
            for j,item in enumerate(g.itertuples()):
                if not matched['gt_matched'][j]:ax.add_patch(plt.Rectangle((item.x,item.y),item.w,item.h,fill=False,edgecolor='orange',linewidth=1.2))
            ax.set_title(f'{name}, frame {frame}: TP={int(matched["tp_flags"].sum())}, FP={int((~matched["tp_flags"]).sum())}, FN={matched["fn"]}',fontsize=10)
            ax.set_xlabel('original x (pixels)');ax.set_ylabel('original y (pixels)')
            for kind,indices,frame_table in [('FP',np.flatnonzero(~matched['tp_flags']),det),('FN',np.flatnonzero(~matched['gt_matched']),g)]:
                if len(indices):
                    item=frame_table.iloc[int(indices[0])]
                    cases.append({'model':name,'frame':frame,'kind':kind,'xywh':[float(item[k]) for k in ['x','y','w','h']],
                                  'definition':'canonical score>=.50 / greedy matching at IoU .50; no causal/visibility annotation implied'})
    fig.suptitle('Actual validation predictions: green TP, red FP, orange missed GT; unchanged reporting threshold .50')
    fig.tight_layout();fig.savefig(out/'prediction_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
    if cases:
        fig,axes=plt.subplots(2,3,figsize=(13,7));axes=axes.flat
        for ax,case in zip(axes,cases[:6]):
            image=cv2.cvtColor(cv2.imread(str(run/f'full_frame_comparison/original_{case["frame"]}.jpg')),cv2.COLOR_BGR2RGB)
            x,y,w,h=case['xywh'];x0=max(0,int(x)-100);y0=max(0,int(y)-80)
            x1=min(image.shape[1],int(x+w)+100);y1=min(image.shape[0],int(y+h)+80)
            ax.imshow(image[y0:y1,x0:x1]);ax.add_patch(plt.Rectangle((x-x0,y-y0),w,h,fill=False,edgecolor='red' if case['kind']=='FP' else 'orange',linewidth=2))
            ax.set_title(f'{case["model"]} / frame{case["frame"]} / {case["kind"]}',fontsize=9)
            ax.set_xlabel('crop x (pixels)');ax.set_ylabel('crop y (pixels)')
        fig.suptitle('Examples chosen by evaluator matching; causes require interpretation')
        fig.tight_layout();fig.savefig(out/'error_gallery.png',dpi=160,bbox_inches='tight');plt.close(fig)
    write_json(run/'full_frame_comparison/error_cases.json',{'cases':cases})
    write_json(run/'full_frame_comparison/localization_error_analysis.json',{'unmatched_gt_nearest_predictions':localization,
        'interpretation':'FP/FN pairs can reflect localization below IoU .50, not necessarily background detections.'})


def build_notebook(run):
    """Author an executable cache-only scientific notebook; execution is separate."""
    import nbformat as nbf
    relative=run.relative_to(ROOT).as_posix()
    nb=nbf.v4.new_notebook()
    cells=[]
    def md(text):cells.append(nbf.v4.new_markdown_cell(text))
    def code(text):cells.append(nbf.v4.new_code_cell(text))
    md('# Member 1 â€” YOLOv8n transfer learning\n\nSBES 426 SoccerTrack Phase 3. Real approved training/validation evidence only. Opening/executing this notebook loads verified caches; it does not train, infer, download, or access held-out data.')
    md('## Objective and scientific scope\n\nSpecialize COCO-pretrained YOLOv8n for player-only annotations. Preserve Phase 2 and match-level separation. Tile validation selects the checkpoint; canonical full-frame E3 provides a separate matched reference comparison. Validation is reused for selection, so results are not independent held-out generalization. Movement/physiological fatigue claims are outside this work.')
    code(f'''from pathlib import Path
import os,json,hashlib
ROOT=Path.cwd()
if not (ROOT/'configs/project.yaml').is_file(): ROOT=ROOT.parents[1]
RUN=ROOT/os.environ.get('SOCCERTRACK_MEMBER1_RUN','{relative}')
def load(path): return json.loads((RUN/path).read_text(encoding='utf-8'))
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
manifest=load('primary/model_manifest.json')
assert digest(ROOT/manifest['checkpoint_path'])==manifest['checkpoint_sha256']
assert digest(ROOT/manifest['training_data_manifest'])==manifest['training_data_manifest_sha256']
import pandas as pd
from IPython.display import display,Image,Markdown
def show(relative): display(Image(filename=str(RUN/relative)))
display(pd.DataFrame([{{'model':manifest['model_id'],'checkpoint_sha256':manifest['checkpoint_sha256'],'best_epoch':manifest['best_epoch'],'selection':manifest['selection_metric']}}]))''')
    md('## Approved inputs and dataset audit\n\nTrain matches: 118575, 118576, 118577, 118578, 128058. Validation: 117093. Optional matches stay disabled. Raw frame IDs are already zero-based. Original datasets are read-only. Uniformly spread samples from a stride-10 grid bound compute while covering the approved clips. All sampled tiles, including empty tiles, are retained.')
    code('''dataset=load('dataset/dataset_manifest.json')
display(pd.DataFrame([{'match':k,'split':v['split'],'annotation_frames':v['annotation_frames'],'annotation_rows':v['annotation_rows'],'sampled_frames':len(v['sampled_frames']),'cleaning_issues':v['issues']} for k,v in dataset['matches'].items()]))
display(pd.DataFrame([dataset['verification']]))
show('figures/dataset_distribution.png')''')
    md('## Native tiles, clipping and label conversion\n\nNative 1280Ã—1080 overlapping tiles reuse Phase 2 geometry. Each clipped GT box is intersected with the actual tile; retain visible fraction â‰¥0.5 and sides â‰¥2 pixels. Subtract tile origin, then divide centre/width/height by the actual crop dimensions. No frame-index subtraction. Match/frame/tile-origin identities prevent duplicates; a match never crosses splits. Overlap may duplicate a player across tiles within the same split.')
    code("show('figures/label_alignment_examples.png')\nshow('figures/boundary_conversion.png')")
    md('## Architecture and transfer learning\n\nYOLOv8n uses Conv/C2f and SPPF features, a multiscale neck and anchor-free Detect heads at strides 8/16/32. Approved COCO backbone/neck weights transfer; the class head is adapted from 80 COCO classes to one player class. Training optimizes box regression, classification and distribution focal losses. Anchor-free still uses feature-grid reference points. Kalman tracking and scratch classifiers are not trained here.')
    code("show('figures/transfer_learning_architecture.png')\ndisplay(pd.DataFrame([load('tile_comparison/pretrained_architecture.json'),load('tile_comparison/fine_tuned_architecture.json')])[['parameters','strides','names']])")
    md('## Resource smoke tests and selected budget\n\nGTX 1650 Ti 4 GiB. FP32 is deliberate: the installed Ultralytics AMP check flags this GPU family. The two smoke configurations test feasibility only; their tiny training subsets and one epoch are not a scientific hyperparameter ranking. The primary run starts again from approved COCO weights.')
    code('''display(pd.DataFrame([{'run':name,**{k:v for k,v in load(name+'/training_summary.json').items() if k in ['runtime_seconds','epochs_completed','peak_allocated_bytes','peak_reserved_bytes']},'imgsz':load(name+'/requested_config.json')['train']['imgsz'],'batch':load(name+'/requested_config.json')['train']['batch']} for name in ['smoke640','smoke960']]))
settings=load('primary/requested_config.json')
display(pd.DataFrame([settings['train']]).T.rename(columns={0:'actual requested value'}))
display(pd.DataFrame([settings['augmentation']]).T.rename(columns={0:'augmentation magnitude'}))
show('figures/augmentation_flip.png')
display(Image(filename=str(RUN/'primary/fit/train_batch0.jpg')))''')
    md('## Training progress, recoverability and checkpoint selection\n\nEvery epoch records real learning rates, validation losses/metrics and GPU memory. Optimizer-bearing resume_last.pt is retained before final stripping. The first valid checkpoint was published early for Member 2. Final checkpoint selection uses the maximum recorded tile-validation AP50:95; no held-out information is used. Final weights and early weights are separate immutable artifacts.')
    code("history=pd.read_csv(RUN/'primary/fit/results.csv')\ndisplay(history)\nassert manifest['best_epoch'] in history.epoch.tolist()\nassert float(history['metrics/mAP50-95(B)'].max())==max(e['fitness'] for e in load('primary/progress.json')['epochs'])\nshow('figures/primary_curves.png')")
    md('## Bounded learning-rate comparison\n\nThe baseline first-six-epoch prefix is reused. Candidate lr0=.0005 uses the same dataset/seed/960 input/batch4/augmentation and 20-epoch cosine horizon, with an explicit six-epoch stop. Compare best AP50:95 and epoch6 only within the matched six-epoch budget. This tests early adaptation, not final convergence; do not attribute a primary20-versus-candidate6 difference solely to learning rate.')
    code("if (RUN/'bounded_comparison.json').is_file():\n    display(pd.DataFrame(load('bounded_comparison.json')['results']))\n    show('figures/bounded_learning_rate.png')\nelse:\n    print('Optional short-budget LR comparison not executed; no result claimed.')")
    md('## Matched tile-level model comparison\n\nPretrained person class 0 and fine-tuned player class 0 are evaluated on identical sampled validation tiles at the primary training image size, single-class mode, confidence floor .001 and NMS .7. Ultralytics tile P/R use its maximum-F1 operating point, not the canonical .50 reporting threshold. These tile metrics differ from canonical full-frame AP and its .05 source floor. General person detections may include people absent from player-only labels.')
    code("tile=load('tile_comparison/comparison.json')\ndisplay(pd.DataFrame({k:v['metrics'] for k,v in tile.items()}))")
    md('## Canonical full-frame detection comparison\n\nSame validation117093, 598 eval10 frames, identical GT, original coordinates, native tiles1280Ã—1080/overlap128/imgsz1280, global NMS.50, source floor.05 and reporting.50. Reuse the accepted pretrained cache; only fine-tuned inference is newly run. Both are evaluated by the existing canonical E3 implementation. No inference-optimization claim is made: Member 2 owns D4 and final review.')
    code("full=load('full_frame_comparison/comparison.json')\ndisplay(pd.DataFrame({k:full[k]['metrics'] for k in ['baseline','fine_tuned']}))\ndisplay(pd.DataFrame({k:full[k]['counts'] for k in ['baseline','fine_tuned']}))\nshow('figures/full_frame_comparison.png')")
    md('## Real predictions and error analysis\n\nGreen: matched TP; red: FP; orange: missed GT at scoreâ‰¥.50 and IoUâ‰¥.50. Galleries are selected from actual matching events, not invented visibility or causal annotations. Player-only labels can penalize unannotated people. Tiny players, panorama stitching, crowding, tile boundaries and localization remain plausible challenges; inspect cases before assigning a cause.')
    code("show('figures/prediction_comparison.png')\nshow('figures/error_gallery.png')\ndisplay(pd.DataFrame(load('full_frame_comparison/error_cases.json')['cases']))")
    md('In the inspected baseline crops at frames0/500, a touchline person carrying a board is counted as FP under player-only GT. In the fine-tuned frame500 crops, a yellow-kit player appears in both an FP and FN event. The nearest prediction has IoU≈.2842, below.50: this is a paired localization failure rather than evidence that every FP is background. These selected examples do not estimate the prevalence of all failure causes.')
    code("display(load('full_frame_comparison/localization_error_analysis.json'))")
    md('## Independent verification and tests\n\nDataset hashes and conversion round-trips, finite saved checkpoint tensors, optimizer-bearing recovery, selection from recorded metrics and canonical contracts are checked. Shared CRLF fixture hashes and architecture tests that assert all members remain unimplemented are integration issues; they are reported rather than edited outside ownership. The historical HOG reference limitation is preserved.')
    code("verification=load('final_verification.json')\ndisplay(verification)")
    md('## Limitations and conclusions\n\nOnly 32 sampled frames per training match and 32 validation frames were used for the bounded training dataset. Adjacent/correlated tile samples remain within a match split. One validation match supports selection, not broad generalization. Runtime scopes differ between training, tile validation, cached baseline and new full-frame inference; no unmatched FPS ranking is made. Optional YOLOv8s requires an approved local registry entry/resources and is not assumed. No held-out, physiological or clinical validation is claimed.')
    code("display(Markdown((RUN/'conclusions.md').read_text(encoding='utf-8')))")
    md('## Model handoff and reproduction\n\nMember 2 receives the final model manifest and checkpoint with SHA-256, class mapping, initial provenance, sampled-data manifest, exact hyperparameters/augmentation, environment, Git revision and dirty-source hashes. Large artifacts are not in Git. Reproduction uses a fresh run directory; cached evidence execution never triggers training. See docs/phase3/members/MEMBER_1_HANDOFF.md for exact commands and missing shared fixes.')
    code("display(manifest['reproduction_commands'])\nprint('Checkpoint:',manifest['checkpoint_path'])\nprint('SHA-256:',manifest['checkpoint_sha256'])")
    nb.cells=cells
    nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}}
    nbf.write(nb,ROOT/'notebooks/phase3/member_1.ipynb')


def publish_handoff(run):
    """Publish validated manifests and a portable checkpoint bundle from real caches."""
    if (run/'member2_model_handoff.zip').exists():
        raise FileExistsError('published handoff is immutable; use a new run destination')
    import zipfile
    from soccertrack import config
    from soccertrack.phase3.contracts import validate_experiment_manifest,validate_model_manifest,config_digest
    data_path=run/'dataset/dataset_manifest.json';dataset=json.loads(data_path.read_text())
    primary=run/'primary';model_path=primary/'model_manifest.json';model=json.loads(model_path.read_text())
    validate_model_manifest(model)
    if sha256(ROOT/model['checkpoint_path'])!=model['checkpoint_sha256']:raise ValueError('checkpoint hash changed')
    if sha256(data_path)!=model['training_data_manifest_sha256']:raise ValueError('data manifest changed')
    settings=json.loads((primary/'requested_config.json').read_text())
    training_frames={k:v['sampled_frames'] for k,v in dataset['matches'].items() if v['split']=='train'}
    base={'schema_version':'phase3-1.0','run_id':run.name+'_primary','experiment_id':'D1','owner':'member1',
          'split':'train','match_ids':dataset['splits']['train'],'frameset':'uniform_stride10_capped32_per_match',
          'frame_indices':sorted({f for ids in training_frames.values() for f in ids}),'per_match_frame_indices':training_frames,
          'model_id':'yolov8n_ft','tracker_id':None,
          'config_hashes':{'requested_config_json':sha256(primary/'requested_config.json'),'phase3_canonical_config':config_digest(settings)},
          'input_hashes':{'initial_weights':settings['initial_weights_sha256'],'dataset_manifest':sha256(data_path)},
          'output_hashes':{'checkpoint':model['checkpoint_sha256'],'model_manifest':sha256(model_path),'training_results_csv':sha256(primary/'fit/results.csv')},
          'runtime_scope':json.loads((primary/'training_summary.json').read_text())['scope'],
          'seeds':{'python':42,'numpy':42,'torch':42},'environment':model['environment'],
          'scientific_status':'validation','git_commit':model['git_commit'],'reproduction_commands':model['reproduction_commands'],
          'uncommitted_source_sha256':model['uncommitted_source_sha256']}
    validate_experiment_manifest(base);write_json(primary/'experiment_manifest.json',base)
    full=json.loads((run/'full_frame_comparison/comparison.json').read_text())
    validation=dict(base,run_id=run.name+'_D1_eval10',split='val',match_ids=['117093'],frameset='eval10',frame_indices=list(range(0,5976,10)))
    validation.pop('per_match_frame_indices')
    validation['config_hashes']={'canonical_phase2_four_file_hash':config.config_sha256(),'phase3_canonical_config':config_digest(settings)}
    validation['input_hashes']={'checkpoint':model['checkpoint_sha256'],'validation_annotation':dataset['matches']['117093']['mot_sha256'],
                               'baseline_prediction':full['baseline_prediction_sha256']}
    validation['output_hashes']={'fine_tuned_prediction':full['fine_tuned_prediction_sha256'],'canonical_comparison_json':sha256(run/'full_frame_comparison/comparison.json')}
    validation['runtime_scope']='canonical E3 over cached D0/new D1; inference scopes in source sidecars; no direct cached/new runtime ranking'
    validation['reproduction_commands']=['.venv/Scripts/python.exe -B demos/phase3/member1.py compare-full --run '+run.relative_to(ROOT).as_posix()]
    validate_experiment_manifest(validation);write_json(run/'full_frame_comparison/experiment_manifest.json',validation)
    registry={'yolov8n_ft':{'path':model['checkpoint_path'],'sha256':model['checkpoint_sha256']}}
    write_json(run/'artifact_registry.json',registry)
    files=[ROOT/model['checkpoint_path'],model_path,primary/'experiment_manifest.json',primary/'requested_config.json',primary/'training_summary.json',
           primary/'fit/results.csv',primary/'environment.json',data_path,run/'artifact_registry.json',
           run/'full_frame_comparison/experiment_manifest.json',run/'full_frame_comparison/comparison.json']
    files.extend((primary/'source_snapshot').rglob('*'))
    files.extend((run/'full_frame_comparison/source_snapshot').rglob('*'))
    bundle=run/'member2_model_handoff.zip'
    if bundle.exists():raise FileExistsError('handoff bundle already exists; preserve immutable transfer bytes')
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if path.is_file():archive.write(path,path.relative_to(ROOT).as_posix())
    write_json(run/'handoff_bundle.json',{'path':bundle.relative_to(ROOT).as_posix(),'sha256':sha256(bundle),'bytes':bundle.stat().st_size,
        'layout':'repository-relative paths; extract into a dedicated artifact transfer root, not a dataset root',
        'registry':(run/'artifact_registry.json').relative_to(ROOT).as_posix(),'includes_dataset_images':False,
        'note':'training images not bundled; dataset manifest and exact provenance included; share full dataset separately if needed'})


def compare_learning_rates(run):
    """Matched six-epoch comparison; reuse the existing baseline prefix, never retrain it."""
    import os
    os.environ['MPLCONFIGDIR']=str(run/'mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    base=json.loads((run/'primary/requested_config.json').read_text())
    other=json.loads((run/'bounded_lr/requested_config.json').read_text())
    expected=json.loads(json.dumps(base));expected['train']['lr0']=.0005;expected['stop_after_epochs']=6
    if expected!=other:raise ValueError('short-budget comparison changed unplanned controls')
    primary=json.loads((run/'primary/model_manifest.json').read_text())
    candidate=json.loads((run/'bounded_lr/model_manifest.json').read_text())
    if primary['training_data_manifest_sha256']!=candidate['training_data_manifest_sha256']:
        raise ValueError('comparison dataset differs')
    if primary['initial_weight_provenance']!=candidate['initial_weight_provenance']:
        raise ValueError('comparison initial weights differ')
    tables={name:pd.read_csv(run/name/'fit/results.csv') for name in ['primary','bounded_lr']}
    if tables['bounded_lr'].epoch.tolist()!=list(range(1,7)):raise ValueError('candidate must stop at six epochs')
    results=[];fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name,label in [('primary','lr0=.001 (cached prefix)'),('bounded_lr','lr0=.0005')]:
        table=tables[name].loc[lambda x:x.epoch<=6]
        best=table.loc[table['metrics/mAP50-95(B)'].idxmax()]
        results.append({'configuration':label,'matched_epochs':6,'best_tile_ap50_95':float(best['metrics/mAP50-95(B)']),
                        'best_prefix_epoch':int(best.epoch),'epoch6_tile_ap50_95':float(table.iloc[-1]['metrics/mAP50-95(B)']),
                        'scheduler_horizon_epochs':20})
        axes[0].plot(table.epoch,table['metrics/mAP50-95(B)'],marker='o',label=label)
        axes[1].plot(table.epoch,table['val/cls_loss'],marker='o',label=label)
    axes[0].set_ylabel('tile validation AP50:95 (fraction)');axes[1].set_ylabel('tile validation classification loss')
    for ax in axes:ax.set_xlabel('matched epoch budget');ax.legend(fontsize=9);ax.grid(alpha=.2)
    fig.suptitle('Bounded learning-rate comparison: same data/seed/image/batch/augmentation and 20-epoch schedule')
    fig.tight_layout();fig.savefig(run/'figures/bounded_learning_rate.png',dpi=160,bbox_inches='tight');plt.close(fig)
    write_json(run/'bounded_comparison.json',{'results':results,'controls_verified':True,
        'scope':'six-epoch early adaptation comparison; no primary20-versus-candidate6 LR-only claim',
        'predeclared_plan_sha256':sha256(run/'bounded_comparison_plan.json'),
        'baseline_prefix_checkpoint':(run/'primary/fit/weights/epoch5.pt').relative_to(ROOT).as_posix(),
        'baseline_prefix_checkpoint_sha256':sha256(run/'primary/fit/weights/epoch5.pt'),
        'candidate_checkpoint_sha256':candidate['checkpoint_sha256'],
        'candidate_training_summary':(run/'bounded_lr/training_summary.json').relative_to(ROOT).as_posix()})


def execute_notebook(run):
    """Execute real cached evidence with this existing venv, without installing a kernel."""
    import os
    import sys
    jupyter=run/'jupyter';kernel=jupyter/'kernels/member1-venv';kernel.mkdir(parents=True,exist_ok=True)
    write_json(kernel/'kernel.json',{'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
                                    'display_name':'SoccerTrack existing approved venv','language':'python'})
    os.environ.update(JUPYTER_PATH=str(jupyter),JUPYTER_RUNTIME_DIR=str(jupyter/'runtime'),
        JUPYTER_CONFIG_DIR=str(jupyter/'config'),IPYTHONDIR=str(run/'ipython'),
        SOCCERTRACK_MEMBER1_RUN=str(run),PYTHONPATH=str(ROOT/'src'),PYTHONDONTWRITEBYTECODE='1')
    for path in [jupyter/'runtime',jupyter/'config',run/'ipython']:path.mkdir(parents=True,exist_ok=True)
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter
    path=ROOT/'notebooks/phase3/member_1.ipynb';notebook=nbformat.read(path,as_version=4)
    NotebookClient(notebook,timeout=180,kernel_name='member1-venv',resources={'metadata':{'path':str(ROOT)}}).execute()
    codes=[c for c in notebook.cells if c.cell_type=='code']
    errors=[o for c in codes for o in c.get('outputs',[]) if o.output_type=='error']
    if errors or any(c.execution_count is None for c in codes):raise RuntimeError('notebook execution incomplete or erroneous')
    nbformat.write(notebook,path)
    output=run/'notebooks';output.mkdir(exist_ok=True)
    nbformat.write(notebook,output/'member_1_executed.ipynb')
    html,_=HTMLExporter(exclude_input=False).from_notebook_node(notebook)
    (output/'member_1_executed.html').write_text(html,encoding='utf-8')
    report={'code_cells':len(codes),'markdown_cells':sum(c.cell_type=='markdown' for c in notebook.cells),
        'executed_code_cells':len(codes),'error_outputs':0,'notebook_sha256':sha256(path),
        'html_embedded_png_count':html.count('data:image/png;base64,'),'kernel_executable':sys.executable,
        'mode':'verify and load real cached artifacts only; no inference/training'}
    write_json(run/'notebook_execution.json',report)
    print(json.dumps(report,indent=2))




def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['figures','compare-tiles','compare-full','comparison-figures','notebook','handoff','compare-learning-rates','execute-notebook'])
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--training-name',default='primary')
    a=p.parse_args();run=a.run.resolve()
    if not run.is_relative_to(ROOT/'outputs/phase3/member1'):raise ValueError('Member 1 output required')
    if a.operation=='figures':generate_figures(run)
    elif a.operation=='compare-tiles':compare_tiles(run,a.training_name)
    elif a.operation=='compare-full':compare_full_frames(run,a.training_name)
    elif a.operation=='comparison-figures':comparison_figures(run)
    elif a.operation=='notebook':build_notebook(run)
    elif a.operation=='handoff':publish_handoff(run)
    elif a.operation=='compare-learning-rates':compare_learning_rates(run)
    else:execute_notebook(run)

if __name__ == '__main__':
    main()
