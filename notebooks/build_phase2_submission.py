"""Build a cache-first submission notebook; never train or replay experiments.

Run from the repository with its existing environment. All writes are confined to
the new notebook and the explicitly supplied fresh submission output directory.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, ast, hashlib, html, json, os, re, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import nbformat as nb
from soccertrack import config, data_io, features, patches, metrics, tracker_iou

ACCEPTED = ROOT / 'outputs/phase2_final/phase2_20261125_01'
M1 = ROOT / 'outputs/member1_scientific/runs/expanded_20261120T044321992233Z'
M2 = ROOT / 'outputs/member2_scientific/runs/member2_validation_20261125'
COLORS = ['#456d87', '#b67b39', '#507b60', '#8a5f82']
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p, value): Path(p).write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def rel(p): return Path(p).resolve().relative_to(ROOT).as_posix()
def rgb(p):
    x = cv2.imread(str(p))
    if x is None: raise FileNotFoundError(p)
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
def archive(p):
    with np.load(p, allow_pickle=False) as z: return {k:z[k] for k in z.files}
def annotation_cache(match):
    # Only approved entries are resolved. Protected IDs are never opened.
    assert match in {'118575','118576','118577','118578','128058','117093'}
    item = next(d for d in read(M1/'manifest.json')['dataset'] if d['match']==match)
    return pd.DataFrame(archive(ROOT/item['cache_geometry']))
def overlay(ax, image, table, title, color='#51bd75', ids=False, region=None):
    ax.imshow(image); ax.set_title(title, fontsize=10); ax.axis('off')
    for row in table.itertuples():
        ax.add_patch(Rectangle((row.x,row.y),row.w,row.h,fill=False,edgecolor=color,linewidth=1))
        if ids and hasattr(row,'track_id'):
            ax.text(row.x,row.y,str(row.track_id),fontsize=6,color='white',clip_on=True,bbox=dict(facecolor='black',alpha=.6,pad=.3))
    if region:
        x,y,w,h=region; ax.set_xlim(x,x+w); ax.set_ylim(y+h,y)

def comparison(out,a,frame,truth):
    """Same-frame actual predictions against GT, including a legible ROI."""
    fig,axes=plt.subplots(4,2,figsize=(15,11),gridspec_kw={'width_ratios':[2,1]})
    region=(1700,120,700,450)
    names=['scratch_mwb0','scratch_hog_svm','scratch_cnn','yolov8n_coco']
    for rr,k in enumerate(names):
        d=pd.read_csv(ACCEPTED/a['artifacts'][f'detections/{k}/eval10']['path'])
        d=d[(d.frame==0)&(d.score>=.5)]
        for ax,roi in zip(axes[rr],[None,region]):
            overlay(ax,frame,truth,'',color='#e2b34f')
            overlay(ax,frame,d,k+(' · same ROI' if roi else f' · {len(d)} predictions'),color='#20b2aa',region=roi)
    fig.suptitle('117093/frame0 · amber ground truth / teal predictions · reporting threshold.50')
    fig.tight_layout();fig.savefig(out/'figures/11_four_detectors.png',dpi=160,bbox_inches='tight');plt.close(fig)

def build_assets(out):
    figures=out/'figures'; figures.mkdir(exist_ok=True)
    evidence=[]; used={}
    def use(p):
        p=Path(p);used[rel(p)]=sha(p);return p
    def save(fig,name,title,section,sources,provenance,kind='actual evidence'):
        fig.tight_layout();fig.savefig(figures/name,dpi=160,bbox_inches='tight');plt.close(fig)
        evidence.append(dict(file='figures/'+name,title=title,section=section,
            sources=[rel(use(p)) for p in sources],provenance=provenance,kind=kind))
    def copy(p,name,title,section,provenance):
        shutil.copyfile(use(p),figures/name)
        evidence.append(dict(file='figures/'+name,title=title,section=section,
            sources=[rel(p)],provenance=provenance,kind='actual saved evidence'))
    a=read(use(ACCEPTED/'accepted_results.json'))
    hist=read(use(M1/'configuration.json'))
    modelref=read(use(ACCEPTED/'model_references.json'))
    tr=archive(use(M1/'patches_train.npz')); va=archive(use(M1/'patches_val.npz'))
    train=tr['X'];y=tr['y']
    # Cache artifacts are independently hash checked before visualization.
    for item in a['artifacts'].values():
        assert sha(ACCEPTED/item['path'])==item['sha256'],item['path']
    for info in modelref['models'].values():
        assert sha(ROOT/info['checkpoint'])==info['sha256']
        use(ROOT/info['checkpoint'])
    for d in (tr,va):
        assert set(d['match']).issubset({'118575','118576','118577','118578','128058','117093'})
    # Data-flow diagram (explicitly explanatory, not experimental output).
    fig,ax=plt.subplots(figsize=(13,3));ax.axis('off')
    nodes=[(.03,.5,'Approved videos\n+ MOT labels'),(.23,.5,'Clean + sample\n+ preprocess'),(.45,.75,'Scratch: rules\nHOG/SVM · CNN'),(.45,.25,'Pretrained YOLO\noverlapping tiles'),(.68,.5,'IoU/Hungarian\nor ByteTrack'),(.87,.5,'E1–E4\nvalidation')]
    for x,z,label in nodes:ax.text(x,z,label,ha='center',va='center',bbox=dict(boxstyle='round,pad=.6',fc='#edf2f5',ec='#49667b'))
    for p,q in [(0,1),(1,2),(1,3),(2,4),(3,4),(4,5)]:
        ax.annotate('',xy=(nodes[q][0]-.065,nodes[q][1]),xytext=(nodes[p][0]+.065,nodes[p][1]),arrowprops=dict(arrowstyle='->',color='#49667b'))
    ax.set(xlim=(-.06,1),ylim=(0,1));save(fig,'01_pipeline.png','Implemented Phase 2 flow',1,[ROOT/'src/soccertrack/detector_scratch.py',ROOT/'src/soccertrack/tracker_iou.py'],'Diagram; pitch-space workload is future work','explanatory diagram')
    stats=read(use(ACCEPTED/'eda/stats.json'))['matches'];gt=annotation_cache('117093')
    frame=rgb(use(ACCEPTED/'stages/000000_frame.png'));truth=gt[gt.frame==0]
    assert frame.shape==(1080,4096,3)
    fig,axes=plt.subplots(2,1,figsize=(14,8));overlay(axes[0],frame,truth.iloc[:0],'117093 · frame 0 · original RGB · 4096 × 1080')
    overlay(axes[1],frame,truth,'Same frame · 22 ground-truth boxes and persistent label IDs',ids=True)
    save(fig,'02_frame_gt.png','Original and actual GT',2,[ACCEPTED/'stages/000000_frame.png',M1/'manifest.json'],'Validation117093/frame0; native panoramic aspect')
    fig,axes=plt.subplots(1,6,figsize=(12,3))
    for ax,(_,row) in zip(axes,truth.sort_values('h').iloc[[0,3,8,12,17,21]].iterrows()):
        ax.imshow(patches.crop_patch(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR),tuple(row[['x','y','w','h']]),.1));ax.set_title(f'GT {int(row.track_id)}\n{row.w:.0f}×{row.h:.0f}px');ax.axis('off')
    save(fig,'03_player_crops.png','Real small and large players',2,[ACCEPTED/'stages/000000_frame.png',M1/'manifest.json'],'117093/frame0; 10% context; displayed64×32 crops')
    fig,axes=plt.subplots(1,2,figsize=(13,3.5))
    names=list(stats);axes[0].bar(names,[stats[k]['frames_annotated'] for k in names],color=[COLORS[0]]*5+[COLORS[2]]);axes[0].set(ylabel='Annotated frames',title='Five train matches; one validation match')
    splitnames=['Train (5 matches)','Validation (1)','Protected test (2)','Disabled optional']
    for i,(label,ids) in enumerate(zip(splitnames,['118575/76/77/78, 128058','117093','128057, 132831 — not opened','117092; optional val132877 off'])):
        axes[1].text(.02,.88-i*.25,label+'\n'+ids,va='top',fontsize=10)
    axes[1].axis('off');save(fig,'04_split.png','Match-separated data split',2,[ACCEPTED/'eda/stats.json',ROOT/'configs/project.yaml'],'Counts from approved cached EDA; held-out IDs are labels only')
    copy(ACCEPTED/'figures/eda/box_size_hist.png','05_box_sizes.png','Real box-size distributions',2,'Approved EDA box sample; not all source boxes replotted')
    # Historical patch rows with verified per-row provenance.
    fig,axes=plt.subplots(4,6,figsize=(12,9))
    for rr,kind in enumerate(['gt','random','partial','proposal']):
        ids=np.flatnonzero(tr['kind']==kind)[:6]
        for ax,i in zip(axes[rr],ids):
            ax.imshow(train[i]);ax.set_title(f'{kind} · y={y[i]}\n{tr["match"][i]} / f{tr["frame"][i]}',fontsize=8);ax.axis('off')
    save(fig,'06_training_patches.png','Actual positive and three negative types',3,[M1/'patches_train.npz'],'24 original training rows; repeated patches deliberately retained')
    # One approved train frame, same exact crop as its saved historical positive.
    idx=int(np.flatnonzero((tr['match']=='118575')&(tr['frame']==0)&(tr['kind']=='gt'))[0])
    paths=config.match_paths('118575',config.load_data_sources());it=data_io.iter_frames(paths.clip,[0])
    try: _,bgr=next(it)
    finally:it.close()
    patch=patches.crop_patch(bgr,tuple(tr['box'][idx]),hist['patches']['context'])
    assert np.array_equal(patch,train[idx]),'Historical patch reconstruction differs'
    x,z,w,h=tr['box'][idx];x0,y0=int(np.floor(x-.1*w)),int(np.floor(z-.1*h));x1,y1=int(np.ceil(x+1.1*w)),int(np.ceil(z+1.1*h))
    context=cv2.cvtColor(bgr[y0:y1,x0:x1],cv2.COLOR_BGR2RGB)
    fig,axes=plt.subplots(1,4,figsize=(13,4));overlay(axes[0],cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),pd.DataFrame([dict(x=x,y=z,w=w,h=h)]),'118575/frame0 · sampled GT')
    axes[1].imshow(context);axes[1].set_title(f'Context crop\n{context.shape[:2]}');axes[2].imshow(patch);axes[2].set_title('INTER_AREA resize\nRGB uint8 (64,32,3)')
    axes[3].imshow(patch);axes[3].set_title('Same pixel content\nHOG vector / CNN tensor')
    for ax in axes[1:]:ax.axis('off')
    save(fig,'07_patch_journey.png','Verified frame-to-model input',3,[M1/'patches_train.npz',ROOT/'src/soccertrack/patches.py'],'118575/frame0/patch0; reconstruction byte-identical; only one new train frame decoded')
    fig,axes=plt.subplots(1,2,figsize=(11,3.4));axes[0].bar(['Train +','Train −','Val +','Val −'],[858,2574,176,528],color=[COLORS[2],COLORS[1]]*2);axes[0].set_ylabel('Saved patch rows')
    for k,d in enumerate([tr,va]):
        rows=np.unique(np.stack([d['match'],d['frame'].astype(str)],axis=1),axis=0)
        for j,match in enumerate(sorted(set(d['match']))):
            ff=sorted(set(d['frame'][d['match']==match]));axes[1].scatter(ff,[j if k==0 else 5]*len(ff),s=25,color=COLORS[k*2])
    axes[1].set(yticks=range(6),yticklabels=sorted(set(tr['match']))+['117093'],xlabel='Actual sampled frame index',title='39 train + 8 validation frames')
    save(fig,'08_sampling.png','Imbalance and actual frame coverage',3,[M1/'patches_train.npz',M1/'patches_val.npz'],'Historical row provenance; train frame1500 in118575 excluded')
    # Reuse raw stages, current accepted proposals and historical starting proposals.
    sourcepro=ACCEPTED/a['artifacts']['proposals/scratch_hog_svm/eval10']['path'];selected=pd.read_csv(use(sourcepro));start=pd.read_csv(use(ACCEPTED/'variants/starting/proposals.csv'))
    bg=rgb(use(ROOT/'outputs/backgrounds/117093.png'))
    from soccertrack import segmentation
    sc=config.load_config()['scratch'];mask=segmentation.pitch_mask(cv2.cvtColor(bg,cv2.COLOR_RGB2BGR),sc,'117093',None)
    fig,axes=plt.subplots(3,2,figsize=(14,10))
    items=[(frame,'Original 117093/frame0'),(bg,'Published offline estimated background'),(mask,'HSV pitch mask'),(rgb(ACCEPTED/'stages/000000_foreground.png'),'Raw foreground: Lab difference'),(rgb(ACCEPTED/'stages/000000_morph.png'),'Median + opening + closing + vertical dilation')]
    for ax,(im,title) in zip(axes.flat,items):ax.imshow(im,cmap='gray');ax.set_title(title);ax.axis('off')
    overlay(axes.flat[5],frame,selected[selected.frame==0],'Selected candidates · before classification')
    save(fig,'09_scratch_stages.png','Actual scratch intermediate stages',4,[ACCEPTED/'stages/000000_frame.png',ROOT/'outputs/backgrounds/117093.png',ACCEPTED/'stages/000000_foreground.png',ACCEPTED/'stages/000000_morph.png',sourcepro],'117093/frame0; mask geometry2048×540; full-frame candidate coordinates')
    fig,axes=plt.subplots(2,2,figsize=(14,7));region=(1750,120,600,250)
    for col,(table,title) in enumerate([(start,'Starting'),(selected,'Selected')]):
        d=table[table.frame==0];overlay(axes[0,col],frame,d,title+f' · frame0 · {len(d)} candidates');overlay(axes[1,col],frame,d,title+' · same enlarged ROI',region=region)
    save(fig,'10_proposal_changes.png','Starting versus selected candidate geometry',4,[ACCEPTED/'variants/starting/proposals.csv',sourcepro,ACCEPTED/'stages/000000_frame.png'],'Same117093/frame0; x1750–2350/y120–370 ROI; actual saved candidate boxes')
    comparison(out,a,frame,truth)
    evidence.append(dict(file='figures/11_four_detectors.png',title='Four accepted detectors against GT',section=4,
        sources=[rel(use(ACCEPTED/a['artifacts'][f'detections/{k}/eval10']['path'])) for k in ['scratch_mwb0','scratch_hog_svm','scratch_cnn','yolov8n_coco']],provenance='117093/frame0; same full panorama and enlarged ROI; amber GT/teal predictions; score≥.50',kind='actual cached predictions'))
    geometry=read(use(ACCEPTED/'figures/yolo_stages/geometry.json'))
    original=rgb(use(ACCEPTED/'figures/yolo_stages/original.jpg'))
    fig,axes=plt.subplots(3,2,figsize=(14,11))
    for ax,(filename,title) in zip(axes.flat,[('tiles.jpg','Four native overlapping tiles'),('tile_local.jpg','Actual historical tile-local detections'),('pre_nms.jpg','Translated full-frame boxes before global NMS'),('post_nms.jpg','Historical boxes after global NMS')]):
        ax.imshow(rgb(ACCEPTED/'figures/yolo_stages'/filename));ax.set_title(title);ax.axis('off')
    xx,yy,xx2,yy2=geometry['tiles'][1];axes.flat[4].imshow(original[yy:yy2,xx:xx2]);axes.flat[4].set_title('Actual tile1 input ·1280×1080');axes.flat[4].axis('off')
    yd=pd.read_csv(ACCEPTED/a['artifacts']['detections/yolov8n_coco/eval10']['path']);overlay(axes.flat[5],frame,yd[(yd.frame==0)&(yd.score>=.5)],'Canonical final YOLO · frame0 · score≥.50')
    save(fig,'12_yolo_stages.png','Actual tiled YOLO stages',4,[ACCEPTED/'figures/yolo_stages'/n for n in ['geometry.json','original.jpg','tiles.jpg','tile_local.jpg','pre_nms.jpg','post_nms.jpg']]+[ACCEPTED/a['artifacts']['detections/yolov8n_coco/eval10']['path']],'117093/frame0; historical full-precision stage evidence clearly distinguished from canonical rounded final boxes')
    # Feature visualization; no classifier predictions are recomputed.
    H=features.hog_features(train[:1],hist)
    assert H.shape==(1,756)
    fig,axes=plt.subplots(1,3,figsize=(10,3.5));axes[0].imshow(train[0]);axes[0].set_title('Saved player patch');axes[1].imshow(features.hog_glyph(H[0],hist),cmap='gray');axes[1].set_title('Actual custom HOG glyph');axes[2].plot(H[0],lw=.7,color=COLORS[0]);axes[2].set(title='756 descriptor values',xlabel='Feature index')
    axes[0].axis('off');axes[1].axis('off');save(fig,'13_hog.png','Real patch, HOG glyph and descriptor',5,[M1/'patches_train.npz',ROOT/'src/soccertrack/features.py'],'118575/frame0/patch0; OpenCV numerical parity unknown')
    # Read local trusted checkpoints only, inspecting architecture/normalization.
    import torch,joblib
    state=torch.load(ROOT/modelref['models']['cnn']['checkpoint'],map_location='cpu',weights_only=True)
    svm=joblib.load(ROOT/modelref['models']['hog_svm']['checkpoint'])
    est=svm['estimator'].calibrated_classifiers_[0].estimator
    cnn=state['cfg']['cnn'];mean=np.asarray(state['mean']);std=np.asarray(state['std'])
    channels=cnn['channels'];h,w=64,32;previous=3;layers=[];params=0
    for c in channels:
        h//=2;w//=2;count=c*previous*9+c+2*c;params+=count
        layers.append(dict(block=f'Conv2d({previous},{c},3,pad1)+BN+ReLU+MaxPool2d(2)',output=f'N×{c}×{h}×{w}',parameters=count));previous=c
    params+=previous+1;layers.append(dict(block=f'AdaptiveAvgPool2d(1)+Flatten+Dropout({cnn["dropout"]})+Linear({previous},1)',output='N×1 logit',parameters=previous+1))
    assert params==sum(v.numel() for k,v in state['weights'].items() if not any(x in k for x in ('running_mean','running_var','num_batches_tracked')))==23873
    fig,ax=plt.subplots(figsize=(13,3));ax.axis('off');labels=['RGB tensor\nN×3×64×32']+[d['output']+'\n'+('Conv3×3+BN+ReLU\nPool2×2' if i<3 else 'Global average\nDropout .3 + Linear') for i,d in enumerate(layers)]
    for i,label in enumerate(labels):
        ax.text(.02+i*.21,.52,label,ha='center',va='center',fontsize=10,bbox=dict(boxstyle='round,pad=.5',fc='#edf2f5',ec='#49667b'))
        if i<4:ax.annotate('',xy=(.02+(i+1)*.21-.08,.52),xytext=(.02+i*.21+.08,.52),arrowprops=dict(arrowstyle='->'))
    ax.set(xlim=(-.1,1),ylim=(0,1));ax.set_title('Actual Small CNN · 23,873 trainable parameters · one binary logit')
    save(fig,'14_cnn_architecture.png','Verified CNN architecture and tensor sizes',5,[ROOT/'src/soccertrack/classifiers.py',ROOT/modelref['models']['cnn']['checkpoint']],'Layer settings derived from definition and checkpoint; not inferred from a generic network','explanatory diagram')
    copy(ACCEPTED/'figures/cnn_training.png','15_cnn_history.png','Actual eight-epoch CNN training history',5,'Historical train/validation weighted BCE and validation AP; best epoch7')
    # Actual cached tracking frames100–102; only103 frames walked for sequential alignment.
    vp=config.match_paths('117093',config.load_data_sources()).clip
    trackframes={f:cv2.cvtColor(im,cv2.COLOR_BGR2RGB) for f,im in data_io.iter_frames(vp,[100,101,102])}
    assert set(trackframes)=={100,101,102}
    tracks={k:pd.read_csv(use(ACCEPTED/a['artifacts'][f'tracks/{k}/win60s']['path'])) for k in ['scratch_cnn+iou_hungarian','yolov8n_coco+bytetrack','gt_oracle+iou_hungarian','gt_noisy+iou_hungarian']}
    fig,axes=plt.subplots(2,3,figsize=(14,7));tracking_roi=(1700,120,700,450)
    trajectory_ids={}
    for rr,k in enumerate(['scratch_cnn+iou_hungarian','yolov8n_coco+bytetrack']):
        d=tracks[k];local=d[(d.frame.between(100,102))&(d.x.between(1700,2400))&(d.y.between(120,570))]
        counts=local.groupby('track_id').frame.nunique();trajectory_ids[k]=[int(i) for i in counts[counts==3].index]
        for ax,f in zip(axes[rr],range(100,103)):
            overlay(ax,trackframes[f],d[d.frame==f],k+f' · frame{f}',ids=True,region=tracking_roi)
            for tid in trajectory_ids[k]:
                t=d[(d.track_id==tid)&d.frame.between(95,f)].sort_values('frame')
                ax.plot(t.x+t.w/2,t.y+t.h,'-',color='#ffd15c',lw=1)
    save(fig,'16_tracking_consecutive.png','Real consecutive tracking IDs and short trajectories',6,[ACCEPTED/a['artifacts'][f'tracks/{k}/win60s']['path'] for k in ['scratch_cnn+iou_hungarian','yolov8n_coco+bytetrack']],'117093/frames100,101,102; same ROI; trajectories show only actual emitted observations')
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,k in zip(axes,['gt_oracle+iou_hungarian','gt_noisy+iou_hungarian']):overlay(ax,trackframes[100],tracks[k][tracks[k].frame==100],k+' · controlled input/output',ids=True)
    save(fig,'17_controlled_tracks.png','Oracle and noisy-GT controlled tracking',6,[ACCEPTED/a['artifacts'][f'tracks/{k}/win60s']['path'] for k in ['gt_oracle+iou_hungarian','gt_noisy+iou_hungarian']],'117093/frame100; oracle/noisy tracking outputs, not real detector claims')
    # E1 verification from historical canonical scores; no inference or experiment rerun.
    from sklearn.metrics import confusion_matrix,roc_curve,precision_recall_curve,roc_auc_score,average_precision_score
    scoretables={};summary=[];fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for ax,(label,key,doc) in zip(axes,[('Majority','majority_baseline',a['auxiliary_majority_baseline']),('HOG/SVM','hog_svm',next(d for d in a['results'] if d['eval_id']=='E1' and d['method']=='scratch_hog_svm')),('CNN','cnn',next(d for d in a['results'] if d['eval_id']=='E1' and d['method']=='scratch_cnn'))]):
        p=(M1/f'validation_patch_scores_{key}.csv' if key=='majority_baseline' else ROOT/f'outputs/scores/scratch_{key}/val/patches.csv');t=pd.read_csv(use(p));scoretables[label]=t
        cm=confusion_matrix(t.y_true,t.score>=.5,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
        assert dict(tp=int(tp),fp=int(fp),tn=int(tn),fn=int(fn))==doc['counts']
        ax.imshow(cm,cmap='Blues');ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Background','Player'],yticklabels=['Background','Player'],xlabel='Predicted label',ylabel='True label',title=f'{label} ·704patches · threshold .50')
        for (yy,xx),v in np.ndenumerate(cm):ax.text(xx,yy,str(v),ha='center',va='center',color='white' if v>cm.max()/2 else 'black',fontsize=15)
        summary.append({'method':label,**doc['counts'],**doc['metrics']})
    scorepaths=[M1/'validation_patch_scores_majority_baseline.csv',ROOT/'outputs/scores/scratch_hog_svm/val/patches.csv',ROOT/'outputs/scores/scratch_cnn/val/patches.csv']
    save(fig,'18_confusion_matrices.png','Three verified E1 confusion matrices',7,scorepaths,'Same704patches; threshold.50; actual TN/FP/FN/TP')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for color,(label,t) in zip(COLORS,scoretables.items()):
        fpr,tpr,_=roc_curve(t.y_true,t.score);pr,rec,_=precision_recall_curve(t.y_true,t.score)
        axes[0].plot(fpr,tpr,label=f'{label}: AUC {roc_auc_score(t.y_true,t.score):.4f}',color=color)
        axes[1].step(rec,pr,where='post',label=f'{label}: AP {average_precision_score(t.y_true,t.score):.4f}',color=color)
    axes[0].set(xlabel='False-positive rate',ylabel='Sensitivity',title='E1 ROC · validation704patches');axes[1].set(xlabel='Recall',ylabel='Precision',title='E1 Precision–Recall · AP, not trapezoidal area')
    for ax in axes:ax.legend(fontsize=8);ax.set(xlim=(0,1),ylim=(0,1.03))
    save(fig,'19_patch_curves.png','Actual patch-score ROC and PR curves',7,scorepaths,'Same704patches; exact canonical accepted scores for HOG/CNN; majority scores are all zero')
    copy(ACCEPTED/'figures/proposal_comparison.png','20_proposal_metrics.png','Proposal recall and count comparison',7,'117093/eval10/598frames; starting14615 versus selected17360')
    copy(ACCEPTED/'figures/detection_comparison.png','21_detection_metrics.png','Accepted full-frame detector comparison',7,'117093/eval10/598frames; same13156GT; score.50')
    copy(ACCEPTED/'figures/eval/pr_detection_val.png','22_detection_pr.png','Accepted detection Precision–Recall curves',7,'117093/eval10; accepted shared all-point AP protocol; retained score floor.05')
    copy(ACCEPTED/'figures/tracking_comparison.png','23_tracking_metrics.png','Accepted controlled and real tracking comparison',7,'117093/win60s/1500frames; HOTA averaged19alphas')
    copy(ACCEPTED/'figures/tracking_transition.png','24_association_error.png','Actual matched-identity transition',9,'Read tracking_transition_diagnostics.csv; qualitative match changes, NOT official CLEAR IDSW events')
    copy(ACCEPTED/'figures/tracking_timeline.png','25_identity_timeline.png','Actual local identity timeline',9,'Saved match assignments across accepted tracks; not unique-ID count interpreted as IDSW')
    # Error crops from three existing raw frames; no additional inference/decode.
    det=pd.read_csv(ACCEPTED/a['artifacts']['detections/scratch_cnn/eval10']['path'])
    errors=[];crops=[]
    for f in [0,500,1000]:
        image=rgb(ACCEPTED/f'stages/{f:06d}_frame.png');g=gt[gt.frame==f].reset_index(drop=True);d=det[(det.frame==f)&(det.score>=.5)].reset_index(drop=True)
        iou=tracker_iou._iou(g[['x','y','w','h']].to_numpy(),d[['x','y','w','h']].to_numpy())
        match=metrics.match_frame(g[['x','y','w','h']].to_numpy(),d[['x','y','w','h']].to_numpy(),d.score.to_numpy(),.5)
        for label,indices,table in [('Missed GT',np.flatnonzero(~match['gt_matched']),g),('False positive',np.flatnonzero(~match['tp_flags']),d)]:
            for i in indices[:2]:
                row=table.iloc[i];crops.append((label,f,image,row,g,d));errors.append(dict(label=label,frame=f,box=row[['x','y','w','h']].tolist(),criterion='shared match_frame IoU .5'))
        # A missed GT with moderate maximum overlap is an observed localization failure.
        for i in np.flatnonzero(~match['gt_matched']):
            overlap=float(iou[i].max()) if iou.shape[1] else 0.
            if .1<=overlap<.5:
                crops.append((f'Localization: best IoU {overlap:.2f}',f,image,g.iloc[i],g,d));errors.append(dict(label='Localization',frame=f,best_iou=overlap,box=g.iloc[i][['x','y','w','h']].tolist()));break
    # Tiny GT and nearby/overlapping pair: geometric criterion, not invented occlusion labels.
    image=frame;row=truth.sort_values('h').iloc[0];crops.append(('Small player (GT)',0,image,row,truth,det[(det.frame==0)&(det.score>=.5)]))
    boxes=truth[['x','y','w','h']].to_numpy();overlap=tracker_iou._iou(boxes,boxes);np.fill_diagonal(overlap,0);i,j=np.unravel_index(np.argmax(overlap),overlap.shape)
    pair_iou=float(overlap[i,j]);r1,r2=truth.iloc[i],truth.iloc[j]
    if pair_iou>0:
        b=pd.Series(dict(x=min(r1.x,r2.x),y=min(r1.y,r2.y),w=max(r1.x+r1.w,r2.x+r2.w)-min(r1.x,r2.x),h=max(r1.y+r1.h,r2.y+r2.h)-min(r1.y,r2.y)))
        crops.append((f'Overlapping GT boxes (IoU {pair_iou:.2f})',0,image,b,truth,det[(det.frame==0)&(det.score>=.5)]))
    wanted=[]
    for category in ['Missed GT','False positive','Localization','Small player','Overlapping']:
        v=next((x for x in crops if x[0].startswith(category)),None)
        if v:wanted.append(v)
    while len(wanted)<6:wanted.append(crops[len(wanted)])
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for ax,(label,f,image,row,g,d) in zip(axes.flat,wanted[:6]):
        overlay(ax,image,g,'',color='#e2b34f');overlay(ax,image,d,label+f' · f{f}',color='#20b2aa',region=(max(0,row.x-40),max(0,row.y-35),max(120,row.w+80),max(150,row.h+70)))
    fig.suptitle('CNN score≥.50 · amber GT / teal predictions · each crop preserves pixel aspect')
    save(fig,'26_detection_errors.png','Observed missed players, false positives and localization',9,[ACCEPTED/a['artifacts']['detections/scratch_cnn/eval10']['path']]+[ACCEPTED/f'stages/{f:06d}_frame.png' for f in [0,500,1000]],'117093/frames0,500,1000; shared IoU.5 matching; overlapping boxes do not establish semantic occlusion')
    unique={};provenance=[]
    for split,d in [('train',tr),('val',va)]:
        hashes=[hashlib.sha256(im.tobytes()).hexdigest() for im in d['X']];n=len(set(hashes));unique[split]=dict(rows=len(hashes),unique=n,repeated_rows=len(hashes)-n)
        for match in sorted(set(d['match'])):
            ff=sorted(set(map(int,d['frame'][d['match']==match])));provenance.append(dict(split=split,match=str(match),sampled_frames=len(ff),frame_ids=ff))
    assert unique['train']['unique']==2782 and unique['val']['unique']==580
    assert sum(v['sampled_frames'] for v in provenance if v['split']=='train')==39
    assert sum(v['sampled_frames'] for v in provenance if v['split']=='val')==8
    facts=dict(historical_cnn=cnn,normalization=dict(mean=mean.tolist(),std=std.tolist()),cnn_layers=layers,
        cnn_parameters=params,svm=dict(C=float(svm['selected_C']),loss=est.loss,penalty=est.penalty,class_weight=est.class_weight,max_iter=est.max_iter,calibration=svm['estimator'].method,folds=3,ensemble=svm['estimator'].ensemble),
        svm_class_weights={'negative':len(y)/(2*int((y==0).sum())),'positive':len(y)/(2*int((y==1).sum()))},cnn_pos_weight=float((y==0).sum()/(y==1).sum()),unique=unique,sampling=provenance,
        patch_reconstruction=dict(match='118575',frame=0,sample_id=idx,byte_identical=True),trajectory_ids=trajectory_ids,
        bounded_read=dict(training_emitted_frames=[0],training_match='118575',validation_emitted_frames=[100,101,102],validation_match='117093',sequential_validation_indices_walked='0..102; no inference'),
        errors=errors,overlapping_gt_iou=pair_iou,occlusion_evidence='Overlapping GT boxes only; semantic occlusion/merged-player causes are not certified',config_sha256=a['config_sha256'])
    architecture=read(use(M2/'architecture.json'))
    fig,ax=plt.subplots(figsize=(12,2.6));ax.axis('off')
    for i,label in enumerate(['Backbone\nConv · C2f · SPPF','Neck\nUpsample · Concat · C2f','Detect heads\nstrides8/16/32 · 80classes']):
        ax.text(.14+i*.34,.5,label,ha='center',va='center',bbox=dict(boxstyle='round,pad=.7',fc='#edf2f5',ec='#49667b'))
        if i<2:ax.annotate('',xy=(.14+(i+1)*.34-.12,.5),xytext=(.14+i*.34+.12,.5),arrowprops=dict(arrowstyle='->'))
    ax.set_title(f"Verified pretrained YOLOv8n · {architecture['parameters']:,} parameters · person-class filtering")
    save(fig,'27_yolo_architecture.png','Verified YOLO architecture overview',5,[M2/'architecture.json'],'Saved actual model architecture; no network forward pass','explanatory diagram')
    write(out/'verified_facts.json',facts);write(out/'visual_evidence_inventory.json',evidence);write(out/'source_hashes.json',used)
    return facts,evidence

def build_notebook(out):
    from textwrap import dedent
    cells=[]
    def md(s):cells.append(nb.v4.new_markdown_cell(dedent(s).strip()))
    def code(s):cells.append(nb.v4.new_code_cell(dedent(s).strip()))
    md('''
    # SoccerTrack · Phase 2 submission
    ## 1. Objective and implemented system
    **Question:** How do locally trained scratch baselines compare with pretrained YOLO for small-player detection and image-space tracking?

    This notebook presents actual accepted validation evidence, without training or rerunning E1–E4. Phase 2 produces boxes and temporary track IDs. Pitch-space trajectories and external workload analysis are future work; physiological fatigue is not estimated.
    ''')
    code(f'''
    from pathlib import Path
    import json, hashlib, inspect, sys
    import numpy as np
    import pandas as pd
    from IPython.display import display, Image, Markdown, HTML
    here = Path.cwd().resolve()
    ROOT = next(p for p in (here, *here.parents) if (p/'src/soccertrack').is_dir())
    RUN = ROOT / {rel(out)!r}
    ACCEPTED = ROOT / 'outputs/phase2_final/phase2_20261125_01'
    M1 = ROOT / 'outputs/member1_scientific/runs/expanded_20261120T044321992233Z'
    M2 = ROOT / 'outputs/member2_scientific/runs/member2_validation_20261125'
    read = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
    accepted = read(ACCEPTED/'accepted_results.json')
    facts = read(RUN/'verified_facts.json')
    assert facts['config_sha256'] == accepted['config_sha256']
    def show(name, caption):
        import re
        caption=re.sub(r'(?<=\\d)(?=(?:patches|frames|train|validation|sampled|pixels|parameters|classes|epochs|trainable|blocks|images|rows|seconds|at|GT)\\b)',' ',caption)
        display(Image(filename=str(RUN/'figures'/name)))
        display(Markdown('*'+caption+'*'))
    def table(data, columns=None):
        t=pd.DataFrame(data)
        display((t[columns] if columns else t).style.format(precision=4))
    def excerpt(path, function, start=0, stop=None, owner=None):
        import ast
        text=(ROOT/path).read_text(encoding='utf-8-sig')
        tree=ast.parse(text)
        scope=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==owner) if owner else tree
        node=next(n for n in ast.walk(scope) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==function)
        lines=text.splitlines()[node.lineno-1:node.end_lineno][start:stop]
        display(Markdown('```python\\n'+'\\n'.join(lines)+'\\n```'))
    print('Accepted validation117093; configuration',accepted['config_sha256'][:16])
    show('01_pipeline.png','Explanatory diagram of the implemented system. All subsequent photos and metric figures use actual saved evidence.')
    ''')
    md('''
    ## 2. Dataset, cleaning and match-level separation
    SoccerTrack v2 uses fixed panoramic video. Our approved subset has five train matches and one validation match; the two protected test IDs remain unopened. Randomly mixing neighbouring frames across splits would share scene and player appearance.

    Released MOT rows are **already 0-based**, with full-image `x,y,w,h` and player IDs. Columns7–10 are unused `−1` fields, not valid class/confidence labels. GT score becomes1.0. Sequential frame indexing avoids validation clip117093's container timestamp offset. Source: `docs/team/SETUP_AND_DATA.md` §1.3 and actual `data_io.py` parser.
    ''')
    code('''
    stats=read(ACCEPTED/'eda/stats.json')['matches']
    rows=[dict(match=k,split=v['split'],frames=v['frames_annotated'],boxes=v['boxes'],resolution=f"{v['image_width']}×{v['image_height']}",fps=v['fps'],**v['issues']) for k,v in stats.items()]
    table(rows)
    assert sum(r['frames'] for r in rows)==35932 and sum(r['boxes'] for r in rows)==790504
    print('Historical inspected totals: 35,932 annotated frames; 790,504 boxes. Counts use annotations and video headers, not a fresh full decode.')
    print('Structure: mot/clips/<match>.mp4 + mot/<match>.txt; calibration is reserved for future pitch-space work.')
    show('04_split.png','Match-level separation; protected/disabled IDs appear only as assignment labels. Optional validation132877 is also disabled.')
    show('05_box_sizes.png','Actual approved EDA sample: player boxes are small relative to a4096×1080 panorama.')
    ''')
    code('''
    # Read only five real annotation rows from the approved validation file.
    from soccertrack import config
    path=config.match_paths('117093',config.load_data_sources()).mot
    raw=pd.read_csv(path,header=None,nrows=5,names=['frame_0based','player_id','left_px','top_px','width_px','height_px','unused_7','unused_8','unused_9','unused_10'])
    assert (raw.iloc[:,6:]==-1).all().all()
    table(raw)
    show('02_frame_gt.png','Same actual117093/frame0 before and after GT overlay. Native panoramic aspect is preserved; IDs come from labels, not a tracker.')
    show('03_player_crops.png','Enlarged real GT crops make distant players inspectable.')
    print('Cleaning: reject malformed/missing/nonfinite fields; exact integer IDs; deduplicate exact rows; clip bounds; remove ≤1px boxes; reject conflicting frame/ID rows. Missing expected frames are counted. Approved EDA reports zero geometry issues.')
    ''')
    md('''
    ## 3. What actually entered the locally trained models
    The 790,504 inspected annotations are **not** the training sample count. Historical sampling produced3432 train and704 validation patches from39/8frames. Each positive uses a GT box; negatives are random pitch regions, partial-player crops or proposal-derived hard negatives. Ratios are historical and are preserved.
    ''')
    code('''
    def load_npz(path):
        with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
    train=load_npz(M1/'patches_train.npz');val=load_npz(M1/'patches_val.npz')
    counts=[]
    for split,d in [('train',train),('val',val)]:
        u=facts['unique'][split]
        counts.append(dict(split=split,patches=len(d['y']),positive=int(d['y'].sum()),negative=int((d['y']==0).sum()),unique_pixels=u['unique'],repeated_rows=u['repeated_rows']))
    table(counts);table(facts['sampling'])
    table(pd.DataFrame({'kind':train['kind'],'label':train['y']}).value_counts().rename('rows').reset_index())
    assert counts[0]['patches']==3432 and counts[1]['patches']==704
    show('08_sampling.png','Exact sampling coverage from NPZ provenance.650train and124validation rows repeat pixel content; no silent deduplication.')
    ''')
    code('''
    show('07_patch_journey.png','118575/frame0:10%context per side, border zero padding if needed, INTER_AREA resize to64×32, BGR→RGB. The reconstructed patch was byte-identical to its saved training row.')
    show('06_training_patches.png','Actual saved positive/random/partial/proposal patches, with match and frame provenance. Negative examples can include player fragments by design.')
    ''')
    code('''
    from soccertrack import features
    historical=read(M1/'configuration.json')
    H=features.hog_features(train['X'][:8],historical)
    mu=np.asarray(facts['normalization']['mean'],np.float32);sd=np.asarray(facts['normalization']['std'],np.float32)
    tensor=((train['X'][:8].astype(np.float32)/255-mu)/sd).transpose(0,3,1,2)
    table([dict(input='RGB train patches',shape=str(train['X'].shape),dtype=str(train['X'].dtype)),dict(input='Full HOG matrix shape (derived); first8computed',shape=str((len(train['y']),H.shape[1])),dtype=str(H.dtype)),dict(input='HOG demonstration',shape=str(H.shape),dtype=str(H.dtype)),dict(input='CNN demonstration (channel-first)',shape=str(tensor.shape),dtype=str(tensor.dtype)),dict(input='Full CNN train shape (derived)',shape=str((len(train['y']),3,64,32)),dtype='float32'),dict(input='Binary labels',shape=str(train['y'].shape),dtype=str(train['y'].dtype))])
    assert H.shape==(8,756) and tensor.shape==(8,3,64,32)
    table([dict(setting='SVM balanced class weights',value=str(facts['svm_class_weights'])),dict(setting='CNN positive BCE weight',value=facts['cnn_pos_weight']),dict(setting='Train-only RGB mean',value=str(mu)),dict(setting='Train-only RGB std',value=str(sd))])
    excerpt('src/soccertrack/classifiers.py','fit',7,12,owner='CnnClassifier')
    print('CNN training uses BCEWithLogitsLoss(pos_weight=3); augmentation: p=.5horizontal flip, brightness/contrast ±.2. Validation has no augmentation. All normalization statistics come from train patches.')
    ''')
    md('''
    ## 4. Implemented scratch and pretrained detection pipelines
    A proposal is a geometric candidate **before classification**. Rules, HOG/SVM or CNN score it; thresholding and NMS produce detections. Scratch preparation uses a half-scale Lab background difference, HSV pitch mask and morphology. The selected proposal variant lowers difference/area limits and broadens perspective-size tolerance; its classifier checkpoints are unchanged.
    ''')
    code('''
    import yaml
    selected=yaml.safe_load((ACCEPTED/'configurations/scratch.yaml').read_text())
    original=read(M1/'configuration.json')
    table([dict(setting=f'{group}.{key}',starting=str(original[group][key]),selected=str(selected[group][key])) for group,key in [('segmentation','diff_threshold'),('segmentation','open_ksize'),('segmentation','close_ksize'),('proposals','min_area_px'),('proposals','size_tolerance')]])
    show('09_scratch_stages.png','117093/frame0: actual saved intermediate images; candidate boxes are mapped back to full-frame coordinates. Background is estimated offline and may use future frames.')
    show('10_proposal_changes.png','Starting and selected proposal files on exactly the same frame and ROI. Perspective-size filtering and splitting wide components help retain candidates.')
    show('11_four_detectors.png','Rules, HOG/SVM, CNN and YOLO on the same117093/frame0, threshold.50. These are cached accepted detections, not new inference.')
    ''')
    code('''
    ycfg=read(M2/'selected_config.json')
    table([dict(setting=k,value=str(v)) for k,v in {'tiles':ycfg['tiling'],'source score floor':ycfg['inference']['conf_floor'],'report score':ycfg['operating_threshold'],'within-tile NMS IoU':ycfg['inference']['iou_nms_in_tile'],'global NMS IoU':ycfg['merge']['global_nms_iou'],'pitch filtering':ycfg['merge']['pitch_filter']}.items()])
    show('12_yolo_stages.png','Actual historical first-frame tile/local/global/NMS evidence, plus canonical final boxes. Historical intermediates retain full precision; canonical outputs are rounded by contract.')
    geom=read(ACCEPTED/'figures/yolo_stages/geometry.json')
    tile=geom['tiles'][1];local=np.asarray(geom['local_boxes'][1][0]);global_box=local+np.array([tile[0],tile[1],tile[0],tile[1]])
    table([dict(stage='tile1 local xyxy',coordinates=str(local)),dict(stage='add tile origin1152,0',coordinates=str(global_box))])
    print('Score thresholds filter confidence; NMS IoU suppresses overlapping predictions; evaluation IoU matches predictions to GT. These are three different decisions.')
    ''')
    md('''
    ## 5. Baselines: actual models and training settings
    Rules require no classifier training. HOG/SVM and Small CNN were trained locally on the saved patch set. **YOLOv8n uses COCO-pretrained weights and was never trained or fine-tuned on SoccerTrack in Phase2.** No training runs execute in this notebook.
    ''')
    code('''
    excerpt('src/soccertrack/detector_scratch.py','rule_scores',14,30)
    print('Rules: height/width aspect1.2–4, triangular shape agreement, fill normalized by.3, perspective-size agreement; score=shape×fill×agreement, clipped[0,1]. Provisional size-score context is documented in the implementation.')
    show('13_hog.png','64×32patch →8×4cells of8×8pixels →7×3overlapping2×2cell blocks ×36values =756. Custom HOG numerical parity with OpenCV remains unverified because its reference API is unavailable.')
    print('HOG: grayscale central differences; unsigned9orientation bins; bilinear spatial/orientation votes; L2-Hys blocks. CNN instead receives normalized RGB tensors.')
    table([facts['svm']]);table(read(M1/'svm_search.json'))
    print('Squared-hinge / L2 LinearSVC; C∈{.01,.1,1,10}; selected.01 by validation AP. Sigmoid calibration uses three train-only stratified folds, ensemble=False. Historical search AP and accepted saved-score AP differ slightly due to score precision.')
    excerpt('src/soccertrack/classifiers.py','_fit_hog',1,15)
    ''')
    code('''
    show('14_cnn_architecture.png','Verified Conv3×3 stride1/pad1, BatchNorm, ReLU, MaxPool2 blocks; global average pooling, dropout.3, linear1logit. Total23873trainable parameters.')
    table(facts['cnn_layers']);table([dict(setting=k,value=str(v)) for k,v in facts['historical_cnn'].items()])
    history=pd.DataFrame(read(M1/'training_history.json'));display(history.style.format(precision=5).highlight_max(subset=['val_pr_auc'],color='#d9eddf'))
    show('15_cnn_history.png','Epoch7AP=.97883, epoch8AP=.96340. Epoch8train loss decreases, but validation ranking worsens. Best validation AP selects the checkpoint; validation loss breaks AP ties.')
    excerpt('src/soccertrack/classifiers.py','fit',22,34,owner='CnnClassifier') # Display only; never called.
    print('Historical CNN: weighted BCE(pos_weight3), Adam lr.001, weight_decay.0001, batch128,8epochs. Current production defaults differ; this table uses the actual checkpoint-era configuration.')
    ''')
    code('''
    architecture=read(M2/'architecture.json')
    show('27_yolo_architecture.png','Explanatory architecture diagram derived from the saved actual YOLO model. No local YOLO training is claimed.')
    table([dict(parameters=architecture['parameters'],classes=architecture['nc'],strides=str(architecture['strides']),head=architecture['head'],reg_max=architecture['reg_max'])])
    print('YOLO architecture: Conv/C2f/SPPF backbone → upsample/concat/C2f feature-fusion neck → Detect multi-scale heads (strides8/16/32). COCO80classes; inference retains person class0.')
    dev=pd.read_csv(M2/'development_results.csv');best=dev.loc[dev.groupby('configuration').f1.idxmax()]
    table(best,['configuration','threshold','frames','precision','recall','f1'])
    print('Historical33-frame development selection preferred overlap128, imgsz1280 and reporting.50. This development F1 is not the accepted598-frame E3 result. No local YOLO training curve exists.')
    ''')
    md('''
    ## 6. Tracking: association across consecutive frames
    IoU/Hungarian applies gated one-to-one assignment (IoU≥.3), confirms after3hits and removes tracks after15misses; it emits confirmed current observations and uses no Kalman motion model. ByteTrack uses Kalman prediction, high-score association followed by lower-score recovery, with track ageing. Our selected real YOLO tracker uses high/new=.4, low=.1, buffer30, match=.8, score fusion and original detection boxes.

    Oracle and seeded noisy-GT experiments isolate tracking behavior: exact GT input versus10%drop and2pxGaussian jitter(seed42). They are not detector performance. Controlled ByteTrack retains starting high/new=.25; only the real YOLO pipeline uses selected conservative settings.
    ''')
    code('''
    table([accepted['tracker_selection']['settings']])
    show('16_tracking_consecutive.png','Actual accepted tracks at frames100–102, same ROI. IDs are temporary predictions; yellow paths join actual recent bottom-centres. No association was rerun.')
    show('17_controlled_tracks.png','Oracle/noisy-GT tracking outputs on the same frame100. Oracle tracking is not perfect: confirmation/association can omit observations or change identity.')
    print('Unique predicted IDs count trajectories created; IDSW counts GT identity-association changes under TrackEval. They are not interchangeable.')
    ''')
    md('''
    ## 7. Scientific experiments · E1–E4
    **E1:** same704validation patches. **E2/E3:**117093, eval10=frames0,10,…5970 (598frames;13156GT). **E4:**117093, win60s=frames0…1499 (1500contiguous frames;33000GT). Classification/reporting score=.50; detection match IoU=.50. AP uses retained score floor=.05; AP50:95 averages IoU.50:.05:.95. HOTA uses TrackEval's19alpha thresholds. Tables load accepted metrics; no experiment is rerun.
    ''')
    code('''
    # E1: verify actual confusion counts from saved canonical scores.
    from sklearn.metrics import confusion_matrix,roc_auc_score,average_precision_score
    e1=[accepted['auxiliary_majority_baseline']]+[d for d in accepted['results'] if d['eval_id']=='E1']
    table([dict(method=d.get('method','Majority negative (auxiliary)'),**d['counts'],**d['metrics']) for d in e1],['method','tp','fp','tn','fn','accuracy','precision','sensitivity','specificity','f1','roc_auc','pr_auc'])
    for d in e1[1:]:
        scores=pd.read_csv(ROOT/d['inputs']['prediction'])
        tn,fp,fn,tp=confusion_matrix(scores.y_true,scores.score>=.5).ravel()
        assert dict(tp=int(tp),fp=int(fp),tn=int(tn),fn=int(fn))==d['counts']
        assert abs(average_precision_score(scores.y_true,scores.score)-d['metrics']['pr_auc'])<.0001
        assert abs(roc_auc_score(scores.y_true,scores.score)-d['metrics']['roc_auc'])<.0001
    show('18_confusion_matrices.png','All three confusion matrices use actual labels/scores; majority75%accuracy hides zero player recall.')
    show('19_patch_curves.png','Curves use canonical accepted patch scores; AP means average_precision_score, not a trapezoidal PR integral.')
    print('At.50,HOG has fewer false positives and better F1; CNN has better ranking metrics and recall but more false positives. Threshold performance and ranking quality answer different questions.')
    ''')
    code('''
    # E2: natural proposals, not the sampled1:3patch distribution.
    e2=[d for d in accepted['results'] if d['eval_id']=='E2'];start=accepted['starting_E2']
    table([dict(method=d['method'],**d['counts'],**d['metrics']) for d in e2],['method','proposals','positives','tp','fp','tn','fn','precision','sensitivity','specificity','f1','roc_auc','pr_auc'])
    table([dict(variant=n,proposals=d['counts']['proposals'],**d['breakdown']['proposal_recall_at_iou']) for n,d in [('Starting',start),('Selected',e2[0])]])
    show('20_proposal_metrics.png','GT coverage rises.5412→.7083at IoU.5; selected recall at.3is.8867. Both classifiers share candidate geometry. A classifier cannot recover a player with no usable candidate.')
    print('Natural proposal labels are based on best GT overlap; multiple proposals may match one player. E2positive proposal count is not the count of uniquely covered GT players.')
    ''')
    code('''
    e3=[d for d in accepted['results'] if d['eval_id']=='E3']
    table([dict(method=d['method'],**d['counts'],**d['metrics']) for d in e3],['method','frames','gt','tp','fp','fn','precision','recall','f1','ap50','ap50_95'])
    assert max(e3,key=lambda d:d['metrics']['f1'])['method']=='yolov8n_coco'
    assert max((d for d in e3 if d['method']!='yolov8n_coco'),key=lambda d:d['metrics']['f1'])['method']=='scratch_cnn'
    show('21_detection_metrics.png','CNN is selected scratch by full-frame E3F1.7174vs HOG.7093. E1classification alone does not capture proposal coverage or full-frame detection errors.')
    show('22_detection_pr.png','Actual accepted detection PR curves; all four methods share the same frame IDs and GT. All-point AP is the project protocol, not a claim of identical COCO tooling.')
    ''')
    code('''
    e4=[d for d in accepted['results'] if d['eval_id']=='E4']
    table([dict(method=d['method'],**d['counts'],**d['metrics']) for d in e4],['method','frames','gt','pred_ids','tp','fp','fn','hota','idf1','mota','idsw'])
    table([dict(candidate=k,**v) for k,v in accepted['tracker_selection']['candidates'].items()],['candidate','hota','idf1','mota','idsw'])
    for d in e4:
        c=d['counts'];mota=1-(c['fn']+c['fp']+d['metrics']['idsw'])/c['gt']
        assert abs(mota-d['metrics']['mota'])<.0001
    show('23_tracking_metrics.png','Controlled rows isolate association; real CNN/IoU and YOLO/ByteTrack include detector errors. Conservative YOLO settings won the preplanned max-HOTA comparison.')
    print('MOTA evidence: CNN FN12071+FP7071+IDSW465=19607errors; YOLO FN3711+FP18374+IDSW172=22257errors. YOLO reduces misses and switches but adds11303false positives, lowering MOTA despite higher HOTA/IDF1.')
    print('The denominator is33000GT observations. HOTA/IDF1 reward different detection/association/global-identity behavior; no universal winner or independent test result is implied.')
    ''')
    md('''
    ## 8. Selected baselines and reference-paper comparison
    HOG/SVM and Small CNN satisfy the locally trained baseline requirement. Select **CNN for scratch** by E3F1; use **YOLOv8n as the practical detection baseline** and **YOLO+conservative ByteTrack as the HOTA-based Phase3starting point**. These choices are validation-driven, not frozen independent-test conclusions.

    Reference: [Scott et al., SoccerTrack v2, arXiv2508.01802v2](https://arxiv.org/html/2508.01802v2), §§2.3,4.5–4.8,Table3. The published GSR task reconstructs metric pitch positions and player attributes over longer sequences. Our image-space HOTA is not GS-HOTA; numerical superiority cannot be inferred.
    ''')
    code('''
    table([
      dict(aspect='Task',ours='Image-space boxes + temporary MOT IDs',paper='Game-state reconstruction; also ball-action spotting'),
      dict(aspect='Data/split',ours='MOT clips;5train/1val; protected tests unopened',paper='10matches/20halves; published match-level benchmark'),
      dict(aspect='Input',ours='RGB patches / native panorama tiles',paper='Panoramic video for GSR; player trajectories for BAS'),
      dict(aspect='Models',ours='Rules, trained HOG/SVM,CNN; pretrained YOLO; IoU/ByteTrack',paper='RF-DETR,ViTPose,PRTReID,BoT-SORT,ViTSTR + pitch calibration; BAS temporal model'),
      dict(aspect='Metrics',ours='Patch AP; image AP50:95; HOTA/IDF1/MOTA',paper='GS-HOTA and attribute/position measures; BAS metrics'),
      dict(aspect='Performance',ours='YOLO AP50.7739; real HOTA.4321(60s)',paper='Table3: GS-HOTA12.25all20halves;10.96testhalves'),
      dict(aspect='Directly comparable?',ours='No: pixels, temporary IDs,60swindow',paper='Pitch coordinates, attributes, full-half sequences')])
    print('No measured improvement over the reference paper is claimed. The table contrasts scope and protocol, not a leaderboard ranking.')
    ''')
    md('''
    ## 9. Errors, limitations and Phase3plan
    Our saved validation outputs contain missed small players, false positives, poor localization and identity fragmentation. Geometrically overlapping GT boxes are shown as an ambiguous/overlapping case; no unsupported semantic occlusion label is assigned. Amber denotes GT; teal denotes CNN predictions in the crop grid.
    ''')
    code('''
    show('26_detection_errors.png','Real accepted CNN errors on117093frames0/500/1000. IoU.5matching verifies miss/FP labels. Enlarged ROIs retain the native pixel aspect.')
    show('24_association_error.png','Actual accepted matched-ID transition. This qualitative diagnostic is not an official CLEAR IDSW event annotation.')
    show('25_identity_timeline.png','Actual identity timeline provides evidence of fragmentation; compare it with official E4switch counts rather than equating counts of IDs and switches.')
    print(facts['occlusion_evidence'])
    ''')
    md('''
    **Limits:** one validation match;39sampled train frames;650/124repeated pixel rows; validation-based selection; unresolved OpenCV HOG parity; offline/noncausal background; different runtime scopes; substantial tracking errors; no independent held-out results; no physiological fatigue estimation. Original experiments and datasets remain unchanged.

    **Phase3plan (not implemented):** investigate football-specific pretrained detectors and authorized fine-tuning; improve distant/occluded players, pitch filtering and false-positive control; study appearance association; freeze decisions before authorized held-out evaluation; investigate pitch-space trajectories and external workload proxies.

    **Conclusion:** pretrained YOLO leads accepted detection; CNN is the selected scratch detector. YOLO/ByteTrack improves HOTA/IDF1but has more false positives and lower MOTA. These are complementary findings, not a universal superiority claim.
    ''')
    code('''
    coverage=[('Cleaning/preprocessing','§§2–4','Actual annotations, crops, normalization, masks and integrity counts'),('Match-level split/test protection','§2','5train/1val; protected/disabled IDs unopened'),('Imbalance','§3','1:3sampling; balanced SVM; BCEpositive weight3'),('Locally trained baseline','§5','Historical HOG/SVM and Small CNN checkpoints'),('Architecture/training settings','§5','Verified source/checkpoint/history, not current-default guesses'),('Classification metrics/confusion','E1','Accuracy,P/R,F1,specificity,ROC-AUC,AP and actual matrices'),('Detection/tracking','E2–E4','Same accepted protocols; TrackEval supporting counts'),('Phase1paper comparison','§8','Verified primary paper; image HOTA ≠ GS-HOTA'),('Limitations','§9','Evidence limits and no held-out/generalization claim'),('Phase3plan','§9','Future work only; no new models implemented')]
    table([dict(requirement=a,where=b,evidence=c) for a,b,c in coverage])
    print('Complete cache-first submission notebook. No training, full inference/tracker evaluation, dependency install, downloader invocation or Git writes are part of this notebook.')
    ''')
    # Presentation-only spacing, without altering code or model identifiers.
    for cell in cells:
        if cell.cell_type=='markdown':
            cell.source=re.sub(r'(?<=\d)(?=(?:patches|frames|train|validation|sampled|positive|negative|pixels|parameters|classes|epochs|trainable|blocks|images|all|test|by|is|and|vs|with|rows|seconds|code|sections|at|over|GT)\b)',' ',cell.source)
            cell.source=re.sub(r'\b(Phase|frame|epoch|batch|seed)(?=\d)',r'\1 ',cell.source)
    notebook=nb.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3 (project environment)',language='python',name='python3'),language_info=dict(name='python'),submission_scope='Read-only accepted evidence; no experiment replay'))
    assert 25<=len(cells)<=35,len(cells)
    nb.write(notebook,ROOT/'notebooks/phase2_submission.ipynb')
    return notebook

def execute(out,notebook):
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter
    runtime=out/'runtime';runtime.mkdir(exist_ok=True)
    env=dict(os.environ)
    for key,name in [('IPYTHONDIR','ipython'),('JUPYTER_CONFIG_DIR','config'),('JUPYTER_DATA_DIR','data'),('JUPYTER_RUNTIME_DIR','jupyter'),('MPLCONFIGDIR','mpl'),('YOLO_CONFIG_DIR','yolo'),('TMP','tmp'),('TEMP','tmp')]:
        p=runtime/name;p.mkdir(exist_ok=True);env[key]=str(p)
    env['PYTHONDONTWRITEBYTECODE']='1';env['PYTHONPATH']=str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH','')
    kernel=runtime/'kernels/phase2_submission';kernel.mkdir(parents=True,exist_ok=True)
    write(kernel/'kernel.json',dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Project submission',language='python'))
    env['JUPYTER_PATH']=str(runtime)
    os.environ.update(env)
    notebook.metadata.kernelspec=dict(display_name='Project submission',language='python',name='phase2_submission')
    NotebookClient(notebook,timeout=300,kernel_name='phase2_submission',resources={'metadata':{'path':str(ROOT)}}).execute()
    target=out/'phase2_submission_executed.ipynb';nb.write(notebook,target)
    exporter=HTMLExporter();exporter.embed_images=True
    exporter.exclude_input_prompt=True;exporter.exclude_output_prompt=True
    body,_=exporter.from_notebook_node(notebook)
    # Static HTML needs neither remote JavaScript nor the GUI. Keep all outputs,
    # embedded images and styles; remove optional template script dependencies.
    body=re.sub(r'<script\b[^>]*>.*?</script\s*>','',body,flags=re.S|re.I)
    body=re.sub(r'<link\b[^>]*href=[\"\']https?://[^>]*>','',body,flags=re.I)
    (out/'phase2_submission_executed.html').write_text(body,encoding='utf-8')

def verify_and_handoff(out,evidence):
    executed=nb.read(out/'phase2_submission_executed.ipynb',as_version=4)
    source=nb.read(ROOT/'notebooks/phase2_submission.ipynb',as_version=4)
    code=[c for c in executed.cells if c.cell_type=='code'];errors=[o for c in code for o in c.outputs if o.output_type=='error']
    assert not errors and all(c.execution_count is not None for c in code)
    assert all(c.execution_count is None and not c.outputs for c in source.cells if c.cell_type=='code')
    assert [c.execution_count for c in code]==list(range(1,len(code)+1))
    from html.parser import HTMLParser
    class Links(HTMLParser):
        def __init__(self):super().__init__();self.images=[];self.links=[];self.ids=set()
        def handle_starttag(self,tag,attrs):
            a=dict(attrs)
            if 'id' in a:self.ids.add(a['id'])
            if tag=='img':self.images.append(a.get('src',''))
            if tag=='a' and 'href'in a:self.links.append(a['href'])
    parser=Links();parser.feed((out/'phase2_submission_executed.html').read_text(encoding='utf-8'))
    assert all(s.startswith('data:image/') for s in parser.images), 'External/missing figure image'
    assert not [x for x in parser.links if x.startswith('#') and x[1:] not in parser.ids]
    assert not [x for x in parser.links if not x.startswith(('https://','http://','#','mailto:','data:'))]
    dims={}
    for item in evidence:
        p=out/item['file'];im=cv2.imread(str(p));assert im is not None
        h,w=im.shape[:2];assert min(h,w)>100
        dims[item['file']]=dict(width=w,height=h)
    before=read(out/'preservation_before.json');changed=[]
    for p,h in before.items():
        if not (ROOT/p).is_file() or sha(ROOT/p)!=h:changed.append(p)
    assert not changed,changed
    # Compare metrics to accepted JSON, not rounded narrative guesses.
    accepted=read(ACCEPTED/'accepted_results.json');facts=read(out/'verified_facts.json')
    assert facts['config_sha256']==accepted['config_sha256']
    assert len([d for d in accepted['results'] if d['eval_id']=='E3'])==4
    assert len([d for d in accepted['results'] if d['eval_id']=='E4'])==6
    for p,h in read(out/'source_hashes.json').items():assert sha(ROOT/p)==h,p
    sections=sum(c.cell_type=='markdown' and bool(re.search(r'^## [1-9]\.',c.source,re.M)) for c in executed.cells)
    images=sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)
    result=dict(verified_utc=datetime.now(timezone.utc).isoformat(),sections=sections,cells=len(executed.cells),code_cells=len(code),executed_code_cells=len(code),error_outputs=len(errors),embedded_image_outputs=images,figure_files=len(evidence),html_embedded_images=len(parser.images),figure_dimensions=dims,historical_files_checked=len(before),changed_historical_files=changed,source_notebook_outputs_cleared=True,html_local_links_broken=0,browser_visual_review='Not performed; HTML structure, actual image outputs and selected exported figures reviewed locally instead',scope='No training/inference/tracker-evaluation replay; bounded approved frame reads only')
    assert sections==9 and images>=len(evidence)
    write(out/'verification.json',result)
    listing='\n'.join(f"| {e['file']} | {e['title']} | {e['section']} | {e['provenance']} | {'; '.join(e['sources'])} |" for e in evidence)
    (out/'VISUAL_EVIDENCE_INVENTORY.md').write_text('# Visual evidence inventory\n\nFigures are actual evidence unless explicitly marked as explanatory diagrams in JSON.\n\n| Figure | Title | Section | Provenance | Exact source artifacts |\n|---|---|---|---|---|\n'+listing+'\n',encoding='utf-8')
    (out/'REQUIREMENTS_COVERAGE.md').write_text('''# Phase 2 requirement coverage

| Requirement | Evidence in notebook |
|---|---|
| Cleaning, resize, normalization and image processing | Sections2–4: verified parser conventions; cached issues; actual patch journey/masks |
| Train/validation/test split and leakage | Section2: match-level diagram; protected/disabled data unopened |
| Class imbalance | Section3: exact counts, negative kinds, class weights/positive loss weight |
| Locally trained baseline | Section5: historical HOG/SVM and CNN; no retraining |
| Architecture/training | Section5: exact checkpoint-era settings, source excerpts, architecture, real history |
| Classification metrics | E1: actual confusion, sensitivity/specificity/P/R/F1/ROC-AUC/AP |
| Detection/tracking | E2–E4: accepted same-protocol counts/AP/HOTA/IDF1/MOTA/IDSW |
| Phase1 reference comparison | Section8: primary paper comparison, no numerical superiority claim |
| Limitations | Section9 and captions; HOG parity remains unresolved |
| Phase3 plan | Section9; future work only |

Semantic merged-player/occlusion ground truth is unavailable. The notebook shows actual overlapping GT boxes and localization/miss evidence without inventing occlusion labels. Qualitative association transitions are not certified official CLEAR switch events. External paper link requires internet; all figures and outputs are embedded offline. Production test suite was not rerun because production behavior was not modified.
''',encoding='utf-8')
    changedfiles=['notebooks/build_phase2_submission.py','notebooks/phase2_submission.ipynb']
    (out/'changed_files.txt').write_text('\n'.join(changedfiles)+'\n',encoding='utf-8')
    (out/'MANUAL_STAGING.md').write_text('''# Manual staging — commands NOT executed

The existing historical Member1notebook change predates this task and was left byte-for-byte unchanged. Review only these new source paths:

```powershell
git diff --check
git add -- notebooks/build_phase2_submission.py notebooks/phase2_submission.ipynb
git diff --cached --name-only
git diff --cached --check
```

Do not stage outputs/, data, weights or the historical notebook. This task performed no Git write operations. No commit/push command is provided.
''',encoding='utf-8')
    (out/'SUBMISSION_HANDOFF.md').write_text(f'''# Submission notebook handoff

Open `{out/'phase2_submission_executed.html'}` for a self-contained review. Source: `{ROOT/'notebooks/phase2_submission.ipynb'}`. Executed: `{out/'phase2_submission_executed.ipynb'}`.

{sections}sections;{len(executed.cells)}cells;{len(code)}code cells executed sequentially; zero errors;{images}visible image outputs;{len(evidence)}reusable figure files. Source outputs are cleared. HTML embeds all images; ordinary notebook outputs require no GUI or custom JavaScript.

The new notebook concentrates on actual inputs, same-frame stages, historical training and accepted E1–E4counts. The comprehensive notebook/report remain unchanged. Verified HOG:756features, balanced L2/squared-hinge LinearSVC,C.01selected from.01/.1/1/10by validation AP,3-fold train sigmoid calibration. CNN:23873parameters,3Conv/BN/ReLU/Pool blocks16/32/64,weighted BCEpos_weight3,Adam lr.001,decay.0001,batch128,8historical epochs,selected epoch7by AP. YOLO:3157200parameters,80COCOclasses,strides8/16/32,Detect head,person0; pretrained only. Current production CNN defaults differ from historical training and are not substituted.

CNN is the selected scratch detector by E3F1.7174. YOLO leads detection(F1.8162/AP50.7739)and YOLO/conservative ByteTrack is the preferred HOTA-based Phase3starting point. Its higher FP count lowers MOTA despite improved HOTA/IDF1. No independent held-out result or paper superiority claim.

No retraining, E1–E4/full YOLO/tracker-evaluation rerun, dependency installation/download, dataset-downloader invocation, held-out/disabled-data access or Git writes occurred. All{len(before)}snapshot files remain byte-identical, including the comprehensive notebooks and pre-existing user change. Bounded new reads: one118575/frame0train frame; validation100–102(sequential0..102walk), reread during ROI visual QA (exact scope in verified_facts.json); all other visuals use saved raw frames/patches/predictions. No production pipeline was modified.

Limits: OpenCV HOG numerical parity unresolved; single validation match; limited39/8sampled train/valframes; repeated negative pixels; validation-driven selection; offline background; runtime scopes differ; no physiological fatigue claim. Semantic occlusion/merged-player labels and official CLEAR switch-event visual annotations are unavailable and are not fabricated. Browser rendering was not used; structural HTML checks and selected actual figure inspection substitute for practical local QA. See verification.json and source_hashes.json.

Exact changes and unexecuted staging instructions: changed_files.txt / MANUAL_STAGING.md. Reusable figure provenance: VISUAL_EVIDENCE_INVENTORY.md and JSON. All ten course requirements are mapped in REQUIREMENTS_COVERAGE.md. No PowerPoint or report redesign was created. Stop here for manual review.
''',encoding='utf-8')
    write(out/'ARTIFACT_MANIFEST.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'accepted_config_sha256':facts['config_sha256'],'files':{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file() and 'runtime' not in p.parts and p.suffix!='.log' and p.name!='ARTIFACT_MANIFEST.json'},'sources':{p:sha(ROOT/p) for p in changedfiles}})
    print(json.dumps({k:v for k,v in result.items() if k!='figure_dimensions'},indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--reuse-figures',action='store_true');args=p.parse_args()
    out=args.output.resolve()
    assert out.is_relative_to(ROOT/'outputs/phase2_submission')
    assert (out/'preservation_before.json').is_file(),'Snapshot must precede generation'
    if args.reuse_figures:evidence=read(out/'visual_evidence_inventory.json')
    else:_,evidence=build_assets(out)
    notebook=build_notebook(out);execute(out,notebook);verify_and_handoff(out,evidence)

if __name__=='__main__':main()
