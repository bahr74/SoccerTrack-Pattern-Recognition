# Member 1 scientific handoff

**P0 COMPLETE: REAL TRAINING AND VALIDATION; SHARED SETUP LIMITATIONS DOCUMENTED.**

## Audit and authorized scope

Branch feature/phase3-yolo-training; approved architecture/base HEAD
0b0eec55ded909f10a2602e8b30afb727834aa84. Training code was uncommitted: exact producing-source
hashes and byte snapshots accompany the model. Git revision alone is not its complete code provenance.
Initial index was empty; only the pre-existing Member 1 scratch-notebook newline normalization appeared.
That notebook is byte-preserved and matches HEAD after CRLF/LF normalization. No Git write was performed.

Read and applied the shared architecture/contracts/ownership/protocol/transfer documents and full
experiment registry. Only the eleven Member 1 owned paths were changed. Original Phase 2 source,
scratch models, accepted outputs and original pretrained weights are preserved. Active source data are
read-only. No held-out data/annotations/hashes were accessed, no downloader/dry-run was invoked,
and no package/model/dataset was installed or downloaded. Historical HOG reference limitation remains.

## Implementation and prepared dataset

Implemented native-tile dataset conversion, explicit augmentation, offline training with atomic progress,
optimizer-bearing recovery checkpoints, model manifests, real scientific tests and evidence tools.
Reuse canonical MOT reader/cleaner, sequential grab/retrieve decoder, tiling, detector and E3 evaluator.
Train matches 118575/118576/118577/118578/128058; validation 117093; optional matches remain disabled.
SoccerTrack v2 v1.2 configured revision 325bd4c57ee8e135ab652f3921d274526ada496b.

Dataset: `outputs/phase3/member1/yolov8n_20261217_v1/dataset/dataset_manifest.json`; 160 training source frames, 32 validation source
frames, 32 evenly spread frames per match from the stride 10 grid. 640 train/128 val native 1280x1080
tiles; overlap 128 with edge-aligned final tiles. 5,640 retained tile labels, 118 empty tiles retained.
Overlapping tiles may repeat a player within the same split; counts are tile labels, not distinct players.
All six approved annotation files had zero reported duplicates/degenerates/clips/count mismatches.
Frame IDs are already zero-based. Box clipping follows canonical geometry; tile intersections require
visible fraction>=.5 and sides>=2px; centres and sizes normalize by each actual crop. All image/label
hashes, shapes, round-trips and exact frame/tile coverage were independently verified. No match crosses splits.
Original videos were reused; only sampled derived tiles were written. Video identity is filename/size/header
plus selected decode coverage; no expensive full-video hash claim is made. Approved annotation hashes exist.

## Resources, training design and recovery

Existing Python 3.12.10 environment; torch 2.9.1+cu126, Ultralytics 8.4.182; GTX 1650 Ti 4 GiB / CUDA 12.6.
Approximately 307.8 GB workspace free at audit. FP32 follows the installed AMP warning for this GPU family.

| Smoke | Image size | Batch | Wall seconds | Peak allocated GiB |
|---|---|---|---|---|
| smoke640 | 640 | 2 | 47.40 | 0.480 |
| smoke960 | 960 | 4 | 15.77 | 1.849 |

Smoke runs use <=2 source frames per match and one epoch; they are feasibility checks, not a causal
accuracy/runtime ranking. Cold-start/cache effects differ. Primary starts fresh from the approved COCO
checkpoint SHA f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36.

Primary: image size 960, batch 4, FP32, AdamW,lr0=.001,lrf=.1,weight_decay=.0005,nbs 16, warmup 1 epoch,
cosine schedule, seed 42, deterministic, workers 0,no multiscale/no mosaic/no MixUp/no geometric scale/translate.
Augmentation: horizontal flip 0.5, hsv_h 0.015, hsv_s 0.3, hsv_v 0.2; vertical flip/rotation off. Exact explicit and
effective library arguments, learning rates per epoch, memory, environments and CSV are saved under primary/.
No additional Albumentations package was installed or present. Native image size differs from letterboxed
960 training input. See the notebook's actual stochastic training batch and deterministic flip illustration.

Completed 20 epochs; selected epoch 18 using maximum recorded
tile-validation AP50:95=0.71513.
Installed fitness uses AP50:95 alone (weights 0,0,0,1), verified against the installed metrics implementation.
Training wall time 1215.64s includes setup/epochs/validation/plots; excludes dataset
preparation. Peak allocated 1.880GiB. Actual per-epoch timings and
full effective arguments are in primary/training_summary.json and fit/results.csv. Do not compare these
times directly with cached baseline or different inference scopes.

`primary/checkpoints/resume_last.pt` preserves optimizer/scaler/epoch before final stripping; best.pt is
for inference. Atomic progress is primary/progress.json; snapshots/periodic epoch checkpoints are retained.
Resume only an interrupted original run using the same dataset/config and recovery checkpoint; never
overwrite historical paths or treat a completed run as interrupted. Resume guards require the original
configuration and scientific source; changed code is rejected pending review. Recoverability contents are tested;
an actual interruption/resumption was not imposed on the primary experiment.

## Model comparisons and scientific interpretation

Tile comparison: `outputs/phase3/member1/yolov8n_20261217_v1/tile_comparison/comparison.json`. Both models use identical sampled
validation tiles at image size 960, class 0/single-class mode, score floor 0.001, NMS 0.7. Ultralytics tile P/R are at
its maximum-F1 point, not canonical .50. Tile AP is not official full-frame AP.

Canonical full-frame E3: existing pretrained cache versus new fine-tuned weights, identical 117093 GT,
598 eval10 frames 0..5970 step 10, unchanged Phase 2 native tiles 1280x1080 / overlap 128 / imgsz 1280,
global NMS 0.50, source floor 0.05, reporting 0.50, pitch filter off. Both metric documents were independently
recomputed by soccertrack.evaluate.evaluate_detections from canonical serialized tables.

| Metric | Pretrained D0 | Fine-tuned D1 |
|---|---|---|
| precision | 0.7886 | 0.8936 |
| recall | 0.8458 | 0.9525 |
| f1 | 0.8162 | 0.9221 |
| ap50 | 0.7739 | 0.9576 |
| ap50_95 | 0.5552 | 0.6954 |

No inference-optimization or held-out claim is made. Member 2/4 should review/adopt these shared-interface
artifacts; Member 2 retains D4 optimization ownership. Full predictions, canonical sidecar, exact coverage,
timing scope and experiment manifest are in `outputs/phase3/member1/yolov8n_20261217_v1/full_frame_comparison/`.

P1: Matched six-epoch learning-rate comparison completed with identical data, seed, image size, batch, augmentation and 20-epoch scheduler horizon.

| Initial LR | Best AP50:95 in epochs 1-6 |
|---|---|
| 0.001 | 0.68115 |
| 0.0005 | 0.70442 |

This compares early adaptation; it does not establish better final convergence. The primary 20-epoch run remains best overall.

P2 YOLOv8s was not run: no approved yolov8s registry entry was available; no external weights were fetched.

## Evidence, notebook and tests

Figures under `outputs/phase3/member1/yolov8n_20261217_v1/figures/`: distribution, train/val label alignment, boundary conversion,
augmentation, architecture, actual loss/validation curves, canonical PR/AP comparisons, before/after
predictions and evaluator-selected FP/FN crops. Actual matching events include coordinates/definitions;
causes/visibility are not fabricated. Training outputs also retain real validation plots/prediction images.

Executed owned notebook: notebooks/phase3/member_1.ipynb. 14/
14 code cells executed, zero error outputs, existing venv kernel. Cache-only
execution verified checkpoint/data hashes and loaded actual saved results; it did not train or infer.
Executed copy and embedded-image HTML: `outputs/phase3/member1/yolov8n_20261217_v1/notebooks/`. Raw notebook inputs remain editable.

Focused owned synthetic + existing canonical contract/split tests: **101 passed, 2 deselected** (saved-artifact
tests deliberately selected separately). Saved-artifact tests: **2 passed, 22 deselected** in 18.02s; see tests_real.log.
Shared Phase 3 contract run observed **4 failed, 126 passed**: three raw-byte CSV round-trips and one fixture
registry SHA fail after Git CRLF conversion. They are outside Member 1 ownership and remain unchanged.
Lead request M1-01: preserve byte fixtures using repository eol=lf attributes (CSV/artifact.txt), or fix
fixture generation/hash publication consistently; never weaken actual artifact hash verification.
Lead request M1-02: migrate shared test_architecture's preparation-only NotImplemented/unexecuted-notebook
expectations to implementation-aware acceptance. Those stale expectations were not disabled or rewritten.
Lead request M1-03: update shared project status/experiment registry only after integration review.
The full historical suite was not claimed green; the inherited HOG reference issue remains separate.
Exact commands/logs and independent preservation/metric checks: `outputs/phase3/member1/yolov8n_20261217_v1/final_verification.json`.

## Member 2 handoff and portable transfer

Final checkpoint: `outputs/phase3/member1/yolov8n_20261217_v1/primary/checkpoints/best.pt`
SHA-256: `c50a36aea5c64fa0040c8bf1931b11ed8b1660606732a312089e44e71e4024d1`
Model manifest: `outputs/phase3/member1/yolov8n_20261217_v1/primary/model_manifest.json`
Training experiment manifest: `outputs/phase3/member1/yolov8n_20261217_v1/primary/experiment_manifest.json`
Class 0 = player. Architecture, training image size/augmentation/selection/environment/source hashes are
explicit. No guessing or substitution of a different pretrained checkpoint is allowed.

Early valid epoch 1 checkpoint was published during training as early_epoch_001.pt with its separate
model_manifest_early.json; final selection is this final manifest, not the early model.

Portable bundle: `outputs/phase3/member1/yolov8n_20261217_v1/member2_model_handoff.zip`
Bundle SHA-256: `94974093bea99ee5204db9bd2dc97239b792cde5c13a00c4298a5e6e5ea036e4`; bytes=6326414.
Copy the ZIP outside Git, verify SHA, extract to a dedicated local artifact root. It preserves repository-
relative paths and includes final checkpoint/model/data manifests, training configs/results/environment,
source snapshots, comparison and artifact_registry.json. Dataset images and optimizer recovery file are
not bundled; share those separately only if needed. Set SOCCERTRACK_ARTIFACT_ROOT to the extraction root,
read the packaged registry and use phase3.contracts.resolve_artifact('yolov8n_ft',registry,root).
Verify metadata and hashes before loading. Full-frame cache is separate and can also be shared with its
sidecar/coverage/hashes. Large bytes remain Git-ignored. No message/upload was sent automatically.

## Reproduction (fresh outputs; existing approved environment)

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
.venv/Scripts/python.exe -B scripts/phase3/prepare_yolo_dataset.py --config configs/phase3/training.yaml --split train --output outputs/phase3/member1/NEW_RUN/dataset
.venv/Scripts/python.exe -B scripts/phase3/train_yolo.py --config configs/phase3/training.yaml --dataset outputs/phase3/member1/NEW_RUN/dataset --output outputs/phase3/member1/NEW_RUN/smoke640 --smoke --imgsz 640 --batch 2
.venv/Scripts/python.exe -B scripts/phase3/train_yolo.py --config configs/phase3/training.yaml --dataset outputs/phase3/member1/NEW_RUN/dataset --output outputs/phase3/member1/NEW_RUN/smoke960 --smoke --imgsz 960 --batch 4
.venv/Scripts/python.exe -B scripts/phase3/train_yolo.py --config configs/phase3/training.yaml --dataset outputs/phase3/member1/NEW_RUN/dataset --output outputs/phase3/member1/NEW_RUN/primary
.venv/Scripts/python.exe -B demos/phase3/member1.py compare-tiles --run outputs/phase3/member1/NEW_RUN
.venv/Scripts/python.exe -B demos/phase3/member1.py compare-full --run outputs/phase3/member1/NEW_RUN
.venv/Scripts/python.exe -B demos/phase3/member1.py figures --run outputs/phase3/member1/NEW_RUN
.venv/Scripts/python.exe -B demos/phase3/member1.py comparison-figures --run outputs/phase3/member1/NEW_RUN
.venv/Scripts/python.exe -B -m pytest tests/phase3/test_member1.py tests/test_contracts.py tests/test_split.py -q -p no:cacheprovider --basetemp outputs/phase3/member1/NEW_RUN/unit_tests
```

Additional exact reproduction commands for saved artifacts, P1 and cache-only notebook execution:

```powershell
$env:SOCCERTRACK_MEMBER1_RUN = (Resolve-Path outputs/phase3/member1/yolov8n_20261217_v1).Path
.venv/Scripts/python.exe -B -m pytest tests/phase3/test_member1.py -o addopts= -m data -q -p no:cacheprovider --basetemp outputs/phase3/member1/NEW_VERIFICATION/tests_real
# Optional predeclared six-epoch candidate after the primary run:
.venv/Scripts/python.exe -B scripts/phase3/train_yolo.py --config configs/phase3/training.yaml --dataset outputs/phase3/member1/NEW_RUN/dataset --output outputs/phase3/member1/NEW_RUN/bounded_lr --lr0 0.0005 --stop-after 6
.venv/Scripts/python.exe -B demos/phase3/member1.py compare-learning-rates --run outputs/phase3/member1/NEW_RUN
# Existing evidence is re-executed through the approved venv without installing a kernel:
.venv/Scripts/python.exe -B demos/phase3/member1.py execute-notebook --run outputs/phase3/member1/yolov8n_20261217_v1
```

Existing caches may be reused only after hashes/config/coverage are verified. Dataset preparation refuses
overwrite; --verify-existing rechecks a prepared dataset. Comparison commands validate cached lineage.
The owned notebook executes cache-only after receiving the documented run artifacts; use the existing
venv kernel. Its run location can be selected using SOCCERTRACK_MEMBER1_RUN.

## Limitations and remaining integration

Small capped training sample; overlapping/correlated tiles within matches; one validation match reused
for checkpoint selection and evaluation. These are validation results, not independent test generalization.
Player-only labels omit other visible people; no visibility/occlusion labels or physiological/clinical
fatigue outcomes are established. Final model selection across team candidates belongs to integration
validation; held-out execution still requires explicit freeze/approval. Optional larger-model training
and shared test migrations remain separate. No historical scratch development occurred.

## Exact changed files and manual staging

- `configs/phase3/training.yaml`
- `demos/phase3/member1.py`
- `docs/phase3/members/MEMBER_1_HANDOFF.md`
- `docs/phase3/members/MEMBER_1_YOLO_TRAINING.md`
- `notebooks/phase3/member_1.ipynb`
- `scripts/phase3/prepare_yolo_dataset.py`
- `scripts/phase3/train_yolo.py`
- `src/soccertrack/phase3/augmentation.py`
- `src/soccertrack/phase3/dataset_yolo.py`
- `src/soccertrack/phase3/training.py`
- `tests/phase3/test_member1.py`

Generated dataset/weights/predictions/figures/bundles remain under `outputs/phase3/member1/yolov8n_20261217_v1` and are not staging targets.
Historical modified-looking scratch notebook is excluded. No stage/commit/push/merge was executed.
Review these literal commands manually:

```powershell
git branch --show-current
git status --short
git diff --check
git add -- configs/phase3/training.yaml
git add -- demos/phase3/member1.py
git add -- docs/phase3/members/MEMBER_1_HANDOFF.md
git add -- docs/phase3/members/MEMBER_1_YOLO_TRAINING.md
git add -- notebooks/phase3/member_1.ipynb
git add -- scripts/phase3/prepare_yolo_dataset.py
git add -- scripts/phase3/train_yolo.py
git add -- src/soccertrack/phase3/augmentation.py
git add -- src/soccertrack/phase3/dataset_yolo.py
git add -- src/soccertrack/phase3/training.py
git add -- tests/phase3/test_member1.py
git diff --cached --name-only
git diff --cached --stat
git commit -m "Train YOLOv8n player detector with verified Phase 3 evidence"
git push -u origin feature/phase3-yolo-training
gh pr create --base feature/phase3-integration --head feature/phase3-yolo-training --title "Member 1 YOLO transfer learning and scientific handoff" --body-file docs/phase3/members/MEMBER_1_HANDOFF.md
```
