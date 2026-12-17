# Member 1: YOLO training and transfer learning

## Context and objective

SBES 426 SoccerTrack final phase, deadline 19 December 2026 Cairo; Phase 2 merged PR #7 at 16a5c82.
Five-member YOLO direction replaces historical four-member/scratch improvement plan. Architecture scaffolds
are not implementations. Objective: Specialize approved pretrained YOLOv8n for football players using supervised train-only transfer learning.

Branch: `feature/phase3-yolo-training` from the same approved architecture SHA as all members.

## Audit before editing

Read ../START_HERE.md, ../ARCHITECTURE.md, ../SHARED_CONTRACTS.md, ../EXPERIMENT_PROTOCOL.md,
../FILE_OWNERSHIP.md, ../ARTIFACT_TRANSFER_GUIDE.md and ../experiment_registry.json.
Verify branch/HEAD/status/index, preserve unrelated edits, and stop for wrong branch/unmerged state or
substantive unrelated changes. Inspect relevant code/signatures/config and accepted source manifests.
Do not trust older handoff completion statuses over the later accepted Phase 2 final run.

Existing implementation: soccertrack.data_io (MOT cleaning/sequential frames), split/config, detector_yolo.make_tiles and tile_to_frame; historical finetune is unimplemented. Do not call scratch classifiers.

## Exact owned paths

- `src/soccertrack/phase3/dataset_yolo.py`
- `src/soccertrack/phase3/augmentation.py`
- `src/soccertrack/phase3/training.py`
- `scripts/phase3/prepare_yolo_dataset.py`
- `scripts/phase3/train_yolo.py`
- `configs/phase3/training.yaml`
- `tests/phase3/test_member1.py`
- `notebooks/phase3/member_1.ipynb`
- `demos/phase3/member1.py`
- `docs/phase3/members/MEMBER_1_YOLO_TRAINING.md`
- `docs/phase3/members/MEMBER_1_HANDOFF.md`

All other shared source/config/docs and historical notebooks/artifacts are read-only. New helper paths
require a documented lead integration request. See ../ownership.json. Output root:
`outputs/phase3/member1/<unique_run_id>/`; create only needed subfolders. Never overwrite historical runs.

## Starting inputs and dependencies

Approved active train matches, validation117093, local COCO weights. No dependency on another new member. Verify all local paths and weight hash before loading.

Use the portable registry and approved environment in ../DATA_AND_SETUP.md. No implicit drive assumptions,
package installs/upgrades, model/dataset downloads or downloader dry-runs. Missing artifacts/dependencies
must be documented. Independent cached/synthetic work proceeds while awaiting a new upstream artifact.

## Implementation sequence

1. Audit approved train/val annotation geometry and class semantics; count valid/invalid/empty samples, retain exclusion reasons. Assert disjoint match IDs and unique source identifiers. Do not access test metadata beyond configured IDs.

2. Implement MOT-to-YOLO conversion using the existing reader: this repository documents raw SoccerTrack frames as already zero-based. Never subtract one blindly; validate source indexing against the approved reader/manifest. Clip original boxes, intersect each native tile, apply declared partial visibility/min-side rules, subtract tile offsets, normalize centre x/y/w/h by actual individual tile dimensions. Assert image/label alignment including edge-clamped tiles.

3. Sample deterministically with seed 42/stride 10 initially, record exact matches/frames/tile origins and empty-tile policy. Never split tiles from one source match across train/val. Produce label audit, distribution, boxed samples and augmentation figures.

4. Run a tiny training smoke on <=2 source frames/match and one epoch before full training. Verify class0=player, finite losses, saved outputs, memory and reproducibility. Do not promise batch fit on the 4 GiB lead GPU.

5. Proposed bounded start: imgsz 640, batch 1, AdamW lr0=.001, weight_decay=.0005, <=30 epochs, patience7, AMP if supported. Measure memory; adjust only from recorded smoke evidence. These are proposals, not established optimum.

6. Use conservative horizontal/color augmentation; no vertical flip. Document geometry transforms. Compare one justified augmentation or learning-rate variant if time permits. Optional YOLOv8s needs already-approved resources; no automatic weights download.

7. Select best checkpoint on declared validation tile AP50:95, freeze epoch/config/hash and record curves. Ask Member 2/4 for official full-frame evaluation using the original inference config; never call tile mAP official E3.

8. Create immutable model/data manifests with architecture, initial provenance, player mapping, config/image size/augmentation, best epoch/criterion, environment/full code revision, commands and actual validation evidence. Transfer checkpoint to Member 2 and record acceptance.

## Contracts and configuration

Read canonical soccertrack.contracts: Detection(frame,x,y,w,h,score), Track(frame,track_id,x,y,w,h,score),
PitchTrack(frame,track_id,x_m,y_m,quality), exact order/dtypes/serialization. Preserve canonical sidecars;
attach Phase 3 manifests and complete frame coverage separately. Validate handoff hashes and provenance.
Use your owned YAML files exactly as listed above; shared project/contract changes go to the lead.
Proposed config values are not experimentally validated. Scientific functions currently raise NotImplementedError;
replace only owned implementations. No fake successful return values.

## Experiments and priorities

P0 D1 and D0 reference context; small justified augmentation/hyperparameter comparison P1; D3 optional P2. Member 2 runs matched full-frame D0 versus D1.

See ../EXPERIMENT_MATRIX.md and registry for controls, exact validation frame indices, metric/evidence,
compute budget and dependency gates. All new real work is train/val only. No held-out data may be opened,
decoded, sampled, annotation-inspected, enumerated or hashed; final test execution is a separate lead gate.

## Required tests and visuals

Implement real synthetic tests for: Box conversion; tile offsets; label normalization; partial boundary intersections; image-label alignment; empty frames; split leakage rejection; deterministic sampling; manifest/hash integrity; invalid/NaN/negative annotations.
Current test_member1.py checks only scaffold ownership/import behavior and is not scientific acceptance.
Keep this boundary clear when replacing/adding tests. Do not weaken the historical HOG assertion.

Create actual visual evidence: Train/val distribution, boxed samples, native label conversion and augmentation examples, architecture diagram, loss and validation curves, best-epoch evidence.
Plots require readable axes, units, legends and captions; videos preserve aspect/frame timing.

## Notebook and documentation

Use notebooks/phase3/member_1.ipynb: objective/inputs, pipeline diagram, parameters, actual settings,
results, before/after plots, error analysis, limitations, conclusions and reproduction. Execute on real
generated artifacts; default cache mode verifies hashes and never triggers expensive work on opening.
Record exact outputs and failed experiments. Update your assignment status and MEMBER_1_HANDOFF.md;
include audit findings, changed files, test commands/results, artifact hashes/transfer locations, actual
experiments/metrics/protocol, visuals, notebook execution, pending work and downstream instructions.

## Reproduction commands

From repository root, approved environment; set `$env:PYTHONPATH = (Resolve-Path src).Path`.
Run `.venv/Scripts/python.exe -m pytest tests/phase3/test_member1.py -q -p no:cacheprovider`.
The following are future command contracts: currently they fail explicitly until your implementation
exists. After implementation, run only approved train/val work into a fresh directory:

```powershell
.venv/Scripts/python.exe scripts/phase3/prepare_yolo_dataset.py --config configs/phase3/training.yaml --split train --registry configs/phase3/artifacts.local.json --output outputs/phase3/member1/REPLACE_WITH_FRESH_RUN_ID
.venv/Scripts/python.exe scripts/phase3/train_yolo.py --config configs/phase3/training.yaml --split train --registry configs/phase3/artifacts.local.json --output outputs/phase3/member1/REPLACE_WITH_FRESH_RUN_ID
```

## Acceptance and scientific handoff

Real smoke and bounded training logs, selected checkpoint with verified bytes/hash, no split leakage, all geometry tests, curves and manifest usable by Member 2 without guessing.

Initial target:17 Dec 22:00 smoke;18 Dec 12:00 first artifact;18 Dec 18:00 accepted integration evidence,
all Cairo, proposed internal coordination targets subject to lead approval. Lead accepts hash/contract/
coverage/evidence gates; no placeholder counts as done. Transfer large artifacts outside Git; commit
lightweight metadata/source only and list exact bytes recipients need. See ../INTEGRATION_PLAN.md.

Known limitations: 4 GiB lead GPU is limited; batch/imgsz fit unverified. Tile validation differs from full-frame detection; person pretraining differs from player annotations.

## Manual Git handoff

No automatic Git writes/pushes. Run read-only status/diff/check, list exact owned changes and provide
literal file-by-file staging commands for manual review; never git add . or git add -A. User performs
commit/push/PR targeting feature/phase3-integration. Do not stage/restore/rewrite historical Member 1 notebook.
Report incomplete work honestly and independently recheck all reported numbers from saved artifacts.

## Concrete synthetic cases to implement

Shared read-only case catalog: tests/phase3/fixtures/member_cases.json, key member1. These are
hand-constructed expected inputs, not measured scientific results. Use them in your owned tests along
with the full required cases above. Record tolerance for float geometry and any algorithm-dependent
identity/score expectations; never hardcode an unproven scientific improvement.

- `boundary_box`: {"frame_size": [100, 80], "tile_xywh": [40, 0, 60, 80], "source_xywh": [30, 10, 30, 20], "expected_tile_xywh": [0, 10, 20, 20], "expected_yolo_cxcywh": [0.16666666666666666, 0.25, 0.3333333333333333, 0.25], "visible_fraction": 0.6666666666666666, "min_visible_fraction": 0.5, "keep": true}
- `reject_partial`: {"tile_xywh": [40, 0, 60, 80], "source_xywh": [15, 10, 30, 20], "visible_fraction": 0.16666666666666666, "min_visible_fraction": 0.5, "keep": false}
- `empty_frame`: {"match": "999101", "frame": 1, "boxes": [], "expected_yolo_lines": []}
- `sampling`: {"source_frames": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], "stride": 10, "expected_frames": [0, 10, 20]}
- `leakage`: {"train_matches": ["999101"], "val_matches": ["999101"], "expected": "reject"}
- `invalid_boxes`: [[-1, 2, 3, 4], [1, 2, 0, 4], [1, 2, 3, -4]]
