# Member 2: Detector optimization and ensemble

## Current implementation status - 18 Dec 2026

The implementation provides an explicit-manifest detection runner, deterministic WBF for compatible
single-class sources, a bounded four-candidate inference config, synthetic contract tests, and a provenance
notebook. The epoch-18 Member 1 checkpoint and paired 598-frame D0/D1 summary have since been received
and hash-verified. The approved P0 D4 validation has now run on the 598-frame eval10 set: D4_imgsz960 was selected by AP50:95 (.7004), with P/R/F1 .9621/.9412/.9516 and CPU inference time 144.11 s. The three candidate results and D1 baseline are recorded in MEMBER_2_HANDOFF.md and the ignored output comparison summary. D5/WBF remains optional P2 work. See [Member 2 handoff](MEMBER_2_HANDOFF.md) for the full candidate table, hashes and artifact paths.

## Context and objective

SBES 426 SoccerTrack final phase, deadline 19 December 2026 Cairo; Phase 2 merged PR #7 at 16a5c82.
Five-member YOLO direction replaces historical four-member/scratch improvement plan. Architecture scaffolds
are not implementations. Objective: Optimize full-frame YOLO inference and assess optional fusion without confounding training changes.

Branch: `feature/phase3-detector-optimization` from the same approved architecture SHA as all members.

## Audit before editing

Read ../START_HERE.md, ../ARCHITECTURE.md, ../SHARED_CONTRACTS.md, ../EXPERIMENT_PROTOCOL.md,
../FILE_OWNERSHIP.md, ../ARTIFACT_TRANSFER_GUIDE.md and ../experiment_registry.json.
Verify branch/HEAD/status/index, preserve unrelated edits, and stop for wrong branch/unmerged state or
substantive unrelated changes. Inspect relevant code/signatures/config and accepted source manifests.
Do not trust older handoff completion statuses over the later accepted Phase 2 final run.

Existing implementation: soccertrack.detector_yolo.YoloTiledDetector, make_tiles, tile_to_frame and merge_tile_detections; configs/yolo.yaml; accepted Phase 2 caches under outputs/detections/yolov8n_coco/val.

## Exact owned paths

- `src/soccertrack/phase3/detector.py`
- `src/soccertrack/phase3/ensemble.py`
- `scripts/phase3/run_detection.py`
- `configs/phase3/detector.yaml`
- `configs/phase3/ensemble.yaml`
- `tests/phase3/test_member2.py`
- `notebooks/phase3/member_2.ipynb`
- `demos/phase3/member2.py`
- `docs/phase3/members/MEMBER_2_DETECTOR_OPTIMIZATION.md`
- `docs/phase3/members/MEMBER_2_HANDOFF.md`

All other shared source/config/docs and historical notebooks/artifacts are read-only. New helper paths
require a documented lead integration request. See ../ownership.json. Output root:
`outputs/phase3/member2/<unique_run_id>/`; create only needed subfolders. Never overwrite historical runs.

## Starting inputs and dependencies

Start now with Phase 2 weights/cached Detection tables and provenance. Later consume Member 1 immutable model manifest, verifying architecture and class mapping (COCO person0 versus fine-tuned player0).

Use the portable registry and approved environment in ../DATA_AND_SETUP.md. Model/data downloads and package installation require explicit approval. For the completed run, the user approved the CPU-only Python 3.12 environment and the pinned official 117093 validation files; no held-out data was accessed.
package installs/upgrades, model/dataset downloads or downloader dry-runs. Missing artifacts/dependencies
must be documented. Independent cached/synthetic work proceeds while awaiting a new upstream artifact.

## Implementation sequence

1. Replay/validate D0 baseline metadata and coverage without overwriting historical paths. Reuse native tiling/restoration/global NMS; inspect actual APIs and cache signatures before adapting.

2. Support local approved pretrained and fine-tuned models through explicit manifests. Require original image dimensions and tile coordinates; round-trip tests must cover right/bottom edges and empty tiles.

3. Retain score >=.05 detections for AP and tracker input. Reporting .50 is a separate operation. Cache keys include checkpoint/config/input/frame-set hashes; missing or mismatched cache must fail.

4. Evaluate D1 with unchanged D0 inference settings to isolate learning. Then pre-register at most four justified combinations from overlap64/128, imgsz960/1280 and NMS.5/.6; do not expand an exhaustive grid.

5. Choose D4 by validation full-frame AP50:95, secondary F1/recall and scope-matched runtime. Use identical eval10 frames/GT/evaluator and documented reporting thresholds. Preserve all candidates including negative results.

6. P2 WBF: fuse only compatible original-coordinate classes and coverage. Define per-model weights, normalized score rule, unmatched-box retention, missing-source behavior, deterministic ordering and score calibration limits. Compare against each component on identical frames.

7. P2 TTA: correctly invert flips/coordinates and compare incremental AP/runtime. Alternative models require approved local weights and feasible memory. Optional expensive ensembles must not block P0.

8. Export canonical Detection CSV, canonical metadata, explicit coverage incl empty frames, experiment/config/hash manifests, PR/AP/threshold/runtime evidence and annotated validation examples. Handoff to Member 3/4/5.

## Contracts and configuration

Read canonical soccertrack.contracts: Detection(frame,x,y,w,h,score), Track(frame,track_id,x,y,w,h,score),
PitchTrack(frame,track_id,x_m,y_m,quality), exact order/dtypes/serialization. Preserve canonical sidecars;
attach Phase 3 manifests and complete frame coverage separately. Validate handoff hashes and provenance.
Use your owned YAML files exactly as listed above; shared project/contract changes go to the lead.
D4 candidate settings were experimentally evaluated on the approved validation protocol; D4_imgsz960 is selected by AP50:95. Other future proposals remain unvalidated. Replace only owned implementations; do not fabricate successful results.
replace only owned implementations. No fake successful return values.

## Experiments and priorities

P0 D1 and all registered D4 candidates are complete; D4_imgsz960 is selected. Optional D2/D5/D6 P2 remain outside this acceptance. Model-training change and inference change remain separable.

See ../EXPERIMENT_MATRIX.md and registry for controls, exact validation frame indices, metric/evidence,
compute budget and dependency gates. All new real work is train/val only. No held-out data may be opened,
decoded, sampled, annotation-inspected, enumerated or hashed; final test execution is a separate lead gate.

## Required tests and visuals

Implement real synthetic tests for: Tile geometry; coordinate round-trip; cross-tile duplicates; WBF behavior; single/empty source fusion; deterministic ordering; canonical output; model/class compatibility; cache provenance; runtime scope definitions.
Current test_member2.py checks only scaffold ownership/import behavior and is not scientific acceptance.
Keep this boundary clear when replacing/adding tests. Do not weaken the historical HOG assertion.

Create actual visual evidence: Tile layouts/boundaries, PR curves, AP50/AP50:95 and P/R/F1 comparisons, confidence analysis, NMS/WBF ablations, FP/FN galleries, accuracy-runtime plots and annotated video.
Plots require readable axes, units, legends and captions; videos preserve aspect/frame timing.

## Notebook and documentation

Use notebooks/phase3/member_2.ipynb: objective/inputs, pipeline diagram, parameters, actual settings,
results, before/after plots, error analysis, limitations, conclusions and reproduction. Execute on real
generated artifacts; default cache mode verifies hashes and never triggers expensive work on opening.
Record exact outputs and failed experiments. Update your assignment status and MEMBER_2_HANDOFF.md;
include audit findings, changed files, test commands/results, artifact hashes/transfer locations, actual
experiments/metrics/protocol, visuals, notebook execution, pending work and downstream instructions.

## Reproduction commands

From repository root, approved environment; set `$env:PYTHONPATH = (Resolve-Path src).Path`.
Run `.venv/Scripts/python.exe -m pytest tests/phase3/test_member2.py -q -p no:cacheprovider`.
The following are future command contracts: currently they fail explicitly until your implementation
exists. After implementation, run only approved train/val work into a fresh directory:

```powershell
.venv/Scripts/python.exe scripts/phase3/run_detection.py --config configs/phase3/detector.yaml --split val --registry configs/phase3/artifacts.local.json --output outputs/phase3/member2/REPLACE_WITH_FRESH_RUN_ID
```

## Acceptance and scientific handoff

Paired genuine full-frame experiment, validated low-score Detection handoff and exact frames, model/config/input hashes, reproducible candidate selection and no unqualified score-calibration claims.

Initial target:17 Dec 22:00 smoke;18 Dec 12:00 first artifact;18 Dec 18:00 accepted integration evidence,
all Cairo, proposed internal coordination targets subject to lead approval. Lead accepts hash/contract/
coverage/evidence gates; no placeholder counts as done. Transfer large artifacts outside Git; commit
lightweight metadata/source only and list exact bytes recipients need. See ../INTEGRATION_PLAN.md.

Known limitations: Scores across model sources may be uncalibrated; NMS can suppress adjacent players; annotated player-only GT can penalize other people.

## Manual Git handoff

No automatic Git writes/pushes. Run read-only status/diff/check, list exact owned changes and provide
literal file-by-file staging commands for manual review; never git add . or git add -A. User performs
commit/push/PR targeting feature/phase3-integration. Do not stage/restore/rewrite historical Member 1 notebook.
Report incomplete work honestly and independently recheck all reported numbers from saved artifacts.

## Concrete synthetic cases to implement

Shared read-only case catalog: tests/phase3/fixtures/member_cases.json, key member2. These are
hand-constructed expected inputs, not measured scientific results. Use them in your owned tests along
with the full required cases above. Record tolerance for float geometry and any algorithm-dependent
identity/score expectations; never hardcode an unproven scientific improvement.

- `coordinate_round_trip`: {"tile_xyxy": [40, 0, 100, 80], "local_xyxy": [0, 10, 20, 30], "expected_original_xyxy": [40, 10, 60, 30]}
- `duplicate`: {"boxes_xyxy": [[10, 10, 30, 50], [10, 10, 30, 50]], "scores": [0.9, 0.8], "nms_iou": 0.5, "expected_count": 1, "expected_kept_score": 0.9}
- `empty_fusion`: {"sources": [], "expected_count": 0}
- `single_source_fusion`: {"source_box_xyxy": [10, 10, 30, 50], "expected_geometry_unchanged": true}
- `class_mismatch`: {"models": [{"class0": "player"}, {"class0": "vehicle"}], "expected": "reject"}
- `score_policy`: "For WBF declare confidence normalization before expected score assertions; do not assume cross-model calibration."
