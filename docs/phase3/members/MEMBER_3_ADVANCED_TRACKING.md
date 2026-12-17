# Member 3: Advanced tracking and identity preservation

## Context and objective

SBES 426 SoccerTrack final phase, deadline 19 December 2026 Cairo; Phase 2 merged PR #7 at 16a5c82.
Five-member YOLO direction replaces historical four-member/scratch improvement plan. Architecture scaffolds
are not implementations. Objective: Improve identity consistency using fixed detections, consecutive updates and validated association evidence.

Branch: `feature/phase3-advanced-tracking` from the same approved architecture SHA as all members.

## Audit before editing

Read ../START_HERE.md, ../ARCHITECTURE.md, ../SHARED_CONTRACTS.md, ../EXPERIMENT_PROTOCOL.md,
../FILE_OWNERSHIP.md, ../ARTIFACT_TRANSFER_GUIDE.md and ../experiment_registry.json.
Verify branch/HEAD/status/index, preserve unrelated edits, and stop for wrong branch/unmerged state or
substantive unrelated changes. Inspect relevant code/signatures/config and accepted source manifests.
Do not trust older handoff completion statuses over the later accepted Phase 2 final run.

Existing implementation: soccertrack.tracker_bytetrack and tracker_iou; installed ByteTrack already includes Kalman prediction and two-stage association. Accepted T0 override is outputs/phase2_final/phase2_20261125_01/selected_tracker_settings.json.

## Exact owned paths

- `src/soccertrack/phase3/tracking.py`
- `src/soccertrack/phase3/reid.py`
- `scripts/phase3/run_tracking.py`
- `configs/phase3/tracking.yaml`
- `tests/phase3/test_member3.py`
- `notebooks/phase3/member_3.ipynb`
- `demos/phase3/member3.py`
- `docs/phase3/members/MEMBER_3_ADVANCED_TRACKING.md`
- `docs/phase3/members/MEMBER_3_HANDOFF.md`

All other shared source/config/docs and historical notebooks/artifacts are read-only. New helper paths
require a documented lead integration request. See ../ownership.json. Output root:
`outputs/phase3/member3/<unique_run_id>/`; create only needed subfolders. Never overwrite historical runs.

## Starting inputs and dependencies

Start immediately from cached full win60s Phase 2 Detection tables. Later use Member 2 selected Detection table. No waiting for training and no sparse eval10 tracking.

Use the portable registry and approved environment in ../DATA_AND_SETUP.md. No implicit drive assumptions,
package installs/upgrades, model/dataset downloads or downloader dry-runs. Missing artifacts/dependencies
must be documented. Independent cached/synthetic work proceeds while awaiting a new upstream artifact.

## Implementation sequence

1. Audit installed BYTETracker adapter and existing motion/association/output_box behavior. Preserve reference implementation and conservative high/new .4, low .1, buffer 30, match cost ceiling.8, fuse_score true, detection geometry.

2. Validate contiguous0..1499 frame coverage and call update on every frame, including no detections. Preserve low-score input; reset tracker per sequence; distinguish observed states from prediction/interpolation.

3. Pre-register at most three ByteTrack candidates and compare on identical cached detections. Select using validation HOTA with IDF1/IDSW/error evidence; fewer produced IDs alone never proves improved identity.

4. Produce 2x2 detector/tracker effects D0T0/DfinalT0/D0T1/DfinalT1 with Member 4. Report HOTA, DetA, AssA, IDF1, MOTA, IDSW, supported fragmentation and association runtime.

5. P1 compare installed compatible alternative such as BoT-SORT only after API/environment audit. Do not install libraries or implicitly download ReID weights. If unavailable, document blocker and retain reference.

6. P2 investigate approved local appearance information or tracklet stitching; declare reactivation/gap/identity semantics and ablate. Kalman/two-stage association are baseline functionality, not new contributions.

7. Export sorted unique canonical Track table, metadata incl observed/predicted policy, frame coverage, config/input/output hashes and real evaluator identity-event evidence.

8. Create crossing/miss/reactivation visual cases and timelines supported by matching evidence. Call overlap/crowding a proxy if verified visibility labels are absent. Handoff tracks to Member 4/5.

## Contracts and configuration

Read canonical soccertrack.contracts: Detection(frame,x,y,w,h,score), Track(frame,track_id,x,y,w,h,score),
PitchTrack(frame,track_id,x_m,y_m,quality), exact order/dtypes/serialization. Preserve canonical sidecars;
attach Phase 3 manifests and complete frame coverage separately. Validate handoff hashes and provenance.
Use your owned YAML files exactly as listed above; shared project/contract changes go to the lead.
Proposed config values are not experimentally validated. Scientific functions currently raise NotImplementedError;
replace only owned implementations. No fake successful return values.

## Experiments and priorities

P0 T0/T1 and controlled 2x2. T2 P1 if installed/compatible; T3 P2 only after P0.

See ../EXPERIMENT_MATRIX.md and registry for controls, exact validation frame indices, metric/evidence,
compute budget and dependency gates. All new real work is train/val only. No held-out data may be opened,
decoded, sampled, annotation-inspected, enumerated or hashed; final test execution is a separate lead gate.

## Required tests and visuals

Implement real synthetic tests for: Birth/death; consecutive empty frames; crossing objects; missing detections; reactivation; association gating; duplicate assignment prevention; unique IDs; deterministic replay; canonical compatibility.
Current test_member3.py checks only scaffold ownership/import behavior and is not scientific acceptance.
Keep this boundary clear when replacing/adding tests. Do not weaken the historical HOG assertion.

Create actual visual evidence: Association diagram, actual overlap examples, ID timelines, evaluator-supported switches, before/after videos, metric and runtime comparisons.
Plots require readable axes, units, legends and captions; videos preserve aspect/frame timing.

## Notebook and documentation

Use notebooks/phase3/member_3.ipynb: objective/inputs, pipeline diagram, parameters, actual settings,
results, before/after plots, error analysis, limitations, conclusions and reproduction. Execute on real
generated artifacts; default cache mode verifies hashes and never triggers expensive work on opening.
Record exact outputs and failed experiments. Update your assignment status and MEMBER_3_HANDOFF.md;
include audit findings, changed files, test commands/results, artifact hashes/transfer locations, actual
experiments/metrics/protocol, visuals, notebook execution, pending work and downstream instructions.

## Reproduction commands

From repository root, approved environment; set `$env:PYTHONPATH = (Resolve-Path src).Path`.
Run `.venv/Scripts/python.exe -m pytest tests/phase3/test_member3.py -q -p no:cacheprovider`.
The following are future command contracts: currently they fail explicitly until your implementation
exists. After implementation, run only approved train/val work into a fresh directory:

```powershell
.venv/Scripts/python.exe scripts/phase3/run_tracking.py --config configs/phase3/tracking.yaml --split val --registry configs/phase3/artifacts.local.json --output outputs/phase3/member3/REPLACE_WITH_FRESH_RUN_ID
```

## Acceptance and scientific handoff

Fixed-input tracking comparisons, real HOTA/identity evaluation, consecutive updates incl empties, valid Track handoff, honest baseline/alternative semantics and reproduction.

Initial target:17 Dec 22:00 smoke;18 Dec 12:00 first artifact;18 Dec 18:00 accepted integration evidence,
all Cairo, proposed internal coordination targets subject to lead approval. Lead accepts hash/contract/
coverage/evidence gates; no placeholder counts as done. Transfer large artifacts outside Git; commit
lightweight metadata/source only and list exact bytes recipients need. See ../INTEGRATION_PLAN.md.

Known limitations: Track IDs are sequence-local, not player identity across matches. Interpolation/recovery can hide errors. No verified visibility or external ReID resources assumed.

## Manual Git handoff

No automatic Git writes/pushes. Run read-only status/diff/check, list exact owned changes and provide
literal file-by-file staging commands for manual review; never git add . or git add -A. User performs
commit/push/PR targeting feature/phase3-integration. Do not stage/restore/rewrite historical Member 1 notebook.
Report incomplete work honestly and independently recheck all reported numbers from saved artifacts.

## Concrete synthetic cases to implement

Shared read-only case catalog: tests/phase3/fixtures/member_cases.json, key member3. These are
hand-constructed expected inputs, not measured scientific results. Use them in your owned tests along
with the full required cases above. Record tolerance for float geometry and any algorithm-dependent
identity/score expectations; never hardcode an unproven scientific improvement.

- `frames`: [0, 1, 2, 3, 4]
- `observations`: [{"frame": 0, "xywh": [10, 10, 12, 24], "score": 0.9}, {"frame": 1, "xywh": [12, 10, 12, 24], "score": 0.9}, {"frame": 3, "xywh": [16, 10, 12, 24], "score": 0.9}]
- `empty_frames`: [2, 4]
- `expected_update_calls`: 5
- `invariants`: ["unique frame/track IDs", "no fabricated observed boxes on empty frames", "fresh tracker replay is deterministic", "reactivation depends on declared buffer/gating"]
- `crossing`: {"a_centres": [[10, 20], [20, 20], [30, 20]], "b_centres": [[30, 20], [20, 20], [10, 20]], "expected": "No guaranteed crossing identity from geometry alone; evaluate rather than hardcode success."}
