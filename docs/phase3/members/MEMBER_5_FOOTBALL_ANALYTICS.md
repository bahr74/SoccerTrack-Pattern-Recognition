# Member 5: Football analytics and integrated application

> **Status (19 Dec 2026):** W1 (P0), W2 (P1) and W3 (P0) implemented and executed on validation match 117093;
> final run `m5_val_117093_20261219_04`. W1 gate passed (selected mapping LOO median 1.53 m), so metric analytics
> are enabled for that run. Pending upstream: D-final + T1b workload row (Member 2 `win60s` detections).
> Evidence, tests and hashes: [MEMBER_5_HANDOFF.md](MEMBER_5_HANDOFF.md); explanation:
> [MEMBER_5_WORK_EXPLAINED.md](MEMBER_5_WORK_EXPLAINED.md). The assignment text below is unchanged.

## Context and objective

SBES 426 SoccerTrack final phase, deadline 19 December 2026 Cairo; Phase 2 merged PR #7 at 16a5c82.
Five-member YOLO direction replaces historical four-member/scratch improvement plan. Architecture scaffolds
are not implementations. Objective: Turn verified tracking into interpretable football movement views and, only where calibration is valid, estimated external workload.

Branch: `feature/phase3-football-analytics` from the same approved architecture SHA as all members.

## Audit before editing

Read ../START_HERE.md, ../ARCHITECTURE.md, ../SHARED_CONTRACTS.md, ../EXPERIMENT_PROTOCOL.md,
../FILE_OWNERSHIP.md, ../ARTIFACT_TRANSFER_GUIDE.md and ../experiment_registry.json.
Verify branch/HEAD/status/index, preserve unrelated edits, and stop for wrong branch/unmerged state or
substantive unrelated changes. Inspect relevant code/signatures/config and accepted source manifests.
Do not trust older handoff completion statuses over the later accepted Phase 2 final run.

Existing implementation: Unimplemented soccertrack.pitch/workload APIs are assigned to you; phase3 facades reexport them. Reuse demos/member1/app.py, final_provider.py and demos/phase2/launch.py architecture through new demos/phase3/app.py composition; historical GUI remains unchanged.

## Exact owned paths

- `src/soccertrack/phase3/pitch.py`
- `src/soccertrack/phase3/workload.py`
- `scripts/phase3/run_workload.py`
- `configs/phase3/workload.yaml`
- `tests/phase3/test_member5.py`
- `notebooks/phase3/member_5.ipynb`
- `demos/phase3/member5.py`
- `docs/phase3/members/MEMBER_5_FOOTBALL_ANALYTICS.md`
- `docs/phase3/members/MEMBER_5_HANDOFF.md`
- `src/soccertrack/pitch.py`
- `src/soccertrack/workload.py`
- `demos/phase3/app.py`

All other shared source/config/docs and historical notebooks/artifacts are read-only. New helper paths
require a documented lead integration request. See ../ownership.json. Output root:
`outputs/phase3/member5/<unique_run_id>/`; create only needed subfolders. Never overwrite historical runs.

## Starting inputs and dependencies

Start from synthetic trajectories, approved validation GT and existing Phase 2 tracks. Active registry calibration_dir is null: investigate approved available resources without touching test. Later consume improved tracks and Member 4 XAI/metric artifacts.

Use the portable registry and approved environment in ../DATA_AND_SETUP.md. No implicit drive assumptions,
package installs/upgrades, model/dataset downloads or downloader dry-runs. Missing artifacts/dependencies
must be documented. Independent cached/synthetic work proceeds while awaiting a new upstream artifact.

## Implementation sequence

1. Audit approved validation camera/calibration resources and panorama geometry. Do not assume a single global homography fits stitched panoramic video. Record missing resources as a blocker, never derive made-up metre values.

2. Implement existing pitch APIs with validated official calibration where compatible, foot bottom-centre mapping, declared centre-origin 105x68 m axes and frame/fps timestamps. Check image undistortion/projection assumptions and landmark fit.

3. Measure independent landmark error where available and leave-one-out residuals as sensitivity (not equivalent independent validation). Record calibration provenance, units/orientation/quality and invalid/out-of-pitch rejection.

4. Implement existing workload APIs: gap-aware smoothing per contiguous identity segment, speed/acceleration with actual delta time, distance, mean speed, bands/time/occupancy. Never bridge long gaps/ID changes. Record interpolated observations and sensitivity to windows/gaps/calibration.

5. Compare predicted versus GT-derived movement through identical projection with supported player association. These are annotation-derived estimates, not independent physiological measurement. Without valid calibration provide image-plane paths, disable metre/speed outputs and state pending.

6. Build synchronized tactical board with frame/player selection and trajectory/heatmap views. Off-pitch/invalid/missing estimates must be explicit; plot rendering orientation follows declared pitch coordinates.

7. Compose new cached app views: original, GT, baseline/fine-tuned/optimized detections, baseline/improved tracks, XAI, synchronized tactical board, player heatmaps/paths, available distance/speed, baseline-final tables and provenance. Missing artifacts show availability state, never fake data or launch automatic inference.

8. Test GUI API/cache loading and historical behavior through read-only composition. Changes to legacy endpoints/static assets require lead integration request. Produce screenshots/demo video from real artifacts and full handoff.

## Contracts and configuration

Read canonical soccertrack.contracts: Detection(frame,x,y,w,h,score), Track(frame,track_id,x,y,w,h,score),
PitchTrack(frame,track_id,x_m,y_m,quality), exact order/dtypes/serialization. Preserve canonical sidecars;
attach Phase 3 manifests and complete frame coverage separately. Validate handoff hashes and provenance.
Use your owned YAML files exactly as listed above; shared project/contract changes go to the lead.
Proposed config values are not experimentally validated. Scientific functions currently raise NotImplementedError;
replace only owned implementations. No fake successful return values.

## Experiments and priorities

P0 W1 geometry investigation/validity decision and W3 integration; W2 P1 metric extension only if calibration is defensible. Always complete synthetic tests and honest fallback.

See ../EXPERIMENT_MATRIX.md and registry for controls, exact validation frame indices, metric/evidence,
compute budget and dependency gates. All new real work is train/val only. No held-out data may be opened,
decoded, sampled, annotation-inspected, enumerated or hashed; final test execution is a separate lead gate.

## Required tests and visuals

Implement real synthetic tests for: Synthetic transform/direction/units; constant-velocity trajectory; distance; speed; missing frames; invalid projection; identity breaks; tactical/video synchronization; GUI API and artifact loading.
Current test_member5.py checks only scaffold ownership/import behavior and is not scientific acceptance.
Keep this boundary clear when replacing/adding tests. Do not weaken the historical HOG assertion.

Create actual visual evidence: Calibration overlays/errors, trajectories, heatmaps, speed/acceleration, GT-derived comparison and uncertainty/smoothing plots, app screenshots and demo video.
Plots require readable axes, units, legends and captions; videos preserve aspect/frame timing.

## Notebook and documentation

Use notebooks/phase3/member_5.ipynb: objective/inputs, pipeline diagram, parameters, actual settings,
results, before/after plots, error analysis, limitations, conclusions and reproduction. Execute on real
generated artifacts; default cache mode verifies hashes and never triggers expensive work on opening.
Record exact outputs and failed experiments. Update your assignment status and MEMBER_5_HANDOFF.md;
include audit findings, changed files, test commands/results, artifact hashes/transfer locations, actual
experiments/metrics/protocol, visuals, notebook execution, pending work and downstream instructions.

## Reproduction commands

From repository root, approved environment; set `$env:PYTHONPATH = (Resolve-Path src).Path`.
Run `.venv/Scripts/python.exe -m pytest tests/phase3/test_member5.py -q -p no:cacheprovider`.
The following are future command contracts: currently they fail explicitly until your implementation
exists. After implementation, run only approved train/val work into a fresh directory:

```powershell
.venv/Scripts/python.exe scripts/phase3/run_workload.py --config configs/phase3/workload.yaml --split val --registry configs/phase3/artifacts.local.json --output outputs/phase3/member5/REPLACE_WITH_FRESH_RUN_ID
```

## Acceptance and scientific handoff

Validated projection or explicit calibration blocker, meaningful synthetic motion tests, gap-safe estimates where valid, cache/provenance-aware integrated GUI, honest image-plane fallback and evidence notebook.

Initial target:17 Dec 22:00 smoke;18 Dec 12:00 first artifact;18 Dec 18:00 accepted integration evidence,
all Cairo, proposed internal coordination targets subject to lead approval. Lead accepts hash/contract/
coverage/evidence gates; no placeholder counts as done. Transfer large artifacts outside Git; commit
lightweight metadata/source only and list exact bytes recipients need. See ../INTEGRATION_PLAN.md.

Known limitations: No physiological fatigue, injury risk or clinical diagnosis. Stitched panorama can invalidate planar mapping; track switches and calibration noise distort speed.

## Manual Git handoff

No automatic Git writes/pushes. Run read-only status/diff/check, list exact owned changes and provide
literal file-by-file staging commands for manual review; never git add . or git add -A. User performs
commit/push/PR targeting feature/phase3-integration. Do not stage/restore/rewrite historical Member 1 notebook.
Report incomplete work honestly and independently recheck all reported numbers from saved artifacts.

## Concrete synthetic cases to implement

Shared read-only case catalog: tests/phase3/fixtures/member_cases.json, key member5. These are
hand-constructed expected inputs, not measured scientific results. Use them in your owned tests along
with the full required cases above. Record tolerance for float geometry and any algorithm-dependent
identity/score expectations; never hardcode an unproven scientific improvement.

- `projection`: {"affine_image_to_pitch": [[0.1, 0, -10], [0, 0.1, -5], [0, 0, 1]], "image_point": [100, 50], "expected_pitch_m": [0, 0]}
- `constant_velocity`: {"fps": 25, "frames": [0, 1, 2], "x_m": [0, 0.04, 0.08], "y_m": [0, 0, 0], "expected_distance_m": 0.08, "expected_interval_speed_mps": [1, 1], "expected_interval_acceleration_mps2": 0}
- `gap`: {"fps": 25, "frames": [0, 25], "x_m": [0, 1], "y_m": [0, 0], "elapsed_seconds": 1, "speed_if_same_valid_segment_mps": 1, "default_interpolate": false, "note": "Apply declared max-gap policy; never assume dt=1/25 for the gap."}
- `invalid_projection`: {"x_m": 60, "y_m": 0, "expected": "omit canonical row and record rejection"}
- `sync`: {"video_frame": 25, "fps": 25, "expected_tactical_time_s": 1}
