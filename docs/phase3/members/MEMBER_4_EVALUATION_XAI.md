# Member 4: Scientific evaluation and detection-specific XAI

## Context and objective

SBES 426 SoccerTrack final phase, deadline 19 December 2026 Cairo; Phase 2 merged PR #7 at 16a5c82.
Five-member YOLO direction replaces historical four-member/scratch improvement plan. Architecture scaffolds
are not implementations. Objective: Certify fair E3/E4 comparisons and meaningful model-specific explanations, with frozen-test workflow prepared but not executed without approval.

Branch: `feature/phase3-evaluation-xai` from the same approved architecture SHA as all members.

## Audit before editing

Read ../START_HERE.md, ../ARCHITECTURE.md, ../SHARED_CONTRACTS.md, ../EXPERIMENT_PROTOCOL.md,
../FILE_OWNERSHIP.md, ../ARTIFACT_TRANSFER_GUIDE.md and ../experiment_registry.json.
Verify branch/HEAD/status/index, preserve unrelated edits, and stop for wrong branch/unmerged state or
substantive unrelated changes. Inspect relevant code/signatures/config and accepted source manifests.
Do not trust older handoff completion statuses over the later accepted Phase 2 final run.

Existing implementation: soccertrack.evaluate/metrics/contracts and canonical TrackEval export; historical soccertrack.explain contains scratch-oriented placeholders and is not a YOLO explanation implementation.

## Exact owned paths

- `src/soccertrack/phase3/explainability.py`
- `src/soccertrack/phase3/error_analysis.py`
- `src/soccertrack/phase3/evaluation.py`
- `scripts/phase3/run_explainability.py`
- `scripts/phase3/run_evaluation.py`
- `configs/phase3/evaluation.yaml`
- `tests/phase3/test_member4.py`
- `notebooks/phase3/member_4.ipynb`
- `demos/phase3/member4.py`
- `docs/phase3/members/MEMBER_4_EVALUATION_XAI.md`
- `docs/phase3/members/MEMBER_4_HANDOFF.md`

All other shared source/config/docs and historical notebooks/artifacts are read-only. New helper paths
require a documented lead integration request. See ../ownership.json. Output root:
`outputs/phase3/member4/<unique_run_id>/`; create only needed subfolders. Never overwrite historical runs.

## Starting inputs and dependencies

Start from accepted Phase 2 metrics/caches and synthetic evaluator sanity fixtures. Use only approved validation images for real XAI. Later consume Member 1/2/3 handoffs.

Use the portable registry and approved environment in ../DATA_AND_SETUP.md. No implicit drive assumptions,
package installs/upgrades, model/dataset downloads or downloader dry-runs. Missing artifacts/dependencies
must be documented. Independent cached/synthetic work proceeds while awaiting a new upstream artifact.

## Implementation sequence

1. Audit accepted Phase 2 E3/E4 protocol, canonical matching/AP and TrackEval export. Verify fixtures: perfect predictions, known TP/FP/FN, empty predictions, GT-as-tracker identity sanity. Do not implement a competing evaluator.

2. Maintain experiment registry and verify same match/frame/GT/coordinate/evaluator/threshold policy. Cross-check member metrics from serialized artifacts and inspect hashes/coverage, not handwritten tables.

3. Implement detection-specific occlusion sensitivity as practical fallback or validated YOLO Grad-CAM/EigenCAM. Document selected layer (or N/A for perturbation), target score/box/class, checkpoint, preprocessing and original-image alignment. Qualify EigenCAM interpretation if target-independent.

4. Select actual representative TP/FP and missed-player validation examples. For FN no accepted detection exists: explicitly define a counterfactual/proposal target and limitations, or analyze missed region without claiming prediction attribution.

5. Produce finite aligned maps and sanity checks including target response to perturbation; avoid attractive unexplained activation maps. Cap representative cases to a bounded <=6 initially and book short GPU slot after training.

6. Stratify size/region/crowding-proxy errors, duplicates/background/unannotated people; tracking fragmentation and downstream calibration/workload effects where evidence supports. Record denominators and undefined metrics as null.

7. Prepare frozen-test runner design that rejects access before explicit lead approval + verified immutable weights/config/code/evaluator/protocol manifest. Development validator forbids test. Do not weaken this to a frozen_test boolean. Actual test execution needs separate authorization.

8. Review original SoccerTrack paper and primary reference sources during member work, checking task/split/length/coordinates. Incompatible numbers are contextual, not direct gains. Report per-match/appropriate pooled metrics only after any approved full-clip evaluation.

## Contracts and configuration

Read canonical soccertrack.contracts: Detection(frame,x,y,w,h,score), Track(frame,track_id,x,y,w,h,score),
PitchTrack(frame,track_id,x_m,y_m,quality), exact order/dtypes/serialization. Preserve canonical sidecars;
attach Phase 3 manifests and complete frame coverage separately. Validate handoff hashes and provenance.
Use your owned YAML files exactly as listed above; shared project/contract changes go to the lead.
Proposed config values are not experimentally validated. Scientific functions currently raise NotImplementedError;
replace only owned implementations. No fake successful return values.

## Experiments and priorities

P0 X1/X2/X3 and certification of D/T experiments. Test full clips only after separate explicit approval and freeze; setup does not authorize it.

See ../EXPERIMENT_MATRIX.md and registry for controls, exact validation frame indices, metric/evidence,
compute budget and dependency gates. All new real work is train/val only. No held-out data may be opened,
decoded, sampled, annotation-inspected, enumerated or hashed; final test execution is a separate lead gate.

## Required tests and visuals

Implement real synthetic tests for: Prediction matching; metric sanity; perfect predictions; empty predictions; incompatible protocol rejection; XAI shape/finite values; coordinate alignment; authorization enforcement before file access.
Current test_member4.py checks only scaffold ownership/import behavior and is not scientific acceptance.
Keep this boundary clear when replacing/adding tests. Do not weaken the historical HOG assertion.

Create actual visual evidence: Original/aligned explanation overlays, TP/FP/FN galleries, PR curves, size/region performance, ablations, baseline/final tracking/detection comparisons.
Plots require readable axes, units, legends and captions; videos preserve aspect/frame timing.

## Notebook and documentation

Use notebooks/phase3/member_4.ipynb: objective/inputs, pipeline diagram, parameters, actual settings,
results, before/after plots, error analysis, limitations, conclusions and reproduction. Execute on real
generated artifacts; default cache mode verifies hashes and never triggers expensive work on opening.
Record exact outputs and failed experiments. Update your assignment status and MEMBER_4_HANDOFF.md;
include audit findings, changed files, test commands/results, artifact hashes/transfer locations, actual
experiments/metrics/protocol, visuals, notebook execution, pending work and downstream instructions.

## Reproduction commands

From repository root, approved environment; set `$env:PYTHONPATH = (Resolve-Path src).Path`.
Run `.venv/Scripts/python.exe -m pytest tests/phase3/test_member4.py -q -p no:cacheprovider`.
The following are future command contracts: currently they fail explicitly until your implementation
exists. After implementation, run only approved train/val work into a fresh directory:

```powershell
.venv/Scripts/python.exe scripts/phase3/run_explainability.py --config configs/phase3/evaluation.yaml --split val --registry configs/phase3/artifacts.local.json --output outputs/phase3/member4/REPLACE_WITH_FRESH_RUN_ID
.venv/Scripts/python.exe scripts/phase3/run_evaluation.py --config configs/phase3/evaluation.yaml --split val --registry configs/phase3/artifacts.local.json --output outputs/phase3/member4/REPLACE_WITH_FRESH_RUN_ID
```

## Acceptance and scientific handoff

Independently verified canonical metrics, actual targeted XAI with limitations, clear error strata, genuine evidence notebook and fail-closed frozen-test workflow; no test access during ordinary member work.

Initial target:17 Dec 22:00 smoke;18 Dec 12:00 first artifact;18 Dec 18:00 accepted integration evidence,
all Cairo, proposed internal coordination targets subject to lead approval. Lead accepts hash/contract/
coverage/evidence gates; no placeholder counts as done. Transfer large artifacts outside Git; commit
lightweight metadata/source only and list exact bytes recipients need. See ../INTEGRATION_PLAN.md.

Known limitations: No detector TN/specificity/accuracy; historical E1/E2 are separate tasks. Baseline validation and final held-out are not interchangeable. Reference comparability is not assumed.

## Manual Git handoff

No automatic Git writes/pushes. Run read-only status/diff/check, list exact owned changes and provide
literal file-by-file staging commands for manual review; never git add . or git add -A. User performs
commit/push/PR targeting feature/phase3-integration. Do not stage/restore/rewrite historical Member 1 notebook.
Report incomplete work honestly and independently recheck all reported numbers from saved artifacts.

## Concrete synthetic cases to implement

Shared read-only case catalog: tests/phase3/fixtures/member_cases.json, key member4. These are
hand-constructed expected inputs, not measured scientific results. Use them in your owned tests along
with the full required cases above. Record tolerance for float geometry and any algorithm-dependent
identity/score expectations; never hardcode an unproven scientific improvement.

- `matching`: {"gt_xywh": [[10, 10, 12, 24]], "pred_xywh": [[10, 10, 12, 24], [100, 100, 12, 24]], "scores": [0.9, 0.8], "iou": 0.5, "expected": {"tp": 1, "fp": 1, "fn": 0}}
- `empty_predictions`: {"gt_boxes": 1, "pred_boxes": 0, "expected": {"tp": 0, "fp": 0, "fn": 1}}
- `xai_alignment`: {"original_size": [640, 360], "crop_origin": [40, 20], "crop_pixel": [10, 5], "expected_original_pixel": [50, 25]}
- `authorization`: "Reject test split before resolver/reader invocation; use a mock reader that fails if called."


## Status (2026-12-18)
P0 X1/X2/X3 executed on real validation data (match 117093, eval10, 598 frames); D0/D1/D4 certified; open: D0 per-stratum, tracking certification (Member 3), frozen test (lead). See MEMBER_4_HANDOFF.md.
