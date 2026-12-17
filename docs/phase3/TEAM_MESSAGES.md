# Team messages — prepared text, not sent

## General announcement

Phase 2 is merged through PR #7. Phase 3 uses five independent YOLO-focused roles; scratch work remains historical. After the architecture is approved, branch from the single published architecture SHA and open PRs to feature/phase3-integration. Read docs/phase3/START_HERE.md. Train/val only; no held-out access, automatic installs/downloads or Git pushes by AI. Exchange large artifacts with hashes outside Git. Internal smoke/first-handoff targets are17 Dec 22:00 and18 Dec 12:00 Cairo; confirm timing with the lead.

## Message to Member 1

Your branch is feature/phase3-yolo-training. Responsibility: Specialize approved pretrained YOLOv8n for football players using supervised train-only transfer learning.
Start with docs/phase3/START_HERE.md, your assignment docs/phase3/members/MEMBER_1_YOLO_TRAINING.md
and copy docs/phase3/prompts/MEMBER_1_AI_PROMPT.md into Codex. Use the approved architecture SHA.
Begin independently: Approved active train matches, validation117093, local COCO weights. No dependency on another new member. Verify all local paths and weight hash before loading.
Deliver owned code/config/tests, real executed notebook notebooks/phase3/member_1.ipynb, actual figures,
immutable hash/provenance manifests and docs/phase3/members/MEMBER_1_HANDOFF.md. Share large outputs
outside Git using ARTIFACT_TRANSFER_GUIDE; submit a manually reviewed PR to feature/phase3-integration
with exact changed files, test/validation evidence and honest limitations. Do not access held-out data.


## Message to Member 2

Your branch is feature/phase3-detector-optimization. Responsibility: Optimize full-frame YOLO inference and assess optional fusion without confounding training changes.
Start with docs/phase3/START_HERE.md, your assignment docs/phase3/members/MEMBER_2_DETECTOR_OPTIMIZATION.md
and copy docs/phase3/prompts/MEMBER_2_AI_PROMPT.md into Codex. Use the approved architecture SHA.
Begin independently: Start now with Phase 2 weights/cached Detection tables and provenance. Later consume Member 1 immutable model manifest, verifying architecture and class mapping (COCO person0 versus fine-tuned player0).
Deliver owned code/config/tests, real executed notebook notebooks/phase3/member_2.ipynb, actual figures,
immutable hash/provenance manifests and docs/phase3/members/MEMBER_2_HANDOFF.md. Share large outputs
outside Git using ARTIFACT_TRANSFER_GUIDE; submit a manually reviewed PR to feature/phase3-integration
with exact changed files, test/validation evidence and honest limitations. Do not access held-out data.


## Message to Member 3

Your branch is feature/phase3-advanced-tracking. Responsibility: Improve identity consistency using fixed detections, consecutive updates and validated association evidence.
Start with docs/phase3/START_HERE.md, your assignment docs/phase3/members/MEMBER_3_ADVANCED_TRACKING.md
and copy docs/phase3/prompts/MEMBER_3_AI_PROMPT.md into Codex. Use the approved architecture SHA.
Begin independently: Start immediately from cached full win60s Phase 2 Detection tables. Later use Member 2 selected Detection table. No waiting for training and no sparse eval10 tracking.
Deliver owned code/config/tests, real executed notebook notebooks/phase3/member_3.ipynb, actual figures,
immutable hash/provenance manifests and docs/phase3/members/MEMBER_3_HANDOFF.md. Share large outputs
outside Git using ARTIFACT_TRANSFER_GUIDE; submit a manually reviewed PR to feature/phase3-integration
with exact changed files, test/validation evidence and honest limitations. Do not access held-out data.


## Message to Member 4

Your branch is feature/phase3-evaluation-xai. Responsibility: Certify fair E3/E4 comparisons and meaningful model-specific explanations, with frozen-test workflow prepared but not executed without approval.
Start with docs/phase3/START_HERE.md, your assignment docs/phase3/members/MEMBER_4_EVALUATION_XAI.md
and copy docs/phase3/prompts/MEMBER_4_AI_PROMPT.md into Codex. Use the approved architecture SHA.
Begin independently: Start from accepted Phase 2 metrics/caches and synthetic evaluator sanity fixtures. Use only approved validation images for real XAI. Later consume Member 1/2/3 handoffs.
Deliver owned code/config/tests, real executed notebook notebooks/phase3/member_4.ipynb, actual figures,
immutable hash/provenance manifests and docs/phase3/members/MEMBER_4_HANDOFF.md. Share large outputs
outside Git using ARTIFACT_TRANSFER_GUIDE; submit a manually reviewed PR to feature/phase3-integration
with exact changed files, test/validation evidence and honest limitations. Do not access held-out data.


## Message to Member 5

Your branch is feature/phase3-football-analytics. Responsibility: Turn verified tracking into interpretable football movement views and, only where calibration is valid, estimated external workload.
Start with docs/phase3/START_HERE.md, your assignment docs/phase3/members/MEMBER_5_FOOTBALL_ANALYTICS.md
and copy docs/phase3/prompts/MEMBER_5_AI_PROMPT.md into Codex. Use the approved architecture SHA.
Begin independently: Start from synthetic trajectories, approved validation GT and existing Phase 2 tracks. Active registry calibration_dir is null: investigate approved available resources without touching test. Later consume improved tracks and Member 4 XAI/metric artifacts.
Deliver owned code/config/tests, real executed notebook notebooks/phase3/member_5.ipynb, actual figures,
immutable hash/provenance manifests and docs/phase3/members/MEMBER_5_HANDOFF.md. Share large outputs
outside Git using ARTIFACT_TRANSFER_GUIDE; submit a manually reviewed PR to feature/phase3-integration
with exact changed files, test/validation evidence and honest limitations. Do not access held-out data.
