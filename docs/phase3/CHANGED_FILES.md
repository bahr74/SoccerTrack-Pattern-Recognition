# Exact changed-file inventory

108 intended repository files: 106 new and 2 updated Phase 3 placeholders.
The historical Member 1 notebook is excluded and untouched. `staging_inventory.json` contains this exact
allowlist for the lead's manual staging loop. Git index was not modified during setup.
Ignored authoring/verification scratch files are confined to tmp/phase3_setup; no scientific output was generated.

## Complete created/updated structure

- `START_HERE.md` — new
- `configs/phase3/.gitignore` — new
- `configs/phase3/detector.yaml` — new
- `configs/phase3/ensemble.yaml` — new
- `configs/phase3/evaluation.yaml` — new
- `configs/phase3/project.yaml` — new
- `configs/phase3/tracking.yaml` — new
- `configs/phase3/training.yaml` — new
- `configs/phase3/workload.yaml` — new
- `demos/phase3/app.py` — new
- `demos/phase3/member1.py` — new
- `demos/phase3/member2.py` — new
- `demos/phase3/member3.py` — new
- `demos/phase3/member4.py` — new
- `demos/phase3/member5.py` — new
- `docs/phase3/ACCEPTANCE_CRITERIA.md` — new
- `docs/phase3/ARCHITECTURE.md` — new
- `docs/phase3/ARCHITECTURE_PR_BODY.md` — new
- `docs/phase3/ARTIFACT_TRANSFER_GUIDE.md` — new
- `docs/phase3/CHANGED_FILES.md` — new
- `docs/phase3/COURSE_REQUIREMENTS_MATRIX.md` — new
- `docs/phase3/DATA_AND_SETUP.md` — new
- `docs/phase3/EXPERIMENT_MATRIX.md` — new
- `docs/phase3/EXPERIMENT_PROTOCOL.md` — new
- `docs/phase3/FILE_OWNERSHIP.md` — new
- `docs/phase3/FINAL_DELIVERABLES.md` — new
- `docs/phase3/GIT_WORKFLOW.md` — new
- `docs/phase3/INTEGRATION_PLAN.md` — new
- `docs/phase3/PHASE2_BASELINE.md` — new
- `docs/phase3/PHASE3_MASTER_PLAN.md` — new
- `docs/phase3/PROJECT_STATUS.md` — new
- `docs/phase3/README.md` — updated existing Phase 3 placeholder
- `docs/phase3/REPOSITORY_READINESS.md` — new
- `docs/phase3/REVIEW_CHECKLIST.md` — new
- `docs/phase3/SHARED_CONTRACTS.md` — new
- `docs/phase3/START_HERE.md` — new
- `docs/phase3/TEAM_MESSAGES.md` — new
- `docs/phase3/VERIFICATION_REPORT.md` — new
- `docs/phase3/experiment_registry.json` — new
- `docs/phase3/members/MEMBER_1_HANDOFF.md` — new
- `docs/phase3/members/MEMBER_1_YOLO_TRAINING.md` — new
- `docs/phase3/members/MEMBER_2_DETECTOR_OPTIMIZATION.md` — new
- `docs/phase3/members/MEMBER_2_HANDOFF.md` — new
- `docs/phase3/members/MEMBER_3_ADVANCED_TRACKING.md` — new
- `docs/phase3/members/MEMBER_3_HANDOFF.md` — new
- `docs/phase3/members/MEMBER_4_EVALUATION_XAI.md` — new
- `docs/phase3/members/MEMBER_4_HANDOFF.md` — new
- `docs/phase3/members/MEMBER_5_FOOTBALL_ANALYTICS.md` — new
- `docs/phase3/members/MEMBER_5_HANDOFF.md` — new
- `docs/phase3/ownership.json` — new
- `docs/phase3/preservation.json` — new
- `docs/phase3/prompts/FINAL_INTEGRATION_AI_PROMPT.md` — new
- `docs/phase3/prompts/MEMBER_1_AI_PROMPT.md` — new
- `docs/phase3/prompts/MEMBER_2_AI_PROMPT.md` — new
- `docs/phase3/prompts/MEMBER_3_AI_PROMPT.md` — new
- `docs/phase3/prompts/MEMBER_4_AI_PROMPT.md` — new
- `docs/phase3/prompts/MEMBER_5_AI_PROMPT.md` — new
- `docs/phase3/staging_inventory.json` — new
- `notebooks/phase3/member_1.ipynb` — new
- `notebooks/phase3/member_2.ipynb` — new
- `notebooks/phase3/member_3.ipynb` — new
- `notebooks/phase3/member_4.ipynb` — new
- `notebooks/phase3/member_5.ipynb` — new
- `notebooks/phase3_final.ipynb` — updated existing Phase 3 placeholder
- `scripts/phase3/prepare_yolo_dataset.py` — new
- `scripts/phase3/run_detection.py` — new
- `scripts/phase3/run_evaluation.py` — new
- `scripts/phase3/run_explainability.py` — new
- `scripts/phase3/run_tracking.py` — new
- `scripts/phase3/run_workload.py` — new
- `scripts/phase3/train_yolo.py` — new
- `src/soccertrack/phase3/__init__.py` — new
- `src/soccertrack/phase3/augmentation.py` — new
- `src/soccertrack/phase3/cli.py` — new
- `src/soccertrack/phase3/contracts.py` — new
- `src/soccertrack/phase3/dataset_yolo.py` — new
- `src/soccertrack/phase3/detector.py` — new
- `src/soccertrack/phase3/ensemble.py` — new
- `src/soccertrack/phase3/error_analysis.py` — new
- `src/soccertrack/phase3/evaluation.py` — new
- `src/soccertrack/phase3/explainability.py` — new
- `src/soccertrack/phase3/pitch.py` — new
- `src/soccertrack/phase3/reid.py` — new
- `src/soccertrack/phase3/tracking.py` — new
- `src/soccertrack/phase3/training.py` — new
- `src/soccertrack/phase3/workload.py` — new
- `tests/phase3/__init__.py` — new
- `tests/phase3/fixtures/README.md` — new
- `tests/phase3/fixtures/artifact.txt` — new
- `tests/phase3/fixtures/coverage.json` — new
- `tests/phase3/fixtures/detections.csv` — new
- `tests/phase3/fixtures/detections.meta.json` — new
- `tests/phase3/fixtures/experiment_manifest.json` — new
- `tests/phase3/fixtures/member_cases.json` — new
- `tests/phase3/fixtures/model_manifest.json` — new
- `tests/phase3/fixtures/pitch_metadata.json` — new
- `tests/phase3/fixtures/pitch_tracks.csv` — new
- `tests/phase3/fixtures/registry.json` — new
- `tests/phase3/fixtures/synthetic_dataset.json` — new
- `tests/phase3/fixtures/tracks.csv` — new
- `tests/phase3/fixtures/tracks.meta.json` — new
- `tests/phase3/test_architecture.py` — new
- `tests/phase3/test_contracts.py` — new
- `tests/phase3/test_member1.py` — new
- `tests/phase3/test_member2.py` — new
- `tests/phase3/test_member3.py` — new
- `tests/phase3/test_member4.py` — new
- `tests/phase3/test_member5.py` — new

## Preservation

Of 163 initial tracked files inventoried, 161 are byte-for-byte unchanged; only the existing Phase 3
README and final-notebook scaffold were intentionally updated. See preservation.json for source hashes.
Historical Member 1 notebook remains identical to its initial working bytes and equal to HEAD after
CRLF/LF normalization. No staging, restore or rewriting was performed on it. Ignored historical scientific
outputs were not written; no full hash audit of large outputs/datasets was performed.
