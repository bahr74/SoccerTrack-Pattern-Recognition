# Exact ownership

Authoritative machine-readable list: [ownership.json](ownership.json). No wildcards grant production ownership.

## Member 1

Branch `feature/phase3-yolo-training`. May create/modify only:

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

Output only: `outputs/phase3/member1/<run_id>/`.

## Member 2

Branch `feature/phase3-detector-optimization`. May create/modify only:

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

Output only: `outputs/phase3/member2/<run_id>/`.

## Member 3

Branch `feature/phase3-advanced-tracking`. May create/modify only:

- `src/soccertrack/phase3/tracking.py`
- `src/soccertrack/phase3/reid.py`
- `scripts/phase3/run_tracking.py`
- `configs/phase3/tracking.yaml`
- `tests/phase3/test_member3.py`
- `notebooks/phase3/member_3.ipynb`
- `demos/phase3/member3.py`
- `docs/phase3/members/MEMBER_3_ADVANCED_TRACKING.md`
- `docs/phase3/members/MEMBER_3_HANDOFF.md`

Output only: `outputs/phase3/member3/<run_id>/`.

## Member 4

Branch `feature/phase3-evaluation-xai`. May create/modify only:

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

Output only: `outputs/phase3/member4/<run_id>/`.

## Member 5

Branch `feature/phase3-football-analytics`. May create/modify only:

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

Output only: `outputs/phase3/member5/<run_id>/`.

## Integration lead

Owns phase3/contracts.py, phase3/cli.py, shared project.yaml, fixtures, shared tests, prompts, ownership registry, all master docs, START_HERE.md, final notebook/report/slides, root files and all canonical shared contracts/evaluation/configuration. Members read these only.

Existing scratch modules and historical source/artifacts are protected. Member 5 alone owns the preexisting unimplemented pitch/workload APIs listed above; these are not Phase 2 scientific implementations. New helper source paths, GUI endpoint changes or shared identifiers require an integration request identifying path, reason, compatibility and tests. Lead allocates an exact new path before edits. Each member owns their assignment and handoff document, not other member sections. Legacy sections remain historical; create final report/slides only under lead coordination.
