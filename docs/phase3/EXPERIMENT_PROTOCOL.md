# Scientific protocol

Development: train/val only. Select on validation; never select using test outcomes. Active split remains
match-level; generated tiles inherit source split. Log all candidates, seeds, rejected settings and errors.
E1/E2 remain historical classification/proposal context. E3/E4 use the same canonical evaluator,
matching/AP definitions and GT across all candidates. No invented detector TN, specificity or accuracy.

Continuity: 117093 eval10 indices 0..5970 step10 (598 frames) and win60s 0..1499 step1 (1500 frames),
verified against accepted run coverage before reuse. Detector AP uses source floor .05; P/R/F1 at
declared threshold. Preserve greedy_by_score/all_point AP and IoU .50:.05:.95. Sparse eval10 must
never become a tracking sequence. TrackEval metrics HOTA/DetA/AssA/IDF1/MOTA/IDSW and supported
fragmentation use canonical export. Undefined bins are null, not zero. Report counts/denominators.

Select detector by validation AP50:95, then F1/recall/runtime under equivalent scopes; select tracker
by HOTA, with identity evidence. Tie-break pre-register before running. Retain baseline if no justified
improvement. Tuning on validation limits claims of independent generalization; small development subsets
are not final evaluation. Tile-level training mAP is not official full-frame AP.

Controlled 2x2: D0+T0, D1(or selected D4)+T0, D0+T1, selected detector+T1. Fixed Detection table for
tracker comparisons, fixed tracker for detector effect. Ensembles compare component models on the
identical frames/protocol; include unmatched-box and score-calibration policy. Bound candidate counts.

Runtime: report model-forward-only separately from tiled processing (tile copy/preprocess/model/NMS/
restoration/fusion), association-only, and end-to-end (decode through output). Record setup/warmup,
CUDA synchronization, device, frame count, repeats, peak reset and contention. Never rank incompatible FPS.

Final test plan (not authorized): complete clips at stride1 for baseline and frozen final system, same GT,
canonical evaluator and thresholds. Resolve actual clip lengths only after written lead approval and
verified freeze. Freeze contains model/checkpoint SHA, all config hashes, code revision, evaluator/protocol
hashes, class mapping, seeds, frame coverage policy and approval record. Log access through canonical
split audit mechanism. Report per-match metrics; detection aggregates recompute pooled ranking/counts,
tracking aggregates use official evaluator, never unweighted mean of HOTA/FPS. No changes after test.
Missing clip, weight, approval or evaluator artifact must be explicit; do not silently shorten coverage.

References: Member 4 reviews original SoccerTrack source already cited by the repository and primary
paper before numerical comparison. Record task/split/frame-length/coordinates/evaluator. Incompatible
benchmark numbers are context only. No literature values were newly verified during architecture setup.
