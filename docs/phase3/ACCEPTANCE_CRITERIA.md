# Acceptance criteria

Architecture acceptance: exact ownership, contracts compatible with Phase 2, config parse success,
offline synthetic tests pass, explicit placeholder failures, no unauthorized operations, preserved index
and historical bytes. Lead manually reviews before merge. See VERIFICATION_REPORT.md.

Scientific acceptance (all pending): real YOLO improvement investigation with paired frozen baseline;
immutable model handoff and genuine training evidence where performed; same-frame full-frame E3 and
contiguous E4; detector/tracker effects isolated; representative detection-specific XAI; documented error
analysis; reproducible real notebooks/figures; honest calibration and workload limitations; cached GUI.
Optional models/ensembles/ReID cannot block P0. Report failed hypotheses rather than invent gains.

Final acceptance additionally requires authorized frozen held-out comparison or an explicit missing-test
limitation, final report, repository/notebook, reference comparisons with protocol caveats, ~10-minute
presentation and lead sign-off. Missing required held-out artifact remains a course gap, not complete.
