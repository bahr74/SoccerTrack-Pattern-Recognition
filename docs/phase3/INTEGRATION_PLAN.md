# Integration gates

Lead reviews and merges architecture before publishing integration branch and the shared base SHA.
Members begin independently using the master-plan inputs; deadline targets are in PHASE3_MASTER_PLAN.md.

1. Member 1: accept local checkpoint bytes/hash, training-data manifest (train only), selected epoch,
   tile-validation curves, full config/augmentation/environment and canonical model manifest.
2. Member 2: verify model class mapping/config, canonical original-frame detections, source .05 scores,
   complete coverage including empty frames, matched D0/D1/D4 evaluation and detector runtime scope.
3. Member 3: verify consecutive updates, low-score preservation, unique IDs, baseline conservative
   settings, fixed-input tracker comparisons and canonical Track tables with observation policy.
4. Member 4: independently recompute tables, inspect real TP/FP/FN and explanation alignment, enforce
   canonical protocol; review model-specific targets and unsupported benchmark comparisons.
5. Member 5: verify projection camera geometry/axes/units, independent landmarks where possible,
   gap/smoothing sensitivity, GT-derived comparisons, cached GUI and tactical synchronization.
6. Lead: review exact ownership, API compatibility and code; no historical overwrites. Reject fake
   outputs, untracked required artifacts, hidden failures or test data access. Run synthetic/regression
   checks scoped to changed modules; retain documented HOG failure without relaxing assertions.
7. Run integrated validation; controlled D0T0/DfinalT0/D0T1/DfinalT1 isolates improvements. Select on
   validation evidence, not model size/newness, with predeclared objectives and timing tradeoffs.
8. Freeze weights/config/code/evaluator hashes, protocol, seeds and full-clip coverage policy. Missing
   artifact or unresolved protocol blocks frozen test. Obtain explicit lead approval record.
9. Only after approval: run frozen baseline and final full clips once with identical protocols;
   log access and per-match/aggregate results. Never retune after observing test results.
10. Assemble final GUI, fast cached notebook, report, ~10-minute slides and evidence. Verify cached
    artifacts against manifest; no training/inference starts on opening notebook/UI.
11. Manual acceptance: lead reviews all real evidence, limitations, reference protocol, missing test
    artifacts, executable reproduction and private path hygiene; release/submission performed manually.

Failed gates are documented with owner, missing artifact, impact and fallback. Baseline fallback is
labelled; calibration failure disables metre metrics. No placeholder counts as integration acceptance.
