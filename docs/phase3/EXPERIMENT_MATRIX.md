# Experiment matrix

Exact registry: [experiment_registry.json](experiment_registry.json). All rows planned. Fixed controls are match/frame/GT/evaluator/threshold policy; each run records actual frame indices and hashes.

| ID | Owner | Priority | Hypothesis | Change | Primary | Dependency |
|---|---|---|---|---|---|---|
| D0 | 2 | P0 | Frozen pretrained reference | none | AP50:95 | none |
| D1 | 1 | P0 | Transfer learning improves player localization | approved training only | full-frame AP50:95 | approved local weights |
| D2 | 2 | P2 | Alternative pretrained capacity helps | architecture | AP50:95 | separate model approval |
| D3 | 1 | P2 | Alternative transfer learning helps | architecture/training | AP50:95 | D1 |
| D4 | 2 | P0 | Inference geometry/suppression improves recall/AP | <=4 predeclared inference combinations | AP50:95 | D0; D1 later |
| D5 | 2 | P2 | Fusion helps over components | WBF/weights | AP50:95 | D1 + optional model |
| D6 | 2 | P2 | TTA improves detection | flip augmentation | AP50:95 | D4 |
| T0 | 3 | P0 | Frozen tracking reference is reproducible | none | HOTA | D0 cache |
| T1 | 3 | P0 | Bounded association tuning improves identity | <=3 tracker configs | HOTA | T0 |
| T2 | 3 | P1 | Compatible alternative tracker helps | tracker algorithm | HOTA | T0 + installed API |
| T3 | 3 | P2 | Appearance/stitching recovers identities | recovery policy | HOTA | T1 |
| X1 | 4 | P0 | Prediction-specific perturbation explains target | target perturbation | target-score response | D0; selected model later |
| X2 | 4 | P0 | Actual errors reveal failure modes | case category | TP/FP/FN counts | D0 |
| X3 | 4 | P0 | Size/region/crowding stratification identifies weaknesses | stratum | per-stratum recall/AP | X2 |
| W1 | 5 | P0 | Projection supports movement estimates | camera mapping | landmark error metres | calibration resources |
| W2 | 5 | P1 | Tracks permit external-workload comparison | smoothing/gap uncertainty | GT-derived distance/speed difference | W1 valid |
| W3 | 5 | P0 | Cached GUI integrates evidence | view/player selection | cache/API/synchronization checks | W1 fallback + shared handoffs |

P0 is the submission core. P1 is recommended; P2 optional and never blocks a credible submission. W1 may produce an honest documented calibration blocker; W3 must then show image-plane paths and mark metric analytics unavailable. W2 is the application extension. T1 must include genuine bounded investigation, not a promised improvement. D1 loss curves/checkpoint and D4 paired full-frame results are distinct evidence. Full test is pending lead authorization and freeze, not a development experiment.
