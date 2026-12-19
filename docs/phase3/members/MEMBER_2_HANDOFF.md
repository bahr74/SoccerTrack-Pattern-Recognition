# Member 2 handoff - D4 complete; optional D5 not run

**Date:** 18 Dec 2026 (Cairo; D4 run completed after validation data access was approved)

**Branch:** `feature/phase3-detector-optimization`

**Base/current HEAD at audit:** `0b0eec55ded909f10a2602e8b30afb727834aa84`

**Acceptance:** Epoch-18 transfer verified; D4 evaluated on the exact 598-frame validation protocol and D4_imgsz960 selected. Member 2 pytest suite and notebook passed. Optional D5/WBF remains outside this P0 acceptance.

## Audit and available inputs

- Branch matches Member 2 and HEAD equals the approved architecture SHA. Initial working tree, index and diff were clean.
- Native Phase 2 `YoloTiledDetector`, `make_tiles`, `tile_to_frame`, global tile NMS and canonical `soccertrack.contracts` were inspected and reused.
- No Phase 2 prediction cache was available. The approved 117093 MOT validation clip and labels were downloaded from the official v1.2 revision to ignored `data/raw/soccertrack-v2/`; exact documented byte sizes, 5,976 decoded frames and 5,976 labeled frames were verified. Only validation data was accessed; no held-out files were downloaded or inspected.
- The project `.venv` uses Python 3.12.10 and CPU-only Torch 2.9.1/TorchVision 0.24.1. The pinned inference/evaluation packages were installed; CUDA is unavailable, so all candidate runtimes are CPU measurements.
- Received the Member 1 handoff ZIP; the archive passed CRC/path checks; only checkpoint and provenance/summary files were extracted. Archive source snapshots were not executed or copied into the repository.
- ZIP SHA-256: `94974093bea99ee5204db9bd2dc97239b792cde5c13a00c4298a5e6e5ea036e4`.
- Epoch-18 `yolov8n_ft` class-0=`player` checkpoint is 6,550,058 bytes, SHA-256 `c50a36aea5c64fa0040c8bf1931b11ed8b1660606732a312089e44e71e4024d1`. It matches the model manifest, training experiment, and full-frame comparison input hash. The model manifest, primary experiment, validation experiment and comparison JSON passed hash and schema/provenance checks. Dataset manifest declares only approved train matches and validation match 117093; no held-out split.
- All 12 training-code SHA-256 entries in the model manifest matched the corresponding archived source-snapshot bytes. The source files were hashed, not executed.
- Eleven artifacts were extracted under `outputs/phase3/member2/epoch18_handoff_20261217/artifacts/` preserving relative archive paths. Ignored local registry: `configs/phase3/artifacts.local.json`. Every entry resolved through `resolve_artifact` with the expected SHA-256.
- The ZIP includes Member 1's D0/D1 comparison JSON and manifests but not either Detection CSV. It therefore supplies D1 reference metrics and PR points, but not inputs for replay, independent AP recomputation or actual WBF.

## Implementation

- `detector.py` accepts explicit local model manifests for COCO-person class 0 or a validated fine-tuned player-class manifest, verifies checkpoint SHA-256 and the loaded checkpoint's actual class-0 name, preserves the configured source floor (minimum .05), delegates native tiling/restoration/global NMS to Phase 2, and writes canonical Detection CSV/meta, exact frame/empty-frame coverage and a hashed Phase 3 experiment manifest into a new run directory. Irregular coverage, unsafe splits, invalid dimensions/FPS, changed checkpoints and reused run directories fail closed.
- `ensemble.py` implements deterministic original-frame WBF for exact shared coverage and compatible semantic class mappings. It uses model-weight × detection-score for coordinates, reports arithmetic mean cluster confidence without calibration claims, and retains unmatched boxes as singleton clusters. An empty unconfigured source list returns a canonical empty table; if `model_ids` are declared, missing or unexpected sources are rejected.
- `run_detection.py` checks train/val membership before reading data, resolves only registered local artifacts, selects one pre-registered candidate and writes to a fresh directory. It records exact frameset bounds and shared protocol config hash; decoded IDs must match the declared frame range. Fine-tuned `yolov8n_ft` at D0 settings is identified as D1.
- `detector.yaml` pre-registers D0 plus three individual D4 candidates (no Cartesian grid). `ensemble.yaml` documents coordinate, coverage, unmatched, confidence and ordering policies. WBF is optional P2 and does not replace a registered canonical detector identifier.
- Tests cover tile boundary coverage, coordinate restoration, an adjacent-tile duplicate, WBF empty/single/duplicate/unmatched/mismatch/coverage/order cases, checkpoint mapping/hash rejection, low-score retention, empty-frame coverage, output provenance and fresh-run behavior.

## Evidence executed here

- `python -m py_compile src/soccertrack/phase3/detector.py src/soccertrack/phase3/ensemble.py scripts/phase3/run_detection.py tests/phase3/test_member2.py demos/phase3/member2.py` — passed.
- `PYTHONPATH=src python demos/phase3/member2.py --output outputs/phase3/member2/synthetic_review_20261217_r3` — passed and generated synthetic tile layout, WBF figure, CSV and summary with artifact SHA-256s. The summary reports 3 hand-built input boxes, 2 fused boxes, 2-frame declared coverage including an empty frame, and `runtime_scope: not benchmarked`. These are synthetic results only.
- A direct API smoke using a temporary fake detector and temporary checkpoint passed canonical CSV/meta validation, retained a .07 score, recorded the empty second frame and emitted a valid hashed experiment manifest. The mock is test plumbing and is not evidence of YOLO inference.
- ZIP transfer verification passed: checkpoint SHA and byte count, model/experiment/comparison output hashes, training dataset-manifest hash, exact `0,10,...,5970` validation frames, train/val-only split map, model/experiment schema validators, and all eleven local-registry `resolve_artifact` checks.
- Member 1's comparison JSON reports D0 COCO (598 frames): P=.7886, R=.8458, F1=.8162, AP50=.7739, AP50:95=.5552; D1 epoch-18: P=.8936, R=.9525, F1=.9221, AP50=.9576, AP50:95=.6954. The supplied counts independently reproduce P/R/F1 to rounding. AP was not independently recalculated because the ZIP does not include detection CSVs. The reported D1 processing FPS is 9.0798; D0 cache-migration runtime has no inference timing, so FPS comparison is not valid.
- Executed `.venv/Scripts/python.exe -m pytest tests/phase3/test_member2.py -q -p no:cacheprovider` under Python 3.12.10: **13 passed**.
- Executed `notebooks/phase3/member_2.ipynb` with the Python 3.12.10 Jupyter kernel via `nbconvert --execute --inplace`; all code cells completed. Jupyter runtime/config paths were directed to the system temp directory.
- D4 ran the transferred epoch-18 `yolov8n_ft` checkpoint at baseline settings (D1) and all three registered inference candidates on the same 598 `eval10` frames of validation match 117093. Ground truth contains 13,156 boxes; the full 5,976-frame MOT file passed geometry checks with no removed/clipped/duplicate rows. All four runs used CPU and identical hashed frame streams/checkpoint.
- Canonical detection CSVs, metadata, exact coverage sidecars, experiment manifests, and evaluator metrics are stored under `outputs/phase3/member2/epoch18_d4_117093_eval10_*_cpu_*/`. Combined evidence is in `outputs/phase3/member2/epoch18_d4_117093_eval10_comparison_20261218/`.
- D4 comparison (runtime covers tile preprocessing, model inference, NMS and coordinate restoration; excludes video decoding, model load and file writing):

| Run | P | R | F1 | AP50 | AP50:95 | Runtime (s) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| D1_baseline_settings | 0.8936 | 0.9525 | 0.9221 | 0.9576 | 0.6954 | 240.77 | 2.4836 |
| D4_overlap64 | 0.8910 | 0.9523 | 0.9207 | 0.9573 | 0.6951 | 240.85 | 2.4829 |
| D4_imgsz960 | 0.9621 | 0.9412 | 0.9516 | 0.9477 | 0.7004 | 144.11 | 4.1495 |
| D4_nms06 | 0.8904 | 0.9526 | 0.9205 | 0.9565 | 0.6946 | 241.36 | 2.4777 |

- Selected **D4_imgsz960** by the registered primary metric AP50:95 (.7004). Versus D1, it improves AP50:95 by .0050, F1 by .0295, and measured inference speed by 1.67x (40.1% less runtime). Recall falls from 0.9525 to 0.9412, and AP50 from 0.9576 to 0.9477; these trade-offs are recorded in the comparison report.
- Corrected two runner provenance issues found during real evaluation: val runs now carry the shared protocol config hash and declared frameset range; decoded IDs must match exact coverage. Member 2 pytest suite passes (13 tests), and the notebook was executed under Python 3.12.10 after the final changes.
- D5/WBF, threshold sweeps and error-gallery/video outputs are optional P2 work and were not part of this D4 acceptance run. The handoff ZIP omits prediction tables needed for a compatible independent model-fusion comparison.

Synthetic smoke files: `outputs/phase3/member2/synthetic_review_20261217_r3/`. Epoch-18 transferred model/provenance and reported comparison: `outputs/phase3/member2/epoch18_handoff_20261217/`; locally generated D0/D1 report figures: `outputs/phase3/member2/epoch18_handoff_20261217/figures_r3/`. These paths are git-ignored; the checkpoint has not been copied into production or committed.

## Known limitations and remaining optional work

1. Local validation inputs, Hugging Face credentials, data-source paths, and the transferred checkpoint registry are machine-specific and git-ignored. They are already configured on this machine; do not commit them.
2. D5/WBF remains optional P2. The handoff ZIP lacks the D0/D1 Detection CSVs; COCO `person` and fine-tuned `player` are incompatible semantics under the current fusion guard. Do not claim a real cross-model fusion result.
3. D4 selection is validation-only on match 117093 and eval10 frames. No held-out test data was touched.
4. The D4 comparison JSON, CSV and selection note, plus every per-run detection/evaluation artifact, are git-ignored outputs. Keep those artifacts outside Git; the tracked handoff records metrics, run IDs, hashes and local paths.
## Reproduction command when approved inputs/environment are available

The following commands were used with the local approved validation inputs; use new unique output IDs to reproduce. The completed run IDs are recorded in the comparison summary.

```powershell
$env:SOCCERTRACK_ARTIFACT_ROOT = (Resolve-Path outputs/phase3/member2/epoch18_handoff_20261217/artifacts).Path
$env:PYTHONPATH = (Resolve-Path src).Path
.venv/Scripts/python.exe scripts/phase3/run_detection.py --config configs/phase3/detector.yaml --split val --registry configs/phase3/artifacts.local.json --model-artifact member1_epoch18_model_manifest --match 117093 --frameset eval10 --candidate D0 --output outputs/phase3/member2/epoch18_d1_reference_RUN_ID
.venv/Scripts/python.exe scripts/phase3/run_detection.py --config configs/phase3/detector.yaml --split val --registry configs/phase3/artifacts.local.json --model-artifact member1_epoch18_model_manifest --match 117093 --frameset eval10 --candidate D4_overlap64 --output outputs/phase3/member2/epoch18_d4_overlap64_RUN_ID
.venv/Scripts/python.exe scripts/phase3/run_detection.py --config configs/phase3/detector.yaml --split val --registry configs/phase3/artifacts.local.json --model-artifact member1_epoch18_model_manifest --match 117093 --frameset eval10 --candidate D4_imgsz960 --output outputs/phase3/member2/epoch18_d4_imgsz960_RUN_ID
.venv/Scripts/python.exe scripts/phase3/run_detection.py --config configs/phase3/detector.yaml --split val --registry configs/phase3/artifacts.local.json --model-artifact member1_epoch18_model_manifest --match 117093 --frameset eval10 --candidate D4_nms06 --output outputs/phase3/member2/epoch18_d4_nms06_RUN_ID
```

Candidate `D0` with the fine-tuned manifest is experiment D1 (same inference settings, changed model). All four completed run IDs and canonical evaluator outputs are recorded in the comparison summary. The supplied ZIP still omits Member 1 detection CSVs, so the external D0 COCO result remains producer-reported; it is not needed for the requested fine-tuned D1/D4 ablation.

Scores across models are not calibrated. COCO `person` semantics and fine-tuned `player` semantics are treated as incompatible by fusion. Annotated player-only ground truth may penalize other people. WBF is not AP-tested and remains optional. No P2 TTA, alternative model, or D5 fusion experiment ran.

## Changed-file inventory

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

No other paths are intended to change. No Git stage, commit, push or PR action was performed.

## Manual review and handoff

Run `git status --short`, `git diff --check`, and `git diff --name-only` before staging. Stage only the ten listed paths individually after review; do not stage outputs or unrelated files. Target PR base is `feature/phase3-integration`. This handoff is not a scientific acceptance claim; lead review should remain blocked on paired real validation evidence and executed tests.
