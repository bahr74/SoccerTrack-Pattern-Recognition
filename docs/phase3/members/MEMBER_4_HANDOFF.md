# Member 4 handoff — Scientific evaluation and detection XAI

**Branch:** `feature/phase3-evaluation-xai` (PR #10 merged into `feature/phase3-integration`; this branch then fast-forwarded to `main` `4fa4ad2`, which contains Members 1, 2, 3, 5). Commits and pushes in this round were made by the agent at the user's explicit request; nothing was merged by the agent.
**Acceptance status: P0 DONE; nothing in Member 4's scope is waiting on a teammate except the optional D-final rows and the lead's gate.** X1, X2, X3 and certification of D0/D1/D4 are executed on real validation data (D0, D1, D4 from files received from Members 1 and 2). Members 3 and 5 are merged: their reported tracking numbers are **consistency-certified** (section 4.5); their calibration/workload were **not** recomputed here; Member 3's tracking counts were recounted from his real Track tables (section 4.5). Still open: the **frozen held-out run** (lead gate, not authorised).

## 0. Scope of the data (read first)
Validation match **117093 is a 4-minute curated clip** (5,976 frames, 25 fps, 4096×1080), not a full match. `eval10` = frames 0,10,…,5970 (**598 frames**, 13,156 GT boxes); `win60s` = first 1,500 frames. Every number below is for those frames only. The held-out test is the two fixed matches 128057/132831 (`configs/project.yaml`), evaluated once by the lead for the whole team; members cannot choose different clips.

## 1. Process disclosure (rules in the Member 4 prompt vs what happened)
| Prompt rule | What happened |
|---|---|
| No package installs | **2026-12-20: `trackeval==1.3.0` (the team pin in `requirements.txt`, `--no-deps`) was installed with the user's explicit instruction, relayed as the lead's approval.** `ultralytics==8.4.182` (the team pin; adds `torchvision 0.29.2+cpu`, `polars`, `ultralytics-thop`, a few small deps, upgrades nothing) was installed into the user-level Python 3.14 **at the user's explicit instruction**. A copy of the same version already existed in an unrelated project venv, which I did not know about; it was not used. |
| No data downloads | `mot/117093.txt` (6,221,412 B) and `mot/clips/117093.mp4` (304,980,773 B) were downloaded **at the user's explicit instruction**, via the user's own logged-in Hugging Face session, at the pinned revision `325bd4c5…`, to git-ignored `data/raw/`. `scripts/download_test_matches.py` was **not** invoked. No held-out file was downloaded, opened or hashed. |
| No Git writes | `git clone`, `git fetch`, `git switch --track` (team instructions) and one `git stash` + `git stash pop` (to test whether 4 test failures pre-existed; restored at once, stash list empty). Nothing staged/committed/pushed; no Git config changed. |
| Lead coordination | Both the install and the download needed lead (Member 1) coordination per the team rules; **please tell Member 1**. |
| Historical Member 1 notebook normalization | Not present in this clone; nothing touched. |
| HOG reference limitation | Unchanged and still unresolved. |

Every document listed in the prompt was read in full (first pass partly after coding began; gaps found were then fixed). Environment is Python 3.14.3, not the pinned 3.12; CPU only.

## 2. Implementation (owned files only)
`src/soccertrack/phase3/evaluation.py` (frozen-test gate, protocol comparability, recomputation, registry frame check, hash verification, ablation table, `evaluate_run`), `error_analysis.py` (canonical matcher; FP taxonomy; strata by size/crowding/neighbours/region; per-stratum AP; plots), `explainability.py` (occlusion sensitivity on the actual detection response, counterfactual FN rule, sanity checks, alignment helpers, hash-verified `load_yolo_predict_fn`, case selection, overlay/gallery renderers), `scripts/phase3/run_evaluation.py` (`certify` and `evaluate` modes), `scripts/phase3/run_explainability.py`, `configs/phase3/evaluation.yaml`, `demos/phase3/member4.py`, `tests/phase3/test_member4.py`, `notebooks/phase3/member_4.ipynb` (executed, 4.6 MB because of embedded figures), this file and `MEMBER_4_EVALUATION_XAI.md` (status line). Method: occlusion sensitivity (selected layer N/A); EigenCAM/Grad-CAM not implemented.

### 2b. Added after the first PR commit
* Notebook: D0 / D1 / D4 ablation table (transfer learning +0.140 AP50:95; inference change +0.005), cache-hash verification of every file read, prepared (not executed) final held-out protocol, pending-inputs table, outdated "blocked" text removed; re-executed without errors.
* **Integration request M4-01 (lead):** lightweight PNG copies of the real figures in `docs/phase3/members/member4_figures/` (13 PNGs + README, ~4 MB) so reviewers can see them in the PR. This path is not on the ownership list; remove it if declined — nothing depends on it.

## 3. Tests executed
`python -m pytest tests/phase3/test_member4.py -q -p no:cacheprovider` → **36 passed**. Whole `tests/phase3` on `main` + this branch (2026-12-20): 154 pass, 14 fail, 1 skip — none from Member 4 code: 9 `test_architecture` cases (lead-owned: scaffold assumptions for notebooks and scripts, plus `test_syntax`, which reads `demos/phase3/member1.py` with the Windows code page), 4 `test_contracts` line-ending/registry cases, 1 Member 5 OpenCV-version case. Earlier count (85 pass / 7 fail) was before Members 1–3 and 5 were merged. The original list:
* 4 pre-existing (`test_contracts` round-trip/registry; Windows `autocrlf` changes fixture bytes — Member 1 reported the same as lead request M1-01);
* 3 shared scaffold tests that now correctly fail because scaffolds were replaced (`test_notebooks_are_unexecuted_scaffolds`, `test_help_and_explicit_failure` for the two Member 4 scripts) — the lead should relax them.

## 4. Real results (validation 117093, eval10, 598 frames, 13,156 GT)
### 4.1 Independent reproduction and certification
* Member 1's D1 comparison: all counts/derived metrics recompute; checkpoint SHA-256 `c50a36ae…` identical in file, manifest, metrics, comparison; D0 equals the accepted Phase 2 YOLOv8n row exactly (P .7886 R .8458 F1 .8162 AP50 .7739 AP50:95 .5552, weights `f59b3d83…`); model manifest passes `validate_model_manifest`; experiment manifest frames == registry (598).
### 4.1b Files received from Members 1 and 2 (2026-12-19), evaluated with the canonical evaluator
* Member 1: `D0_pretrained` and `D1_finetuned` CSVs + sidecars. SHA-256 equal to `baseline_prediction_sha256` / `fine_tuned_prediction_sha256` / `fine_tuned_metadata_sha256` in his `comparison.json`. Evaluated: D0 P .7886 R .8458 F1 .8162 AP50 .7739 AP50:95 .5552; D1 P .8936 R .9525 F1 .9221 AP50 .9576 AP50:95 .6954 — exact.
* Member 2: `D1_baseline_settings` and `D4_imgsz960` run folders; his `SHA256SUMS.txt` verified (all 8 files). **His two CSVs are byte-identical to my independent reproductions (same SHA-256 `84d26480…`, `bd8d3788…`)**, which also confirms the reproduction was faithful. D4 evaluated: P .9621 R .9412 F1 .9516 AP50 .9477 AP50:95 .7004 — exact.
* Two findings for the team: (a) Member 2's D1 sidecar records a detector-config hash (`da7f7c45…`) instead of the shared-config hash (`fe6d0d1d…`), so the canonical evaluator rejects it by design; D1 of record is therefore Member 1's file (not bypassed); (b) Member 1's and Member 2's D1 CSVs differ in 71 of 17,080 rows by ±0.0001 in a coordinate/score (different machine/runtime), with identical metrics.

* **I regenerated the D1 and D4_imgsz960 detections** (Member 2's branch code run from a scratch copy; his files untouched) on CPU and evaluated with the canonical evaluator: **D1 TP 12,531 / FP 1,492 / FN 625, P .8936 R .9525 F1 .9221 AP50 .9576 AP50:95 .6954; D4_imgsz960 TP 12,383 / FP 488 / FN 773, P .9621 R .9412 F1 .9516 AP50 .9477 AP50:95 .7004.** Both equal the figures reported by Members 1 and 2 exactly. (Reproduced meta carries a zero git revision because the scratch copy has no `.git`.)

### 4.2 X2/X3 (error analysis, real)
| | D0 pretrained | D1 | D4_imgsz960 |
|---|---|---|---|
| FP: background / localisation / duplicate | 2,829 / 148 / 6 | 915 / 463 / 114 | 315 / 157 / 16 |
| FN: below threshold / localisation / above-threshold-unmatched / no candidate | 1,395 / 388 / 223 / 23 | 244 / 194 / 168 / 19 | 175 / 290 / 233 / 75 |
| Precision, GT-size <30 px | 0.31 | 0.44 | 0.88 |
| Recall, <30 px | 0.39 | 0.87 | 0.58 |
| Recall, 30–45 / 45–60 / 60+ px | .75 / .94 / .98 | .94 / .97 / .96 | .92 / .98 / .99 |
| Stratified AP50, <30 / 30–45 / 45–60 / 60+ px | see notebook | .43 / .79 / .76 / .90 | .28 / .81 / .84 / .93 |
| Recall, overlap IoU ≥0.3 (crowded) | see notebook | 0.60 | 0.53 |
D0's errors are 95 % background false positives and 69 % below-threshold misses; fine-tuning removes most background FPs (2,829 → 915) and lifts <30 px recall .39 → .87. Isolated players are found at 0.98 recall. **D4's AP50:95 gain (+.005) is a trade-off**: it removes most small-box false positives but misses many more distant players — relevant to tracking and workload; worth reporting. High-score D1 FPs in the gallery are visibly people in dark kit absent from the labels (annotation scope), not quantified. Crowding is an overlap proxy, not a visibility label; region is descriptive (bottom grid row has no GT).

### 4.3 X1 (occlusion sensitivity, 6 deterministic cases: 2 TP, 2 FP, 2 FN, fine-tuned epoch 18)
All six maps are finite, aligned to original pixels and pass the deletion test. TP evidence lies on torso/legs (in-box mass 0.54–0.59 for a box ≈6 % of the crop); the checked FP is diffuse (0.16). The explained model is the **single-pass crop model at the training scale**, not the tiled production pipeline (scores differ, e.g. FP frame 580: 0.60 vs 0.94 production). The two FN targets were *below threshold* in production (0.47/0.50) yet fire in the crop model (0.84/0.80): the maps explain the crop model, not production's miss. A first run gave zero responses because the crop was up-sampled ≈4×; the zero-response guard caught it and the binding was fixed before these results (`scale=0.75`). Coarse resolution: 48 px patches vs 20–40 px-wide players. FN cases are the earliest GT misses (deterministic, but early-frame biased).

### 4.4 Reference paper (Scott et al., arXiv:2508.01802v2, read 2026-12-18)
Evaluates game-state reconstruction (GS-HOTA 12.25 all halves; 10.96 on test halves M7/M9) and ball action spotting; **no detector AP and no box-level MOT/HOTA**; pitch coordinates except a 4-minute curated box subset. Not comparable with our AP/HOTA/split/clip lengths; no gain over the paper is claimed. (Tail of §4.6/4.9/4.10 was read from a fetched summary; the box-MOT leaderboard was not consulted.)

### 4.5 Review of Members 3 and 5 (merged in `main`, 2026-12-20)
**Tracking (Member 3, T0–T3, win60s, 1,500 frames, 33,000 GT boxes).** Run `m3_val_117093_win60s_20261219_01` received as a zip (not in Git) and checked with `--mode certify_tracking --tracking-run <extracted folder>` (run `track_cert_20261220_v3`): (a) all six Track tables match the SHA-256 in his manifest, and his GT file matches `input_hashes.gt`; (b) no duplicate track ID inside any frame, all frames in 0..1499; (c) an **independent CLEAR-MOT recount** from the Track tables (IoU ≥ 0.5, Hungarian) reproduces his FP/FN/ID switches **exactly for T0, T1b, T2, T3 and within one box for T1a and T1c** (tie-breaking); (d) MOTA = 1 − (FP+FN+IDSW)/33,000 holds for all runs; (e) T0 equals the accepted Phase 2 row exactly (HOTA .4321, DetA .4797, AssA .3903, IDF1 .4327, MOTA .3255, IDSW 172); (f) the pre-registered rule in `tracking.yaml` selects **T1b**; (g) his tests pass (24). (h) **canonical TrackEval 1.3.0 recomputation** (`soccertrack.evaluate.evaluate_tracking`, ground truth = the official 117093 annotations loaded independently, not his exported `gt.txt`) reproduces his HOTA, DetA, AssA, IDF1, MOTA and ID switches **exactly (difference 0.0000)** for T0, T1a, T1b, T1c and T3 (T2 BoT-SORT has no canonical metadata, so only the count recount applies). **Not verified:** the Phase 2 detection file behind his input hash (not on this machine). Interpretation to carry: T1b (new-track threshold 0.6) halves FP (18,374 → 9,332) and raises DetA .480 → .568 but adds 669 misses; T3 stitching trades −9 ID switches for −0.001 HOTA and is not selected; everything is selected and measured on the same 60 s of one clip, on **D0** detections.
**Football analytics (Member 5, W1–W3)** — read, not recomputed (needs calibration/keypoint files I do not have). Cross-member consistency checked from the committed text: track counts per run (240/195/119/102/237/85) equal Member 3's produced-ID counts. Points a reader should weigh: the pre-registered 13-frame smoothing **failed** plausibility and the 37-frame window was chosen post hoc on validation (stated by Member 5); tracker peak speeds of 18.6–25 m/s versus a GT maximum of 7.71 m/s mean the tracker outputs are not yet usable for sprint metrics; D-final × T1b is pending. Their `test_fisheye_calibration_recovers_known_synthetic_camera` fails in my environment because OpenCV here has no `cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC` (version difference; not investigated further, not my module).
**Cross-member dependency found:** the D-final × tracker/workload rows need Member 2's selected detections on `win60s` (consecutive frames); his delivery covers `eval10` only.

## 5. Caveats that travel with the numbers
Match 117093 selected the epoch-18 checkpoint (tile validation) and is also the comparison set — D1/D4 are optimistic development estimates. Tile mAP50:95 (.715) ≠ full-frame AP50:95 (.695). The D0/D1/D4 evaluation uses the files received from Members 1 and 2 (hash-verified); my own reproductions are byte-identical to Member 2's. Wilson intervals ignore frame correlation. Single clip, every 10th frame.

## 6. Open items / waiting on
| Item | Waiting on |
|---|---|
| D-final × T0/T1b matrix and workload row | Member 2: selected detections on `win60s` |
| Frozen held-out test | Lead only; gate implemented, not run |

## 7. Artifacts (git-ignored, SHA-256 prefixes) and reproduction
`outputs/phase3/member4/`: `cert_20261218_v3/certification.json` 93264d88; **`eval_D0_D1_D4_20261219_v5/`** (current; D0/D1/D4 from received files) evaluation.json 684d5acf; older `eval_D1_D4_20261218_v4` kept; `D1/D4_*_error_gallery.png`, `strata_recall_by_size_region.png`; `xai_D1_20261218_v4/explanations.json` e2ec936a + 6 overlays; `repro_D1_20261218`, `repro_D4imgsz960_20261218` (my regenerated detections; CSV SHA D1 84d26480, D4 bd8d3788); earlier `cert_…_v1`, `xai_…_v3` kept for history. Config `evaluation.yaml` 436316eb. Local registries (ignored): `configs/phase3/artifacts.local.json` (Member 1 bundle), `artifacts.m4.local.json` (root `artifacts_m4/`: checkpoint, manifests, my D1/D4 reproductions, and `received/` files from Members 1 and 2 with SHA-256). `evaluation.yaml` `evaluate.runs` now points at the received D0 (Member 1), D1 (Member 1) and D4 (Member 2) files.
```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pytest tests/phase3/test_member4.py -q -p no:cacheprovider
python scripts/phase3/run_evaluation.py --config configs/phase3/evaluation.yaml --split val --registry configs/phase3/artifacts.local.json --output outputs/phase3/member4/<fresh_id>
python scripts/phase3/run_evaluation.py --config configs/phase3/evaluation.yaml --split val --registry configs/phase3/artifacts.m4.local.json --mode evaluate --output outputs/phase3/member4/<fresh_id>
python scripts/phase3/run_explainability.py --config configs/phase3/evaluation.yaml --split val --registry configs/phase3/artifacts.m4.local.json --output outputs/phase3/member4/<fresh_id>
```
**Artifacts available on request (not yet sent; Member 4 holds them).** Package `member4_transfer_20261218.zip` (482,162 bytes, SHA-256 `43111fb5736cbbcb687005be9c3d7ed12c6479b7266db40a1511e751efc8b050`) containing `results/` (certification.json, evaluation.json, D1 and D4 E3 metrics, explanations.json), `reproduced_detections/` (Member 4's own D1 and D4_imgsz960 re-runs; byte-identical to Member 2's received files) and `SHA256SUMS.txt`. The lead can ask Member 4 for it; the PNG figures are already in this PR under `member4_figures/`.

## 8. Manual staging (never `git add .`)
```powershell
git status --short; git diff --check
git add src/soccertrack/phase3/explainability.py src/soccertrack/phase3/error_analysis.py src/soccertrack/phase3/evaluation.py
git add scripts/phase3/run_explainability.py scripts/phase3/run_evaluation.py configs/phase3/evaluation.yaml
git add tests/phase3/test_member4.py notebooks/phase3/member_4.ipynb demos/phase3/member4.py
git add docs/phase3/members/MEMBER_4_HANDOFF.md docs/phase3/members/MEMBER_4_EVALUATION_XAI.md
git add docs/phase3/members/member4_figures/README.md docs/phase3/members/member4_figures/*.png   # integration request M4-01
git diff --cached --name-only; git diff --cached --check
```
PR base: `feature/phase3-integration`.
