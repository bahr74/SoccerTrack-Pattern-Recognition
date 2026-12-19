# Member 3 handoff: advanced tracking (validation, match 117093, win60s)

**Status:** implementation complete; validation experiments run on the official Phase 2 artifacts. Awaiting independent review by the lead.
**Branch:** `feature/phase3-advanced-tracking`. Code revision used for the run: `0b0eec55ded909f10a2602e8b30afb727834aa84` (plus this commit).
**Run ID:** `m3_val_117093_win60s_20261219_01` (`outputs/phase3/member3/`, transferred as a zip, never committed).

## 1. Result in one paragraph

On the identical Phase 2 YOLOv8n detections, the pre-registered candidate **T1b, stricter births** (ByteTrack with the new-track threshold raised from 0.4 to 0.6), is selected.

| Metric | T0 | T1b | Change |
|---|---|---|---|
| HOTA | 0.4321 | 0.4854 | +5.3 points |
| IDF1 | 0.4327 | 0.5107 | |
| MOTA | 0.3255 | 0.5803 | |
| ID switches | 172 | 137 | |
| Produced IDs (GT has 22) | 240 | 119 | |

Most of the gain comes from fewer false tracks: FP falls from 18,374 to 9,332 and DetA rises from 0.480 to 0.568. Association also improves (AssA 0.390 → 0.416). The cost is 669 more missed boxes (FN 3,711 → 4,380).

All numbers are validation numbers, selected on the same window; the held-out matches were never opened.

## 2. Audit of the starting point

* **Baseline reproduced exactly.** T0, i.e. ByteTrack with the accepted conservative settings (high/new 0.4, low 0.1, buffer 30, match cost 0.8, fuse score, detection boxes), run on **all** rows of `117093__win60s.csv`, reproduces the official `tracks.csv` row for row, with the same E4 metrics.
  * Detection SHA-256 `203dfaac…f98207` matches `source_detection_sha256` in `tracks.meta.json`.
  * HOTA 0.4321, DetA 0.4797, AssA 0.3903, LocA 0.8703, IDF1 0.4327, MOTA 0.3255, IDSW 172.
* **No extra confidence filter.** As in Phase 2, the tracker receives every detection in the table (score floor 0.05). Filtering at the 0.5 operating threshold would **not** reproduce the baseline (33,750 rows instead of 47,663).
* **GT frame indexing.** The bundle's `gt.txt` is TrackEval-exported: 1-based frames 1..1500, 9 columns, conf/class/vis = 1. It is converted with `frame = frame_te − 1` (`--gt-format trackeval`). 33,000 rows, 22 IDs.

## 3. Files changed (all owned by Member 3)

| File | Content |
|---|---|
| `src/soccertrack/phase3/tracking.py` | Contiguous-frame tracking with the installed ultralytics ByteTrack/BoT-SORT through the Phase 2 adapter; input and settings validation; observed-only output; run report (update calls, empty frames, low-score inputs, association runtime); GT matching and identity events; TrackEval evaluation with the canonical E4 export/settings |
| `src/soccertrack/phase3/reid.py` | T3 tracklet stitching (motion gate, one-to-one, never overlaps, relabels IDs only) and optional local HSV appearance features |
| `scripts/phase3/run_tracking.py` | Runs T0, T1a–c, T2 and T3; checks baseline reproduction; writes Track tables, metadata, results, manifest, comparison table and figures; optional video outputs |
| `configs/phase3/tracking.yaml` | Baseline settings and the **pre-registered** candidates and selection rule |
| `tests/phase3/test_member3.py` | 24 tests |
| `demos/phase3/member3.py` | Summarises a saved run and re-verifies hashes and the Track contract |
| `notebooks/phase3/member_3.ipynb` | Executed in cache mode on the real run |
| `docs/phase3/members/MEMBER_3_HANDOFF.md` | This file |

## 4. Inputs and hashes (SHA-256)

| File | Hash |
|---|---|
| `117093__win60s.csv` (detections) | `203dfaac0005f692b8431cdf9ae4149a16826b0bee1415e64285bc335af98207` |
| `117093__win60s.meta.json` | `15780fc7d433a79d1f52ffd575c86251ad40d4ac610267e086e1d614d208d63b` |
| `gt.txt` (TrackEval format) | `dfe5742419bbd753b586ca12a39364adc6b12aedcb897906856f648191aad3d0` |
| `tracks.csv` (official Phase 2 baseline) | `8fcd547e6aa05d63b735680b6697669367c7c101d0b2e2d877a55fb2269f0e8a` |
| `E4__yolov8n_coco+bytetrack__val__117093__win60s.json` | `0d3a6ceb96c97d8b56fde6c0600be42672f70ecc74923a1a40b42f470a2d3b1b` |

## 5. Method and pre-registered candidates

* **Coverage and output:** every candidate calls `update()` on all 1,500 consecutive frames, including empty ones, and passes low-score detections through. Output boxes are the matched source detections; nothing is predicted or interpolated.
* **Not new contributions:** Kalman prediction and two-stage association are baseline ByteTrack behaviour.
* **Candidates** were fixed in `tracking.yaml` before the run:
  * **T1a** match cost 0.8 → 0.9
  * **T1b** new-track threshold 0.4 → 0.6
  * **T1c** both
  * **T2** installed BoT-SORT, GMC off (fixed panoramic camera, no frames read), no ReID weights
  * **T3** stitching on the selected tracker output: max gap 50 frames, constant-velocity prediction, gate 0.75 + 0.05·gap box heights (≤ 3), height ratio ≤ 1.5, motion only
* **Selection rule:** highest HOTA, then IDF1, fewer IDSW, fewer Frag.

## 6. Results (TrackEval, IoU 0.5, 1,500 frames, 33,000 GT boxes)

| Run | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | Frag | FP | FN | IDs | ms/frame* |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T0 reference | 0.4321 | 0.4797 | 0.3903 | 0.4327 | 0.3255 | 172 | 289 | 18,374 | 3,711 | 240 | 2.27 |
| T1a looser match | 0.4289 | 0.4790 | 0.3851 | 0.4356 | 0.3212 | 163 | 301 | 18,557 | 3,679 | 195 | 2.21 |
| **T1b stricter births** | **0.4854** | **0.5681** | **0.4159** | 0.5107 | 0.5803 | 137 | **276** | **9,332** | 4,380 | 119 | 1.83 |
| T1c combined | 0.4820 | 0.5664 | 0.4112 | **0.5185** | 0.5767 | 138 | 292 | 9,611 | 4,220 | 102 | 1.91 |
| T2 BoT-SORT | 0.4385 | 0.4812 | 0.4009 | 0.4345 | 0.3265 | 166 | 286 | 18,362 | 3,698 | 237 | 2.19 |
| T3 stitch on T1b | 0.4843 | 0.5671 | 0.4145 | 0.5164 | **0.5806** | **128** | **276** | 9,332 | 4,380 | **85** | +0.27 |

\* Association-only runtime (`tracker.update`, or the stitching pass for T3), single CPU process in the development workspace. It excludes detection and I/O and is not comparable with end-to-end FPS.

### Interpretation

* **T1b is the best by the pre-registered rule.** Raising the new-track threshold stops low-confidence boxes from becoming identities. That halves FP and raises DetA, and the tracker also keeps players' IDs better (AssA +0.026).
* **T1a (looser association) slightly hurts.** More false associations outweigh the recovered ones.
* **T2 BoT-SORT gives a small, consistent gain over T0** at the same thresholds (AssA +0.011), much smaller than T1b's.
* **T3 is mixed.** Stitching reduces IDSW (137 → 128) and IDs (119 → 85) and raises IDF1 (+0.006), but HOTA and AssA drop slightly (−0.001). Some of the 34 accepted links (median gap 23.5 frames) join different players. It is not selected.
* **Matching evidence** (per-frame Hungarian vs GT, for the timelines): matched-ID changes 213 → 175 (T0 → T1b) and fragmentations 469 → 425. For T0, half of the switches happen after a gap of ≤ 3 frames.

## 7. Detector × tracker matrix (for Member 4)

| | T0 | T1b |
|---|---|---|
| D0 (Phase 2 YOLOv8n) | HOTA 0.4321 | HOTA 0.4854 |
| D-final (Member 2) | pending | pending |

The D-final row is pending until Member 2's selected Detection table for `win60s` is available. Rerun `run_tracking.py --detections <that table>` and nothing else changes.

## 8. Tests and verification

`python -m pytest tests/phase3/test_member3.py -q -p no:cacheprovider` gives **24 passed**. The tests cover:

* birth/death, consecutive empty frames, missing detections, reactivation versus `track_buffer`, gating, duplicate prevention, unique IDs
* crossing evidence, deterministic replay, sparse/unsorted frames refused, settings validation, ReID downloads refused
* BoT-SORT on the same contract
* **T0 = Phase 2 adapter output exactly**
* canonical Track table round trip
* **evaluator equals the canonical E4 on the fixture**
* identity events
* stitching semantics: links the right tracklet, never adds or moves boxes, respects the max gap, never merges overlapping tracklets, appearance veto

The full `tests/phase3` suite gives 80 passed and 3 failed. **None of the failures is caused by an error in Member 3 code:**

* Two are scaffold-era checks in the lead's `test_architecture.py`. They fail for every member who completes their assignment, so the lead needs to update them:
  * `test_help_and_explicit_failure[run_tracking.py]` expects every Phase 3 script to still raise `NotImplementedError`.
  * `test_notebooks_are_unexecuted_scaffolds` expects notebooks to be unexecuted, while the assignment requires the notebook to be executed on real artifacts.
* `test_contracts.py::test_registry_escape[C:/outside/artifact.txt]` is a Windows-path case that also fails on a clean checkout under Linux.

The demo `python demos/phase3/member3.py --run outputs/phase3/member3/m3_val_117093_win60s_20261219_01` re-verifies all 6 Track-table hashes.

## 9. Environment

Development and run workspace: Python 3.13, ultralytics 8.4.247, TrackEval 1.3.0, lap, NumPy/pandas/SciPy, CPU only. The exact versions are in `manifest.json`.

The team environment pins ultralytics 8.4.182. Please rerun once in the approved Python 3.12 environment to confirm that T0 still reproduces the official tracks (the script refuses to continue if it does not).

## 10. Artifact transfer

Zip `outputs/phase3/member3/m3_val_117093_win60s_20261219_01/` and send it to the lead per `docs/phase3/ARTIFACT_TRANSFER_GUIDE.md`. It contains Track tables (with `.meta.json` for registered tracker IDs), per-run TrackEval workspaces, identity evidence, `results.json`, `manifest.json`, `comparison.csv` and figures. **Do not commit outputs.**

Reproduce:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$I = "outputs/phase3/member3/inputs_phase2_baseline"
python scripts/phase3/run_tracking.py --config configs/phase3/tracking.yaml --split val `
  --detections $I/117093__win60s.csv --gt $I/gt.txt --gt-format trackeval `
  --baseline-tracks $I/tracks.csv --baseline-metrics "$I/E4__yolov8n_coco+bytetrack__val__117093__win60s.json" `
  --output outputs/phase3/member3/<fresh_run_id>
```

## 11. Limitations and open items

* **Selected on validation.** Every candidate was compared and selected on the same 60 s window, so the gains are not independent generalisation evidence. Final testing is the lead's gate.
* **ByteTrack semantics.** A track born after frame 0 is unconfirmed until its second match, so its first box is not output. The same for all candidates.
* **No validation video was provided.** There is no appearance variant of T3, no before/after video and no overlap-case crops. The code supports `--video`.
* **No external ReID network** was used (no weight downloads).
* **No verified occlusion labels exist**, so crowding analysis is not claimed.
* **Shared-contract request.** `botsort` is not in `contracts.TRACKER_IDS`. T2 tracks are saved with a Phase 3 sidecar instead of canonical metadata. The lead should register it if BoT-SORT outputs are to be exchanged.
* **Next experiment, not pre-registered and not run:** T1b thresholds with BoT-SORT.
