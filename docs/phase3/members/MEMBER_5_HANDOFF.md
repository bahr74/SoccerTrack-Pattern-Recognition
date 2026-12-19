# Member 5 handoff — Football analytics and application (W1, W2, W3)

**Branch:** `feature/phase3-football-analytics`, fast-forwarded to `main` at `ae75d1287ed5` (contains Members 1 and 3).
Nothing staged, committed or pushed by the agent. PR target: `feature/phase3-integration`.
**Acceptance status:** W1 (P0) **done**, W2 (P1) **done**, W3 (P0) **done** on validation match 117093. Open:
D-final + T1b workload row (waiting for Member 2 `win60s` detections), held-out test (lead gate, not authorised).
**Final run:** `outputs/phase3/member5/m5_val_117093_20261219_04` (git-ignored; 44 hashed outputs, all verified).

A plain-language explanation of everything below, with discussion questions, is in
[MEMBER_5_WORK_EXPLAINED.md](MEMBER_5_WORK_EXPLAINED.md) (integration request M5-01, see section 9).

## 1. Audit

| Item | Finding |
|---|---|
| Upstream code | Member 1 and Member 3 merged in `main`; Member 2 (`fb6c6da`) and Member 4 (`d63a37e`) complete on their branches, **not merged** |
| Upstream artifacts on this machine | None at start. Member 3 run `m3_val_117093_win60s_20261219_01` received as a zip from the user; all 6 Track tables match the SHA-256 in its manifest; T0 = official Phase 2 tracks (`8fcd547e…`) |
| Dataset | Not present. **With the user's explicit approval**, the user downloaded (own logged-in Hugging Face account, gated dataset, pinned revision `325bd4c5…`) validation-only files into git-ignored `data/raw/`: `117093.txt`, `117093.mp4`, `117093_keypoints.json`, `_homography.npy`, `_mapy.npy` (+ unused `_padding_info.csv`, `_player_nodes.csv`, `_12_class_events.json`). Sizes equal the official listing. No held-out file was listed, downloaded, opened or hashed; the downloader script was not invoked |
| Calibration | Registry `calibration_dir: null`. The official repository fits an OpenCV fisheye model to 65 landmarks; `camera_intrinsics.npz` was not downloaded and was **regenerated** with the official flags. Verified: regenerated undistortion map is **byte-identical** to the released `117093_mapy.npy` (0 differing entries) and RMS 8.637 px equals the documented 8.64 px |
| Environment | Existing `.venv`, Python 3.12.7, numpy 2.5.5, pandas 3.1.1, OpenCV 5.1.0, matplotlib 3.11.2. **No scipy, torch, ultralytics or Flask**: Savitzky-Golay implemented in numpy, GUI on the standard library. No package installed |
| Scaffold tests | `test_member5.py` only checked `NotImplementedError`; replaced by 31 real tests |

## 2. Changed files (all on the Member 5 ownership list)

| File | Content |
|---|---|
| `src/soccertrack/pitch.py` | Calibration loading with measured orientation, official fisheye fit, 5 mapping methods, exact inverse for overlays, in-sample / leave-one-out landmark error, fold check, projection to canonical PitchTrack with rejection sidecar and quality rules |
| `src/soccertrack/workload.py` | Gap- and teleport-aware segmentation, numpy Savitzky-Golay, kinematics from real timestamps, canonical workload table, bands/occupancy, GT-vs-prediction matching/pairing, controlled error simulation |
| `src/soccertrack/phase3/pitch.py`, `phase3/workload.py` | Facades re-exporting the implemented APIs (no cv2 at import) |
| `scripts/phase3/run_workload.py` | W1+W2+W3 runner: hashed registry inputs, fresh run directory, manifest validated by `validate_experiment_manifest` |
| `configs/phase3/workload.yaml` | Pre-registered W1 candidates/selection/gate, workload policies, smoothing rule, W2/W3 settings |
| `demos/phase3/app.py` | Cached, hash-verified GUI (6 views); no model import, no inference |
| `demos/phase3/member5.py` | `summary`, `upstream` (bundle of other members' real artifacts), `serve` |
| `tests/phase3/test_member5.py` | 31 tests |
| `notebooks/phase3/member_5.ipynb` | Executed, cache mode, 13 code cells, 0 errors |
| `docs/phase3/members/MEMBER_5_HANDOFF.md`, `MEMBER_5_FOOTBALL_ANALYTICS.md` | This handoff and the assignment status |
| `docs/phase3/members/MEMBER_5_WORK_EXPLAINED.md` | **New path** (request M5-01) |

Not changed: shared contracts, registry, project config, historical code, other members' files, `test_architecture.py`.

## 3. Method summary

* **Coordinates.** Source landmarks are corner-origin metres; canonical PitchTrack is centred 105 x 68 m, `x_m` to the
  right of the camera view, `y_m` towards the far touchline. Orientation is **measured** from the landmarks (which
  touchline is higher in the image), not assumed. Foot point = bottom-centre; `t = frame / fps`.
* **W1 candidates** (pre-registered): C0 raw homography; C1 official (fisheye + released homography); C2 fisheye +
  least-squares homography in metres; C3/C4 C2 + ridge-regularised polynomial residual (degree 2/3, λ = 0.1).
  Selection: fold-free only, lowest LOO median, tie ≤ 0.05 m → lower p90 → fewer parameters.
  Gate: LOO median ≤ 3.0 m, p90 ≤ 5.0 m, fold-free.
* **Projection rules.** Off-pitch / non-finite rows are omitted from the canonical table and recorded with a reason
  (never clipped). Quality 0 when the box touches the image border or is truncated (< 0.7 × running median height).
* **Workload.** Per identity: gaps ≤ 2 frames interpolated and flagged, longer gaps split; robust teleport detector
  (median of 5 rows before vs after > 12 m/s) splits; fragments < 13 frames excluded; Savitzky-Golay window 37,
  order 2; speed/tangential acceleration from real timestamps; bands exclusive [5.5, 7) and ≥ 7 m/s; events
  |a| ≥ 3 m/s² for ≥ 0.5 s.
* **Comparison.** Same mapping and policies for GT and predictions; per-frame greedy IoU ≥ 0.5 matching (declared);
  player view (new segment at each tracker-ID change) and system view (all tracks).

## 4. Results (validation 117093; all numbers re-computed in the notebook from saved artifacts)

### W1 — calibration (65 landmarks)

| Candidate | LOO median (m) | LOO p90 (m) | LOO max (m) | in-sample median (m) |
|---|---|---|---|---|
| C0 raw homography | 6.34 | 10.30 | 14.92 | 5.90 |
| C1 official homography | 2.37 | 7.33 | 19.54 | 1.79 |
| C2 fisheye + homography | 2.76 | 4.38 | 5.82 | 2.59 |
| C3 + poly 2 | 1.90 | 3.62 | 5.30 | 1.74 |
| **C4 + poly 3 (selected)** | **1.53** | **2.41** | **4.31** | 1.38 |

Gate passed → metric analytics enabled for the run. All candidates fold-free. Pixel ground footprint 1.5–22 cm
(median 10 cm). GT projection: 130,005 rows kept, 1,467 (1.1 %) off-pitch omitted, 62 truncated boxes quality 0.

### W2 — GT-derived workload (full clip, 5,976 frames, 22 players)

Pre-registered smoothing (13 frames) **failed** physical plausibility (p90 of player peak speed 20.2 m/s). Causes
verified in the video: ~1.4 px annotation jitter amplified on the far side, and truncated boxes under occlusion
(player 22, frame 1952→1953: height 38→18 px, 8.6 m jump); camera static (< 0.05 px). After the declared policies,
the rule "smallest tested window with p90 peak ≤ 10.5 m/s" selected **37 frames** (post-hoc, on validation).

| Window | 1 | 5 | 9 | 13 | 25 | **37** | 51 |
|---|---|---|---|---|---|---|---|
| Median distance (m) | 973 | 817 | 696 | 646 | 595 | **583** | 577 |
| p90 peak speed (m/s) | 63.6 | 47.3 | 28.7 | 20.2 | 10.54 | **9.14** | 8.88 |

Selected: median distance 582.9 m (203–662) in 238 s; median mean speed 2.52 m/s; peak speed median 7.88 m/s,
max 12.75 m/s (one player, residual artefact); team high-speed 1,125 m, sprint 272 m; 20 acceleration / 25
deceleration events. Policy counts: 44 gap breaks, 43 teleport breaks, 22 short fragments excluded.
Calibration sensitivity of per-player distance vs C4: C2 −2.6…+2.3 %, C1 −6.1…+6.2 %, C0 −18.5…+12.3 %.

### W2 — tracker output vs GT (frames 0–1499, same projection)

| Run | Tracks | Off-pitch rows | Team distance ratio | Unpaired-track distance (m) | Player-view distance error (median) | Coverage | Position error median / p90 (m) | Max peak speed (m/s) |
|---|---|---|---|---|---|---|---|---|
| T0 baseline | 240 | 15,900 | 1.017 | 61.2 | −2.6 % | 0.911 | 0.168 / 0.547 | 19.4 |
| **T1b selected** | 119 | 6,973 | **1.005** | 54.0 | −3.6 % | 0.894 | 0.166 / 0.543 | 18.6 |
| T1a | 195 | 16,066 | 1.026 | 47.3 | −2.2 % | 0.912 | 0.170 / 0.550 | 25.1 |
| T1c | 102 | 7,242 | 1.014 | 40.5 | −2.3 % | 0.894 | 0.166 / 0.546 | 24.1 |
| T2 BoT-SORT | 237 | 15,883 | 1.017 | 142.4 | −3.5 % | 0.911 | 0.168 / 0.548 | 19.4 |
| T3 stitching | 85 | 6,973 | 1.005 | 40.5 | −3.6 % | 0.894 | 0.166 / 0.543 | 18.6 |

GT team distance in the window: 2,676.7 m; GT max peak speed in the window 7.71 m/s, so tracker peaks of
18.6–25 m/s are artefacts (fragment edges, identity jumps). D-final + T1b: **pending upstream**.

### W2 — simulated error sensitivity (SIMULATED on GT, seed 42; team distance bias, raw / smoothed)

Jitter 1 px +144 % / +2.2 %; 2 px +334 % / +7.2 %; 4 px +675 % / +19.3 %. Drop 5 % −1.6 / −0.1 %; 20 % −8.4 / −2.7 %.
Fragment every 10 s −0.5 / −0.3 %; 2 s −2.4 / −1.5 %. Swaps 2/min and 10/min ≈ 0 % (but raw peak 93 m/s at 10/min).

### W3 — application

6 views (video + tactical board, player analytics, tables, figures, other members, provenance); 44/44 run artifacts
and 19 upstream artifacts verified at start-up; 3 upstream items shown as not available (Member 1 D1 detections,
Member 2 D4 detections, D-final tracks). Sync check: frame 25 → 1.00 s. Screenshots in `w3/screenshots/`;
demo video `w3/demo_tactical_sync.mp4` (750 frames, 25 fps, video + board).

## 5. Tests executed

* `.venv/Scripts/python.exe -m pytest tests/phase3/test_member5.py -q -p no:cacheprovider` → **31 passed**.
  Covers: shared cases (projection, constant velocity, gap, invalid projection, sync); synthetic fisheye camera
  recovery and LOO; measured orientation; missing calibration; border/truncation quality; interpolation and splits;
  identity breaks; teleport vs jitter; short fragments; Savitzky-Golay against its definition; bands and events;
  occupancy; matching, player view, pairing, perturbations; GUI sync, API, tamper refusal, path traversal, HTTP;
  CLI guards; the three historical acceptance criteria of `tests/test_pitch_workload.py`.
* Whole `tests/phase3`: 90 passed, 1 skipped, 10 failed — none caused by Member 5 logic:
  4 `test_contracts` (CRLF byte fixtures, M1-01); `test_syntax` (`demos/phase3/member1.py` not decodable as cp1252);
  `test_help_and_explicit_failure` for scripts 0/4/6 (other members) and 5 (`run_workload.py`, now implemented);
  `test_notebooks_are_unexecuted_scaffolds` (notebooks must be executed). Same stale-scaffold pattern as M1/M3/M4.
* Notebook executed with the `.venv` kernel via nbclient: 13 code cells, 0 errors, all assertions passed.

## 6. Artifacts (git-ignored) and transfer

| Artifact | SHA-256 |
|---|---|
| `m5_val_117093_20261219_04/manifest.json` | `cbeeed7d462b237b520ee486a14bad808279a832cc3c8e63c0573a68254b5f59` |
| `m5_val_117093_20261219_04/results.json` | `de0f962d2ed9e8b19477c6b208745126bf5637a3180f145156e83d1571e3d3c3` |
| `…/w3/gui_cache.json` | `44c113952a998272f3cda70f57189a3465d6adcf5483a40f5e508a215f11f239` |
| `…/w3/demo_tactical_sync.mp4` | `4239e9c35b4e26b64c2b03a9c4b60f05acfb0d81bf74c60061f3717776ee212d` |
| `…/tables/workload__gt__117093__full.csv` | `9c9387ed7f3a1ff8288b8eadf068edb9f2cc2e2134c9639b8cd9126ca8d9b75a` |
| `upstream_20261219_01/upstream_manifest.json` | `b62a4b964fe97445e8d7aee3e617b92df08c1bb2ec564af3cd5178173302c884` |
| `configs/phase3/workload.yaml` (bytes) | `63e2a32c8c568f44f620452fb1289b09838162a1a7f0bb664406c7e1deaeb807` |

All other output hashes are in the run's `manifest.json`. The run is 150 MB (300 cached frames, 21 MB video,
per-frame kinematics); the upstream bundle is 5.7 MB. Zip both folders and share outside Git. Recipients verify
with `python demos/phase3/member5.py summary --run <dir>`. Superseded development runs `dev_01`, `dev_02`,
`m5_…_01` (window 25, failed the rule after the jump-localisation fix), `_02`, `_03` (figure layout) are kept, not used.

## 7. Limitations and open items

* One 4-minute validation clip; mapping and smoothing were chosen on it (no independent generalisation claim).
* LOO error is a sensitivity estimate on 65 line landmarks, not an independent position ground truth.
* 37-frame smoothing chosen post-hoc after the pre-registered 13 failed; one GT player still peaks at 12.75 m/s.
* Acceleration-event counts are unstable across windows; peak speed from tracker output is fragile at fragment edges.
* GT is annotation, not physical measurement; external load only, no physiological/clinical claim.
* Greedy (not Hungarian) IoU matching for the paired analysis.
* Pending: D-final + T1b row (needs Member 2 `win60s` detections); held-out test (lead gate).
* The worktree was uncommitted when the run executed (`git_worktree_dirty: true`); `source_sha256` in the manifest
  records the exact owned source bytes used.

## 8. Reproduction

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
# configs/phase3/artifacts.local.json (ignored): {"artifact_root": ".", "artifacts": {"gt_117093": {"path": "data/raw/117093.txt", "sha256": "..."}, ...}}
.venv/Scripts/python.exe scripts/phase3/run_workload.py --config configs/phase3/workload.yaml --split val --registry configs/phase3/artifacts.local.json --output outputs/phase3/member5/<fresh_run_id>
.venv/Scripts/python.exe demos/phase3/member5.py upstream --output outputs/phase3/member5/<fresh_upstream_id> --member3 "<member3 run dir>"
.venv/Scripts/python.exe demos/phase3/member5.py serve --run outputs/phase3/member5/<run_id> --upstream outputs/phase3/member5/<upstream_id>
.venv/Scripts/python.exe -m pytest tests/phase3/test_member5.py -q -p no:cacheprovider
```

## 9. Requests to the lead

* **M5-01** new documentation path `docs/phase3/members/MEMBER_5_WORK_EXPLAINED.md` (explanatory study guide; nothing depends on it).
* **M5-02** relax `test_architecture.py` scaffold expectations (`metric_analytics_enabled` is kept `false` as a static default — the per-run W1 gate enables metric outputs and is recorded in the manifest).
* **M5-03** request Member 2 `win60s` detections so the D-final + T1b workload row can be produced (no code change needed: add the Track table to the registry as `m3_<run>` and list it in `w2.supplementary_runs`).

## 10. Manual staging (never `git add .`)

```powershell
git status --short; git diff --check
git add src/soccertrack/pitch.py src/soccertrack/workload.py src/soccertrack/phase3/pitch.py src/soccertrack/phase3/workload.py
git add scripts/phase3/run_workload.py configs/phase3/workload.yaml
git add demos/phase3/app.py demos/phase3/member5.py tests/phase3/test_member5.py notebooks/phase3/member_5.ipynb
git add docs/phase3/members/MEMBER_5_HANDOFF.md docs/phase3/members/MEMBER_5_FOOTBALL_ANALYTICS.md
git add docs/phase3/members/MEMBER_5_WORK_EXPLAINED.md   # request M5-01
git diff --cached --name-only; git diff --cached --check
```
Do not stage `data/`, `outputs/` or `configs/phase3/artifacts.local.json` (all ignored).
