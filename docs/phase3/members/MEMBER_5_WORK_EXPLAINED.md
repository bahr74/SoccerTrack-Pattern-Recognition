# Member 5 — Football analytics and application: what was done, why, and how to explain it

This guide explains the Member 5 Phase 3 work in plain language: the ideas, the decisions, the results, and the
weak points. The formal evidence (hashes, test logs, staging commands) is in
[MEMBER_5_HANDOFF.md](MEMBER_5_HANDOFF.md). The executed notebook is `notebooks/phase3/member_5.ipynb`.

---

## 0. The work in one paragraph

Members 1–3 produce **boxes in pixels** (detections and tracks). Member 5 turns them into **football information in
metres and seconds**: where each player was on the pitch, how far and how fast they moved, and where they spent
their time. Three experiments were run on the validation match 117093:

- **W1 (calibration).** Map image pixels to pitch metres, and measure how accurate that mapping is.
- **W2 (workload).** Compute distance, speed, acceleration and heatmaps, compare tracker output with ground truth,
  and measure which kinds of tracking error damage which indicator.
- **W3 (application).** Build a GUI that shows everything synchronised (video, boxes, tactical board, player
  analytics, other members' evidence) from cached, verified files only.

**Headline results:**
- The pitch mapping error is **1.53 m median** (4× better than a naive homography).
- The improved tracker (T1b) reports team distance within **+0.5 %** of ground truth (baseline: +1.7 %).
- The biggest threat to workload numbers is **position noise**, not identity switches.

---

## 1. Did the other members finish what Member 5 depends on?

| Member | What Member 5 needs | Status | Effect on Member 5 |
|---|---|---|---|
| 1 – YOLO fine-tuning | Better detector | **Done, merged** into `main` (AP50:95 0.555 → 0.695) | Used indirectly. Its detections were never transferred to this machine, so the GUI lists them as "not available" |
| 2 – Detector optimisation | Final detector (D4) detections | **Done on its branch, not merged**. D4 ran only on `eval10` (every 10th frame) | Sparse frames cannot drive tracking or speed. **Missing:** D4 detections on `win60s` (consecutive frames) |
| 3 – Advanced tracking | Track tables (T0 baseline, T1b improved…) | **Done, merged**. You supplied the run zip; all 6 hashes verified | **Used** as the main comparison input |
| 4 – Evaluation & XAI | XAI heatmaps, error galleries | **Done on its branch, not merged**. Figures committed there | **Used**: 13 real figures read from that branch's Git objects and shown in the GUI |

**Still missing upstream:**
- the **"D-final + T1b" tracks**: tracks produced from Member 2's final detector. Member 2 must first run D4 on
  `win60s`, then Member 3 re-runs T1b. Member 3's own handoff marks this row "pending". It is the one row of
  Member 5's comparison that could not be produced. The pipeline handles it with no code change: add the file to
  the registry and list it in `w2.supplementary_runs`.
- branches 2 and 4 are **not merged**. The lead has to merge them into `feature/phase3-integration`.

---

## 2. Data: real versus synthetic, and why both were used

- **Synthetic data** means hand-built cases with a known correct answer. Example: a player moving at exactly
  1 m/s must give 0.08 m in 3 frames. Synthetic data proves the **code is correct** (units, directions, time
  steps, gap handling). It is used only in the tests.
- **Real data** means validation match **117093**, a 4-minute curated clip: 5,976 frames, 4096×1080 px, 25 fps,
  22 annotated players. Real data produces the **scientific results**.

The dataset is not in Git; it is large, gated and licensed. Every member downloads it locally. For this work you
downloaded, with your own Hugging Face account, only **validation** files:

- the GT boxes (`117093.txt`)
- the video (`117093.mp4`)
- the calibration files (`117093_keypoints.json`, `117093_homography.npy`, `117093_mapy.npy`)

They sit in the ignored `data/raw/` folder. The **held-out test matches (128057, 132831) were never touched**.
That is a project rule: final testing is done once by the lead, after everything is frozen.

---

## 3. W1 — Camera calibration and pitch mapping

### 3.1 The problem

The camera produces a **stitched panoramic image** with strong **lens (fisheye) distortion**: straight touchlines
look curved. To measure metres we need a function f(pixel) → (x, y) metres on the pitch.

### 3.2 Key concepts

| Concept | Plain explanation |
|---|---|
| **Homography** | A 3×3 matrix that maps one plane to another (pitch plane ↔ image). Valid only for an ideal pinhole camera: straight lines stay straight |
| **Fisheye model** | Lens model with radial distortion parameters (k1, k2) plus focal length and image centre (K). "Undistorting" a pixel removes the curvature |
| **Landmarks / keypoints** | 65 points whose pitch position (metres) and pixel position are both known: corners, penalty boxes, centre circle, touchline marks. Provided by the dataset authors |
| **Foot point** | The bottom-centre of a player's box. The feet touch the pitch, so this point lies on the pitch plane and can be mapped |
| **Leave-one-out (LOO) error** | Remove one landmark, refit the whole model without it, then measure how far the model places that landmark from its true position. Repeat for all 65. This estimates the error on points the model did **not** see |
| **Fold-free** | The mapping must never "fold over" (two different pixels mapping to the same metre position). Checked by verifying that the Jacobian sign is constant over the whole pitch region |

### 3.3 What was done

1. **Audit.** The project registry had no calibration (`calibration_dir: null`). The official SoccerTrack v2 code
   showed how the dataset authors calibrate: an OpenCV **fisheye** fit on the 65 landmarks, then a homography on
   the undistorted image.
2. **Reproduced the official camera.** The intrinsics file was not downloaded, so it was regenerated with the
   official settings. Proof that it is right:
   - the regenerated undistortion map is **byte-for-byte identical** to the released `117093_mapy.npy`;
   - the fit error (8.637 px) equals the value the authors documented (8.64 px).
3. **Pre-registered five candidates.** The candidates, the selection rule and the pass/fail gate were written
   into the config **before** the real run:

| ID | Method | Idea |
|---|---|---|
| C0 | raw homography | baseline: ignores the lens |
| C1 | official | fisheye + the homography released by the authors |
| C2 | fisheye + homography | homography fitted by least squares **in metres** |
| C3 / C4 | C2 + polynomial correction (degree 2 / 3) | a smooth, regularised correction of the residual errors caused by stitching |

4. **Selection rule:** among fold-free candidates, choose the lowest LOO median error; break ties by p90, then by
   fewer parameters.
5. **Gate:** LOO median ≤ 3 m and p90 ≤ 5 m. If the gate had failed, all metre and speed outputs would have been
   switched off, and the GUI would show only image-plane views.

### 3.4 Results

| Candidate | LOO median | LOO p90 | LOO max |
|---|---|---|---|
| C0 raw homography | 6.34 m | 10.30 m | 14.92 m |
| C1 official | 2.37 m | 7.33 m | 19.54 m |
| C2 fisheye + homography | 2.76 m | 4.38 m | 5.82 m |
| C3 + poly 2 | 1.90 m | 3.62 m | 5.30 m |
| **C4 + poly 3 (selected)** | **1.53 m** | **2.41 m** | **4.31 m** |

- **Gate passed**, so metric analytics are enabled.
- Figure `w1_calibration_overlay.png` shows the pitch lines drawn through C4 lying on the painted lines. The raw
  homography draws a straight near touchline where the real one is curved.
- **Pixel footprint:** one pixel covers about 1.5 cm of ground near the camera, about 22 cm on the far side
  (median 10 cm), and vertically even more on the far side. The same 1-pixel error therefore costs far more
  metres on the far side.
- **Pixels versus metres:** the official homography is better in **pixel** error, because it was fitted in pixels.
  C4 is better in **metre** error, because it was fitted in metres. Workload needs metres.
- **Orientation is measured, not assumed:** the code checks which touchline is higher in the image. Output frame:
  x to the right of the camera view, y towards the far touchline, origin at the centre spot.
- **Off-pitch rows:** 1.1 % of GT rows map just outside 105×68 m (players on a line plus calibration error).
  These rows are **removed and recorded with a reason**, never clipped onto the line.

### 3.5 Honest caveat

LOO on the landmarks is a **sensitivity estimate**, not an independent ground truth. All landmarks lie on painted
lines, and the candidates were compared on the same landmarks. Areas between lines (e.g. midfield away from the
centre circle) have no landmarks.

---

## 4. W2 — Trajectories and external workload

### 4.1 Concepts

| Term | Meaning here |
|---|---|
| **External load** | What the player *did* (distance, speed, accelerations), as opposed to internal load (heart rate, fatigue). Only external load is estimated. **No fatigue, injury or clinical claims** |
| **Segment** | A continuous piece of one player's trajectory. Gaps ≤ 2 frames are filled by linear interpolation (and flagged); longer gaps start a new segment. Movement is never invented across a long gap or an identity change |
| **Savitzky–Golay filter** | Smoothing that fits a small polynomial in a sliding window. It removes jitter while keeping real accelerations better than a plain moving average. Implemented in numpy (no scipy available) and tested against its mathematical definition |
| **Speed / acceleration** | Speed is the derivative of the smoothed position. Acceleration is the derivative of speed (speeding up / slowing down). Time is always `frame / 25`, never an assumed constant |
| **Speed bands** | < 5.5 m/s; **high-speed** 5.5–7 m/s; **sprint** ≥ 7 m/s (standard football thresholds) |
| **Accel / decel events** | Periods with acceleration ≥ +3 m/s² (or ≤ −3) lasting at least 0.5 s |
| **Heatmap (occupancy)** | Seconds spent in each 3×3 m cell of the pitch |

### 4.2 Important finding: the ground truth itself is noisy in metres

With the pre-registered smoothing (13 frames), the GT gave **impossible speeds**: the 90th percentile of player
peak speed was 20 m/s, the maximum 30 m/s. The world record is about 12.4 m/s, and elite footballers reach about
10 m/s. Looking at the video revealed two causes:

1. **Jitter.** Annotated boxes move by about 1.4 px between frames. On the far side that is up to about 0.4 m per
   pixel vertically, so pure annotation noise looks like running.
2. **Truncated boxes.** When a player is partly hidden, annotators sometimes shrink the box to the upper body.
   The "foot" point then jumps up. Example: player 22, frame 1952 → 1953, box height 38 → 18 px, an **8.6 m jump
   in 1/25 s**.

The camera does not move (phase correlation shows < 0.05 px of shift), so these are annotation effects, not
camera motion. A suspicious coordinated run (player 16, frames 2436–2481) was checked visually; it is a **real
sprint** (6.4 m/s), correctly annotated.

### 4.3 Policies added (declared, tested, counted in every run)

| Policy | What it does | Count in GT |
|---|---|---|
| Truncation flag | A box shorter than 0.7 × its usual height gets quality 0 and is not used | 62 rows |
| Teleport detector | Compares the median position of the 5 frames before and after; an implied speed > 12 m/s **splits** the segment. A first, naive per-frame version produced about 6,000 false breaks from jitter, so it was replaced by this robust version | 43 breaks |
| Short fragments | Pieces shorter than 13 frames are excluded (too short to differentiate) | 22 fragments |
| Smoothing rule | "Smallest tested window whose 90th-percentile player peak speed is ≤ 10.5 m/s" | selected 37 frames (1.5 s) |

**Important for discussion:** the 37-frame window was chosen **after** seeing the data (post-hoc). This is stated
openly. Distance converges: 595 → 583 → 577 m for windows 25 / 37 / 51, so the choice changes distance by only
about 2 %.

### 4.4 GT-derived workload (full clip, 238 s, 22 players)

- **Distance:** median 583 m (range 203–662). Median mean speed 2.52 m/s (≈ 151 m/min). That is high for a full
  match, but this is a curated 4 minutes of play.
- **Peak speed:** median 7.9 m/s. One player still reaches 12.75 m/s, a residual artefact.
- **Team totals:** high-speed 1,125 m, sprint 272 m, 20 acceleration and 25 deceleration events.
- **Two low-distance players (P2, P6)** stay in the penalty areas: they behave like goalkeepers (see their
  heatmaps).
- **Calibration sensitivity:** with the same boxes and a different mapping, per-player distance changes by at most
  about 2.6 % (C2), 6 % (C1) or 19 % (C0). Distance is much less sensitive to calibration than absolute position.
- **Acceleration-event counts are unstable:** they change a lot with the smoothing window. Present them with
  caution.

### 4.5 Comparing tracker output with ground truth (first 60 s = Member 3's window)

Every tracker run is projected with **the same mapping and the same policies** as GT. Boxes are matched to GT per
frame (IoU ≥ 0.5). There are two views:

- **Player view:** for each real player, the tracker boxes that cover them. A new segment starts whenever the
  tracker ID changes, so an ID switch never creates a fake jump.
- **System view:** every tracker track, as a naive system would report it, including false tracks.

| Run | Tracks | Rows mapped off the pitch | Team distance vs GT | Player distance error | Position error (median) |
|---|---|---|---|---|---|
| T0 baseline (Phase 2) | 240 | 15,900 (33 %) | **+1.7 %** | −2.6 % | 0.17 m |
| **T1b improved (Member 3)** | 119 | 6,973 | **+0.5 %** | −3.6 % | 0.17 m |
| T2 BoT-SORT | 237 | 15,883 | +1.7 % (142 m in false tracks) | −3.5 % | 0.17 m |

**What this means:**
1. **The pitch mapping acts as a false-positive filter.** A third of T0's boxes are off the pitch: spectators,
   staff and substitutes. This agrees with Member 4's finding that many confident false positives are unlabelled
   people.
2. **Better tracking gives better workload.** T1b's stricter track births halve the off-pitch boxes and bring team
   distance within 0.5 % of GT.
3. **Localisation is not the problem.** Matched boxes are 0.17 m from GT on the pitch, far smaller than the
   calibration error.
4. **Peak speed from tracker output is unreliable:** 18.6–25 m/s at fragment edges, versus a GT maximum of 7.7 m/s
   in the same 60 s. Never report tracker peak speed without these policies.
5. T3 (stitching) gives the same distance as T1b, because stitching only relabels IDs; it does not move boxes.

### 4.6 Controlled error simulation (labelled SIMULATED everywhere)

To answer *"how do detection and tracking errors affect workload?"* causally, **one error type at a time** was
injected into the GT boxes, and the pipeline was re-run.

| Injected error | Team distance (raw → smoothed) | Lesson |
|---|---|---|
| Jitter 1 / 2 / 4 px | +144 / +334 / +675 % → **+2.2 / +7.2 / +19 %** | Position noise is the dominant threat; smoothing is essential |
| Missed frames 5 % / 20 % | −1.6 / −8.4 % → −0.1 / −2.7 % | Gaps slightly **reduce** distance (never bridged) |
| Fragmentation every 10 s / 2 s | −0.5 / −2.4 % → −0.3 / −1.5 % | Small effect |
| ID swaps 2 / 10 per min | ≈ 0 % | Team totals unaffected, but **per-player** speeds spike (raw peak 93 m/s) |

---

## 5. W3 — The integrated application

`demos/phase3/app.py` is started with
`python demos/phase3/member5.py serve --run <run> --upstream <bundle>`, then open `http://127.0.0.1:8770`.

| View | Content |
|---|---|
| Video + tactical board | Video frame with GT / T0 / T1b boxes and a 2-D pitch with player dots and 3-s trails. **One slider drives both**: frame 25 ↔ 1.00 s (tested). A play button animates them. Off-pitch boxes are counted, not drawn |
| Player analytics | Pick a player: speed curve (hover for values), heatmap, workload row, and how each tracker saw that player |
| Result tables | W1 candidates, smoothing rule, tracker-vs-GT table, simulation (labelled) |
| Figures | All run figures with captions |
| Other members | Member 4 XAI heatmaps, error galleries and PR curves; Member 3 tracking figures; missing items marked "not available" |
| Provenance | Run ID, Git commit, 44/44 files verified, demo video link |

**Safety rules:**
- The app never imports a detector or tracker and never runs inference.
- At start-up it checks the SHA-256 of every file and refuses to serve a changed file (tested by tampering).
- It blocks path traversal.
- Missing artifacts are shown as missing, never replaced with fake data.
- The historical GUIs are left untouched.

**Evidence:** six screenshots in `w3/screenshots/` and a 30-second demo video (`w3/demo_tactical_sync.mp4`,
video above a synchronised tactical board, 25 fps).

---

## 6. Tests

`tests/phase3/test_member5.py` has **31 tests, all passing**, covering:

- **Mapping**
  - the shared example cases (projection, constant velocity, gap, invalid projection, synchronisation)
  - a synthetic fisheye camera with a known answer: the code recovers positions to < 5 cm
  - orientation detection on a flipped image
  - missing calibration reported as a blocker
  - border and truncation quality flags
- **Workload**
  - interpolation versus splitting
  - identities never merged
  - teleport detected but jitter not
  - short fragments excluded
  - Savitzky–Golay checked against its definition
  - speed bands and events
  - heatmap time weighting
- **Comparison**
  - matching, player view, pairing
  - simulation functions
- **GUI**
  - synchronisation, API, refusal of tampered files, path traversal, real HTTP server
- **Command line**
  - refuses `--split test`, refuses `--split train`, never overwrites a run
- **Historical criteria**
  - the three skipped acceptance criteria of `tests/test_pitch_workload.py`

The **whole shared suite** gives 90 passed and 10 failed. None of the failures is a Member 5 bug:

- 4 failures come from Windows line-ending conversion of byte fixtures; Member 1 already reported this.
- 1 failure (`test_syntax`) is caused by Member 1's demo file containing a character that cannot be decoded with
  the Windows code page.
- 5 failures are "scaffold" tests that expect scripts to still be unimplemented and notebooks unexecuted. They
  fail for every member who finished; Members 1, 3 and 4 reported the same.

---

## 7. Limitations (say these before you are asked)

1. **One validation clip** of 4 minutes. The mapping and the smoothing were chosen on it, so there is no claim of
   generalisation.
2. **LOO landmark error** is not an independent position truth.
3. **Smoothing was chosen post-hoc**, after the pre-registered value failed; one player still peaks at 12.75 m/s.
4. **GT boxes are annotations**, not GPS: "GT-derived" workload is a reference, not truth.
5. **Acceleration counts** and **tracker peak speeds** are fragile.
6. **Greedy matching** (not Hungarian) was used for the paired comparison; they differ only when boxes overlap.
7. **Missing upstream:** D-final + T1b tracks, Member 1/2 detection tables.
8. **External load only**: no physiological, fatigue or medical conclusions.

---

## 8. Questions the instructors may ask — with short answers

**Why not just one homography?**
The image is fisheye-distorted and stitched: lines are curved, and a homography cannot curve them. The data shows
it: 6.3 m LOO error versus 1.5 m.

**Why trust your mapping?**
1. The camera model reproduces the dataset authors' undistortion map byte for byte.
2. LOO error was measured on all 65 landmarks.
3. The mapping is fold-free over the whole pitch.
4. The pitch lines drawn through it land on the painted lines.

**Isn't a cubic polynomial overfitting?**
It is regularised (ridge), it is evaluated by leave-one-out (not in-sample), it is checked fold-free, and it was
chosen by a rule fixed beforehand. The risk remains between lines without landmarks; that is stated as a
limitation.

**Why did you change the smoothing window?**
The pre-registered window produced physically impossible speeds. Investigation found annotation jitter and
truncated boxes. A transparent rule was declared, and the smallest window passing it was used. Both windows are
reported, and distance changes by about 2 %.

**Is ground truth really "truth"?**
No. It is human annotation; Section 4.2 shows its errors. That is why the comparison is called "GT-derived", and
why the same mapping and policies are applied to GT and to predictions.

**How do tracking errors affect workload?**
- Measured: the T1b improvement cut team-distance error from +1.7 % to +0.5 % and halved off-pitch false boxes.
- Simulated: jitter hurts most; gaps and fragmentation slightly lower distance; identity swaps barely change team
  totals but spike per-player speeds.

**Why is the pitch mapping useful beyond metres?**
Off-pitch projection removed a third of the baseline false boxes: spectators and staff that the detector found.

**Could this measure fatigue?**
No. Only external load (movement) is measured. Fatigue needs internal measures (heart rate, lactate) and labels
that do not exist here.

**Did you use the test set?**
No. Only validation match 117093. The test matches were never downloaded or opened; final testing is the lead's
frozen-protocol step.

**What would you do next?**
1. Run the D-final + T1b comparison once Member 2's `win60s` detections exist.
2. Add independent position checks, e.g. aligning the raw tracking XML the dataset provides.
3. Model foot points from box height to reduce far-side noise.
4. Repeat on a second validation match.

---

## 9. Where everything is

| What | Where |
|---|---|
| Mapping code | `src/soccertrack/pitch.py` |
| Workload, comparison and simulation code | `src/soccertrack/workload.py` |
| Experiment runner | `scripts/phase3/run_workload.py` |
| Config (pre-registered choices) | `configs/phase3/workload.yaml` |
| GUI | `demos/phase3/app.py`; launcher `demos/phase3/member5.py` |
| Tests | `tests/phase3/test_member5.py` |
| Notebook (executed) | `notebooks/phase3/member_5.ipynb` |
| Final run (not in Git) | `outputs/phase3/member5/m5_val_117093_20261219_04/`: `figures/`, `tables/`, `w1/`, `w2/`, `w3/`, `manifest.json`, `results.json` |
| Other members' evidence bundle (not in Git) | `outputs/phase3/member5/upstream_20261219_01/` |
| Formal handoff | [MEMBER_5_HANDOFF.md](MEMBER_5_HANDOFF.md) |

**Commands:**

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
.venv/Scripts/python.exe -m pytest tests/phase3/test_member5.py -q -p no:cacheprovider
.venv/Scripts/python.exe demos/phase3/member5.py summary --run outputs/phase3/member5/m5_val_117093_20261219_04
.venv/Scripts/python.exe demos/phase3/member5.py serve --run outputs/phase3/member5/m5_val_117093_20261219_04 --upstream outputs/phase3/member5/upstream_20261219_01
```

---

## 10. Glossary

| Term | Meaning |
|---|---|
| AP / HOTA / IDF1 | Detection and tracking quality scores (Members 1–4) |
| eval10 / win60s | Every 10th frame (598 frames), and the first 60 s at full rate (1,500 frames) |
| T0 / T1b | Baseline ByteTrack / Member 3's selected tracker (stricter track births) |
| D0 / D1 / D4 | Pretrained / fine-tuned / inference-optimised detector |
| IoU | Overlap between two boxes (intersection ÷ union) |
| p90 | 90th percentile: 90 % of values are below it |
| Pre-registered | Decided and written down before running the real experiment |
| Post-hoc | Decided after seeing the results; allowed only when stated openly |
| SHA-256 | A file fingerprint; if one byte changes, the hash changes |
