# Shared contracts — Phase 3 extension 1.0

Canonical behavior: src/soccertrack/contracts.py and docs/team/SHARED_CONTRACTS.md. Phase 3 reexports
those validators/readers/writers rather than changing schema 1.0. Integer columns are int64, geometry
and scores float64 in memory. CSV header and column order are exact; no index or additional columns.

Detection: `frame,x,y,w,h,score`; zero-based frame; original-frame top-left xywh pixels; x/y >=0,
w/h >1 (not merely >0); clip xyxy to image bounds before converting back. Reject degenerate/nonfinite
boxes. Score in [0,1]; source floor .05, reporting threshold .50 baseline. Writer sorts frame then score
descending and writes geometry 2 decimals, score 4. Rounding is validated; image tolerance .006 pixels.
Empty frames have no rows, never invented boxes. Declare all processed frame indices in coverage and
canonical `.meta.json` frames {start,stop,stride}, image size/fps/floor/threshold/config/git/runtime.
Sparse detection coverage is allowed; inference evidence must show frames with zero detections too.

Track: `frame,track_id,x,y,w,h,score`; positive int64 IDs scoped to a match and run, not universal player
identity; unique frame/ID; ordered frame,ID. Reset state per sequence. Every consecutive frame gets
an update, including empty detections. Never prefilter to reporting .50 before ByteTrack. Declare
observed detection versus Kalman-predicted box policy; baseline output_box=detection only exports
associated observations. Any future predicted/interpolated rows need separate sidecar flags and
explicit evaluator policy. Preserve canonical TrackEval export via soccertrack.evaluate only.

PitchTrack: `frame,track_id,x_m,y_m,quality`; metre float64 coordinates, int64 frame/ID/quality;
quality in {0,1}. Existing canonical bounds [-52.5,52.5] and [-34,34] imply centred 105x68 m pitch.
New plotting convention x right, y up in a declared diagram; verify source calibration orientation,
never assume image axes. Timestamp t=frame/fps seconds relative to clip start. Use bottom-centre feet;
record calibration ID, landmark errors, camera geometry and transformation. Omit nonfinite or
out-of-pitch projections and retain rejection reasons in sidecars: canonical format forbids NaNs and
coordinates beyond bounds even at quality0. Do not clip invalid positions into apparently valid movement.
Missing rows remain gaps; record interpolation frames, smoothing method/window and identity breaks
separately. Different pitch dimensions need a lead-reviewed canonical extension.

Additional data belongs in sidecars keyed by stable run/match/frame/track or detection row identity,
never extra canonical CSV columns. A Phase 3 experiment manifest supplements canonical run metadata.
New model/tracker identifiers require lead review because canonical vocabularies are closed.

Model manifest exact required fields are MODEL_FIELDS in phase3/contracts.py: identifier, architecture,
checkpoint relative path/hash, initial provenance, train split/data manifest, player mapping, training
config/image size/augmentation, best epoch, selection metric, validation results, environment, full Git
revision and reproduction commands. Distinguish tile validation from official full-frame AP. Store
immutable training/data/config documents alongside, with their hashes in the experiment manifest.

Experiment manifest exact fields are EXPERIMENT_FIELDS: run/experiment/owner, split/matches,
frameset and actual sorted unique frame indices, model/tracker IDs, config/input/output SHA-256 maps,
runtime scope, seeds, environment, scientific status, full Git revision, reproduction commands.
Current validator only permits active train/val or synthetic; it cannot authorize test execution.
A future lead-reviewed frozen-test runner must enforce approval and verify a freeze manifest before
touching any test path; toggling a YAML boolean is insufficient. No such runner is implemented here.
Configuration hashing uses canonical sorted compact JSON; it is distinct from the Phase 2 four-file hash.
Store both when adapting historical evaluators, never relabel one as the other.

Examples: tests/phase3/fixtures/{detections.csv,tracks.csv,pitch_tracks.csv,coverage.json,
pitch_metadata.json,model_manifest.json,experiment_manifest.json,registry.json}. All are synthetic.
Tests verify canonical compatibility and handoff rejection. No scientific metrics are supplied.
