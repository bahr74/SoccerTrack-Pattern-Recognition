# Repository readiness audit — 17 December 2026

Branch `setup/phase3-architecture`; HEAD, local main and cached origin/main:
`16a5c824205e56043f82ac1f3365d27d53d20a65` (merge PR #7). No fetch was performed, so this verifies
local tracking references, not a fresh remote server state. Index initially empty; no merge in progress.
No applicable AGENTS.md was found in the workspace. Initial working-tree entry was only
`demos/member1/notebooks/member1_scratch_pipeline_experiments.ipynb`; normalized HEAD and working
content are identical. Its bytes must remain unchanged throughout setup.

Present: notebooks/phase2_submission.ipynb, its builder, phase2_baseline.ipynb; scratch and tiled YOLO
detectors; IoU and ByteTrack; contracts/evaluate/metrics/visualize; demos/phase2/launch.py delegating to
demos/member1/app.py; docs/phase2/report/phase2_report.md and PROJECT_OVERVIEW.md.
Existing phase3_final notebook and docs/phase3 README contained the superseded four-member plan;
these two Phase 3 placeholders are updated. Existing explain/pitch/workload APIs were inspected.

Accepted local run: `outputs/phase2_final/phase2_20261125_01`, selected by latest.json. Inspected only
accepted scientific JSON/Markdown and approved registry/configuration, not dataset video or test labels.
Phase 2 E3/E4 values match the supplied prompt. Earlier Member 2 handoff said official metrics were
blocked; the later accepted final integration supersedes that historical status. Preserve both records.
Accepted tracker is conservative (high/new .4); configs/yolo.yaml still holds starting .25 thresholds.
Use selected_tracker_settings.json for T0, never silently substitute YAML defaults.

Local weight key yolov8n_coco resolves through ignored configs/data_sources.yaml. Accepted Member 2
provenance records SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.
No checkpoint or dataset was loaded or rehashed during setup. Original registry paths are machine-local
F: paths; teammates must configure their own roots. Calibration directories are null in the active registry.

Default system Python lacks numpy. Use existing `.venv/Scripts/python.exe`: Python 3.12.10;
numpy 2.5.4, pandas 3.1.1, pytest 9.1.1, PyYAML 6.0.3, scipy 1.18.1, torch 2.9.1+cu126,
torchvision 0.24.1+cu126, ultralytics 8.4.182, OpenCV 5.0.0.93. CUDA 12.6 reports available.
NVIDIA GeForce GTX 1650 Ti, 4096 MiB, driver 576.83; no model allocation/training-fit claim.
Workspace volume approximately 307.8 GB free at audit. No package installation occurred.
Unresolved OpenCV HOGDescriptor reference limitation remains untouched; see demos/member1/HOG_REFERENCE_ISSUE.md.

Additional approved-path checks: all five active training MOT/video paths, validation117093 MOT/video,
and the local yolov8n_coco checkpoint exist. These were existence checks only, not data decoding or
checkpoint loading. Installed TrackEval1.3.0, lap0.5.13, scikit-learn1.9.1, matplotlib3.11.2,
ipykernel7.4.0 and nbconvert7.17.2 were inventoried through package metadata. Team machines remain unverified.
Accepted configuration snapshots for project/yolo/evaluation parse identically to current historical YAML.
