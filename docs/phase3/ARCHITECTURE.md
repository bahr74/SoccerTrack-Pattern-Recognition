# Architecture

```mermaid
flowchart LR
  V[Sequential video frames] --> T[Native overlapping tiles]
  T --> Y[YOLO: pretrained or fine-tuned]
  Y --> C[Restore original coordinates]
  C --> F[Global NMS or optional WBF/TTA]
  F --> D[Canonical Detection + coverage]
  D --> R[Selected tracker: consecutive updates]
  R --> K[Canonical Track + provenance]
  K --> P[Verified pitch projection]
  P --> W[Trajectory and external workload]
  D --> E[Canonical E3 evaluation and XAI]
  K --> E
  W --> G[Cached integrated GUI / tactical board]
  E --> G
```

Reuse `soccertrack.data_io` sequential decoding and MOT cleaning, `detector_yolo.make_tiles`,
`tile_to_frame`, `merge_tile_detections`, `YoloTiledDetector`, `tracker_bytetrack.track_sequence`,
`tracker_iou`, `evaluate`, `metrics`, `contracts`, `visualize`, `config` and `split`.
Read their actual signatures before adapting them. Phase 3 modules establish interfaces, not copies
of those implementations. Historical detector `finetune` is a placeholder; new training belongs here.

Member 5 composes the existing `demos/member1/app.py` architecture and cache provider in a separate
Phase 3 app. Existing Phase 2 launcher, endpoints and static assets remain untouched. Shared endpoint
changes require a lead-owned integration request. New UI exposes experiment provenance and cache state;
no repeated inference on view changes. Unavailable calibration disables metre metrics.

Configuration has separate training, detector, ensemble, tracking, evaluation, workload and shared project
ownership. Scientific outputs use `outputs/phase3/memberN/run_id/{models,datasets,predictions,metrics,
figures,videos,notebooks,manifests}` as needed; no empty output tree is committed. Inputs are immutable.
A model manifest selects architecture/class mapping; Phase 3 identifiers live in manifests. Historical
canonical closed identifier vocabularies must not be edited independently. New IDs require a lead-reviewed
adapter/extension and regression checks before evaluator publication; never mislabel an ensemble as COCO.
