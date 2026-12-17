# Confirmed historical Phase 2 baseline

Source: outputs/phase2_final/phase2_20261125_01/FINAL_SCIENTIFIC_RESULTS.md and accepted_results.json.
Snapshot configuration: that run's configurations/{project,evaluation,scratch,yolo}.yaml;
canonical normalized config SHA fe6d0d1d27d3782467090a49543cab3fe32fa48cc9d3b24b119c04e80e261874.
Accepted selected tracker override: selected_tracker_settings.json (high/new .4, low .1, buffer 30,
match cost ceiling .8, fuse_score true, detection output). Historical YAML alone is insufficient for T0.

YOLO: COCO-pretrained YOLOv8n, no local training; tiles 1280x1080, overlap 128, imgsz 1280,
global NMS .50, source floor .05, reporting .50, pitch filter off. Initial weights provenance:
outputs/member2_scientific/runs/member2_validation_20261125/manifest.json weights_sha256
f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36.
Registry key yolov8n_coco resolves the local path. Hash is manifest-derived, not rehashed during setup.
Accepted model_references.json covers historical scratch weights, not the YOLO checkpoint.

E3 117093, eval10, 598 frames; P/R/F1 at reporting threshold .50, AP definitions canonical:

| Method | Precision | Recall | F1 | AP50 | AP50:95 |
|---|---|---|---|---|---|
| Rules | .7554 | .4470 | .5617 | .5104 | .2344 |
| HOG/SVM | .8543 | .6063 | .7093 | .6248 | .3020 |
| CNN | .7477 | .6894 | .7174 | .6327 | .2888 |
| YOLOv8n | .7886 | .8458 | .8162 | .7739 | .5552 |

| E4, 1500 consecutive win60s frames | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|
| CNN + IoU | .2551 | .2680 | .4058 | 465 |
| YOLO + conservative ByteTrack | .4321 | .4327 | .3255 | 172 |

These match the supplied reference and are validation-only. No new evaluation was run during setup.
Earlier provisional Member 2 handoff says official evaluation blocked; later accepted final integration
supersedes that status. Old configs/roadmap may reference different tiling/tracker settings; retain
their provenance rather than silently replacing historical evidence. E1/E2 remain in accepted source
context and report; no scratch retraining is planned. HOG reference API failure remains unresolved.
