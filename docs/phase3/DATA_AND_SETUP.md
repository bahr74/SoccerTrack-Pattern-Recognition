# Data and portable setup

Authoritative split: configs/project.yaml. Active train: 118575,118576,118577,118578,128058;
val: 117093; held-out:128057,132831. Optional train 117092 and optional val 132877 remain disabled.
Never change match membership or divide adjacent frames from one match across splits. Each generated
tile inherits its match split and unique `(match,frame,tile_origin)` identity. Keep source datasets read-only.

Existing ignored configs/data_sources.yaml lists train/val paths and local pretrained weights, but paths
were not assumed accessible on other machines. No held-out files were inspected, decoded, sampled,
enumerated or hashed. Registry declarations are metadata, not authorization to access test bytes.
Train/val availability on each member machine must be checked before that member's authorized experiment.

On Windows choose e.g. `C:/SoccerTrackData` and `C:/SoccerTrackArtifacts`, or equivalent local roots.
Copy configs/data_sources.example.yaml manually to ignored configs/data_sources.yaml and replace
train/val/weight placeholders only; omit test entries during development. Do not enable optional matches.
Configure read_only_roots. Keep derived datasets under outputs/phase3/member1/run_id/datasets.
For a dedicated transfer registry set `$env:SOCCERTRACK_ARTIFACT_ROOT = 'C:/SoccerTrackArtifacts'`.
Copy verified metadata to ignored configs/phase3/artifacts.local.json; relative paths refer to that root.

Use approved Python >=3.12,<3.13 and inspect requirements.txt against your environment. No automatic
pip install, package changes, dataset downloads, model downloads, or downloader dry-runs are authorized.
Missing requirements are blockers for separate approval. Use `$env:PYTHONPATH = (Resolve-Path src).Path`
and `.venv/Scripts/python.exe -m pytest tests/phase3 -q -p no:cacheprovider` when that environment exists.

MOT labels describe players; other visible people can be unannotated, yielding person-detector false
positives. No physiological fatigue labels, clinical outcomes, or verified visibility labels are established.
Crowding/overlap are declared proxies. Clinical relevance is discussion of movement monitoring and its
limitations, never diagnostic validation.
