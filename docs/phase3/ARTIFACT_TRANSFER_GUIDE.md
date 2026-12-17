# Artifact transfer

Git carries source/config/docs, synthetic fixtures and lightweight manifests. Existing ignores exclude
outputs/, data/, models (*.pt/*.pth/*.onnx/*.ckpt), videos, npz/npy/joblib. Do not force-add large bytes.
New local registry files are ignored by configs/phase3/.gitignore. Never commit private absolute paths.

1. Owner creates a fresh immutable run directory and validates canonical tables plus sidecars.
2. Package model/prediction/track/calibration artifacts and metadata using an agreed shared folder,
   Drive link or removable media. This task does not send messages or upload artifacts.
3. Supply SHA-256 per file, byte size, relative layout, class mapping, configs, environment, full code
   revision and reproduction commands. Member 1 supplies model manifest to Member 2; Member 2 Detection
   and complete frame coverage to Member 3/4; Member 3 Track table to Member 4/5; Member 4 metrics/XAI
   and Member 5 analytics to lead. Record lead acceptance and provenance lineage.
4. Recipient places files in a dedicated local artifact root (never dataset root), records relative path
   and expected sha256 in ignored configs/phase3/artifacts.local.json, then calls resolve_artifact.
   This validates containment/existence/hash offline. Read JSON yourself and pass the registry mapping;
   no magic drive mapping or automatic retrieval exists. See tests/phase3/fixtures/registry.json.
5. Verify producer manifest, coverage, configs and input lineage before loading model or publishing results.
   If missing/corrupt/incompatible: stop that experiment, request exact handoff from owner, use explicitly
   labelled baseline caches for independent development. Never download substitutes or relabel results.

Example PowerShell for an explicitly approved local checkpoint only:
`Get-FileHash -Algorithm SHA256 -LiteralPath C:/SoccerTrackArtifacts/member1/run/checkpoint.pt`.
Never point hash tools or registry resolution at held-out data during development. Synthetic example
model artifact is text, deliberately not a runnable network. Historical cache IDs need the accepted
run's canonical metadata, not just an arbitrary CSV filename.
