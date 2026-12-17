# Start here

1. Wait for the architecture PR to be approved and merged. The lead publishes the full architecture
   commit SHA and `feature/phase3-integration`. Every member branches from that same SHA.
2. Read README.md, DATA_AND_SETUP.md, SHARED_CONTRACTS.md, EXPERIMENT_PROTOCOL.md and FILE_OWNERSHIP.md
   in this folder. Read your exact assignment and copy your prompt from `prompts/` into a new Codex session.
3. Follow [manual Git commands](GIT_WORKFLOW.md). Stop on substantive unrelated edits or wrong branch.
   Preserve the historical Member 1 notebook normalization change; never include it in staging.
4. Use Python 3.12 and an approved environment. Set `$env:PYTHONPATH = (Resolve-Path src).Path`.
   Run `.venv/Scripts/python.exe -m pytest tests/phase3 -q -p no:cacheprovider`.
   If dependencies are missing, report them; installation/download needs separate approval.
5. Configure ignored local dataset paths from `configs/data_sources.example.yaml`, using only train/val.
   Obtain approved weights/caches from owners and verify hashes via the artifact-transfer guide.
   Never invoke `scripts/download_test_matches.py`, including dry-run. Never inspect test data.
6. Begin with the independent starting input in your assignment. Implement P0, run meaningful synthetic
   tests, then authorized train/validation experiments. Create real figures, an executed member notebook,
   immutable manifests and a scientific handoff. Report blockers instead of fabricated success.
7. Share large artifacts outside Git with hashes. Review exact file changes, manually stage only owned
   files, commit/push when you choose, and submit a PR to `feature/phase3-integration`.

Output root: `outputs/phase3/memberN/<unique_run_id>/`. Never reuse a historical destination.
Setup scripts currently fail explicitly: implementation is the member's first task.
