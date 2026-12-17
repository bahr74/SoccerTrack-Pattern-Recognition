# Verification report — 17 December 2026

**READY WITH DOCUMENTED SETUP LIMITATIONS.** Architecture is prepared; scientific implementations,
experiments, executed member notebooks, final GUI and held-out evaluation remain pending.

## Tests actually executed

Final successful command, approved existing environment, from repository root:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
.venv/Scripts/python.exe -B -m pytest tests/phase3 tests/test_contracts.py tests/test_split.py -q -p no:cacheprovider --basetemp tmp/phase3_setup/pytest_acceptance
```

**140 passed in 3.89s**. The suite includes Phase 3 synthetic tests and existing canonical contract/split
regressions only. It does not run real data, GPU inference, training, full evaluation or downloader tests.
Phase 3 CLI subprocesses exercise --help, explicit NotImplementedError and test-split rejection before
any file read. Safe import test imports all Phase 3 modules without torch/ultralytics/cv2. AST syntax,
seven YAML configs, six unexecuted notebook scaffolds, exact ownership, Markdown links, experiment IDs/
frames, canonical CSV/meta serialization, invalid handoffs, artifact containment/hash mismatch and empty
frame coverage are checked. Temporary files are synthetic and workspace-local.

Earlier Phase 3-only pass:58 tests. A combined run initially failed collection because both old/new test
files had basename test_contracts.py; adding the isolated tests/phase3 package resolved it. A subsequent
139-test run passed; the final 140 includes the added safe-import check. These are superseded by the final
result above; no hidden scientific failure was removed. The full historical suite was not run.

Historical evidence only (not rerun here): accepted Phase 2 FINAL_VALIDATION_AND_TESTS.md records
343 passed,1 failed,5 skipped,17 deselected in23.56s; the known failure is the unavailable OpenCV
HOG reference API. Its implementation/assertion/test remain unchanged. No claim of a full regression pass.

## Preservation and authorization

HEAD/main/cached origin/main remain16a5c82; no remote fetch or Git write commands executed. No merge
in progress. Original index SHA-256 `2ff5de1bedca84fb4113aa6c4d0e79b1fbc08ae5feecb56453f8de2bf0add3ff` is unchanged. Of163 initial tracked files,161 retain
identical bytes. Only docs/phase3/README.md and notebooks/phase3_final.ipynb were intentionally updated.
The existing Member 1 notebook was neither staged, restored nor rewritten and its normalized content
matches HEAD. All historical source behavior is unchanged by byte comparison (preservation.json).
No writes targeted ignored historical outputs or external datasets; no expensive full hash sweep was done.

No held-out files were accessed, sampled, decoded, annotation-inspected or hashed. Only configured split
IDs were read. No download script (including dry-run) was invoked; no network download, package change,
model allocation/training, full inference or real evaluation took place. Package metadata/GPU capability
inventory and explicit approved train/val/weight path-existence checks were read-only.

## Remaining limitations and manual gate

Calibration directories are null in the active registry; metric analytics require verified camera geometry
and calibration. Lead-machine 4GiB GPU capacity does not establish training-batch fit. Other members need
approved environments and local data/artifact registries. Optional models/ReID/third-party extensions need
separate approval when unavailable. Historical HOG parity remains unresolved. Architecture review/merge,
all real science, final test authorization/freeze and final submission acceptance are pending.

Complete allowlist:CHANGED_FILES.md and staging_inventory.json (108 files). Manual Git/PR commands:
GIT_WORKFLOW.md. Final read-only verification passed: `git diff --check` returned no whitespace errors; all 108 intended
paths exist and match exactly the 106 new untracked files plus two updated Phase 3 placeholders.
All 11 local Markdown links resolve; JSON/notebook/YAML/Python files parse; five branch/prompt/test/notebook
assignments are consistent; historical byte hashes, normalized Member 1 notebook and original index hash
remain unchanged. Future output/report/test paths are explicitly documented as planned. Git emitted only
line-ending notices and an inaccessible user-level ignore-file warning; these did not block verification.
