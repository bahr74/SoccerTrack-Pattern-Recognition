# Manual Git workflow — commands prepared, never executed by setup agent

Run from repository root in PowerShell. Review CHANGED_FILES.md and staging_inventory.json first.
Never stage the historical Member 1 notebook. Avoid broad git add . / -A. No automatic merges/pushes.

```powershell
git branch --show-current
git status --short
git diff --stat
git diff -- docs/phase3/README.md notebooks/phase3_final.ipynb
git diff --check
$inventory = Get-Content docs/phase3/staging_inventory.json -Raw | ConvertFrom-Json
foreach ($file in $inventory.paths) { git add -- $file }
git diff --cached --stat
git diff --cached --name-only
git commit -m "Prepare five-member Phase 3 architecture and contracts"
git push -u origin setup/phase3-architecture
gh pr create --base main --head setup/phase3-architecture --title "Prepare Phase 3 architecture and team setup" --body-file docs/phase3/ARCHITECTURE_PR_BODY.md
```

After architecture review and manual PR merge, synchronize and publish integration branch:

```powershell
git switch main
git pull --ff-only origin main
$architectureSha = git rev-parse HEAD
Write-Output $architectureSha
git switch -c feature/phase3-integration $architectureSha
git push -u origin feature/phase3-integration
```

Publish that full architectureSha to all five members. Preserve the unrelated normalization change;
never restore/stash it automatically. If a branch switch would overwrite it, stop for lead handling.
Members clone/update their own working copy, substitute the published SHA, and choose ONE branch:

```powershell
git fetch origin
$architectureSha = 'REPLACE_WITH_FULL_APPROVED_ARCHITECTURE_SHA'
git switch -c feature/phase3-yolo-training $architectureSha
# Other exact branch names (choose your assignment instead):
# feature/phase3-detector-optimization
# feature/phase3-advanced-tracking
# feature/phase3-evaluation-xai
# feature/phase3-football-analytics
```

Stage each owned file explicitly after review; then manually commit/push the chosen branch. To create
the member PR after its actual handoff exists (replace N and branch with assigned values):

```powershell
git diff --check
git diff --cached --name-only
git commit -m "Implement assigned Phase 3 tasks with validation evidence"
git push -u origin HEAD
gh pr create --base feature/phase3-integration --head feature/phase3-yolo-training --title "Phase 3 Member 1 handoff" --body-file docs/phase3/members/MEMBER_1_HANDOFF.md
```

Lead review for each PR, replacing 123 with actual number; merge only accepted PRs:

```powershell
gh pr view 123
gh pr diff 123
gh pr checks 123
gh pr merge 123 --merge
git switch feature/phase3-integration
git pull --ff-only origin feature/phase3-integration
```

Resolve shared-file conflicts through lead review; never checkout/restore whole member trees over
another implementation. Each member supplies exact paths plus integration requests and artifacts.
Local gh availability/authentication were not verified; use repository PR UI if unavailable.

After final validation, approved frozen evaluation and manual acceptance, prepare release PR using a
newly created lead-owned docs/phase3/FINAL_ACCEPTANCE.md with real results, then manually run:

```powershell
git push origin feature/phase3-integration
gh pr create --base main --head feature/phase3-integration --title "Phase 3 final validated submission" --body-file docs/phase3/FINAL_ACCEPTANCE.md
# After review and merge:
git switch main
git pull --ff-only origin main
git tag -a phase3-submission-2026-12-19 -m "Manually accepted Phase 3 submission"
git push origin phase3-submission-2026-12-19
```

FINAL_ACCEPTANCE.md is intentionally a future artifact; do not create a false acceptance during setup.
