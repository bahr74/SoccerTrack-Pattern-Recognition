# Member 4 figures (lightweight copies)

Copies of the PNGs generated under the git-ignored `outputs/phase3/member4/`, kept in Git only so reviewers can see them in the PR.
All real figures are for validation match 117093 (a 4-minute clip), `eval10` = 598 frames. Regenerate with the commands in
`../MEMBER_4_HANDOFF.md` section 7. `synthetic_toy_detector_tp.png` is a mechanism demo on a toy detector, not YOLO evidence.

| File | Content |
|---|---|
| `D0_vs_D1_member1_pr_curves.png`, `_metric_bars.png`, `_recall_by_size.png` | certified D0 vs D1 comparison |
| `D1_epoch18_error_gallery.png`, `D4_imgsz960_error_gallery.png` | TP / FP / missed-GT galleries (3 each) |
| `strata_recall_by_size_region.png` | recall by player size and image region, D1 and D4 |
| `xai_case*_{tp,fp,fn}_f*.png` | occlusion-sensitivity explanations of the fine-tuned model (single-pass crop model) |

New path requested from the lead as integration request **M4-01** (not on the original ownership list).
