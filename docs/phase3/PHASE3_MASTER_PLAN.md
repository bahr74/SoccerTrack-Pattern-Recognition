# Master plan

The shortest credible submission is one genuine transfer-learning experiment, its matched full-frame
baseline comparison, validated tracking, detection-specific explainability, honest error analysis,
reproducibility and integrated deliverables. Negative improvement results must be reported honestly.

| Member | Branch suffix after feature/phase3- | Independent starting input | Final handoff |
|---|---|---|---|
| 1 | yolo-training | approved train/val and local pretrained weights | checkpoint + model manifest |
| 2 | detector-optimization | Phase 2 detector and cached val detections | Detection tables + coverage |
| 3 | advanced-tracking | Phase 2 cached detections, contiguous win60s | Track tables + identity evidence |
| 4 | evaluation-xai | accepted baseline metrics and evaluator fixtures | metrics, explanations, freeze workflow |
| 5 | football-analytics | synthetic paths, approved val GT, existing tracks | projection/workload + cached GUI |

Proposed coordination times, Cairo (not appointments or claims of agreement):
17 Dec 18:00 architecture review/merge and shared base published; 17 Dec 22:00 member smoke/contracts;
18 Dec 12:00 first model/detection/track and independent XAI/calibration handoffs;
18 Dec 18:00 integrated validation and selection; 18 Dec 21:00 configuration freeze and lead review;
19 Dec 09:00 explicitly approved held-out runs if ready; 19 Dec 13:00 report/notebook/GUI;
19 Dec 16:00 final manual acceptance. Confirm the actual submission cutoff with the course;
these are internal targets and must move if architecture approval occurs later.

GPU lease: Member 1 reserves training after a successful small smoke; Member 2 queues bounded inference
afterward. Member 4 XAI uses a short booked slot; Member 3 cached association and Member 5 analytics
prefer CPU. Record contention and warmup; do not compare overlapping runtime measurements.

P0 before P1/P2. If no training capacity, document blocker and prioritize a real detector optimization
experiment; transfer learning remains pending if required by the course. If optional trackers/ReID/WBF
are unavailable, retain the validated reference. Invalid calibration requires image-plane fallback,
with metre workload explicitly pending. Missing authorized test evidence remains a submission gap.
