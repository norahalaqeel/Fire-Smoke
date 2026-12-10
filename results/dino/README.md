# Grounding DINO milestone validation results

Complete saved inference on 3,099 D-Fire validation images. This is validation, not final test evaluation.

## Reproduce

Python 3 standard library only:

    python evaluate_dino.py DINO_validation_review.zip --out results

Use the original uploaded archive (it may have `(1)` in its filename). No GPU, training or model download is needed. Source SHA-256 is in metrics.json.

## Evaluation policy

D-Fire IDs: 0 = smoke, 1 = fire. Convert normalized YOLO center/width/height to pixel xyxy using each image's saved dimensions. Match same-class boxes in descending IoU, one-to-one, at IoU >= 0.50. No NMS and no threshold retuning. Inference used box/text thresholds 0.25 and prompt `fire. smoke.`.

The export has 5,385 smoke boxes, 1,860 fire boxes and 552 ambiguous `fire smoke` boxes on 443 images. Exact-label diagnostic evaluation rejects those 552 boxes rather than guessing a class. This postprocessing choice was made after inspecting validation outputs, not prespecified. Report raw alarm rate alongside the rejection-policy scores. These are not the unmodified model's per-class metrics.

| Class | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Fire |547|1313|1629|29.41%|25.14%|27.11%|
| Smoke |1023|4362|733|19.00%|58.26%|28.65%|

Raw image false-alarm rate: 1350/1375 = 98.18%.
After ambiguous-label rejection: 1301/1375 = 94.62%.
Each negative image counts at most once, regardless of box count.

## Interpretation and limits

The run completed successfully but these settings produce excessive false alarms. Against the previously reported HSV baseline, fire precision/recall improve, while the two-class alarm rate is much worse. HSV detects only fire, so its alarm rate is not a class-equivalent comparison.

Do not label these numbers as accuracy, final test performance or mAP. The export was score-filtered at 0.25 and lacks token-level class scores for ambiguous phrases. A revised export is needed for a clean class-based AP evaluation over a fuller score range. No raw images are included here, so errors have not been independently visually verified. Related video frames may cross the provided dataset splits.

The user screenshot reports 28.7 minutes on T4 for the complete loop. This includes processing and saving and is not a controlled latency measurement.

## Next project work (not an instruction to rerun this milestone)

Resolve phrase-to-class assignment, inspect duplicate boxes, tune thresholds on validation, fine-tune YOLO, run controlled ablations, and evaluate the frozen test set only after choices are fixed.

## Contents

- evaluate_dino.py: reproducible evaluator
- metrics.json: summary and source hash
- per_image_results.csv: all image-level matching/alarm counts
- ambiguous_predictions.json: all rejected phrases and boxes
- DINO_Evaluation.ipynb: evaluator and captured results, no new inference

AI assistance: ChatGPT wrote the evaluator and analyzed the supplied predictions/labels. No model inference was performed by ChatGPT.
