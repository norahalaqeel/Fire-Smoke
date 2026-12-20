# Model Card — YOLOv8n Fire and Smoke Detection

## Model details

- **Project:** Fire and Smoke Early Detection (CpE 433 — Computer Vision).
- **Model:** Ultralytics YOLOv8n, fine-tuned from the pretrained `yolov8n.pt` weights.
- **Task:** Object detection in RGB images. Fire and smoke can occur in the same image.
- **Classes:** `0 = smoke`, `1 = fire`.
- **Trained checkpoint:** [best (1).pt](best%20%281%29.pt), from the 10-epoch run.
- **Checkpoint SHA-256:** `6e2831b48e02a20657db8cf214df8c2b22d7fe982e1852bc45d91e09ddcea74d`.
- **Framework:** Ultralytics 8.4.249, PyTorch 2.14.1+cu130, Python 3.13.18 in the training environment.
- **Training date:** December 19, 2026.
- **License:** The checkpoint records AGPL-3.0 for the Ultralytics model; follow applicable upstream license terms when redistributing or deploying it.

## Intended use

This model is a university research prototype for locating visible fire and smoke in images. It returns bounding boxes, class labels, and confidence scores. It is intended for experiments, comparisons with the HSV and Grounding DINO baselines, and classroom demonstrations. It is not a certified fire-alarm system or a substitute for approved detectors, human supervision, or emergency procedures.

## Training data and procedure

The model was fine-tuned on the D-Fire dataset obtained through the Kaggle dataset `sayedgamal99/smoke-fire-detection-yolo`. The original training and validation splits were used. Labels follow YOLO format: class ID and normalized box center coordinates, width, and height. Empty label files represent images without annotated fire or smoke.

| Setting | Value |
|---|---|
| Training images | 14,122 |
| Validation images | 3,099 |
| Epochs for released checkpoint | 10 |
| Image size | 640 × 640 |
| Batch size | 16 |
| Random seed | 42 |
| Horizontal flip probability | 0.5 |
| HSV value augmentation | 0.4 |
| Training GPU | NVIDIA Tesla T4 |
| Training duration | Approximately 0.65 hours |

The best validation checkpoint was saved using Ultralytics. The released weights are from the 10-epoch run, not the earlier 50-epoch experiment. Test-time augmentation (TTA) was evaluated using the same trained weights without additional training. See [the training notebook](YOLOv8n_Training_and_TTA.ipynb) and [DATA_CARD.md](DATA_CARD.md) for additional details.

## Evaluation

### D-Fire validation results

The following results are from the saved CPU validation comparison on 3,099 images. Values for precision, recall, and mAP are percentages. Inference time is the reported mean inference component per image, not full end-to-end latency.

| Configuration | Precision (%) | Recall (%) | mAP50 (%) | mAP50–95 (%) | Inference (ms/image) |
|---|---:|---:|---:|---:|---:|
| 640, no TTA | 68.45 | 61.16 | 66.80 | 37.25 | 138.22 |
| 640, TTA | 66.94 | 59.91 | 65.46 | 37.14 | 320.94 |

On this validation run, TTA did not improve mAP or recall and increased inference time.

### Frozen test-set results

The frozen test set contains 1,000 images: 750 positive images from the external Indoor Fire Smoke dataset and 250 negative images from the D-Fire test split. This set was used for evaluation, not model training. The detection metrics below are for the combined set; the false-alarm measure is calculated separately using only the 250 D-Fire negative images. The indoor source does not contain negative images, so these results do not establish the false-alarm rate for indoor negative scenes.

| Configuration | Precision (%) | Recall (%) | mAP50 (%) | mAP50–95 (%) | Inference (ms/image, T4) |
|---|---:|---:|---:|---:|---:|
| 640, no TTA | 40.32 | 27.00 | 26.44 | 12.48 | 3.91 |
| 640, TTA | 34.89 | 27.56 | 27.27 | 13.24 | 9.02 |
| 1280, no TTA | 27.16 | 24.17 | 20.53 | 9.21 | 13.85 |

| Configuration | False alarms / negative images | False-alarm rate (%) | Matched small flames / annotated small flames | Small-flame recall (%) |
|---|---:|---:|---:|---:|
| 640, no TTA | 14/250 | 5.60 | 36/152 | 23.68 |
| 640, TTA | 17/250 | 6.80 | 43/152 | 28.29 |
| 1280, no TTA | 46/250 | 18.40 | 69/152 | 45.39 |

### Metric definitions

- **Precision:** proportion of predicted detections that are correct.
- **Recall:** proportion of annotated objects that are detected.
- **mAP50:** mean average precision across the two classes at an intersection-over-union (IoU) threshold of 0.50.
- **mAP50–95:** mean average precision averaged across IoU thresholds from 0.50 to 0.95 at intervals of 0.05.
- **False-alarm rate:** percentage of negative images containing at least one predicted box at confidence threshold 0.20.
- **Small-flame recall:** fraction of annotated fire boxes occupying less than 1% of the image area that are matched to a fire prediction at IoU ≥ 0.50 and confidence threshold 0.20, using one-to-one matching in descending IoU order.

Standard detection metrics are taken from the saved Ultralytics validation outputs. The separately calculated false-alarm and small-flame metrics use the explicitly stated confidence threshold, not necessarily the operating point used for the standard precision and recall summary. CPU and GPU timing results should not be directly compared as an isolated measure of model speed.

## Limitations and ethical considerations

- The model can miss small flames, faint smoke, and partially occluded fire, and can confuse smoke or flames with visually similar backgrounds, lighting, reflections, or haze.
- Performance on the external indoor images is substantially lower than on D-Fire validation, indicating a generalization limitation. The mixed-source frozen test set does not establish performance on all indoor or outdoor settings.
- TTA provides a small increase in frozen-test mAP50 and small-flame recall, but increases false alarms and inference time. The 1280-pixel experiment improves small-flame recall at the expense of overall detection performance and false alarms. These are comparisons on the recorded test set, not independently confirmed improvements.
- Different lighting, camera quality, viewpoints, smoke density and environments may affect results. Dataset coverage and class imbalance limit generalization claims.
- Both missed detections and false alarms have consequences. The prototype must not be relied upon for life-safety decisions or used as the sole basis for declaring an area safe.

## Reproduction and use

Install the pinned dependencies listed in the project environment file when available. For a basic inference example using the released checkpoint:

```python
from ultralytics import YOLO

model = YOLO("best (1).pt")
results = model.predict(
    source="example.jpg",  # Replace with the path to an input image.
    imgsz=640,
    conf=0.20,
    augment=False,
)
results[0].show()
```

Run the code with the checkpoint and an input image available locally. The example loads existing weights and does not retrain the model. A GPU is recommended for training and large-scale evaluation, but CPU inference is also possible.

For experiments and detailed evaluation, see:

- [YOLOv8n_Training_and_TTA.ipynb](YOLOv8n_Training_and_TTA.ipynb)
- [YOLOv8n_Error_Analysis_and_Validation.ipynb](YOLOv8n_Error_Analysis_and_Validation.ipynb)
- [YOLO_Validation_Comparison.ipynb](YOLO_Validation_Comparison.ipynb)
- [DATA_CARD.md](DATA_CARD.md)
- [Frozen test-set manifest directory](test_split/)
- [README.md](README.md)

## Reporting note

This card documents the released 10-epoch model using saved training and evaluation outputs. No additional training or inference was performed to produce the card. The combined frozen-test detection metrics are not indoor-only metrics; indoor-only detection scores would require a separate evaluation. The model card was drafted with ChatGPT assistance from the project's existing artifacts and should be reviewed by the team before submission.
