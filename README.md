# Fire and Smoke Early Detection

**Kuwait University · CpE 433 · Fall 2026**  
Asmaa Faleh Alhajri and Norah Nasser Alaqeel

[Final report](Fire_Smoke_Final.pdf) · [Colab demo](https://colab.research.google.com/github/norahalaqeel/Fire-Smoke/blob/main/Demo.ipynb) · [Trained weights](best%20%281%29.pt) · [Data card](DATA_CARD.md) · [Model card](MODEL_CARD%20%281%29.md)

We compared a color detector, zero-shot Grounding DINO Tiny and fine-tuned YOLOv8n. YOLOv8n gave the highest validation recall and fewest alarms. On the frozen test, small flames and indoor smoke remained difficult. This prototype detects regions in still images. It cannot establish time to alarm or replace a certified detector.

## Run a new image

**Colab:** Open [Demo.ipynb](Demo.ipynb), run the first two cells, and select the downloaded project checkpoint when prompted. Run the last cell for each new photo. Colored boxes show model predictions and scores. No training data is required.

**Desktop:** Use Python 3.11 with Tk support. From a terminal, clone the repository and run the following commands. On Windows, replace the activation line with `.venv\\Scripts\\activate.bat` in Command Prompt.

```bash
git clone https://github.com/norahalaqeel/Fire-Smoke.git
cd Fire-Smoke
python -m venv .venv
source .venv/bin/activate
python -m pip install ultralytics==8.4.249
python tools/demo.py
```

Choose an unseen JPG or PNG. Both demos use the project checkpoint at 640 pixels, confidence 0.20 and no test-time augmentation (TTA). Only load trusted weights. Use the desktop option for private photos. For the research notebooks, see [requirements.txt](requirements.txt) and their environment cells.

## Reproduce the tables from saved outputs

Run from the repository root with Python 3. These commands use the standard library and require no GPU.

```bash
python results/dino/evaluate_dino.py results/dino/DINO_validation_review.zip --out reproduced/dino
python tools/tables.py
```

The first command matches DINO boxes against labels and writes independent results under `reproduced/dino`. The second rebuilds Tables III, IV, VI and VII from the committed [DINO metrics](results/dino/metrics.json), [HSV counts](results/hsv/metrics.json), [YOLO counts](results/yolo/validation_counts.csv) and [frozen results](YOLO_Final_Results.csv). It recomputes ratios from counts and formats the exported validator scores. It does not retrain models. The YOLO validation counts were transcribed from [the comparison notebook](YOLO_Validation_Comparison.ipynb).

### D-Fire validation · 3,099 images

| Detector | Fire precision | Fire recall | Smoke precision | Smoke recall | Clean alerts | FAR |
|---|---:|---:|---:|---:|---:|---:|
| HSV | 3.42% | 10.62% | — | — | 627 | 45.60% |
| Grounding DINO | 29.41% | 25.14% | 19.00% | 58.26% | 1,301 | 94.62% |
| YOLOv8n | **64.84%** | **60.52%** | **76.24%** | **68.91%** | **70** | **5.09%** |

For each class, match boxes one-to-one at IoU ≥ 0.50. An alarm counts once per clean image with any accepted prediction, out of 1,375. HSV predicts fire only. DINO uses the prompt `fire. smoke.` with both thresholds at 0.25 and exact labels. Before filtering ambiguous phrases, DINO triggered 1,350 alarms (98.18%). YOLO uses confidence 0.20 here. The validator's automatically selected operating point gives different precision and recall.

### Frozen test · 750 indoor positives and 250 clean D-Fire images

| YOLO setting | Precision | Recall | mAP50 | mAP50–95 | FAR | Small-flame recall | Inference |
|---|---:|---:|---:|---:|---:|---:|---:|
| 640 | 40.32% | 27.00% | 26.44% | 12.48% | 5.60% | 23.68% | 3.91 ms |
| 640 + TTA | 34.89% | 27.56% | 27.27% | 13.24% | 6.80% | 28.29% | 9.02 ms |
| 1280 | 27.16% | 24.17% | 20.53% | 9.21% | 18.40% | 45.39% | 13.85 ms |

Precision, recall and AP come from the Ultralytics validator over all 1,000 images. FAR and small-flame recall use confidence 0.20. Of 152 fire boxes covering less than 1% of their frame, the three settings matched 36, 43 and 69. Times are model inference per image on a Tesla T4. At 640 without TTA, 2,000 image bootstrap draws gave 95% intervals of 2.99–8.43% for FAR and 16.78–30.67% for small-flame recall.

Both 640 configurations met the ≤10% FAR target. None reached 60% frozen mAP50. The 66.80% mAP50 in [the TTA validation check](Attempted_Fix_Results.csv) is a D-Fire validation score. DINO was evaluated on validation only.

## Rebuild from images

1. Obtain [D-Fire v1](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo) and preserve its train, val and test folders. Use [data preparation](Asmaa_Data_Preparation.ipynb) to check the 14,122 training, 3,099 validation and 4,306 test images. The class order is 0 smoke and 1 fire.
2. Obtain the test folder of [Indoor Fire Smoke Dataset v1](https://doi.org/10.5281/zenodo.15826133) by Arya Krisna Putra ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Follow [the frozen protocol](test_split/TEST_SET.md) for the single class swap, edge correction and 250 blank controls. Verify the inventory with `(cd test_split && sha256sum -c all_test_files.sha256)`. The checksum covers the list. Never remap a prepared copy twice.
3. For Colab, package `test/images/`, `test/labels/`, `all_test_files.txt` and `data.yaml` at the root of `Frozen_Test_1000.zip`. Copy the combined list from test_split. Use the YAML below. Keep the original filenames and blank negative labels. Keep the dataset outside Git.
4. Run [HSV](U_ntitled1ipynb.ipynb) and [DINO](Asmaa_Grounding_DINO.ipynb) on validation. For the supplemental frozen HSV experiment, put the prepared ZIP in the repository root and run `python HSV_frozen.py` in the desktop environment with OpenCV and NumPy. This regenerates [counts](HSV_test_counts.csv), [25 cases](HSV_errors_25.csv) and audit.json. The 100-pixel cutoff is a post-hoc diagnostic. The primary cutoff remains 500.
5. [Train and test YOLO](YOLOv8n_Training_and_TTA.ipynb) in Colab with GPU enabled. Train from yolov8n.pt for 10 epochs, batch 16, size 640 and seed 42 on D-Fire train only. See [training settings](args.yaml) and [epoch log](results.csv). To skip training, upload the project weights and use their actual path in the checkpoint-loading cell. Supply the prepared archive at the upload step. Run the frozen evaluation cells with the same checkpoint for all three settings.
6. Run [YOLO validation](YOLO_Validation_Comparison.ipynb) for the baseline comparison and [error analysis and validation](YOLOv8n_Error_Analysis_and_Validation.ipynb) for [25 error cases](Error_Analysis_Final.csv), bootstrap intervals and the separate D-Fire TTA comparison. Use the project checkpoint in both. Select the requested files at Colab upload prompts.

```yaml
path: /content/frozen_test
train: null
val: test/images
test: test/images
names: [smoke, fire]
```

This YAML is for evaluation only. Keep the training YAML separate. The indoor subset contains no clean controls, so the reported FAR measures clean D-Fire images only.
