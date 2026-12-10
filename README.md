# Fire and Smoke Early Detection

**CpE 433 — Fall 2026 | Milestone submission**

**Team:** Asmaa Faleh Alhajri and Norah Nasser Alaqeel  
**Repository:** https://github.com/norahalaqeel/Fire-Smoke

We aim to detect fire and smoke in images and measure false alarms on images containing neither. This milestone includes data preparation, a frozen test inventory, an HSV fire baseline, and validation results from zero-shot Grounding DINO. YOLOv8n fine-tuning and final test evaluation are planned.

## Report and files

| File or folder | Purpose |
|---|---|
| [Milestone report](Fire_Smoke_Milestone_Corrected.pdf) | Corrected milestone report |
| [Asmaa_Data_Preparation.ipynb](Asmaa_Data_Preparation.ipynb) | Dataset counts, annotation checks, examples and validation packaging |
| [U_ntitled1ipynb.ipynb](U_ntitled1ipynb.ipynb) | Norah's HSV detector and validation evaluation, including saved outputs |
| [Asmaa_Grounding_DINO.ipynb](Asmaa_Grounding_DINO.ipynb) | Original DINO inference code and saved outputs, with setup order corrected |
| [test_split/](test_split/) | Frozen indoor, negative and combined file lists, SHA-256 checksums and overlap review |
| [data_preparation/Prepare_250.ipynb](data_preparation/Prepare_250.ipynb) | Preparation of the separate negative subset and test inventory |
| [results/hsv/metrics.json](results/hsv/metrics.json) | HSV results transcribed from the notebook output |
| [results/dino/](results/dino/) | Saved DINO predictions/labels archive, evaluator, evaluation notebook and metrics |

Both the DINO inference notebook and its saved predictions are included. The separate evaluation notebook reproduces the metrics without rerunning inference.

## Data

D-Fire class IDs are **0 = smoke, 1 = fire**. An existing empty annotation file means neither class is annotated; a missing file is not a negative label.

| Split | Images |
|---|---:|
| Training | 14,122 |
| Validation | 3,099 |
| Public D-Fire test | 4,306 |

Our frozen evaluation inventory contains **750 external indoor images** and **250 negative D-Fire test images**. It is separate from the validation results below. The indoor set contains fire and/or smoke in every image; its detection results and the D-Fire negative-set false-alarm rate must be reported separately.

We have not collected team photographs. The change from the proposal and the optional future photograph plan are documented in the report. Overlap screening found no clear duplicates in the reviewed candidates, but does not prove source-video independence.

Sources:
- [D-Fire original dataset and license](https://github.com/gaia-solutions-on-demand/DFireDataset)
- [Kaggle copy used for the supplied splits](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo), version 1
- [Indoor Fire Smoke Dataset](https://doi.org/10.5281/zenodo.15826133), v1, Arya Krisna Putra, CC BY 4.0

See [test-set documentation](test_split/TEST_SET.md) for selection, class-ID conversion and overlap details. The checksum files verify the frozen list files, not the individual image bytes. Full datasets and model weights are not included.

## Milestone validation results

All results below use **3,099 validation images**, including **1,375 images containing neither fire nor smoke**.

| Measure | HSV (fire only) | Grounding DINO (exact-label policy) |
|---|---:|---:|
| Fire TP / FP / FN | 231 / 6,519 / 1,945 | 547 / 1,313 / 1,629 |
| Fire precision | 3.42% | 29.41% |
| Fire recall | 10.62% | 25.14% |
| Smoke precision | Not applicable | 19.00% |
| Smoke recall | Not applicable | 58.26% |
| Image false-alarm rate | 45.60% (627/1,375) | 94.62% (1,301/1,375) |

HSV uses H = 5–35, S and V = 100–255, and contour area greater than 500 pixels squared. DINO uses `IDEA-Research/grounding-dino-tiny`, prompt `fire. smoke.`, and box/text thresholds of 0.25.

Evaluation uses same-class, one-to-one matching in descending IoU, with IoU at least 0.50. The DINO diagnostic policy excludes 552 ambiguous `fire smoke` boxes on 443 images and uses no NMS. This policy was chosen after inspecting validation outputs. Before exclusion, the raw DINO false-alarm rate was **98.18% (1,350/1,375)**. HSV detects only fire, whereas DINO detects both classes, so the alarm rates are not a class-equivalent comparison.

The DINO loop took 28.7 minutes on a Colab T4, including processing and saving. This is not model-only latency. These are validation results, not final test performance; mAP is not reported from this filtered export.

## How to reproduce

### Data preparation
Open `Asmaa_Data_Preparation.ipynb` in Google Colab. Install its dependencies if needed:

```python
!pip install -q kagglehub pyyaml matplotlib pillow
```

Run its cells in order. It downloads the specified Kaggle version, checks labels, counts the splits, plots examples and creates `validation.zip`. Keep that large ZIP outside the repository.

### HSV baseline
Open `U_ntitled1ipynb.ipynb` in Colab and run the cells in order. The first cell is an interactive single-image demonstration. The later cells download the validation archive and evaluate all 3,099 images. If the existing Drive download is unavailable, use `validation.zip` generated by the data notebook and extract it into `validation/`, so that `validation/images` and `validation/labels` exist. Dependencies include OpenCV, NumPy, PyTorch, torchvision and gdown. The notebook includes the original result output.

### DINO inference
Open `Asmaa_Grounding_DINO.ipynb` in Colab, select a T4 GPU, and run cells in order. Authorize Google Drive when prompted. The notebook saves checkpoints every 50 new images and resumes from a matching saved export. Keep the settings unchanged when resuming. Its saved outputs document the completed 3,099-image run. The Drive setup has been moved before the inference loop so sequential execution can save successfully.

### DINO evaluation from saved predictions
No GPU or model download is needed. With Python 3, run:

```bash
cd results/dino
python evaluate_dino.py DINO_validation_review.zip --out reproduced
```

Alternatively, open `DINO_Evaluation.ipynb` and follow its instructions. The input archive contains predictions and reference labels, not the raw images. See the local README for the evaluation policy and limitations.

### Frozen inventory checks
From `test_split/`:

```bash
sha256sum -c test_files.sha256
sha256sum -c negative_files.sha256
sha256sum -c all_test_files.sha256
```

## Remaining project work

- Fine-tune YOLOv8n using the training data.
- Check source-video grouping where identifiable.
- Compare input sizes 640 and 1280, and TTA on/off, across three training seeds.
- Assess small-flame recall, processing time and bootstrap intervals.
- Resolve DINO phrase-to-class assignment and duplicate boxes; choose settings using validation.
- Evaluate the frozen test set after all model and threshold choices are fixed.

## Contributions

Asmaa prepared the data and frozen test inventories, ran DINO inference and prepared the milestone report. Norah implemented and evaluated the HSV baseline and reviewed detection and false-alarm examples. AI-assisted code was run and reviewed by the team; the saved DINO export was also evaluated using an AI-assisted offline evaluator.
