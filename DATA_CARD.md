# Data Card — Fire and Smoke Early Detection
**CpE 433, Fall 2026 · Milestone version · 10 December 2026**  
**Team:** Asmaa Faleh Alhajri and Norah Nasser Alaqeel

## 1. Summary
This project uses real images with fire and smoke bounding boxes. The working D-Fire copy contains 21,527 images across its supplied training, validation and test splits. Our frozen evaluation inventory comprises 750 external indoor images and 250 negative images selected from the D-Fire test split.

## 2. Motivation and task
Input: a colour image. Output: fire and smoke bounding boxes, class labels and detection scores where supported. The intended audience is researchers and students investigating visual fire detection and false alarms. This is an experimental system, not a certified alarm or emergency-response system.

## 3. Sources and licenses
- **D-Fire:** [original project and license](https://github.com/gaia-solutions-on-demand/DFireDataset). The original repository provides a CC0 1.0 Universal license; its authors disclaim ownership of source images. This should not be interpreted as proof of consent from every depicted person or property owner.
- **Working D-Fire copy:** [Smoke-Fire-Detection-YOLO on Kaggle](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo), version 1, by sayedgamal99. We retained this copy's supplied splits when the original download was inaccessible. The original D-Fire license is referenced above; the mirror is not treated as independent evidence of image ownership.
- **Indoor Fire Smoke Dataset:** Arya Krisna Putra, version 1 (2025), [DOI: 10.5281/zenodo.15826133](https://doi.org/10.5281/zenodo.15826133), CC BY 4.0. We use its published test folder for external indoor evaluation and retain this attribution.

## 4. Collection and selection
No photographs were collected by our team. Public annotations were reused. We use all images in the supplied D-Fire training and validation splits. All 750 images in the indoor test folder were retained after the overlap review.

For the separate negative subset, we selected from 2,005 D-Fire test images with existing empty label files: rank filenames by SHA-256 of the UTF-8 string `CpE433-v1/` followed by the filename, take the first 250, then sort the selected paths. These are standard negative examples, not a verified set of hard negatives.

## 5. Composition and statistics
Image categories are determined by the class IDs present in each annotation file.

| Split | Fire only | Smoke only | Both | Neither | Total |
|---|---:|---:|---:|---:|---:|
| D-Fire training | 770 | 3,836 | 3,058 | 6,458 | 14,122 |
| D-Fire validation | 174 | 845 | 705 | 1,375 | 3,099 |
| D-Fire public test | 220 | 1,186 | 895 | 2,005 | 4,306 |
| External indoor test | 326 | 358 | 66 | 0 | 750 |
| Selected D-Fire negatives | 0 | 0 | 0 | 250 | 250 |

The last row is a subset of the D-Fire public test row, not additional source data. Validation contains **2,176 fire boxes and 1,756 smoke boxes**; the indoor test contains **541 fire boxes and 505 smoke boxes**. Training and full public-test box totals have not been audited for this milestone.

Images retain their source dimensions; a full resolution distribution has not been measured. Example D-Fire images include distant hillside scenes in daylight and at night. Indoor images include rooms and kitchens. These examples do not establish the distribution of lighting or viewpoints across the complete datasets. Fire-only images are less frequent than smoke-only and negative images in D-Fire.

## 6. Labeling and quality checks
Source-dataset annotators supplied the boxes; the team did not draw new boxes. Their original annotation tools and detailed ambiguity rules have not been independently verified. YOLO rows contain `class x_center y_center width height`, with coordinates normalized to image dimensions. Our class mapping is **0 = smoke, 1 = fire**.

An existing empty file means neither class is annotated; a missing file is an error, not a negative example. The data-preparation notebook checks filenames, class IDs and row structure. Review of 60 indoor examples identified the opposite source class mapping, so IDs were swapped throughout the indoor evaluation copy. One out-of-bounds box was clipped as documented in `test_split/TEST_SET.md`. No inter-annotator agreement study or complete re-annotation was performed.

## 7. Preprocessing and cleaning
We did not resize, crop or remove source images during preparation of the frozen indoor inventory. Coordinate conversion for evaluation uses each image's dimensions. The DINO processor applies its model preprocessing at inference; HSV operates on the loaded image dimensions.

The indoor preparation changed class IDs and the single invalid box, not image pixels. A 64-bit dHash screen at Hamming distance <= 6 flagged 373 indoor-to-D-Fire training/validation pairs involving 33 indoor images. Visual review found no clear duplicates, so all 750 indoor images were retained. This screen can miss crops and related frames.

## 8. Splits, leakage control and frozen inventory
Training and validation follow the supplied Kaggle split; grouping by source video has **not** been established. Related frames may cross these splits. Source grouping remains a planned check, and current validation results carry this limitation.

The external test split is separated by dataset source and indoor setting. A different source alone does not prove independence; the overlap screen is supporting evidence, not a guarantee. The negative subset comes only from the D-Fire test split. Thresholds and model choices use validation, never the frozen test set.

The test inventory was committed as `e25c19e`. Preserve these exact list files and their existing checksum files:

| List under `test_split/` | Images | SHA-256 of list bytes |
|---|---:|---|
| `test_files.txt` | 750 | `362bf19dee91e457e08a0e9dd4257ac845dc2ce950a3a63b038fd25301d830c5` |
| `negative_files.txt` | 250 | `f9fff761d47e11c6bf928a21e28b1131b4545a573e4b94d28c46aa60f8715a4d` |
| `all_test_files.txt` | 1,000 | `5ea68428b93220c9a014a9c7c4d3c9310d31ed737c901f398d07d7e977104c4a` |

These hashes verify list files, not individual image bytes. Test performance has not yet been evaluated.

## 9. Known gaps and biases
There are no indoor images containing neither class in the external test subset, and no team-collected Kuwaiti images. False alarms on indoor negatives therefore remain unmeasured. D-Fire examples and indoor scenes differ in background and viewpoint. Small flames, distant objects, steam, orange objects and lighting changes may cause errors. Report indoor detection metrics and D-Fire negative-set alarm rates separately; pooling them could conceal source-specific behaviour.

## 10. Privacy, consent and ethics
We used public datasets and did not obtain new individual consent. A complete audit for identifiable people, plates and private interiors has not been performed; absence of such content is not claimed. Full image datasets are not redistributed in this repository. Before publishing further examples, inspect them for identifiers and blur or omit identifiable details. Missed fires and false alarms can cause harm, so outputs require human review and must not replace certified safety systems.

## 11. Intended use and limits
Suitable for educational object-detection experiments, baseline comparisons and research on source shift. Not evidence of deployment readiness, reliable indoor false-alarm performance or generalization to Kuwait. Current results are validation results; the frozen test set must remain untouched until experimental choices are fixed.

## 12. Access and versioning
Obtain the public datasets from the links in Section 3. `Asmaa_Data_Preparation.ipynb` downloads Kaggle version 1 and reproduces split counts and validation packaging. `data_preparation/Prepare_250.ipynb` and `test_split/TEST_SET.md` document preparation and selection. The overlap review is in `test_split/overlap_review.csv`.

This card documents the existing milestone inventory; adding it does not change membership or hashes. Future documentation updates must preserve the frozen lists.
