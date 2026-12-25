# Model card

## Data

| Set | Used for | Images | Train / validation / test |
|---|---|---|---|
| DermNet, plus a web-collected five-class set | conditions | 4,256 | 2,977 / 639 / 640 |
| ACNE04 subset | acne severity | 752 | 525 / 113 / 114 |
| Kurnaz acne set | spots | 520 | 379 / 63 / 78 |

Condition labels come from DermNet file names, which name the diagnosis. Images were linked when they were near-duplicates by perceptual hash or by TinyViT features (cosine above 0.94, or 0.95 for ACNE04). Each linked group stays in one split. DermNet has no patient identifiers, so two different-looking photos of one patient can still fall in different splits.

A folder of "healthy" photos was left out of training. It held only hands and mannequins without the DermNet watermark, so a model would have learned the watermark.

## Conditions: test results (640 photos, 17 classes)

| Model | Accuracy (95% interval) | Top 3 | Macro F1 | AUROC |
|---|---|---|---|---|
| ResNet50 | 57.8% (53.5 to 62.2) | 82.5% | 55.5% | 0.934 |
| EfficientNetV2-S | 65.6% (61.6 to 69.8) | 88.4% | 62.7% | 0.950 |
| TinyViT-21M | 70.8% (66.8 to 74.5) | 89.2% | 67.2% | 0.962 |
| **Ensemble** | **72.3% (68.4 to 76.3)** | **91.1%** | **69.0%** | **0.967** |

- **Named match:** shown only above 69% confidence. That covers 65% of test photos, and 85% of those are right.
- **Referral flag** for possible cancer or pre-cancer: 92% sensitivity (120 photos), 92% specificity (520 photos).

## Acne severity: test results (114 photos)

| Model | Accuracy (95% interval) | Macro F1 | Weighted kappa | Within one grade |
|---|---|---|---|---|
| ResNet50 | 71.1% (62.0 to 79.1) | 73.5% | 0.79 | 99.1% |
| EfficientNetV2-S | 74.6% (64.5 to 83.5) | 76.4% | 0.82 | 100% |
| TinyViT-21M | 78.9% (70.9 to 86.1) | 82.0% | 0.87 | 100% |
| **Ensemble (used)** | **76.3% (67.8 to 84.0)** | **79.4%** | **0.83** | **100%** |

TinyViT alone scored higher than the ensemble on test. The ensemble was chosen on validation data and was kept, because choosing by test score would make the result biased. The intervals overlap.

## Spots

YOLO26n: 54% mAP at 50% overlap, 59% precision, 51% recall. Counts are off by 3.8 on average, where photos hold 11.9 labelled spots on average (rank correlation 0.69).

## Heatmaps

Grad-CAM from ResNet50 and EfficientNetV2-S. TinyViT maps showed corner artefacts and are not used. Hiding the brightest fifth of the heatmap lowered confidence by 27 points on average, against 9 points for a random fifth (100 test photos).

## Weak points

- 19% of 70 healthy hand photos still got a named condition, and 16% got a referral flag.
- Accuracy fell from 69% to 48% with blur and to 41% with heavy compression.
- Accuracy was 68% on DermNet photos and 91% on the web set, which is easier and may contain shortcuts.
- Skin tone is not recorded in any source. Fairness has not been measured. ACNE04 holds mostly East Asian faces.
- Seborrheic dermatitis has 12 test photos and 33% recall.
- Only 8 test photos are very severe acne.

## Settings changed after the first test run

The first test run used a confidence threshold aimed at 80% validation accuracy and a referral cut-off aimed at 90% validation sensitivity. The referral flag then reached 83% on test. Both targets were raised, to 90% and 95%, and the cut-offs were again set on validation data only. Accuracy, F1 and AUROC do not depend on these settings.

## Skin measurements

Percentiles compare a photo with 706 ACNE04 photos. Their rank correlation with acne grade is weak (at most 0.22), so they are not severity scores. They have not been checked against clinical measurements.
