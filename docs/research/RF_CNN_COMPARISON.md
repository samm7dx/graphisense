# RF and CNN Accuracy Evaluation

## Dataset and scope

Evaluation used the local Mendeley Potential Dysgraphia Handwriting Dataset:
249 images (135 LPD and 114 PD). All splits are stratified by image. The dataset
does not provide writer IDs, so writer-independent performance cannot be
measured. Results are research-only and are not clinical validation.

The supplied full-page handwriting example was excluded from training and
evaluation because it is not labeled and its geometry is outside the
line-crop training distribution.

## Random Forest tuning

The fixed baseline is the existing Random Forest on the reduced nine-feature
set. The tuned alternative searches a small hyperparameter space using three
inner folds within each of five outer folds, repeated three times. The outer
folds estimate performance; their results were not used to select parameters.

| Model | Accuracy (mean ± SD) | Balanced accuracy (mean ± SD) | Brier | ROC-AUC |
|---|---:|---:|---:|---:|
| Fixed RF | 82.59% ± 4.64 pp | 82.68% ± 4.92 pp | 0.1261 | 0.9076 |
| Tuned RF | 82.05% ± 3.98 pp | 82.24% ± 4.09 pp | 0.1276 | 0.9037 |

The paired image-bootstrap accuracy difference (tuned minus fixed) was
−0.82 percentage points (95% CI: −2.81 to +1.20). Tuning did not produce a
stable improvement, so the existing RF remains the preferred RF configuration.

## Pretrained image-backbone comparison

Frozen ImageNet feature extractors were evaluated with standardized logistic
regression heads. ResNet-18 and EfficientNet-B0 used the same stratified
five-fold outer splits, repeated twice. Head regularization and model-family
selection were performed within the outer training data; the outer test folds
were not used for selection. Metrics below are pooled out-of-fold predictions
from the repeated evaluation.

| Candidate | Accuracy | Balanced accuracy | Brier | ROC-AUC | 5-bin ECE |
|---|---:|---:|---:|---:|---:|
| RF on matched outer splits | 82.33% | — | 0.1243 | — | — |
| Frozen ResNet-18 + logistic head | 86.35% | — | 0.0924 | — | — |
| Frozen EfficientNet-B0 + logistic head | 90.36% | 90.29% | 0.0638 | 0.9772 | 0.0229 |

The nested family selector chose EfficientNet-B0 in all 10 outer folds.
Against RF on the same outer splits, the paired image-bootstrap accuracy
difference was +8.06 percentage points (95% CI: +3.21 to +13.25), and the
Brier-score difference was −0.0608 (95% CI: −0.0873 to −0.0358).

These are image-level estimates from 249 images, with repeated predictions
clustered by image in the bootstrap. They do not establish writer-independent
generalization. The logistic-head probabilities and ECE are not evidence of
clinical or deployment calibration. This experiment evaluates frozen
feature-extractor classifiers; it is not a matched cross-validation result for
the existing end-to-end fine-tuned ResNet-18 checkpoint.

## Implementation decision

EfficientNet-B0 is available as an optional CNN training architecture using
Torchvision's official ImageNet-1K V1 weights. ResNet-18 remains the default.
The transfer-learning comparison supports investigating EfficientNet further,
but changing the production default would require a direct, matched evaluation
of the end-to-end trained ResNet-18 and EfficientNet-B0 pipelines, preferably
across multiple training seeds and an independent writer-labeled dataset.

RF hyperparameter tuning did not improve the RF baseline. No RF replacement
or tuning-derived production change is justified by these results.

## External-weight provenance

The evaluated weights are generic ImageNet-1K V1 initialization from
Torchvision, not dysgraphia-trained weights:

- [Torchvision EfficientNet-B0 documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html)
- [Official EfficientNet-B0 weights](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth)

The [Aadhavann/Dysgraphia-Detection repository](https://github.com/Aadhavann/Dysgraphia-Detection)
was reviewed as a related reference, but no compatible dysgraphia-trained
checkpoint was available there to initialize GraphiSense. Its reported
aggregate results were not treated as evidence for this dataset's performance.
