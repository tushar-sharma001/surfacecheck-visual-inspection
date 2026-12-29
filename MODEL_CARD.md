# SurfaceCheck model card

## Intended use

An educational inspection aid for surfaces similar to KolektorSDD2. It supports binary defect screening and a coarse visual explanation. It is not a production quality gate, a safety inspection system, or a general classifier for every manufactured part.

The synthetic flange in the interface is an original drawing for the walkthrough. It is outside the model's evaluated scope.

## Model

- Version: ksdd2-mobilenet-v1; demo-v1 for the synthetic walkthrough.
- Framework: TensorFlow/Keras, CPU inference.
- Backbone: ImageNet-pretrained MobileNetV2, alpha 0.35, frozen weights.
- Input: RGB, TensorFlow bilinear resize to 160 × 160; embedded scaling to [-1, 1].
- Head: average and maximum spatial pooling, optional hidden dense layer, dropout, sigmoid output.
- Tuning: feature layer, hidden size, dropout, learning rate, image threshold, Grad-CAM display threshold.
- Selection: validation F2, with precision as the tie-breaker. Class weights address imbalance; early stopping monitors validation PR AUC.
- Explanation: Grad-CAM. Highlighted areas show model evidence, not pixel-accurate defect boundaries.
- Review rule: a score within 20% of the decision threshold triggers a manual-review suggestion. This is a boundary heuristic, not a calibrated uncertainty estimate.

The displayed inspection index maps the raw score relative to the selected threshold so the decision boundary is 0.5. It is not a calibrated probability.

## Provenance

See [DATASET.md](DATASET.md) for the official source, license, attribution, layout, and split procedure. Source code and trained artifacts have separate licensing terms.

## Measured evaluation

The model was trained on Google Colab's free CPU runtime using source commit bea7670351cba8e51fa37eb9843319ebb46b6b42. Nine validation trials selected block_13_expand_relu, a 32-unit hidden layer, dropout 0.2, Adam learning rate 0.001, and a raw threshold of 0.4616580903530121. Selection used validation F2 and a precision tie-breaker before the official test set was evaluated.

| Partition | Normal | Defect | Total |
| --- | ---: | ---: | ---: |
| Fit | 1,669 | 196 | 1,865 |
| Validation | 416 | 50 | 466 |
| Official test | 894 | 110 | 1,004 |

Seed: 42. No related training groups overlapped the test set in the saved grouping check. Split SHA-256: 90ba376ada8d96231b74f5f9ea7501c9e6ae0125d8dc7cbe0d80e1177b7e0a73. Perceptual grouping cannot prove that every physical production item is independent.

| Metric | TensorFlow model | Color/texture baseline |
| --- | ---: | ---: |
| Accuracy | 90.74% | 87.45% |
| Balanced accuracy | 86.43% | 72.22% |
| Defect precision | 55.28% | 43.94% |
| Defect recall | 80.91% | 52.73% |
| Defect F1 | 65.68% | 47.93% |
| Defect F2 | 74.04% | 50.70% |
| Image AUROC | 0.9303 | 0.7979 |
| Image average precision | 0.8397 | 0.5376 |

Confusion matrix, rows = true normal/defect and columns = predicted normal/defect:

| | Predicted normal | Predicted defect |
| --- | ---: | ---: |
| True normal | 822 | 72 |
| True defect | 21 | 89 |

The model missed 21 of 110 defects and raised 72 false alarms. Almost half of its defect flags were false positives. An always-normal rule would score 89.04% accuracy, so the 90.74% headline alone is weak evidence of usefulness. Human review is required.

Stratified image bootstrap 95% intervals: accuracy 89.04–92.33%, defect F1 60.43–70.63%, recall 73.64–88.18%. These intervals do not include all uncertainty from model selection or unknown physical-item dependence.

Grad-CAM, resized to 160 × 160: pixel AUROC 0.8382, AP 0.1315, F1 0.2522, IoU 0.1443 at threshold 0.35. These are coarse explanation-map metrics, not full-resolution segmentation performance. Do not interpret the overlay as a reliable defect boundary.

See [the full evaluation summary](docs/evaluation.json) and [the model release](https://github.com/tushar-sharma001/surfacecheck-visual-inspection/releases/tag/model-v1). The release also contains the original per-image predictions, split manifest, tuning trials, weights, and checksums. Test results have not been used for further tuning.

## Known failure cases

Small defects may disappear during resizing. Camera, lighting, pose, material, and background changes can alter predictions. A model can learn capture artifacts rather than defects. Most images are normal, so accuracy alone can hide missed defects. A high-recall threshold can increase false alarms. Both accepted and rejected parts still require human judgment.

## Resource limits

The deployment loads one cached CPU model and serializes concurrent inference. Training never runs during app startup. The benchmark measures startup, first inference, steady-state latency, and peak resident memory in Codespaces; hosted performance must be verified separately.

Measured Colab CPU benchmark: startup 5.82 s; first inference 231.19 ms; steady median 126.84 ms; steady p95 138.01 ms; peak RSS 645.52 MiB. This passed the notebook's 1024 MiB budget. The model file is 1,024,305 bytes. Live Streamlit performance remains unverified.
