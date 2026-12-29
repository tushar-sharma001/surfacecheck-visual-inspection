# SurfaceCheck model card

## Intended use

An educational inspection aid for surfaces similar to KolektorSDD2. It supports binary defect screening and a coarse visual explanation. It is not a production quality gate, a safety inspection system, or a general classifier for every manufactured part.

The synthetic flange in the interface is an original drawing for the walkthrough. It is outside the model's evaluated scope.

## Model

- Version: ksdd2-mobilenet-v1 once trained; demo-v1 for the walkthrough.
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

## Evaluation status

Training and real-data evaluation have not yet been completed. No accuracy, F1, recall, or localization performance is claimed at this stage. Pipeline tests use random initialization and synthetic inputs only; passing those tests says nothing about defect-detection accuracy.

The final report will record the exact split digest, per-class precision/recall/F1, accuracy, balanced accuracy, F2, confusion matrix, image AUROC and average precision, and stratified bootstrap intervals. A color/texture logistic-regression baseline provides an image-level comparison.

Grad-CAM localization is evaluated at 160 × 160 with pixel AUROC/AP, F1, and IoU. These coarse resized-map numbers are not equivalent to full-resolution segmentation performance or a published benchmark result.

## Known failure cases

Small defects may disappear during resizing. Camera, lighting, pose, material, and background changes can alter predictions. A model can learn capture artifacts rather than defects. Most images are normal, so accuracy alone can hide missed defects. A high-recall threshold can increase false alarms. Both accepted and rejected parts still require human judgment.

## Resource limits

The deployment loads one cached CPU model and serializes concurrent inference. Training never runs during app startup. The benchmark measures startup, first inference, steady-state latency, and peak resident memory in Codespaces; hosted performance must be verified separately.
