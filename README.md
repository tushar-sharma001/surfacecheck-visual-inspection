# SurfaceCheck

A Streamlit workspace for visual defect inspection of manufactured surfaces. Upload an image, inspect the result, compare the original with model evidence, and keep a short history for the active session.

The app is deliberately explicit about what ran. Its synthetic walkthrough does not produce a model prediction. Real inference loads a trained TensorFlow artifact and its evaluation metadata.

**Current status:** trained and evaluated on Colab free CPU. The [verified model release](https://github.com/tushar-sharma001/surfacecheck-visual-inspection/releases/tag/model-v1) is published outside Git history. GitHub checks cover the app and TensorFlow pipeline. Streamlit deployment is the remaining manual step; no live URL is claimed yet.

![SurfaceCheck running in demonstration mode, captured from the working Streamlit app](docs/screenshots/workspace.png)

The screenshot is a real capture from the GitHub-hosted app check. Its synthetic sample and demonstration-only result are labeled in the interface.

## What is here

- A responsive Streamlit interface with image validation, previews, loading and error states.
- TensorFlow/Keras transfer learning on a small MobileNetV2 backbone.
- Validation-only hyperparameter and threshold selection.
- A locked official test partition, per-class reporting, and a simple baseline.
- Grad-CAM overlays with their limitations stated in the interface.
- Session history held in memory; uploads are not written to disk.
- A Codespaces configuration and GitHub-hosted checks.

## Dataset source

The data source is [KolektorSDD2, published by ViCoS Lab](https://www.vicos.si/resources/kolektorsdd2/). It is licensed CC BY-NC-SA 4.0. Images are not stored in this GitHub repository; the official source and a validated downloader are included instead. See [DATASET.md](DATASET.md) for attribution, permitted use, and directory details.

## Open in Codespaces

Use Code → Codespaces → Create codespace on the feat/surfacecheck branch. The dev container installs Python dependencies. Use the included free quota only; do not add a payment method, raise a spending limit, or select paid compute. Stop the Codespace when finished.

Run these commands in the Codespaces terminal, not on your personal computer:

```bash
streamlit run streamlit_app.py
```

Open forwarded port 8501. Demo mode works without data or model weights.

## Train in Google Colab

[Open the training notebook in Colab](https://colab.research.google.com/github/tushar-sharma001/surfacecheck-visual-inspection/blob/feat/surfacecheck/notebooks/train_surfacecheck_colab.ipynb). Use a free CPU runtime and run the cells in order. TensorFlow CPU 2.20 supports Colab's Python 3.13 runtime; dependency output is streamed so setup errors remain visible. The setup also repairs virtual environments missing pip. It creates an isolated Python environment, downloads the official data, trains and tunes the model, evaluates the locked test set, benchmarks inference, and downloads the model bundle. No Drive mount or API token is needed.

## Train and evaluate

All commands below run in the Codespace from the repository root:

```bash
python -m scripts.download_data
python -m scripts.split_data
python -m scripts.train
python -m scripts.evaluate
python -m scripts.benchmark --image data/ksdd2/surface/test/good/IMAGE.png
```

Replace IMAGE.png with an existing authorized normal test image for the resource benchmark. Training extracts frozen pretrained features, then trains a small head using balanced class weights and early stopping. It tests three feature layers and three head configurations by default. Batch size, epochs, feature layers, data paths, and output paths are configurable.

The saved manifest fixes the split and fingerprints each image. The training command uses only fit/validation rows. The evaluation command refuses to overwrite a prior test report. If validation performance is poor, improve the training experiment before opening the test set. After the test is evaluated, further model selection needs a new independent holdout or a documented cross-validation study.

Artifacts are saved under artifacts/ and ignored by Git:

| File | Purpose |
| --- | --- |
| model.keras | Selected TensorFlow classifier and features |
| metadata.json | Preprocessing, thresholds, model version, measured metrics |
| split.json | Exact partition and image digests |
| tuning.json | Validation trials |
| evaluation.json | Final model/baseline test report and predictions |
| benchmark.json | CPU startup, latency, and memory measurements |

Held-out test results: **90.74% accuracy, 55.28% defect precision, 80.91% defect recall, 65.68% defect F1, and 0.9303 image AUROC** on 1,004 official test images. The model missed 21 defects and raised 72 false alarms. Baseline defect F1 was 47.93%. An always-normal rule scores 89.04% accuracy, so accuracy alone is not a useful quality claim. See [MODEL_CARD.md](MODEL_CARD.md) for per-class results, bootstrap intervals, localization limits, and the split digest.

## Run the trained model

```bash
MODEL_MODE=real MODEL_PATH=artifacts/model.keras MODEL_METADATA_PATH=artifacts/metadata.json streamlit run streamlit_app.py
```

The app uses the same TensorFlow resize and embedded normalization as training. A failed artifact load shows an unavailable-model state; it does not silently become a demo prediction.

## Publish an artifact

After evaluation and resource checks, review the current dataset terms and attribution. Only then prepare a noncommercial release bundle:

```bash
python -m scripts.export_model --allow-public
gh release create model-v1 artifacts/release/* --title "SurfaceCheck model v1" --notes-file docs/artifact-attribution.md
```

Publish from the repository owner's Codespace. Do not include data, masks, uploaded images, or credentials. Weights stay in GitHub Releases, outside Git history. SHA256SUMS pins each release file.

## Free deployment

Deploy the repository to Streamlit Community Cloud. Use repository tushar-sharma001/surfacecheck-visual-inspection, branch feat/surfacecheck, entry point streamlit_app.py, and Python 3.11. The app uses one Streamlit service; no Vercel or Render service is required.

For real inference, copy [the ready-to-paste public model settings](docs/streamlit-settings.toml.example) into Streamlit Cloud's Advanced settings → Secrets. The file contains public release URLs and integrity digests, not private credentials. Keep any actual credentials outside source. The app verifies both artifact digests before loading the model.

Community Cloud may sleep when idle. Initial startup and TensorFlow loading can take time. No keep-alive pings are configured. If hosted memory or startup is unreliable, keep the public walkthrough in demo mode and preserve the trained workflow in Codespaces.

## Evaluation snapshot

| Metric | TensorFlow | Simple baseline |
| --- | ---: | ---: |
| Accuracy | 90.74% | 87.45% |
| Defect precision | 55.28% | 43.94% |
| Defect recall | 80.91% | 52.73% |
| Defect F1 | 65.68% | 47.93% |
| Image AUROC | 0.9303 | 0.7979 |

Fit / validation / test: 1,865 / 466 / 1,004 images, seed 42. Trained on Colab free CPU. Model weights are 0.98 MiB. Measured CPU peak memory was 645.52 MiB and median inference was 126.84 ms; hosted performance must still be checked.

## Verification

GitHub Actions checks the Streamlit interaction flow, valid/invalid uploads, archive safety, model serialization, CPU inference, app health, and a checksum-pinned download/load/inference check of the published trained model. The latter uses a synthetic input to verify serving behavior, not accuracy. It captures desktop, walkthrough, and mobile screenshots from the running app. Tests never download the industrial dataset or present synthetic predictions as performance metrics.

```bash
python -m pytest tests -q
```

See [architecture](docs/architecture.md), [inference contract](docs/inference.md), and [deployment notes](docs/deployment.md).

## Limits

This is a portfolio project for noncommercial educational use. It is not a substitute for a validated inspection process. Small defects, unfamiliar materials, and capture changes can cause false positives and missed defects. The model card explains what the score and overlay can support.
