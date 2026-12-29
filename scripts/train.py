"""Fit normal statistics and select settings on validation data only."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from scripts.ml import (choose_pixel_threshold, choose_threshold, feature_extractor, fit_gaussian,
                        images, maps_for, masks, pixel_extractor, read_manifest, report,
                        rows_for, scores_for, seed_everything)


def fit_candidate(extractor, fit_images, calibration_images, val_images, val_labels, val_masks, batch_size):
    model = fit_gaussian(extractor, fit_images, batch_size)
    calibration = maps_for(model, calibration_images, batch_size)
    validation = maps_for(model, val_images, batch_size)
    threshold = choose_threshold(scores_for(validation), val_labels, scores_for(calibration))
    pixel_threshold = choose_pixel_threshold(validation, val_masks, calibration)
    metrics = report(scores_for(validation), val_labels, threshold)
    return model, threshold, pixel_threshold, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/mvtec"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/split.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--layers", nargs="+", default=["block_3_expand_relu", "block_6_expand_relu", "block_13_expand_relu"])
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    manifest = read_manifest(args.manifest, args.root)
    seed_everything(manifest["seed"])
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "metadata.json").exists():
        parser.error("An experiment already exists here. Use a new --output; preserve its test set.")
    fit = images(args.root, rows_for(manifest, "fit"))
    calibration = images(args.root, rows_for(manifest, "calibration"))
    val_rows = rows_for(manifest, "validation")
    val = images(args.root, val_rows)
    labels = np.asarray([row["label"] for row in val_rows])
    truth = masks(args.root, val_rows)
    tuning = []
    best = (-1.0, -1.0)
    selected = None
    for layer in args.layers:
        tf.keras.backend.clear_session()
        seed_everything(manifest["seed"])
        model, threshold, pixel_threshold, metrics = fit_candidate(
            feature_extractor(layer), fit, calibration, val, labels, truth, args.batch_size)
        tuning.append({"layer": layer, "threshold": threshold, "pixel_threshold": pixel_threshold, "validation": metrics})
        quality = (metrics["f2"], metrics["precision"])
        if quality > best:
            best = quality
            selected = {"feature_layer": layer, "image_threshold": threshold, "pixel_threshold": pixel_threshold}
            model.save(args.output / "model.keras")
        del model
        gc.collect()
    tf.keras.backend.clear_session()
    baseline, threshold, pixel_threshold, metrics = fit_candidate(
        pixel_extractor(), fit, calibration, val, labels, truth, args.batch_size)
    baseline.save(args.output / "baseline.keras")
    manifest_digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    metadata = dict(selected, model_version="mobilenet-gaussian-v1", category="bottle", input_size=160,
                    alpha=.35, seed=manifest["seed"], split_sha256=manifest_digest, split_counts=manifest["counts"],
                    objective="validation F2, tie-break on precision; no test access",
                    preprocessing="RGB 0..255; embedded Rescaling(1/127.5, offset=-1); bilinear resize",
                    score="mean of largest 1% of spatial cells",
                    evaluation_status="not yet measured")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (args.output / "baseline_metadata.json").write_text(json.dumps(
        {"image_threshold": threshold, "pixel_threshold": pixel_threshold, "validation": metrics}, indent=2))
    (args.output / "tuning.json").write_text(json.dumps(tuning, indent=2))
    print("Fitting and validation tuning finished. Final test metrics have not been measured.")
    print("Run: python -m scripts.evaluate --root " + str(args.root) + " --manifest " + str(args.manifest) + " --artifacts " + str(args.output))


if __name__ == "__main__":
    main()
