"""Train the inspection head and tune settings without opening the test set."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from scripts.classifier import (choose_cam_threshold, combine, extract, infer_rows, make_head)
from scripts.ml import choose_threshold, masks, read_manifest, report, rows_for, seed_everything
from scripts.baseline import fit_baseline, baseline_scores

PRESETS = [
    {"hidden": 0, "dropout": .1, "learning_rate": .001},
    {"hidden": 32, "dropout": .2, "learning_rate": .001},
    {"hidden": 32, "dropout": .3, "learning_rate": .0003},
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/ksdd2"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/split.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--layers", nargs="+", default=["block_6_expand_relu", "block_13_expand_relu", "out_relu"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    manifest = read_manifest(args.manifest, args.root)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "metadata.json").exists():
        parser.error("Use a new --output for a new experiment. Preserve the old experiment and its test report.")
    fit_rows, val_rows = rows_for(manifest, "fit"), rows_for(manifest, "validation")
    y_fit = np.asarray([row["label"] for row in fit_rows], dtype="float32")
    y_val = np.asarray([row["label"] for row in val_rows], dtype="float32")
    counts = np.bincount(y_fit.astype(int))
    weights = {label: len(y_fit) / (2 * count) for label, count in enumerate(counts)}
    trials, selected = [], None
    best = (-1.0, -1.0)
    for layer in args.layers:
        tf.keras.backend.clear_session()
        seed_everything(manifest["seed"])
        backbone, fit_features = extract(args.root, fit_rows, layer, args.batch_size)
        from scripts.classifier import image_dataset
        val_features = np.asarray(backbone.predict(image_dataset(args.root, val_rows, args.batch_size), verbose=0))
        for trial, preset in enumerate(PRESETS):
            tf.keras.utils.set_random_seed(manifest["seed"])
            head = make_head(fit_features.shape[1:], **preset)
            history = head.fit(fit_features, y_fit, validation_data=(val_features, y_val), batch_size=32,
                               epochs=args.epochs, class_weight=weights, shuffle=True, verbose=2,
                               callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=5,
                                                                          min_delta=1e-4, restore_best_weights=True)])
            scores = np.asarray(head.predict(val_features, batch_size=32, verbose=0)).reshape(-1)
            threshold = choose_threshold(scores, y_val, scores[y_val == 0])
            metrics = report(scores, y_val, threshold)
            trials.append(dict(layer=layer, **preset, epochs_run=len(history.history["loss"]),
                               threshold=threshold, validation=metrics))
            quality = (metrics["f2"], metrics["precision"])
            if quality > best:
                best = quality
                selected = dict(feature_layer=layer, **preset, image_threshold=threshold)
                combine(backbone, head).save(args.output / "model.keras")
            print(json.dumps({"layer": layer, "trial": trial, "validation_f2": metrics["f2"], "validation_f1": metrics["f1"]}))
            del head
            gc.collect()
        del backbone, fit_features, val_features
        gc.collect()
    tf.keras.backend.clear_session()
    winner = tf.keras.models.load_model(args.output / "model.keras", compile=False, safe_mode=True)
    _, maps = infer_rows(winner, args.root, val_rows, args.batch_size)
    pixel_threshold = choose_cam_threshold(maps, masks(args.root, val_rows))
    baseline = fit_baseline(args.root, fit_rows)
    baseline_val = baseline_scores(baseline, args.root, val_rows)
    baseline["image_threshold"] = choose_threshold(baseline_val, y_val, baseline_val[y_val == 0])
    baseline["validation"] = report(baseline_val, y_val, baseline["image_threshold"])
    metadata = dict(selected, model_version="ksdd2-mobilenet-v1", model_kind="classifier",
                    category="kolektor_surface", input_size=160, alpha=.35, seed=manifest["seed"],
                    pixel_threshold=pixel_threshold, split_counts=manifest["counts"],
                    split_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    objective="validation F2, tie-break on precision; test labels unused",
                    preprocessing="RGB 0..255; TensorFlow bilinear resize 160x160; embedded Rescaling(1/127.5, offset=-1)",
                    localization="Grad-CAM; coarse model evidence, not a segmentation model",
                    evaluation_status="not yet measured")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (args.output / "baseline.json").write_text(json.dumps(baseline, indent=2))
    (args.output / "tuning.json").write_text(json.dumps(trials, indent=2))
    print("Training and validation tuning finished. Final test metrics have not been measured.")


if __name__ == "__main__":
    main()
