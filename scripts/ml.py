"""Shared preprocessing, model construction, and reporting helpers."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score, fbeta_score,
                             jaccard_score, precision_score, recall_score, roc_auc_score)

from surfacecheck.scoring import image_score

INPUT_SIZE = 160


def read_manifest(path, root):
    manifest = json.loads(Path(path).read_text())
    for row in manifest["records"]:
        target = Path(root) / row["path"]
        if hashlib.sha256(target.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Dataset content changed after the split was created.")
    membership = {}
    for row in manifest["records"]:
        if row["split"] != "excluded":
            membership.setdefault(row["group"], set()).add(row["split"])
    if any(len(value) != 1 for value in membership.values()):
        raise ValueError("Related images cross split boundaries.")
    return manifest


def rows_for(manifest, split):
    return [row for row in manifest["records"] if row["split"] == split]


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR), dtype=np.float32)


def images(root, rows):
    return np.stack([rgb(Path(root) / row["path"]) for row in rows])


def masks(root, rows):
    values = []
    for row in rows:
        if row["mask"]:
            with Image.open(Path(root) / row["mask"]) as image:
                values.append(np.asarray(image.convert("L").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.NEAREST)) > 0)
        else:
            values.append(np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=bool))
    return np.stack(values)


def seed_everything(seed):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    if tf.config.threading.get_intra_op_parallelism_threads() != 1:
        tf.config.threading.set_intra_op_parallelism_threads(1)
    if tf.config.threading.get_inter_op_parallelism_threads() != 1:
        tf.config.threading.set_inter_op_parallelism_threads(1)


def feature_extractor(layer_name, weights="imagenet"):
    import tensorflow as tf
    inputs = tf.keras.Input((INPUT_SIZE, INPUT_SIZE, 3))
    scaled = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    backbone = tf.keras.applications.MobileNetV2(include_top=False, weights=weights, alpha=.35,
                                                input_shape=(INPUT_SIZE, INPUT_SIZE, 3))
    feature = tf.keras.Model(backbone.input, backbone.get_layer(layer_name).output)
    feature.trainable = False
    return tf.keras.Model(inputs, feature(scaled, training=False))


def fit_gaussian(extractor, normal, batch_size=8):
    import tensorflow as tf
    features = np.asarray(extractor.predict(normal, batch_size=batch_size, verbose=0))
    mean = features.mean(axis=0)
    variance = np.maximum(features.var(axis=0), 1e-3)
    norm = tf.keras.layers.Normalization(axis=(1, 2, 3), mean=mean, variance=variance)
    normalized = norm(extractor.output)
    squared = tf.keras.layers.Multiply()([normalized, normalized])
    heat = tf.keras.layers.Conv2D(1, 1, use_bias=False, trainable=False,
                                 kernel_initializer=tf.keras.initializers.Constant(1 / features.shape[-1]))(squared)
    return tf.keras.Model(extractor.input, heat, name="surfacecheck_anomaly")


def pixel_extractor():
    import tensorflow as tf
    inputs = tf.keras.Input((INPUT_SIZE, INPUT_SIZE, 3))
    output = tf.keras.layers.Rescaling(1 / 255)(inputs)
    output = tf.keras.layers.Resizing(40, 40, interpolation="bilinear")(output)
    return tf.keras.Model(inputs, output)


def maps_for(model, x, batch_size=8):
    return np.asarray(model.predict(x, batch_size=batch_size, verbose=0))[..., 0]


def resize_maps(maps):
    return np.stack([np.asarray(Image.fromarray(h.astype("float32")).resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)) for h in maps])


def choose_threshold(scores, labels, normal_scores):
    unique = np.unique(scores)
    candidates = np.r_[np.quantile(normal_scores, [.95, .975, .99, .995]),
                       unique * (1 - 1e-6), unique * (1 + 1e-6)]
    candidates = candidates[np.isfinite(candidates) & (candidates > 1e-8)]
    def quality(threshold):
        pred = scores >= threshold
        return (fbeta_score(labels, pred, beta=2, zero_division=0),
                precision_score(labels, pred, zero_division=0), float(threshold))
    return float(max(candidates, key=quality))


def choose_pixel_threshold(validation_maps, truth, normal_maps):
    candidates = np.quantile(normal_maps, [.98, .99, .995, .999, .9995])
    resized = resize_maps(validation_maps).reshape(-1)
    truth = truth.reshape(-1)
    best = max(candidates, key=lambda t: f1_score(truth, resized >= t, zero_division=0))
    return max(float(best), 1e-8)


def report(scores, labels, threshold):
    pred = scores >= threshold
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "f2": float(fbeta_score(labels, pred, beta=2, zero_division=0)),
        "image_auroc": float(roc_auc_score(labels, scores)),
        "image_average_precision": float(average_precision_score(labels, scores)),
        "confusion_matrix_normal_defect": confusion_matrix(labels, pred, labels=[0, 1]).tolist(),
        "per_class": classification_report(labels, pred, labels=[0, 1], target_names=["normal", "defect"],
                                           zero_division=0, output_dict=True)
    }


def pixel_report(maps, truth, threshold):
    scores = resize_maps(maps).reshape(-1)
    labels = truth.reshape(-1)
    pred = scores >= threshold
    return {
        "pixel_auroc_160px": float(roc_auc_score(labels, scores)),
        "pixel_average_precision_160px": float(average_precision_score(labels, scores)),
        "pixel_f1_160px": float(f1_score(labels, pred, zero_division=0)),
        "pixel_iou_160px": float(jaccard_score(labels, pred, zero_division=0)),
        "pixel_threshold": float(threshold)
    }


def bootstrap(scores, labels, threshold, seed=42, repeats=500):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == label) for label in (0, 1)]
    results = {"accuracy": [], "f1": [], "recall": []}
    for _ in range(repeats):
        take = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        pred = scores[take] >= threshold
        results["accuracy"].append(accuracy_score(labels[take], pred))
        results["f1"].append(f1_score(labels[take], pred, zero_division=0))
        results["recall"].append(recall_score(labels[take], pred, zero_division=0))
    return {name: np.quantile(values, [.025, .975]).tolist() for name, values in results.items()}


def scores_for(maps):
    return np.asarray([image_score(h) for h in maps])
