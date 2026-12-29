from surfacecheck.localization import cam_maps
"""A frozen ImageNet backbone and a small, trainable inspection head."""
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

from scripts.ml import INPUT_SIZE, feature_extractor


def image_dataset(root, rows, batch_size=16):
    paths = [str(Path(root) / row["path"]) for row in rows]
    def decode(path):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        image = tf.image.resize(image, (INPUT_SIZE, INPUT_SIZE), method="bilinear", antialias=False)
        return tf.cast(image, tf.float32)
    return tf.data.Dataset.from_tensor_slices(paths).map(decode, num_parallel_calls=1).batch(batch_size).prefetch(1)


def extract(root, rows, layer, batch_size=16):
    backbone = feature_extractor(layer)
    features = np.asarray(backbone.predict(image_dataset(root, rows, batch_size), verbose=0))
    return backbone, features


def make_head(shape, hidden, dropout, learning_rate):
    inputs = tf.keras.Input(shape)
    average = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    maximum = tf.keras.layers.GlobalMaxPooling2D()(inputs)
    x = tf.keras.layers.Concatenate()([average, maximum])
    if hidden:
        x = tf.keras.layers.Dense(hidden, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    score = tf.keras.layers.Dense(1, activation="sigmoid", name="defect_probability")(x)
    head = tf.keras.Model(inputs, score, name="classifier_head")
    head.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                 loss="binary_crossentropy", metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    return head


def combine(backbone, head):
    features = backbone.output
    probability = head(features)
    return tf.keras.Model(backbone.input, [probability, features], name="surfacecheck_classifier")


def infer_rows(model, root, rows, batch_size=16):
    scores, maps = [], []
    for batch in image_dataset(root, rows, batch_size):
        score, heat = cam_maps(model, batch)
        scores.extend(score)
        maps.extend(heat)
    return np.asarray(scores), np.asarray(maps)


def choose_cam_threshold(maps, truth):
    from sklearn.metrics import f1_score
    from scripts.ml import resize_maps
    values = resize_maps(maps).reshape(-1)
    labels = truth.reshape(-1)
    return float(max([.2, .35, .5, .65, .8], key=lambda threshold: f1_score(labels, values >= threshold, zero_division=0)))
