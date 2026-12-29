"""Grad-CAM explains classifier evidence; it does not outline ground-truth defects."""
import numpy as np
import tensorflow as tf


def cam_maps(model, x):
    feature_model = tf.keras.Model(model.inputs, model.outputs[1])
    features = feature_model(x, training=False)
    with tf.GradientTape() as tape:
        tape.watch(features)
        probability = model.get_layer("classifier_head")(features, training=False)
    gradients = tape.gradient(probability, features)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))
    heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat, axis=(1, 2), keepdims=True))
    return np.asarray(probability).reshape(-1), np.asarray(heat)
