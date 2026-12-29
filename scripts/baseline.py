"""A small color-and-texture logistic baseline, with no pretrained features."""
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def features(root, rows):
    result = []
    for row in rows:
        with Image.open(Path(root) / row["path"]) as image:
            rgb = np.asarray(image.convert("RGB").resize((64, 64)), dtype="float32") / 255
        gray = rgb.mean(axis=2)
        result.append(np.r_[rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1)),
                            np.abs(np.diff(gray, axis=0)).mean(), np.abs(np.diff(gray, axis=1)).mean()])
    return np.asarray(result)


def fit_baseline(root, rows):
    x = features(root, rows)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
    model.fit(scaler.transform(x), [row["label"] for row in rows])
    return {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}


def baseline_scores(model, root, rows):
    x = (features(root, rows) - np.asarray(model["mean"])) / np.asarray(model["scale"])
    logits = x @ np.asarray(model["coef"]) + model["intercept"]
    return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
