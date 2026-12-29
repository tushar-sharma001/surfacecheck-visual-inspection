"""Report the selected model once on the untouched official test images."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from scripts.baseline import baseline_scores
from scripts.classifier import infer_rows
from scripts.ml import bootstrap, masks, pixel_report, read_manifest, report, rows_for, seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/ksdd2"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/split.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    target = args.artifacts / "evaluation.json"
    if target.exists():
        parser.error("The test set was already evaluated. Preserve this report and do not tune against it.")
    meta = json.loads((args.artifacts / "metadata.json").read_text())
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != meta["split_sha256"]:
        parser.error("Training and evaluation manifests differ.")
    manifest = read_manifest(args.manifest, args.root)
    seed_everything(manifest["seed"])
    rows = rows_for(manifest, "test")
    labels = np.asarray([row["label"] for row in rows])
    model = tf.keras.models.load_model(args.artifacts / "model.keras", compile=False, safe_mode=True)
    scores, maps = infer_rows(model, args.root, rows)
    metrics = report(scores, labels, meta["image_threshold"])
    metrics.update(pixel_report(maps, masks(args.root, rows), meta["pixel_threshold"]))
    metrics["image_bootstrap_95_percent"] = bootstrap(scores, labels, meta["image_threshold"], manifest["seed"])
    baseline = json.loads((args.artifacts / "baseline.json").read_text())
    output = {"split_sha256": meta["split_sha256"], "test_count": len(rows), "seed": manifest["seed"],
              "split": "official test; related training groups excluded",
              "model": metrics,
              "baseline": report(baseline_scores(baseline, args.root, rows), labels, baseline["image_threshold"]),
              "predictions": [{"path": row["path"], "label": row["label"], "raw_score": float(score),
                               "prediction": int(score >= meta["image_threshold"])} for row, score in zip(rows, scores)]}
    target.write_text(json.dumps(output, indent=2))
    meta["evaluation_status"] = "measured"
    meta["test_metrics"] = {key: metrics[key] for key in ("accuracy", "precision", "recall", "f1", "f2", "image_auroc", "pixel_auroc_160px")}
    meta["test_count"] = len(rows)
    (args.artifacts / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({key: value for key, value in output.items() if key != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
