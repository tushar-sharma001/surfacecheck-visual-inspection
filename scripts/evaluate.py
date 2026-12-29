"""Evaluate a frozen experiment once. Never use this report to tune thresholds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from scripts.ml import (bootstrap, images, maps_for, masks, pixel_report, read_manifest,
                        report, rows_for, scores_for, seed_everything)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/mvtec"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/split.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    target = args.artifacts / "evaluation.json"
    if target.exists():
        parser.error("The locked test set was already evaluated. Preserve the report; do not tune against it.")
    meta = json.loads((args.artifacts / "metadata.json").read_text())
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != meta["split_sha256"]:
        parser.error("Training and evaluation split manifests differ.")
    manifest = read_manifest(args.manifest, args.root)
    seed_everything(manifest["seed"])
    rows = rows_for(manifest, "test")
    x = images(args.root, rows)
    labels = np.asarray([row["label"] for row in rows])
    truth = masks(args.root, rows)
    output = {"split_sha256": meta["split_sha256"], "test_count": len(rows),
              "not_official_mvtec_benchmark": True, "seed": manifest["seed"]}
    for name, metadata in (("model", meta), ("baseline", json.loads((args.artifacts / "baseline_metadata.json").read_text()))):
        model = tf.keras.models.load_model(args.artifacts / (name + ".keras"), compile=False, safe_mode=True)
        maps = maps_for(model, x)
        scores = scores_for(maps)
        output[name] = report(scores, labels, metadata["image_threshold"])
        output[name].update(pixel_report(maps, truth, metadata["pixel_threshold"]))
        output[name]["image_bootstrap_95_percent"] = bootstrap(scores, labels, metadata["image_threshold"], manifest["seed"])
        if name == "model":
            output["predictions"] = [
                {"path": row["path"], "subtype": row["subtype"], "label": row["label"],
                 "raw_score": float(score), "prediction": int(score >= metadata["image_threshold"])}
                for row, score in zip(rows, scores)]
        del model
        tf.keras.backend.clear_session()
    target.write_text(json.dumps(output, indent=2))
    meta["evaluation_status"] = "measured"
    meta["test_metrics"] = {key: output["model"][key] for key in ("accuracy", "precision", "recall", "f1", "f2", "image_auroc", "pixel_auroc_160px")}
    meta["test_count"] = len(rows)
    (args.artifacts / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in output.items() if k != "predictions"}, indent=2))


if __name__ == "__main__":
    main()
