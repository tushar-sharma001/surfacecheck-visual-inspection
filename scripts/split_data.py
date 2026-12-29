"""Keep the official test set locked and group similar images before validation splitting."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold


def difference_hash(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").resize((17, 16)))
    return int.from_bytes(np.packbits((gray[:, 1:] > gray[:, :-1]).reshape(-1)).tobytes(), "big")


def make_manifest(root, distance=2, seed=42):
    root = root.resolve()
    paths = sorted((root / "surface/train").glob("*/*.png")) + sorted((root / "surface/test").glob("*/*.png"))
    if len(paths) < 40:
        raise ValueError("Download and validate KolektorSDD2 first.")
    records, hashes = [], []
    parents = list(range(len(paths)))

    def group(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for path in paths:
        official = path.parent.parent.name
        defective = path.parent.name != "good"
        mask = root / "surface/ground_truth" / official / (path.stem + "_mask.png")
        if defective and not mask.is_file():
            raise ValueError("Missing defect mask.")
        records.append({"path": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "official_split": official, "subtype": path.parent.name, "label": int(defective),
                        "mask": str(mask.relative_to(root)) if defective else None})
        hashes.append(difference_hash(path))
    for i in range(len(paths)):
        for j in range(i):
            if records[i]["sha256"] == records[j]["sha256"] or (hashes[i] ^ hashes[j]).bit_count() <= distance:
                parents[group(i)] = group(j)
    for i, row in enumerate(records):
        row["group"] = group(i)
    test_groups = {r["group"] for r in records if r["official_split"] == "test"}
    for row in records:
        row["split"] = "test" if row["official_split"] == "test" else "excluded" if row["group"] in test_groups else "fit"
    train = [i for i, r in enumerate(records) if r["split"] == "fit"]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    _, validation = next(folds.split(train, [records[i]["label"] for i in train], [records[i]["group"] for i in train]))
    for pos in validation:
        records[train[pos]]["split"] = "validation"
    for split in ("fit", "validation", "test"):
        if {r["label"] for r in records if r["split"] == split} != {0, 1}:
            raise ValueError("Both classes are required in each split.")
    membership = {}
    for row in records:
        if row["split"] != "excluded":
            membership.setdefault(row["group"], set()).add(row["split"])
    if any(len(values) != 1 for values in membership.values()):
        raise ValueError("A related group crossed partitions.")
    return {"version": 2, "seed": seed, "category": "kolektor_surface", "hash_distance": distance,
            "strategy": "official train grouped stratified 80/20 fit/validation; official test locked; overlapping train groups excluded",
            "counts": dict(Counter(r["split"] for r in records)),
            "class_counts": {split: dict(Counter(str(r["label"]) for r in records if r["split"] == split)) for split in ("fit", "validation", "test", "excluded")},
            "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/ksdd2"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/split.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hash-distance", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Manifest already exists. Preserve it; use a new --output for a new experiment.")
    manifest = make_manifest(args.root, args.hash_distance, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({key: manifest[key] for key in ("counts", "class_counts", "strategy")}, indent=2))


if __name__ == "__main__":
    main()
