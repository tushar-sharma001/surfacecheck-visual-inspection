"""Create a fixed project split without reusing validation examples for final reporting."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


def difference_hash(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").resize((17, 16)))
    bits = gray[:, 1:] > gray[:, :-1]
    return int.from_bytes(np.packbits(bits.reshape(-1)).tobytes(), "big")


def make_manifest(root, distance=2, seed=42):
    root = root.resolve()
    category = root / "bottle"
    paths = sorted((category / "train/good").glob("*.png")) + sorted((category / "test").glob("*/*.png"))
    if len(paths) < 40:
        raise ValueError("Download and validate the bottle category first.")
    records = []
    hashes = []
    parents = list(range(len(paths)))

    def group(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for path in paths:
        official = "train" if path.parent.parent.name == "train" else "test"
        subtype = path.parent.name
        mask = category / "ground_truth" / subtype / (path.stem + "_mask.png")
        if official == "test" and subtype != "good" and not mask.is_file():
            raise ValueError("Missing ground truth mask.")
        records.append({"path": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "official_split": official, "subtype": subtype, "label": int(subtype != "good"),
                        "mask": str(mask.relative_to(root)) if official == "test" and subtype != "good" else None})
        hashes.append(difference_hash(path))
    for i in range(len(paths)):
        for j in range(i):
            if records[i]["sha256"] == records[j]["sha256"] or (hashes[i] ^ hashes[j]).bit_count() <= distance:
                parents[group(i)] = group(j)
    for i, row in enumerate(records):
        row["group"] = group(i)
    groups = {}
    for row in records:
        groups.setdefault(row["group"], set()).add(row["official_split"])
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError("Related images span official train/test partitions. Review grouping before continuing; do not train through this warning.")
    train = [i for i, row in enumerate(records) if row["official_split"] == "train"]
    test = [i for i, row in enumerate(records) if row["official_split"] == "test"]
    fit, calibration = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(train, groups=[records[i]["group"] for i in train]))
    for positions, split in ((fit, "fit"), (calibration, "calibration")):
        for pos in positions:
            records[train[pos]]["split"] = split
    # The original test set is now development data; final numbers are NOT official MVTec benchmark numbers.
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (_, holdout) in enumerate(folds.split(test, [records[i]["subtype"] for i in test], [records[i]["group"] for i in test])):
        for pos in holdout:
            records[test[pos]]["split"] = "validation" if fold < 2 else "test"
    for split in ("validation", "test"):
        if {r["label"] for r in records if r["split"] == split} != {0, 1}:
            raise ValueError("Both classes are required in validation and test.")
    for split in ("fit", "calibration"):
        if sum(r["split"] == split for r in records) < 5:
            raise ValueError("Too few independent normal groups for a split.")
    split_groups = {}
    for row in records:
        split_groups.setdefault(row["group"], set()).add(row["split"])
    if any(len(values) != 1 for values in split_groups.values()):
        raise ValueError("A related group crossed partitions.")
    return {"version": 1, "seed": seed, "category": "bottle", "hash_distance": distance,
            "strategy": "normal grouped 80/20; official test grouped stratified 2/5 validation, 3/5 locked test",
            "counts": dict(Counter(row["split"] for row in records)), "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/mvtec"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/split.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hash-distance", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Manifest already exists. Preserve it; use a new --output for a new experiment.")
    manifest = make_manifest(args.root, args.hash_distance, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
