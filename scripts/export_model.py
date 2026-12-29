"""Prepare a reviewed release bundle. This script does not publish anything."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/release"))
    parser.add_argument("--allow-public", action="store_true",
                        help="Confirm you reviewed dataset and pretrained-weight terms for public noncommercial sharing")
    args = parser.parse_args()
    if not args.allow_public:
        parser.error("Review DATASET.md and the current license before preparing a public model artifact.")
    metadata = json.loads((args.artifacts / "metadata.json").read_text())
    if metadata.get("evaluation_status") != "measured":
        parser.error("Evaluate the locked test split before exporting.")
    benchmark = json.loads((args.artifacts / "benchmark.json").read_text())
    if not benchmark.get("within_budget"):
        parser.error("The model has not passed the configured CPU resource budget.")
    args.output.mkdir(parents=True, exist_ok=True)
    names = ["model.keras", "metadata.json", "evaluation.json", "tuning.json", "split.json", "benchmark.json"]
    checksums = []
    for name in names:
        source = args.artifacts / name
        if source.stat().st_size > 32 * 1024 * 1024:
            parser.error("An artifact exceeds the 32 MiB download limit.")
        target = args.output / name
        shutil.copyfile(source, target)
        checksums.append(hashlib.sha256(target.read_bytes()).hexdigest() + "  " + name)
    (args.output / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
    shutil.copyfile("docs/artifact-attribution.md", args.output / "ATTRIBUTION.md")
    print("Release bundle prepared. Review attribution and metrics before publishing with GitHub Releases.")


if __name__ == "__main__":
    main()
