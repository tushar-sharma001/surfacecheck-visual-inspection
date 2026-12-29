"""Download KolektorSDD2 from the link published by ViCoS Lab."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlparse
import zipfile

import httpx
import numpy as np
from PIL import Image

SOURCE = "https://www.vicos.si/resources/kolektorsdd2/"
DOWNLOAD = "https://go.vicos.si/kolektorsdd2"
MAX_DOWNLOAD = 900 * 1024 * 1024
MAX_EXTRACTED = 3 * 1024 * 1024 * 1024


def official_url(url):
    parsed = urlparse(url)
    host = parsed.hostname or ""
    return parsed.scheme == "https" and (host == "vicos.si" or host.endswith(".vicos.si"))


def fetch(url, path):
    digest = hashlib.sha256()
    with httpx.Client(timeout=120, follow_redirects=False) as client:
        for _ in range(6):
            if not official_url(url):
                raise ValueError("The download left the official vicos.si host.")
            with client.stream("GET", url) as response:
                if response.is_redirect:
                    url = str(response.url.join(response.headers["location"]))
                    continue
                response.raise_for_status()
                size = 0
                with path.open("wb") as out:
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > MAX_DOWNLOAD:
                            raise ValueError("Archive exceeds the 900 MiB safety limit.")
                        digest.update(chunk)
                        out.write(chunk)
                return digest.hexdigest(), size
    raise ValueError("Too many download redirects.")


def extract_archive(archive, destination):
    total = 0
    with zipfile.ZipFile(archive) as data:
        for member in data.infolist():
            parts = Path(member.filename).parts
            if Path(member.filename).is_absolute() or ".." in parts or (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Unsafe archive entry.")
            total += member.file_size
            if total > MAX_EXTRACTED:
                raise ValueError("Extracted archive exceeds 3 GiB.")
            if member.is_dir():
                continue
            target = destination.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with data.open(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def normalize(extracted, root):
    counts = {}
    for split in ("train", "test"):
        folders = [path for path in extracted.rglob(split) if path.is_dir()]
        if len(folders) != 1:
            raise ValueError("Expected one train and one test folder in the official archive.")
        folder = folders[0]
        paths = sorted(path for path in folder.glob("*.png") if not path.stem.lower().endswith("_gt"))
        counts[split] = {"normal": 0, "defect": 0}
        for image_path in paths:
            gt = image_path.with_name(image_path.stem + "_GT.png")
            if not gt.exists():
                gt = image_path.with_name(image_path.stem + "_gt.png")
            if not gt.exists():
                raise ValueError("An image is missing its ground truth mask.")
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(gt) as mask:
                defective = bool(np.asarray(mask.convert("L")).max() > 0)
            label = "defect" if defective else "good"
            counts[split]["defect" if defective else "normal"] += 1
            target = root / "surface" / split / label / image_path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image_path, target)
            if defective:
                target_mask = root / "surface/ground_truth" / split / (image_path.stem + "_mask.png")
                target_mask.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(gt, target_mask)
    expected = {"train": {"normal": 2085, "defect": 246}, "test": {"normal": 894, "defect": 110}}
    if counts != expected:
        raise ValueError("Counts differ from the official 3335-image release; review the data version.")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/ksdd2"))
    args = parser.parse_args()
    if (args.root / "surface").exists():
        parser.error("The dataset already exists. Use another --root to keep versions separate.")
    args.root.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=args.root.parent) as temp:
            staging = Path(temp)
            archive = staging / "ksdd2.zip"
            digest, size = fetch(DOWNLOAD, archive)
            extract_archive(archive, staging / "extracted")
            counts = normalize(staging / "extracted", staging / "normalized")
            args.root.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staging / "normalized/surface"), str(args.root / "surface"))
            info = {"source": SOURCE, "license": "CC BY-NC-SA 4.0", "archive_sha256": digest,
                    "compressed_bytes": size, "counts": counts}
            (args.root / "provenance.json").write_text(json.dumps(info, indent=2))
            print(json.dumps(info, indent=2))
    except Exception as error:
        if isinstance(error, ValueError):
            raise SystemExit(str(error)) from None
        raise SystemExit("Official download failed. Retry later or check source availability; no mirrors or gated workarounds are used.") from None


if __name__ == "__main__":
    main()
