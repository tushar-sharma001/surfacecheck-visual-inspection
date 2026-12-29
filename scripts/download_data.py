"""Download only from an official link obtained through MVTec's access process."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.parse import urlparse

import httpx
from PIL import Image

SOURCE = "https://www.mvtec.com/research-teaching/datasets/mvtec-ad"
HOSTS = ("mvtec.com", "mvtec-datasets.com")
MAX_DOWNLOAD = 800 * 1024 * 1024
MAX_EXTRACTED = 2 * 1024 * 1024 * 1024


def official_url(url):
    parsed = urlparse(url)
    host = parsed.hostname or ""
    return parsed.scheme == "https" and any(host == h or host.endswith("." + h) for h in HOSTS)


def fetch(url, path):
    digest = hashlib.sha256()
    with httpx.Client(timeout=120, follow_redirects=False) as client:
        for _ in range(6):
            if not official_url(url):
                raise ValueError("Use the official download host. No third-party mirrors are accepted.")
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
                            raise ValueError("Archive exceeds 800 MiB. Request the bottle category, not the full dataset.")
                        digest.update(chunk)
                        out.write(chunk)
                return digest.hexdigest(), size
    raise ValueError("Too many redirects from the official source.")


def extract_bottle(archive, destination):
    size = 0
    count = 0
    with tarfile.open(archive, "r:*") as data:
        for member in data:
            parts = Path(member.name).parts
            if "bottle" not in parts:
                continue
            parts = parts[parts.index("bottle"):]
            if member.issym() or member.islnk() or ".." in parts or Path(member.name).is_absolute():
                raise ValueError("Unsafe archive entry.")
            target = destination.joinpath(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                size += member.size
                count += 1
                if size > MAX_EXTRACTED or count > 4000:
                    raise ValueError("Extracted archive exceeds expected limits.")
                target.parent.mkdir(parents=True, exist_ok=True)
                with data.extractfile(member) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)


def validate(root):
    category = root / "bottle"
    training = sorted((category / "train/good").glob("*.png"))
    testing = sorted((category / "test").glob("*/*.png"))
    if len(training) < 20 or len(testing) < 20:
        raise ValueError("Expected bottle/train/good/*.png and bottle/test/<type>/*.png.")
    masks = 0
    for path in training + testing:
        with Image.open(path) as image:
            image.verify()
        if path.parent.parent.name == "test" and path.parent.name != "good":
            mask = category / "ground_truth" / path.parent.name / (path.stem + "_mask.png")
            if not mask.is_file():
                raise ValueError("A defect image is missing its ground-truth mask.")
            with Image.open(mask) as image:
                image.verify()
            masks += 1
    return {"train_normal": len(training), "test_images": len(testing), "defect_masks": masks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/mvtec"))
    parser.add_argument("--archive", type=Path, help="Already-authorized archive in the Codespace")
    parser.add_argument("--accept-terms", action="store_true", help="Confirm you reviewed current CC BY-NC-SA terms and obtained authorized access")
    args = parser.parse_args()
    if not args.accept_terms:
        parser.error("Review the current license and obtain access at " + SOURCE + ", then use --accept-terms.")
    url = os.getenv("MVTEC_ARCHIVE_URL")
    if not args.archive and not url:
        parser.error("Complete MVTec's official form, then add its bottle archive link as Codespaces secret MVTEC_ARCHIVE_URL, or provide --archive. Data was not downloaded.")
    args.root.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=args.root.parent) as temp:
            staging = Path(temp)
            archive = args.archive
            details = {}
            if archive is None:
                archive = staging / "bottle.archive"
                details["archive_sha256"], details["compressed_bytes"] = fetch(url, archive)
            else:
                details["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
                details["compressed_bytes"] = archive.stat().st_size
            extract_bottle(archive, staging / "extracted")
            details.update(validate(staging / "extracted"))
            args.root.mkdir(parents=True, exist_ok=True)
            if (args.root / "bottle").exists():
                raise ValueError("The target bottle directory already exists. Use a fresh --root to avoid mixing versions.")
            shutil.move(str(staging / "extracted/bottle"), str(args.root / "bottle"))
            details.update(source=SOURCE, license="CC BY-NC-SA 4.0", category="bottle")
            (args.root / "provenance.json").write_text(json.dumps(details, indent=2))
            print(json.dumps(details, indent=2))
    except Exception:
        raise SystemExit("Download or validation failed. Check authorized access, archive format, disk space, and the expected directory layout. URLs and credentials are not logged.") from None


if __name__ == "__main__":
    main()
