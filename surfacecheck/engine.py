"""One CPU model, no request persistence, no silent demo fallback."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np
from PIL import Image

MAX_ARTIFACT = 32 * 1024 * 1024


def download_artifact(url: str, target: Path, expected: str):
    if urlparse(url).scheme != "https" or not expected or len(expected) != 64:
        raise ValueError("Artifact requires HTTPS and a SHA-256 digest")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    digest = hashlib.sha256()
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            size = 0
            with partial.open("wb") as out:
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > MAX_ARTIFACT:
                        raise ValueError("Artifact exceeds 32 MiB")
                    digest.update(chunk)
                    out.write(chunk)
        if digest.hexdigest() != expected.lower():
            raise ValueError("Artifact checksum mismatch")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


class Engine:
    def __init__(self, config=None):
        self.config = dict(os.environ) if config is None else config
        self.mode = self.config.get("MODEL_MODE", "demo")
        self.ready = False
        self.model = None
        self.version = "demo-v1"
        self.error = None

    def load(self):
        if self.mode not in ("demo", "real"):
            self.error = "Invalid MODEL_MODE"
            return
        if self.mode == "demo":
            self.ready = True
            return
        try:
            # Limit CPU threads so a small host stays responsive.
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
            os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
            os.environ.setdefault("OMP_NUM_THREADS", "1")
            import tensorflow as tf
            if tf.config.threading.get_intra_op_parallelism_threads() != 1:
                tf.config.threading.set_intra_op_parallelism_threads(1)
            if tf.config.threading.get_inter_op_parallelism_threads() != 1:
                tf.config.threading.set_inter_op_parallelism_threads(1)
            model_path = Path(self.config.get("MODEL_PATH", "artifacts/model.keras"))
            meta_path = Path(self.config.get("MODEL_METADATA_PATH", "artifacts/metadata.json"))
            if self.config.get("MODEL_URL"):
                download_artifact(self.config["MODEL_URL"], model_path, self.config.get("MODEL_SHA256", ""))
                download_artifact(self.config["MODEL_METADATA_URL"], meta_path, self.config.get("MODEL_METADATA_SHA256", ""))
            self.meta = json.loads(meta_path.read_text())
            self.threshold = float(self.meta["image_threshold"])
            self.pixel_threshold = float(self.meta["pixel_threshold"])
            if not np.isfinite([self.threshold, self.pixel_threshold]).all() or min(self.threshold, self.pixel_threshold) <= 0:
                raise ValueError("Invalid thresholds")
            if self.meta.get("category") != "kolektor_surface" or self.meta.get("input_size") != 160:
                raise ValueError("Unsupported artifact configuration")
            self.model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
            self.version = str(self.meta["model_version"])
            # No warmup: benchmark startup and first inference separately.
            self.ready = True
        except Exception:
            # URLs may carry signed credentials. Never include exception strings in logs.
            self.error = "Model load failed. Check artifact configuration and dependency profile."
            self.ready = False

    def predict(self, image: Image.Image):
        if self.mode == "demo":
            return dict(prediction="demo_only", score=None, raw_score=None, threshold=None,
                        uncertain=True, manual_review=True, annotation=None,
                        explanation="Demonstration mode: this upload was validated, but no trained model was run. No quality decision was made.")
        import tensorflow as tf
        from .localization import cam_maps
        x = tf.image.resize(np.asarray(image, dtype="float32"), (160, 160), method="bilinear")[None]
        probability, maps = cam_maps(self.model, x)
        heat = maps[0]
        raw = float(probability[0])
        if not np.isfinite(heat).all() or not np.isfinite(raw):
            raise ValueError("Non-finite model output")
        ratio = raw / self.threshold
        score = float(ratio / (1 + ratio))
        uncertain = bool(0.8 <= ratio <= 1.2)
        overlay = np.asarray(image.copy(), dtype=np.float32)
        mask = np.asarray(Image.fromarray(heat.astype("float32")).resize(image.size, Image.Resampling.BILINEAR)) >= self.pixel_threshold
        overlay[mask] = overlay[mask] * 0.45 + np.array([230, 97, 45]) * 0.55
        buffer = io.BytesIO()
        Image.fromarray(overlay.astype("uint8")).save(buffer, format="JPEG", quality=82)
        return dict(prediction="defect" if ratio >= 1 else "no_defect", score=score,
                    raw_score=raw, threshold=self.threshold, uncertain=uncertain,
                    manual_review=uncertain,
                    annotation="data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(),
                    explanation=("The model found features associated with surface defects." if ratio >= 1 else "The defect score is below the validation-selected threshold.")
                    + " The inspection index is not calibrated confidence. Grad-CAM shows coarse model evidence, not a defect boundary. "
                    + ("Near the decision threshold; manual review recommended." if uncertain else "Check capture conditions and domain fit before using this result."))
