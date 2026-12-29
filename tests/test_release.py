"""Check the published weights load; synthetic input here is not an accuracy test."""
import base64
import io
import os
from pathlib import Path
import tomllib

from PIL import Image
import pytest

from surfacecheck.engine import Engine
from surfacecheck.images import decode_image


@pytest.mark.skipif(os.getenv("SURFACECHECK_RELEASE_TEST") != "1", reason="Published artifact check runs explicitly in GitHub Actions")
def test_published_model_loads_and_serves(tmp_path):
    config = tomllib.loads(Path("docs/streamlit-settings.toml.example").read_text())
    config.update(MODEL_PATH=str(tmp_path / "model.keras"),
                  MODEL_METADATA_PATH=str(tmp_path / "metadata.json"))
    engine = Engine(config)
    engine.load()
    assert engine.ready, engine.error
    assert engine.version == "ksdd2-mobilenet-v1"
    assert engine.meta["test_count"] == 1004

    encoded = io.BytesIO()
    Image.new("RGB", (160, 160), (128, 128, 128)).save(encoded, "PNG")
    image = decode_image(encoded.getvalue(), "image/png")
    result = engine.predict(image)
    assert result["prediction"] in ("defect", "no_defect")
    assert 0 <= result["score"] <= 1
    assert result["raw_score"] is not None
    assert result["threshold"] == engine.threshold
    with Image.open(io.BytesIO(base64.b64decode(result["annotation"].split(",", 1)[1]))) as overlay:
        assert overlay.format == "JPEG"
        assert overlay.size == image.size
