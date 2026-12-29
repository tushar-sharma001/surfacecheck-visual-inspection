import io
import pytest
from PIL import Image
from surfacecheck.images import decode_image
from surfacecheck.engine import Engine


def image_bytes(size=(64, 64)):
    out = io.BytesIO()
    Image.new("RGB", size, "gray").save(out, "PNG")
    return out.getvalue()


def test_valid_image_and_truthful_demo():
    image = decode_image(image_bytes(), "image/png")
    engine = Engine({"MODEL_MODE": "demo"})
    engine.load()
    result = engine.predict(image)
    assert result["prediction"] == "demo_only"
    assert result["score"] is None and result["annotation"] is None
    assert result["manual_review"]


@pytest.mark.parametrize("payload,mime", [
    (b"broken", "image/png"), (b"<svg/>", "image/svg+xml"),
    (b"x" * (5*1024*1024+1), "image/png"),
    (image_bytes((10, 10)), "image/png"),
])
def test_invalid_images(payload, mime):
    with pytest.raises((ValueError, OSError)):
        decode_image(payload, mime)


def test_failed_real_model_does_not_fall_back():
    engine = Engine({"MODEL_MODE": "real", "MODEL_PATH": "/missing/model.keras",
                     "MODEL_METADATA_PATH": "/missing/meta.json"})
    engine.load()
    assert not engine.ready and engine.mode == "real"
