import json
import numpy as np
import tensorflow as tf
from PIL import Image

from scripts.classifier import combine, make_head
from scripts.ml import choose_threshold, feature_extractor, report, seed_everything
from surfacecheck.engine import Engine
from surfacecheck.localization import cam_maps


def test_tensorflow_roundtrip_and_inference(tmp_path):
    seed_everything(42)
    normal = np.random.default_rng(42).uniform(0, 255, (2, 160, 160, 3)).astype("float32")
    # Random initialization verifies the pipeline; it is not an evaluation result.
    backbone = feature_extractor("block_6_expand_relu", weights=None)
    head = make_head(backbone.output_shape[1:], hidden=0, dropout=.1, learning_rate=.001)
    model = combine(backbone, head)
    before, _ = cam_maps(model, normal[:1])
    path = tmp_path / "model.keras"
    model.save(path)
    restored = tf.keras.models.load_model(path, compile=False, safe_mode=True)
    np.testing.assert_allclose(cam_maps(restored, normal[:1])[0], before, atol=1e-5)
    meta = tmp_path / "metadata.json"
    meta.write_text(json.dumps({"image_threshold": .5, "pixel_threshold": .5,
                                "category": "kolektor_surface", "input_size": 160, "model_version": "test-only"}))
    engine = Engine({"MODEL_MODE": "real", "MODEL_PATH": str(path), "MODEL_METADATA_PATH": str(meta)})
    engine.load()
    assert engine.ready, engine.error
    output = engine.predict(Image.fromarray(normal[0].astype("uint8")))
    assert output["prediction"] in ("defect", "no_defect")
    assert 0 <= output["score"] <= 1
    assert output["annotation"].startswith("data:image/jpeg;base64,")


def test_validation_threshold_and_report():
    scores = np.array([.1, .2, 1.5, 2.0])
    labels = np.array([0, 0, 1, 1])
    threshold = choose_threshold(scores, labels, np.array([.1, .2, .3]))
    result = report(scores, labels, threshold)
    assert result["recall"] == 1
    assert result["confusion_matrix_normal_defect"] == [[2, 0], [0, 2]]
