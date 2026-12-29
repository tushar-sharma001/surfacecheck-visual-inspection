from datetime import datetime, timezone
from pathlib import Path
import base64
import hashlib
import io
import json
import os
import threading
import time

from PIL import Image
import streamlit as st

from surfacecheck.demo import draw_sample, walkthrough
from surfacecheck.engine import Engine
from surfacecheck.images import decode_image

st.set_page_config(page_title="SurfaceCheck · Visual inspection", page_icon=":material/center_focus_strong:", layout="wide")
st.markdown("<style>" + Path("assets/style.css").read_text() + "</style>", unsafe_allow_html=True)

REPO = "https://github.com/tushar-sharma001/surfacecheck-visual-inspection"
DATASET = "https://www.vicos.si/resources/kolektorsdd2/"
PUBLISHED_EVALUATION = json.loads(Path("docs/evaluation.json").read_text())


@st.cache_resource(show_spinner="Preparing the inspection workspace…")
def load_engine():
    keys = ("MODEL_MODE", "MODEL_URL", "MODEL_SHA256", "MODEL_METADATA_URL",
            "MODEL_METADATA_SHA256", "MODEL_PATH", "MODEL_METADATA_PATH")
    config = {key: os.environ[key] for key in keys if key in os.environ}
    try:
        config.update({key: str(st.secrets[key]) for key in keys if key in st.secrets})
    except FileNotFoundError:
        pass
    engine = Engine(config)
    engine.load()
    return engine, threading.Lock()


def reset_session():
    st.session_state.history = []
    st.session_state.pop("result", None)


engine, model_lock = load_engine()
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    with st.container(key="sidebar-brand"):
        st.markdown('<div class="brand"><span class="brand-icon">SC</span><span>SurfaceCheck<small>VISUAL INSPECTION</small></span></div>', unsafe_allow_html=True)
    with st.container(key="sidebar-workspace"):
        st.markdown('<div class="rail-label">WORKSPACE / 01</div>', unsafe_allow_html=True)
        st.markdown("**Inspection workspace**")
        st.caption("A clear view of surface defects, with room for human judgment.")
    with st.container(key="sidebar-model"):
        st.markdown('<div class="rail-label">MODEL STATUS</div>', unsafe_allow_html=True)
        if engine.mode == "real" and engine.ready:
            st.success("TensorFlow model ready")
            st.caption(engine.version)
        elif engine.mode == "demo":
            st.info("Demonstration mode")
            st.caption("Explore the workflow without a trained prediction.")
        else:
            st.error("Model unavailable")
            st.caption(engine.error)
    with st.container(key="sidebar-links"):
        st.link_button("View source", REPO, use_container_width=True)
        st.link_button("Dataset & license", DATASET, use_container_width=True)
    with st.container(key="sidebar-footer"):
        st.markdown('<p class="rail-note">Surface details.<br>Clearer decisions.</p>', unsafe_allow_html=True)
        st.caption("Educational portfolio · v0.1")
        st.caption("Uploads stay in session memory and are never written to disk.")

with st.container(key="workspace-heading"):
    st.markdown('<div class="eyebrow">QUALITY, IN FOCUS</div>', unsafe_allow_html=True)
    st.title("Inspection workspace")
    st.write("Examine a surface. Understand the signal. Keep a human in the loop.")

    if engine.mode == "demo":
        st.info("Demonstration mode is active. The published model has measured test results in Model & dataset. Connect its release settings to enable trained inference.")
    elif not engine.ready:
        st.error("Model startup failed. Check artifact settings in the host configuration.")
    else:
        st.caption("Supported category: KolektorSDD2 surfaces. Other objects and capture conditions are outside the evaluated scope.")

inspect_tab, history_tab, model_tab = st.tabs(["Inspect a surface", "Session history", "Model & dataset"])
with inspect_tab:
    with st.container(key="inspection-grid"):
        left, right = st.columns(2, gap="medium", border=True)
    image = None
    payload_id = "sample"
    name = "Machined flange · synthetic"
    source = None
    with left, st.container(key="inspection-image"):
        st.markdown('<div class="section-label">01 / INSPECTION IMAGE</div>', unsafe_allow_html=True)
        source = st.radio("Image source", ["Demonstration sample", "Upload product image"], horizontal=True, label_visibility="collapsed")
        if source == "Demonstration sample":
            image = draw_sample()
            st.image(image, caption="Machined flange · synthetic demonstration image", use_container_width=True)

        else:
            payload_id = "empty-upload"
            uploaded = st.file_uploader("Choose a product image", type=["jpg", "jpeg", "png", "webp"], help="Up to 5 MiB. Single frame. Maximum 12 megapixels. Images are processed in memory.")
            if uploaded is not None:
                raw = uploaded.getvalue()
                payload_id = hashlib.sha256(raw).hexdigest()
                name = uploaded.name
                try:
                    image = decode_image(raw, uploaded.type)
                    st.image(image, caption="Selected image · processed in memory", use_container_width=True)
                    st.text(name)
                    st.caption(f"{len(raw) / 1024 / 1024:.2f} MiB · metadata removed during decoding")
                except ValueError as exc:
                    st.error(str(exc))
            else:
                st.caption("JPEG, PNG, or WebP · up to 5 MiB")
    # Clear stale results when the selected image changes.
    if st.session_state.get("input_id") != payload_id:
        st.session_state.pop("result", None)
        st.session_state.input_id = payload_id

    with right, st.container(key="inspection-result"):
        st.markdown('<div class="section-label">02 / INSPECTION RESULT</div>', unsafe_allow_html=True)
        result_area = st.container(key="inspection-result-body")
        with st.container(key="inspection-actions"):
            run = st.button("Inspect demo sample" if source == "Demonstration sample" else "Run inspection",
                            type="primary", use_container_width=True,
                            disabled=image is None or (engine.mode == "real" and not engine.ready))
            st.caption("Processed in memory · no uploaded image is saved")
        if run and image is not None:
            with st.spinner("Inspecting the image…"):
                start = time.perf_counter()
                try:
                    if source == "Demonstration sample":
                        result = walkthrough()
                        result["fixture"] = True
                    elif not engine.ready:
                        raise ValueError("The model is unavailable.")
                    elif not model_lock.acquire(blocking=False):
                        raise ValueError("Another inspection is running.")
                    else:
                        try:
                            result = engine.predict(image)
                        finally:
                            model_lock.release()
                        result.update(mode=engine.mode, model_version=engine.version, fixture=False)
                    result["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
                    st.session_state.result = result
                    label = {"defect": "Defect", "no_defect": "No defect", "demo_only": "Demo only"}[result["prediction"]]
                    st.session_state.history.insert(0, {
                        "Image": name, "Result": label,
                        "Inspection index": result["score"], "Mode": result["mode"],
                        "Time": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                    })
                    st.session_state.history = st.session_state.history[:8]
                except Exception:
                    st.error("The inspection could not run. Check model readiness and try again. Uploaded image contents are not logged.")
        result = st.session_state.get("result")
        with result_area:
            if result:
                if result["mode"] == "demo":
                    st.markdown('<span class="badge">DEMONSTRATION ONLY / NO MODEL RUN</span>', unsafe_allow_html=True)
                    st.subheader("Demo walkthrough")
                else:
                    st.markdown('<span class="badge">TENSORFLOW / CPU INFERENCE</span>', unsafe_allow_html=True)
                    st.subheader("Defect detected" if result["prediction"] == "defect" else "No defect detected")
                st.write(result["explanation"])
                st.metric("Inspection index", "Not measured" if result["score"] is None else f'{result["score"]:.3f}')
                if result["score"] is not None:
                    st.caption("0–1 display index · 0.5 decision boundary · not a probability or confidence estimate")
                    st.caption(f'Raw score {result["raw_score"]:.3f} / threshold {result["threshold"]:.3f}')
                if result["manual_review"]:
                    st.warning("Manual review recommended. " + ("A demonstration cannot determine product quality." if result["mode"] == "demo" else "The signal is close to the decision threshold."))
                timing = "fixed fixture" if result["mode"] == "demo" else f'{result["elapsed_ms"]:.1f} ms processing'
                st.caption(result["model_version"] + " · " + timing)
            else:
                st.markdown('<div class="empty-result"><div class="target">⌖</div><h3>A closer look starts here.</h3><p>Upload a product image or try the sample to explore the result and review guidance.</p></div>', unsafe_allow_html=True)
                st.caption("IMAGE → INSPECTION → REVIEW")
    if image is not None and result and (result.get("fixture") or result.get("annotation")):
        with st.container(border=True, key="inspection-comparison"):
            st.subheader("Illustrated localization" if result["mode"] == "demo" else "Suspicious regions")
            st.caption("Fixed overlay — not model output" if result["mode"] == "demo" else "Grad-CAM highlights model evidence; the overlay is not a segmentation mask.")
            original, overlay = st.columns(2, gap="medium")
            with original:
                st.image(image, caption="Original", use_container_width=True)
            with overlay:
                if result.get("fixture"):
                    annotated = draw_sample(annotated=True)
                else:
                    annotated = Image.open(io.BytesIO(base64.b64decode(result["annotation"].split(",", 1)[1])))
                st.image(annotated, caption="Demonstration overlay" if result["mode"] == "demo" else "Feature anomaly overlay", use_container_width=True)
    if image is not None:
        image.close()

with history_tab:
    st.subheader("Recent inspections")
    st.caption("Up to eight results in the active Streamlit session. This table stores metadata, not uploaded images. There is no database or browser local storage.")
    if st.session_state.history:
        st.dataframe(st.session_state.history, hide_index=True, use_container_width=True)
        st.button("Clear session history", on_click=reset_session)
    else:
        st.info("A fresh inspection session. Your recent results will appear here.")

with model_tab:
    st.markdown('<div class="eyebrow">BEHIND THE INSPECTION</div>', unsafe_allow_html=True)
    st.header("Transparent by design.")
    with st.container(key="model-grid"):
        approach, provenance, evaluation = st.columns(3, gap="medium", border=True)
    with approach:
        st.subheader("Small model. Spatial signal.")
        st.write("The workflow trains a small classifier head on frozen MobileNetV2 features. Validation selects feature layers, head size, dropout, learning rate, and decision thresholds. The official test set stays locked until the model is selected.")
        st.caption("TensorFlow/Keras · CPU · 160 × 160 input")
    with provenance:
        st.subheader("KolektorSDD2")
        st.write("Industrial surface data from Kolektor Group and ViCoS Lab. CC BY-NC-SA 4.0. The downloader uses the official public source. Images and masks stay outside GitHub.")
        st.link_button("Official dataset source", DATASET)
    with evaluation:
        if engine.ready and engine.mode == "real" and engine.meta.get("evaluation_status") == "measured":
            st.subheader("Held-out test results")
            st.dataframe([{"Metric": key, "Value": value} for key, value in engine.meta["test_metrics"].items()], hide_index=True)
            st.caption(f'Official test split · {engine.meta["test_count"]} images · related training groups excluded')
        else:
            st.subheader("Published model results")
            measured = PUBLISHED_EVALUATION["model"]
            st.dataframe([{"Metric": label, "Value": f"{measured[key] * 100:.2f}%"} for key, label in
                          (("accuracy", "Accuracy"), ("precision", "Defect precision"),
                           ("recall", "Defect recall"), ("f1", "Defect F1"))], hide_index=True)
            st.caption("1,004 official test images · published model v1 · training on Colab free CPU")
        st.link_button("Read the model card", REPO + "/blob/main/MODEL_CARD.md")
    st.warning("On the held-out test set, model v1 missed 21 defects and raised 72 false alarms. Defect precision was 55.28%. Grad-CAM is coarse evidence, not a defect boundary.")
    st.divider()
    st.subheader("Before relying on a result")
    st.write("This is an educational inspection aid, not a release gate. A model trained on KolektorSDD2 surfaces does not generalize to arbitrary manufactured parts. Lighting, pose, camera, and background shifts can cause missed defects or false alarms. The synthetic flange only demonstrates the interface.")
    with st.expander("How tuning and evaluation work"):
        st.write("The official training images are grouped by perceptual similarity before an 80/20 train/validation split. Related training groups overlapping the official test set are excluded. Validation selects hyperparameters and thresholds. Final reporting includes accuracy, precision, recall, F1, F2, confusion matrix, per-class results, image AUROC/AP, and coarse Grad-CAM localization metrics at 160 pixels.")
        st.write("The selection objective prioritizes defect recall through F2. Scores are not calibrated probabilities. Small test sets produce wide uncertainty intervals; the report includes bootstrap intervals and the exact split manifest.")
st.markdown('<div class="footer"><span>SurfaceCheck / Visual inspection, with context.</span><span>Educational use · Human review required</span></div>', unsafe_allow_html=True)
