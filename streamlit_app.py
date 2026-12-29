from datetime import datetime, timezone
from pathlib import Path
import base64
import hashlib
import io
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
DATASET = "https://www.mvtec.com/research-teaching/datasets/mvtec-ad"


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
    st.markdown('<div class="brand"><span class="brand-icon">SC</span><span>SurfaceCheck<small>VISUAL INSPECTION</small></span></div>', unsafe_allow_html=True)
    st.markdown('<div class="rail-label">WORKSPACE / 01</div>', unsafe_allow_html=True)
    st.markdown("**Inspection workspace**")
    st.caption("A clear view of surface defects, with room for human judgment.")
    st.divider()
    if engine.mode == "real" and engine.ready:
        st.success("TensorFlow model ready")
        st.caption(engine.version)
    elif engine.mode == "demo":
        st.info("Demonstration mode")
        st.caption("Image handling and workflow are available. Trained inference is not enabled.")
    else:
        st.error("Model unavailable")
        st.caption(engine.error)
    st.markdown('<div class="rail-note">Surface details.<br>Clearer decisions.</div>', unsafe_allow_html=True)
    st.link_button("View source", REPO, use_container_width=True)
    st.link_button("Dataset & license", DATASET, use_container_width=True)
    st.caption("Educational portfolio · v0.1")
    st.caption("Session history clears on browser disconnect. Uploads are never written to disk.")

st.markdown('<div class="eyebrow">QUALITY, IN FOCUS</div>', unsafe_allow_html=True)
st.title("Inspection workspace")
st.write("Examine a surface. Understand the signal. Keep a human in the loop.")

if engine.mode == "demo":
    st.info("Explore the workflow. Real-model evaluation is not yet measured. Demonstration results are clearly labeled.")
elif not engine.ready:
    st.error("Model startup failed. Check artifact settings in the host configuration.")
else:
    st.caption("Supported category: MVTec AD bottle. Other objects and capture conditions are outside the evaluated scope.")

inspect_tab, history_tab, model_tab = st.tabs(["Inspect a surface", "Session history", "Model & dataset"])
with inspect_tab:
    left, right = st.columns([1.15, 1], gap="large")
    image = None
    payload_id = "sample"
    name = "Machined flange · synthetic"
    source = None
    with left, st.container(border=True):
        st.markdown('<div class="section-label">01 / INSPECTION IMAGE</div>', unsafe_allow_html=True)
        source = st.radio("Image source", ["Demonstration sample", "Upload product image"], horizontal=True, label_visibility="collapsed")
        if source == "Demonstration sample":
            image = draw_sample()
            st.image(image, caption="Original vector fixture · demonstration only", use_container_width=True)
            st.caption("Machined flange / synthetic image / no dataset material")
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

    with right, st.container(border=True):
        st.markdown('<div class="section-label">02 / INSPECTION RESULT</div>', unsafe_allow_html=True)
        run = st.button("Inspect demo sample" if source == "Demonstration sample" else "Run inspection",
                        type="primary", use_container_width=True,
                        disabled=image is None or (engine.mode == "real" and not engine.ready))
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
                        "Anomaly index": result["score"], "Mode": result["mode"],
                        "Time": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                    })
                    st.session_state.history = st.session_state.history[:8]
                except Exception:
                    st.error("The inspection could not run. Check model readiness and try again. Uploaded image contents are not logged.")
        result = st.session_state.get("result")
        if result:
            if result["mode"] == "demo":
                st.markdown('<span class="badge">DEMONSTRATION ONLY / NO MODEL RUN</span>', unsafe_allow_html=True)
                st.subheader("Demo walkthrough")
            else:
                st.markdown('<span class="badge">TENSORFLOW / CPU INFERENCE</span>', unsafe_allow_html=True)
                st.subheader("Defect detected" if result["prediction"] == "defect" else "No defect detected")
            st.write(result["explanation"])
            st.metric("Anomaly index", "Not measured" if result["score"] is None else f'{result["score"]:.3f}')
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
        with st.container(border=True):
            st.subheader("Illustrated localization" if result["mode"] == "demo" else "Suspicious regions")
            st.caption("Fixed overlay — not model output" if result["mode"] == "demo" else "Orange regions exceed the calibrated pixel threshold.")
            original, overlay = st.columns(2)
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
    approach, provenance, evaluation = st.columns(3, gap="large")
    with approach:
        st.subheader("Small model. Spatial signal.")
        st.write("The training workflow uses a frozen MobileNetV2 backbone and fits normal-feature statistics. It tunes the feature layer and thresholds on validation data, then evaluates once on held-out test data.")
        st.caption("TensorFlow/Keras · CPU · 160 × 160 input")
    with provenance:
        st.subheader("MVTec AD · bottle")
        st.write("Industrial anomaly data from MVTec Software GmbH. CC BY-NC-SA 4.0. Official access is required. Dataset images and masks are not bundled in GitHub.")
        st.link_button("Official dataset source", DATASET)
    with evaluation:
        if engine.ready and engine.mode == "real" and engine.meta.get("evaluation_status") == "measured":
            st.subheader("Held-out test results")
            st.dataframe([{"Metric": key, "Value": value} for key, value in engine.meta["test_metrics"].items()], hide_index=True)
            st.caption(f'Project test split · {engine.meta["test_count"]} images · not the official MVTec benchmark')
        else:
            st.subheader("Not yet measured")
            st.write("Authorized dataset download, fitting, tuning, and evaluation are pending. No accuracy or F1 claims are made. Metrics will come from a saved, leakage-checked test split.")
        st.link_button("Read the model card", REPO + "/blob/feat/surfacecheck/MODEL_CARD.md")
    st.divider()
    st.subheader("Before relying on a result")
    st.write("This is an educational inspection aid, not a release gate. A bottle model does not generalize to arbitrary manufactured parts. Lighting, pose, camera, and background shifts can cause missed defects or false alarms. The synthetic flange only demonstrates the interface.")
    with st.expander("How tuning and evaluation work"):
        st.write("Normal training images are grouped by perceptual similarity before fitting. The official test images are divided into development validation and a locked test partition; this is a project split, not the official MVTec benchmark. Validation selects the feature layer, image threshold, and pixel threshold. Final reporting includes accuracy, precision, recall, F1, F2, confusion matrix, per-class results, image AUROC/AP, pixel AUROC/AP, and pixel F1/IoU.")
        st.write("The selection objective prioritizes defect recall through F2. Scores are not calibrated probabilities. Small test sets produce wide uncertainty intervals; the report includes bootstrap intervals and the exact split manifest.")
st.markdown('<div class="footer"><span>SurfaceCheck / Visual inspection, with context.</span><span>Educational use · Human review required</span></div>', unsafe_allow_html=True)
