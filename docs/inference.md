# Inference contract

The Streamlit app calls Python functions directly. It does not expose a public prediction REST API.

decode_image(payload, mime_type) accepts a single-frame JPEG, PNG, or WebP, up to 5 MiB, 12 megapixels, and 6000 pixels per dimension. It verifies decoding, transposes EXIF orientation, converts to RGB, and limits the preview to 1024 pixels. Metadata is not retained in the decoded image.

Engine.predict(image) returns:

| Field | Meaning |
| --- | --- |
| prediction | defect, no_defect, or demo_only |
| score | Threshold-relative inspection index, or null in demo mode |
| raw_score | Uncalibrated sigmoid defect score, or null |
| threshold | Validation-selected raw decision threshold, or null |
| uncertain | True within 20% of the decision boundary |
| manual_review | Review suggestion; always true for a demo |
| annotation | JPEG data URI for Grad-CAM overlay, or null |
| explanation | Plain description of what ran and its limits |

The UI adds mode, model_version, elapsed_ms, and fixture metadata. Demo mode validates an upload without making a quality decision. The synthetic sample's fixed overlay is a separate walkthrough fixture.

MODEL_MODE must be demo or real. Real mode requires a compatible native Keras model plus metadata. A missing or invalid artifact leaves the model unavailable.

Streamlit's /_stcore/health endpoint checks the running service. App readiness and model mode are shown in the sidebar; service health alone does not prove model readiness.
