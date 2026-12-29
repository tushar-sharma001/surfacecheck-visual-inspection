# Architecture

```mermaid
flowchart LR
    B[Browser] --> S[Streamlit session]
    S --> V[In-memory image validation]
    V --> M[Cached TensorFlow CPU model]
    M --> C[Score and Grad-CAM]
    C --> S
    G[GitHub source] --> H[Streamlit Community Cloud]
    R[GitHub Release artifact] --> M
```

The browser opens one Streamlit service. There is no separate JavaScript frontend, REST inference server, database, or image bucket.

Each browser session has an eight-entry metadata history. Streamlit temporarily holds the active upload in server memory for that session; the application never writes it to disk, caches it globally, or includes it in logs. Disconnect and host cleanup release session state; this is not a durable audit trail.

The model is shared through Streamlit's resource cache. A lock prevents concurrent inference from exhausting a small host. Artifact download happens during model startup, is size-bounded, and requires SHA-256 verification. Training and evaluation are separate Codespaces commands and never run at deployment startup.

The model returns a defect score, a threshold-relative inspection index, a review flag, and a Grad-CAM overlay. The walkthrough returns an explicit demo-only state with a null score. Its fixed overlay is labeled in the UI.
