# Deployment

Use Streamlit Community Cloud's free service, linked to the owner's GitHub repository.

1. Sign in at https://share.streamlit.io/.
2. Connect GitHub if requested. Authorize only the repository access needed for SurfaceCheck.
3. Create an app from tushar-sharma001/surfacecheck-visual-inspection.
4. Select feat/surfacecheck and streamlit_app.py.
5. In Advanced settings, select Python 3.11.
6. Paste docs/streamlit-settings.toml.example into Advanced settings → Secrets. These are the verified model-v1 public URLs and digests.
7. Deploy and open the returned live URL.
8. Check the sidebar model readiness, run the walkthrough, upload a valid image, and verify /_stcore/health.

The real model profile requires the CPU TensorFlow dependency already pinned in requirements.txt. Configure both artifact URLs and their SHA-256 digests. The app never trains on startup.

Keep the host free. Do not add paid compute, billing, a database, or a disk. Host quotas and sleep behavior can change; review the current free-service limits. A Codespaces benchmark does not establish that the deployed app fits the host; verify the live instance separately.

The GitHub source is the deployment input. Publish model weights through a reviewed noncommercial GitHub Release, not by committing weights to the source branch.
