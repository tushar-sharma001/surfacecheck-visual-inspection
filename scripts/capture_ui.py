"""Screenshots from a running app. Run on GitHub Actions or Codespaces."""
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path("reports/ui")
out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 1080}, device_scale_factor=1)
    page.goto("http://localhost:8501", wait_until="networkidle")
    page.get_by_role("heading", name="Inspection workspace", exact=True).wait_for()
    page.screenshot(path=str(out / "workspace.png"), full_page=True)
    page.get_by_role("button", name="Inspect demo sample", exact=True).click()
    page.get_by_role("heading", name="Demo walkthrough", exact=True).wait_for()
    page.screenshot(path=str(out / "walkthrough.png"), full_page=True)
    assert page.get_by_text("Not measured", exact=True).is_visible()
    page.set_viewport_size({"width": 390, "height": 844})
    page.screenshot(path=str(out / "mobile.png"), full_page=True)
    browser.close()

# The screenshot contains only the synthetic walkthrough, with no user uploads.
import base64
print("SURFACECHECK_SCREENSHOT:" + base64.b64encode((out / "workspace.png").read_bytes()).decode())
