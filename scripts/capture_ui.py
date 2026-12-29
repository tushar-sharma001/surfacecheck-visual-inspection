"""Check the working layout and capture desktop and mobile views on GitHub."""
import base64
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path("reports/ui")
out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    page.goto("http://localhost:8501", wait_until="networkidle")
    page.get_by_role("heading", name="Inspection workspace", exact=True).wait_for()
    page.locator(".st-key-inspection-grid").wait_for()
    page.evaluate("document.fonts.ready")

    header = page.get_by_test_id("stHeader").bounding_box()
    eyebrow = page.locator(".eyebrow").first.bounding_box()
    assert eyebrow["y"] >= header["y"] + header["height"], "Page label is covered by the fixed toolbar"

    columns = page.locator('.st-key-inspection-grid [data-testid="stColumn"]')
    assert columns.count() == 2
    boxes = [column.bounding_box() for column in columns.all()]
    assert abs(boxes[0]["y"] - boxes[1]["y"]) < 2, "Panel tops are not aligned"
    assert abs(boxes[0]["height"] - boxes[1]["height"]) < 2, "Panel bottoms are not aligned"
    headings = [label.bounding_box() for label in page.locator(".st-key-inspection-grid .section-label").all()]
    assert abs(headings[0]["y"] - headings[1]["y"]) < 2, "Panel headings are not aligned"
    layout = {"desktop_panels": boxes, "desktop_heading_y": [box["y"] for box in headings]}
    page.screenshot(path=str(out / "workspace.png"), full_page=True)

    page.get_by_role("button", name="Inspect demo sample", exact=True).click()
    page.get_by_role("heading", name="Demo walkthrough", exact=True).wait_for()
    assert page.get_by_text("Not measured", exact=True).is_visible()
    page.screenshot(path=str(out / "walkthrough.png"), full_page=True)

    mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1)
    mobile.goto("http://localhost:8501", wait_until="networkidle")
    mobile.get_by_role("heading", name="Inspection workspace", exact=True).wait_for()
    mobile.locator(".st-key-inspection-grid").wait_for()
    mobile.evaluate("document.fonts.ready")
    mobile_header = mobile.get_by_test_id("stHeader").bounding_box()
    mobile_eyebrow = mobile.locator(".eyebrow").first.bounding_box()
    assert mobile_eyebrow["y"] >= mobile_header["y"] + mobile_header["height"], "Mobile page label is covered by the toolbar"
    layout["mobile_width"] = mobile.evaluate("({viewport: window.innerWidth, content: document.documentElement.scrollWidth})")
    assert layout["mobile_width"]["content"] <= layout["mobile_width"]["viewport"] + 1, "Mobile content overflows horizontally"
    mobile.screenshot(path=str(out / "mobile.png"), full_page=True)
    (out / "layout.json").write_text(json.dumps(layout, indent=2))
    browser.close()

print("SURFACECHECK_LAYOUT:" + json.dumps(layout))
# Only the synthetic walkthrough is captured; no uploaded images are used.
print("SURFACECHECK_SCREENSHOT:" + base64.b64encode((out / "workspace.png").read_bytes()).decode())
print("SURFACECHECK_MOBILE:" + base64.b64encode((out / "mobile.png").read_bytes()).decode())
