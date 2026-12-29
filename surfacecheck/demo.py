"""A drawing for the walkthrough, not an industrial dataset sample."""
from PIL import Image, ImageDraw


def draw_sample(annotated=False):
    image = Image.new("RGB", (800, 540), "#edf1e9")
    draw = ImageDraw.Draw(image)
    for x in range(0, 800, 25):
        draw.line((x, 0, x, 540), fill="#dfe6da")
    for y in range(0, 540, 25):
        draw.line((0, y, 800, y), fill="#dfe6da")
    draw.ellipse((196, 68, 620, 492), fill="#d9e1d3")
    for radius in range(207, 0, -1):
        shade = int(142 + 55 * (1 - radius / 207))
        draw.ellipse((400-radius, 270-radius, 400+radius, 270+radius),
                     fill=(shade, shade+7, shade))
    draw.ellipse((209, 79, 591, 461), outline="#dce3d7", width=2)
    draw.ellipse((235, 105, 565, 435), outline="#94a28c", width=1)
    draw.ellipse((302, 172, 498, 368), fill="#6f7e66")
    draw.ellipse((314, 184, 486, 356), fill="#e4ebde", outline="#f1f5eb", width=4)
    for x, y in ((400, 115), (555, 270), (400, 425), (245, 270)):
        draw.ellipse((x-16, y-16, x+16, y+16), fill="#707f67")
        draw.ellipse((x-11, y-11, x+11, y+11), fill="#354a2f")
    draw.line(((526, 148), (510, 165), (516, 173), (495, 194)), fill="#45543c", width=4)
    for x, y, dx, dy in ((30, 30, 22, 22), (770, 30, -22, 22), (30, 510, 22, -22), (770, 510, -22, -22)):
        draw.line((x+dx, y, x, y, x, y+dy), fill="#829479", width=2)
    draw.text((34, 477), "SYNTHETIC SAMPLE / NO MODEL INFERENCE", fill="#4d6643")
    if annotated:
        draw.rounded_rectangle((477, 130, 548, 208), radius=5, outline="#b77725", width=3)
        draw.line((548, 137, 622, 137), fill="#b77725", width=2)
        draw.text((630, 131), "Fixture area", fill="#815c23")
    return image


def walkthrough():
    return {
        "prediction": "demo_only", "score": None, "raw_score": None,
        "threshold": None, "uncertain": True, "manual_review": True,
        "annotation": None, "model_version": "demo-v1", "mode": "demo",
        "explanation": "The sample contains an illustrated scratch. Its marked region is a fixed overlay for this walkthrough. No trained model ran and no quality decision was made."
    }
