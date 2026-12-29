import io
import warnings
from PIL import Image, ImageOps

MAX_BYTES = 5 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 12_000_000


def decode_image(payload: bytes, mime_type: str) -> Image.Image:
    if len(payload) > MAX_BYTES:
        raise ValueError("Choose an image under 5 MiB.")
    if mime_type not in ("image/jpeg", "image/png", "image/webp"):
        raise ValueError("Use a JPEG, PNG, or WebP image.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as check:
                if check.format not in ("JPEG", "PNG", "WEBP") or getattr(check, "n_frames", 1) != 1:
                    raise ValueError("Use a single-frame JPEG, PNG, or WebP image.")
                width, height = check.size
                if min(width, height) < 32 or max(width, height) > 6000 or width * height > 12_000_000:
                    raise ValueError("Use dimensions from 32 to 6000 pixels and at most 12 megapixels.")
                check.verify()
            with Image.open(io.BytesIO(payload)) as decoded:
                result = ImageOps.exif_transpose(decoded).convert("RGB")
                result.info.clear()
                result.thumbnail((1024, 1024))
                return result
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ValueError("This image is too large to decode safely.") from None
    except (OSError, SyntaxError):
        raise ValueError("The file could not be decoded. Try exporting it as a fresh PNG or JPEG.") from None
