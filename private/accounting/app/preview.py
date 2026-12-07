"""Invoice previews for the drawer: every page as a JPEG, or the text of an XML e-invoice.

Phones show only the first page of a PDF inside a page, and browsers can't show TIFF or HEIC,
so PDFs and images are rendered here and every device shows the same pages.
"""

from __future__ import annotations

import base64
import io

MAX_PAGES = 12
PAGE_WIDTH = 1400  # px: sharp on a phone and in the drawer on a large screen
PAGE_MAX_HEIGHT = 6000  # long till receipts stay readable
PDF_SCALE = 2.0  # 144 dpi, then sized down to PAGE_WIDTH
TEXT_CHARS = 200_000


def preview(mime: str, data: bytes) -> dict:
    """{"pages": [data URLs], "more": pages not shown, "text": XML text}; all empty if neither."""
    if mime.startswith("text/xml"):
        return {"pages": [], "more": 0, "text": data.decode("utf-8", errors="replace")[:TEXT_CHARS]}
    if mime == "application/pdf":
        images, total = _pdf_pages(data)
    elif mime.startswith("image/"):
        images, total = _image_pages(data)
    else:
        images, total = [], 0
    return {"pages": [_jpeg_url(img) for img in images], "more": max(0, total - len(images)), "text": ""}


def _pdf_pages(data: bytes):
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError:
        return [], 0
    return [pdf[i].render(scale=PDF_SCALE).to_pil() for i in range(min(len(pdf), MAX_PAGES))], len(pdf)


def _image_pages(data: bytes):
    from PIL import Image, ImageOps

    try:
        img = Image.open(io.BytesIO(data))
        frames = getattr(img, "n_frames", 1)  # a TIFF can hold several pages
        out = []
        for i in range(min(frames, MAX_PAGES)):
            img.seek(i)
            out.append(ImageOps.exif_transpose(img.copy()))
        return out, frames
    except Exception:  # noqa: BLE001 - not an image Pillow can read (e.g. HEIC): no preview
        return [], 0


def _jpeg_url(img) -> str:
    img = img.convert("RGB")
    img.thumbnail((PAGE_WIDTH, PAGE_MAX_HEIGHT))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
