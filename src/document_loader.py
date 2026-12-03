"""Load an invoice (PDF/PNG/JPG) and prepare one image per page."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageOps

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg"}
MAX_BYTES = 4_000_000  # stay well under typical API image limits


@dataclass
class Page:
    index: int
    media_type: str
    data: bytes
    width: int
    height: int


def _encode(img: Image.Image) -> tuple[str, bytes]:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    if buf.tell() <= MAX_BYTES:
        return "image/png", buf.getvalue()
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "image/jpeg", buf.getvalue()


def _prepare(img: Image.Image, max_side: int) -> Image.Image:
    img = ImageOps.exif_transpose(img)  # honour camera orientation tags only; no content rotation
    img = img.convert("RGB")
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return img


def load_pages(path: str | Path, dpi: int = 150, max_side: int = 2000, max_pages: int = 2) -> list[Page]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"unsupported file type: {ext}")
    images: list[Image.Image] = []
    if ext == ".pdf":
        with fitz.open(path) as doc:
            for i, page in enumerate(doc):
                if i >= max_pages:
                    break
                pix = page.get_pixmap(dpi=dpi)
                images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    else:
        with Image.open(path) as im:
            images.append(im.copy())
    pages = []
    for i, im in enumerate(images):
        im = _prepare(im, max_side)
        media_type, data = _encode(im)
        pages.append(Page(index=i + 1, media_type=media_type, data=data, width=im.width, height=im.height))
    if not pages:
        raise ValueError("document has no pages")
    return pages
