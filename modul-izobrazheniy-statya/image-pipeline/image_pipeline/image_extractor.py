"""Извлечение растровых изображений из PDF и DOCX."""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

from PIL import Image

from .models import ImageBlob

MIN_AREA = 4096  # 64×64 px
RASTER_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_EXT = {".emf", ".wmf"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _probe_image(data: bytes) -> tuple[int, int] | None:
    try:
        with Image.open(io.BytesIO(data)) as im:
            return im.size
    except Exception:
        return None


def _append_blob(
    blobs: list[ImageBlob],
    seen: set[str],
    data: bytes,
    mime: str,
    page: int | None,
    seq: int,
) -> int:
    if len(data) < 32:
        return seq
    digest = _sha256(data)
    if digest in seen:
        return seq
    size = _probe_image(data)
    if size is None:
        return seq
    w, h = size
    if w * h < MIN_AREA:
        return seq
    seen.add(digest)
    blobs.append(
        ImageBlob(
            data=data,
            mime=mime,
            page=page,
            seq=seq,
            width=w,
            height=h,
            sha256=digest,
        )
    )
    return seq + 1


def extract_from_pdf(path: Path) -> list[ImageBlob]:
    import fitz  # PyMuPDF

    blobs: list[ImageBlob] = []
    seen: set[str] = set()
    seq = 0
    doc = fitz.open(path)
    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    extracted = doc.extract_image(xref)
                except Exception:
                    continue
                data = extracted.get("image")
                if not data:
                    continue
                ext = extracted.get("ext", "png")
                mime = f"image/{ext}" if ext != "jpg" else "image/jpeg"
                seq = _append_blob(blobs, seen, data, mime, page_idx + 1, seq)
    finally:
        doc.close()
    return blobs


def extract_from_docx(path: Path) -> list[ImageBlob]:
    blobs: list[ImageBlob] = []
    seen: set[str] = set()
    seq = 0
    with zipfile.ZipFile(path, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.startswith("word/media/"):
                continue
            ext = Path(name).suffix.lower()
            if ext in SKIP_EXT:
                continue
            if ext not in RASTER_EXT:
                continue
            data = zf.read(name)
            mime = {
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".gif": "image/gif",
                ".bmp": "image/bmp",
                ".tif": "image/tiff",
                ".tiff": "image/tiff",
                ".webp": "image/webp",
            }.get(ext, "application/octet-stream")
            seq = _append_blob(blobs, seen, data, mime, None, seq)
    return blobs


def extract_images(path: str | Path) -> list[ImageBlob]:
    """Единая точка входа: PDF или DOCX → список ImageBlob."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        return extract_from_pdf(p)
    if suffix == ".docx":
        return extract_from_docx(p)
    raise ValueError(f"Формат не поддерживается: {suffix} (ожидается .pdf или .docx)")
