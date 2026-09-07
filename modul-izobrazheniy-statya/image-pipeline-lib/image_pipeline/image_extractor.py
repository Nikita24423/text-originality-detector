"""
Извлечение растровых изображений из PDF и DOCX.

Работает и с путём на диске, и с байтами: воркеру, который уже держит
содержимое загруженного файла в памяти, не нужно сохранять его во временный файл.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Optional

from PIL import Image

from .models import ImageBlob

RASTER_EXT = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_EXT = {".emf", ".wmf"}  # векторные вставки Word — pHash по ним не считается

_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
}


class UnsupportedFormat(ValueError):
    """Формат документа не поддерживается (ожидается .pdf или .docx)."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _probe_size(data: bytes) -> Optional[tuple[int, int]]:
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
    page: Optional[int],
    seq: int,
    min_area: int,
) -> int:
    """Добавляет картинку, если она не дубликат и не мельче min_area."""
    if len(data) < 32:
        return seq

    digest = _sha256(data)
    if digest in seen:  # один и тот же файл встречается в документе не раз
        return seq

    size = _probe_size(data)
    if size is None:  # битые данные или неизвестный формат
        return seq

    width, height = size
    if width * height < min_area:  # иконки, логотипы, линейки-разделители
        return seq

    seen.add(digest)
    blobs.append(
        ImageBlob(
            data=data,
            mime=mime,
            page=page,
            seq=seq,
            width=width,
            height=height,
            sha256=digest,
        )
    )
    return seq + 1


def extract_from_pdf_bytes(content: bytes, *, min_area: int = 4096) -> list[ImageBlob]:
    import fitz  # PyMuPDF

    blobs: list[ImageBlob] = []
    seen: set[str] = set()
    seq = 0

    doc = fitz.open(stream=content, filetype="pdf")
    try:
        for page_index in range(len(doc)):
            for image_info in doc[page_index].get_images(full=True):
                xref = image_info[0]
                try:
                    extracted = doc.extract_image(xref)
                except Exception:
                    continue
                data = extracted.get("image")
                if not data:
                    continue
                ext = extracted.get("ext", "png")
                mime = "image/jpeg" if ext == "jpg" else f"image/{ext}"
                seq = _append_blob(
                    blobs, seen, data, mime, page_index + 1, seq, min_area
                )
    finally:
        doc.close()
    return blobs


def extract_from_docx_bytes(content: bytes, *, min_area: int = 4096) -> list[ImageBlob]:
    blobs: list[ImageBlob] = []
    seen: set[str] = set()
    seq = 0

    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith("word/media/"):
                continue
            ext = Path(name).suffix.lower()
            if ext in SKIP_EXT or ext not in RASTER_EXT:
                continue
            mime = _MIME_BY_EXT.get(ext, "application/octet-stream")
            seq = _append_blob(
                blobs, seen, archive.read(name), mime, None, seq, min_area
            )
    return blobs


def extract_images_from_bytes(
    content: bytes, filename: str, *, min_area: int = 4096
) -> list[ImageBlob]:
    """
    Байты документа → список картинок. Формат определяется по имени файла.

    Бросает UnsupportedFormat, если это не .pdf и не .docx.
    """
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return extract_from_pdf_bytes(content, min_area=min_area)
    if suffix == ".docx":
        return extract_from_docx_bytes(content, min_area=min_area)
    raise UnsupportedFormat(
        f"Формат не поддерживается: {suffix or '(без расширения)'} — ожидается .pdf или .docx"
    )


def extract_images(path: str | Path, *, min_area: int = 4096) -> list[ImageBlob]:
    """Файл на диске → список картинок."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return extract_images_from_bytes(p.read_bytes(), p.name, min_area=min_area)
