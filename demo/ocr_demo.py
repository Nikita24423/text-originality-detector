"""
Демо-стенд модуля распознавания изображений (OCR).

Запускает ТОТ ЖЕ production-код, что и основное приложение
(`detector/document_extractor.py` + `detector/image_ocr.py`),
но без PostgreSQL, Qdrant, torch и HuggingFace-моделей.

Запуск:
    python -m pip install -r demo/requirements-demo.txt
    python demo/ocr_demo.py
    открыть http://127.0.0.1:8010/
"""
from __future__ import annotations

import os
import sys
import time
import types
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Импорт detector.* в обход detector/__init__.py.
# Пакетный __init__ тянет detector.pipeline → torch, psycopg, qdrant-client.
# Подставляем в sys.modules пустой пакет с нужным __path__, тогда
# `from detector.document_extractor import ...` работает без тяжёлых зависимостей.
# ---------------------------------------------------------------------------
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "detector" not in sys.modules:
    _pkg = types.ModuleType("detector")
    _pkg.__path__ = [str(ROOT / "detector")]
    sys.modules["detector"] = _pkg

from detector.document_extractor import (  # noqa: E402
    _ocr_image_bytes,
    ocr_available,
)
from detector.file_parser import ALLOWED_EXTENSIONS, MAX_FILE_SIZE, FileParseError  # noqa: E402
from detector.image_ocr import extract_with_image_priority  # noqa: E402
from services.text_helpers import task_priority_from_meta  # noqa: E402

from fastapi import FastAPI, File, UploadFile  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402

app = FastAPI(title="OCR demo — распознавание изображений")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
DOCX_OCR_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
MIN_IMAGE_SIDE = 80  # значение по умолчанию в _ocr_image_bytes()
DIAG_PAGE_LIMIT = 30  # сколько страниц PDF разбирать в диагностике

INDEX_HTML = (Path(__file__).resolve().parent / "index.html").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Диагностика: что именно произошло внутри модуля
# ---------------------------------------------------------------------------
def _diagnose_docx(content: bytes, text: str) -> dict[str, Any]:
    """Разбор word/media: какие картинки модуль взял в OCR, а какие пропустил."""
    from PIL import Image

    images: list[dict[str, Any]] = []
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            for name in archive.namelist():
                if not name.startswith("word/media/"):
                    continue

                ext = os.path.splitext(name.lower())[1]
                raw = archive.read(name)
                entry: dict[str, Any] = {
                    "name": os.path.basename(name),
                    "ext": ext,
                    "size_kb": round(len(raw) / 1024, 1),
                    "width": None,
                    "height": None,
                    "status": "",
                    "reason": "",
                }

                if ext not in DOCX_OCR_EXTENSIONS:
                    entry["status"] = "пропущено"
                    entry["reason"] = f"расширение {ext} не входит в список OCR (например, .emf/.wmf из Word)"
                    images.append(entry)
                    continue

                try:
                    with Image.open(BytesIO(raw)) as img:
                        entry["width"], entry["height"] = img.width, img.height
                except Exception:
                    pass

                if entry["width"] and (
                    entry["width"] < MIN_IMAGE_SIDE or entry["height"] < MIN_IMAGE_SIDE
                ):
                    entry["status"] = "пропущено"
                    entry["reason"] = f"меньше {MIN_IMAGE_SIDE}px по стороне (фильтр min_size)"
                elif f"[Текст с изображения: {entry['name']}]" in text:
                    entry["status"] = "распознано"
                    entry["reason"] = "текст добавлен в конец документа"
                else:
                    entry["status"] = "текста нет"
                    entry["reason"] = "OCR отработал, но не вернул строк (или упал — исключение проглатывается)"

                images.append(entry)
    except zipfile.BadZipFile:
        return {"error": "Файл не является корректным zip/docx"}

    recognized = sum(1 for i in images if i["status"] == "распознано")
    return {
        "kind": "docx",
        "images_total": len(images),
        "images_recognized": recognized,
        "images": images,
    }


def _diagnose_pdf(content: bytes) -> dict[str, Any]:
    """Постраничный разбор: где сработал бы OCR, а где картинки пропускаются."""
    import pdfplumber

    pages: list[dict[str, Any]] = []
    skipped_images = 0
    truncated = False

    with pdfplumber.open(BytesIO(content)) as pdf:
        total_pages = len(pdf.pages)
        for number, page in enumerate(pdf.pages, 1):
            if number > DIAG_PAGE_LIMIT:
                truncated = True
                break

            text = (page.extract_text() or "").strip()
            tables = page.extract_tables() or []
            image_count = len(page.images or [])
            has_content = bool(text) or bool(tables)

            if has_content and image_count:
                skipped_images += image_count

            pages.append(
                {
                    "page": number,
                    "text_chars": len(text),
                    "tables": len(tables),
                    "images": image_count,
                    # production-условие: OCR только если страница не дала ни текста, ни таблиц
                    "ocr_used": not has_content,
                    "note": (
                        f"{image_count} изобр. не распознано — на странице есть текстовый слой"
                        if has_content and image_count
                        else ("страница целиком отправлена в OCR" if not has_content else "")
                    ),
                }
            )

    return {
        "kind": "pdf",
        "total_pages": total_pages,
        "pages_shown": len(pages),
        "truncated": truncated,
        "images_skipped_on_text_pages": skipped_images,
        "pages": pages,
    }


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.get("/api/status")
async def status() -> dict[str, Any]:
    available = ocr_available()
    engine = "rapidocr-onnxruntime (RapidOCR)" if available else "не установлен"
    return {
        "ocr_available": available,
        "engine": engine,
        "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
        "image_extensions": sorted(IMAGE_EXTENSIONS),
        "max_file_mb": MAX_FILE_SIZE // (1024 * 1024),
        "hint": (
            ""
            if available
            else "OCR-движок не найден: pip install rapidocr-onnxruntime Pillow"
        ),
    }


@app.post("/api/extract")
async def extract(file: UploadFile = File(...)) -> JSONResponse:
    raw = await file.read()
    filename = file.filename or "upload"
    ext = os.path.splitext(filename.lower())[1]
    warnings: list[str] = []

    if len(raw) > MAX_FILE_SIZE:
        warnings.append(
            f"Файл {round(len(raw) / 1024 / 1024, 1)} МБ больше лимита {MAX_FILE_SIZE // (1024 * 1024)} МБ, "
            "но extract_with_image_priority() этот лимит не проверяет — он идёт в обход file_parser."
        )

    started = time.perf_counter()

    # Отдельная ветка: обычная картинка. Production-путь такие файлы не принимает
    # (ALLOWED_EXTENSIONS = txt/md/docx/pdf), поэтому дёргаем OCR-движок напрямую.
    if ext in IMAGE_EXTENSIONS:
        text = _ocr_image_bytes(raw)
        elapsed = time.perf_counter() - started
        meta = {
            "format": ext.lstrip("."),
            "paragraphs": 0,
            "tables": 0,
            "images_ocr": 1 if text else 0,
            "pages": 0,
            "ocr_available": ocr_available(),
        }
        warnings.append(
            "Формат-изображение не поддерживается основным приложением: "
            "detector/file_parser.py:6 ALLOWED_EXTENSIONS = {.txt, .md, .docx, .pdf}. "
            "Здесь вызван напрямую _ocr_image_bytes() — это демо-ветка, а не production-путь."
        )
        return JSONResponse(
            {
                "ok": True,
                "path": "demo-image",
                "filename": filename,
                "format": ext.lstrip("."),
                "elapsed_ms": round(elapsed * 1000),
                "text": text,
                "text_length": len(text),
                "meta": meta,
                "priority": task_priority_from_meta(meta, [filename]),
                "diagnostics": {"kind": "image"},
                "warnings": warnings,
            }
        )

    try:
        text, meta = extract_with_image_priority(raw, filename)
    except FileParseError as exc:
        return JSONResponse(
            {"ok": False, "error": str(exc), "error_type": "FileParseError"},
            status_code=400,
        )
    except Exception as exc:  # то, что в analytics.py превращается в HTTP 500
        return JSONResponse(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "error_type": type(exc).__name__,
                "note": (
                    "extract_with_image_priority() не оборачивает ошибки в FileParseError, "
                    "поэтому в API это отдаётся как HTTP 500 вместо 400."
                ),
            },
            status_code=500,
        )

    elapsed = time.perf_counter() - started

    diagnostics: dict[str, Any] = {"kind": ext.lstrip(".") or "text"}
    try:
        if ext == ".docx":
            diagnostics = _diagnose_docx(raw, text)
        elif ext == ".pdf":
            diagnostics = _diagnose_pdf(raw)
    except Exception as exc:
        diagnostics = {"kind": ext.lstrip("."), "error": f"{type(exc).__name__}: {exc}"}

    if ext in {".docx", ".pdf"} and not ocr_available():
        warnings.append(
            "OCR-движок недоступен (ocr_available=False): текст с изображений извлечён не будет. "
            "pip install rapidocr-onnxruntime Pillow"
        )
    if diagnostics.get("images_skipped_on_text_pages"):
        warnings.append(
            f"PDF, изображений пропущено: {diagnostics['images_skipped_on_text_pages']} — "
            "в detector/document_extractor.py:190 OCR запускается только для страниц "
            "без текстового слоя и без таблиц."
        )
    if not text.strip():
        warnings.append("Извлечённый текст пуст.")

    return JSONResponse(
        {
            "ok": True,
            "path": "production",
            "filename": filename,
            "format": meta.get("format", ext.lstrip(".")),
            "elapsed_ms": round(elapsed * 1000),
            "text": text,
            "text_length": len(text),
            "meta": meta,
            "priority": task_priority_from_meta(meta, [filename]),
            "diagnostics": diagnostics,
            "warnings": warnings,
        }
    )


def main() -> None:
    import uvicorn

    host = os.environ.get("DEMO_HOST", "127.0.0.1")
    port = int(os.environ.get("DEMO_PORT", "8010"))
    print(f"OCR-движок доступен: {ocr_available()}")
    print(f"Демо: http://{host}:{port}/")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
