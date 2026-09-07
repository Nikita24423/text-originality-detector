"""
OCR текста на иллюстрациях (Tesseract) — необязательная часть модуля.

Если pytesseract или сам Tesseract не установлены, ocr_available() вернёт False,
extract_text() — пустую строку, и проверка продолжится только по pHash.
"""
from __future__ import annotations

import io
import os
import re
import shutil
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps

from .models import ImageBlob

# Windows ставит Tesseract мимо PATH — проверяем типовые места установки.
_WIN_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
]
_USER_TESSDATA_PARENT = Path.home() / "AppData" / "Local" / "Tesseract-OCR"

_OCR_MIN_SIDE = 900  # мелкие картинки перед распознаванием увеличиваются


def _ensure_tessdata_prefix() -> None:
    """Tesseract 5 ждёт в TESSDATA_PREFIX каталог с файлами *.traineddata."""
    user_td = _USER_TESSDATA_PARENT / "tessdata"
    if (user_td / "eng.traineddata").is_file() or (user_td / "rus.traineddata").is_file():
        os.environ.setdefault("TESSDATA_PREFIX", str(user_td))
        return
    program_files = Path(r"C:\Program Files\Tesseract-OCR\tessdata")
    if (program_files / "eng.traineddata").is_file():
        os.environ.setdefault("TESSDATA_PREFIX", str(program_files))


def _configure_tesseract() -> Optional[str]:
    """Находит бинарь Tesseract: PATH → TESSERACT_CMD → типовые пути Windows."""
    try:
        import pytesseract
    except ImportError:
        return None

    _ensure_tessdata_prefix()

    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return found

    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).is_file():
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return env_cmd

    for candidate in _WIN_CANDIDATES:
        if Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = candidate
            return candidate

    current = getattr(pytesseract.pytesseract, "tesseract_cmd", None)
    if current and Path(str(current)).is_file():
        return str(current)
    return None


@lru_cache(maxsize=1)
def ocr_available() -> bool:
    """Доступен ли OCR. Результат кэшируется — сбросить можно reset_ocr_cache()."""
    try:
        import pytesseract
    except ImportError:
        return False
    if not _configure_tesseract():
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def reset_ocr_cache() -> None:
    """Перепроверить наличие Tesseract (например, после его установки)."""
    ocr_available.cache_clear()


def ocr_status() -> dict:
    """Диагностика для логов воркера: что именно нашлось в системе."""
    available = ocr_available()
    command = version = None
    if available:
        try:
            import pytesseract

            command = str(pytesseract.pytesseract.tesseract_cmd)
            version = str(pytesseract.get_tesseract_version())
        except Exception:
            pass
    return {
        "available": available,
        "tesseract_cmd": command,
        "version": version,
        "langs": _langs() if available else None,
        "tessdata_prefix": os.environ.get("TESSDATA_PREFIX"),
    }


def normalize_ocr_text(text: str) -> str:
    """Приводит распознанный текст к виду, пригодному для сравнения."""
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\sа-яa-z0-9]+", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def text_similarity(a: str, b: str) -> float:
    """Сходство двух OCR-строк: 0.0 — ничего общего, 1.0 — совпадают."""
    na, nb = normalize_ocr_text(a), normalize_ocr_text(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def _langs() -> str:
    """Языки Tesseract: rus+eng, если есть оба словаря, иначе что нашлось."""
    prefix = Path(os.environ.get("TESSDATA_PREFIX", "") or ".")
    for tessdata in (
        prefix,
        prefix / "tessdata",
        _USER_TESSDATA_PARENT / "tessdata",
        Path(r"C:\Program Files\Tesseract-OCR\tessdata"),
    ):
        has_rus = (tessdata / "rus.traineddata").is_file()
        has_eng = (tessdata / "eng.traineddata").is_file()
        if has_rus and has_eng:
            return "rus+eng"
        if has_rus:
            return "rus"
    return "eng"


def _prepare_for_ocr(image: Image.Image) -> Image.Image:
    """Оттенки серого, автоконтраст и апскейл мелких картинок."""
    image = ImageOps.autocontrast(image.convert("L"))
    width, height = image.size
    if max(width, height) < _OCR_MIN_SIDE:
        scale = _OCR_MIN_SIDE / max(width, height)
        image = image.resize(
            (int(width * scale), int(height * scale)), Image.Resampling.LANCZOS
        )
    return image


def extract_text(blob: ImageBlob, *, lang: str | None = None) -> str:
    """Текст с картинки. Пустая строка, если OCR недоступен или ничего не нашлось."""
    if not ocr_available():
        return ""
    try:
        import pytesseract

        use_lang = lang or _langs()
        with Image.open(io.BytesIO(blob.data)) as raw:
            prepared = _prepare_for_ocr(raw)
            config = "--oem 3 --psm 6"
            try:
                text = pytesseract.image_to_string(prepared, lang=use_lang, config=config)
            except Exception:
                # словаря для выбранного языка нет — пробуем английский
                text = pytesseract.image_to_string(prepared, lang="eng", config=config)
        return normalize_ocr_text(text)
    except Exception:
        return ""
