"""OCR текста на иллюстрациях (Tesseract) + сравнение строк."""
from __future__ import annotations

import io
import os
import re
import shutil
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps

from .models import ImageBlob

_WIN_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    str(Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"),
]

_USER_TESSDATA_PARENT = Path.home() / "AppData" / "Local" / "Tesseract-OCR"


def _ensure_tessdata_prefix() -> None:
    """
    Для Tesseract 5 на Windows TESSDATA_PREFIX = каталог, где лежат *.traineddata
    (обычно .../tessdata).
    """
    user_td = _USER_TESSDATA_PARENT / "tessdata"
    if (user_td / "eng.traineddata").is_file() or (user_td / "rus.traineddata").is_file():
        os.environ.setdefault("TESSDATA_PREFIX", str(user_td))
        return
    pf = Path(r"C:\Program Files\Tesseract-OCR\tessdata")
    if (pf / "eng.traineddata").is_file():
        os.environ.setdefault("TESSDATA_PREFIX", str(pf))


def _configure_tesseract() -> str | None:
    try:
        import pytesseract
    except ImportError:
        return None

    _ensure_tessdata_prefix()

    which = shutil.which("tesseract")
    if which:
        pytesseract.pytesseract.tesseract_cmd = which
        return which

    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).is_file():
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return env_cmd

    for cand in _WIN_CANDIDATES:
        if Path(cand).is_file():
            pytesseract.pytesseract.tesseract_cmd = cand
            return cand

    cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", None)
    if cmd and Path(str(cmd)).is_file():
        return str(cmd)
    return None


@lru_cache(maxsize=1)
def ocr_available() -> bool:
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


def normalize_ocr_text(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\sа-яa-z0-9]+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def text_similarity(a: str, b: str) -> float:
    na, nb = normalize_ocr_text(a), normalize_ocr_text(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def _prepare_for_ocr(im: Image.Image) -> Image.Image:
    im = im.convert("L")
    im = ImageOps.autocontrast(im)
    w, h = im.size
    if max(w, h) < 900:
        scale = 900 / max(w, h)
        im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return im


def _langs() -> str:
    prefix = Path(os.environ.get("TESSDATA_PREFIX", "") or ".")
    candidates = [
        prefix,
        prefix / "tessdata",
        _USER_TESSDATA_PARENT / "tessdata",
        Path(r"C:\Program Files\Tesseract-OCR\tessdata"),
    ]
    for td in candidates:
        has_rus = (td / "rus.traineddata").is_file()
        has_eng = (td / "eng.traineddata").is_file()
        if has_rus and has_eng:
            return "rus+eng"
        if has_rus:
            return "rus"
    return "eng"


def extract_text(blob: ImageBlob, *, lang: str | None = None) -> str:
    if not ocr_available():
        return ""
    try:
        import pytesseract

        use_lang = lang or _langs()
        with Image.open(io.BytesIO(blob.data)) as raw:
            im = _prepare_for_ocr(raw)
            config = "--oem 3 --psm 6"
            try:
                text = pytesseract.image_to_string(im, lang=use_lang, config=config)
            except Exception:
                text = pytesseract.image_to_string(im, lang="eng", config=config)
        return normalize_ocr_text(text)
    except Exception:
        return ""


def ocr_status() -> dict:
    ok = ocr_available()
    cmd = None
    version = None
    if ok:
        try:
            import pytesseract

            cmd = str(pytesseract.pytesseract.tesseract_cmd)
            version = str(pytesseract.get_tesseract_version())
        except Exception:
            pass
    return {
        "available": ok,
        "tesseract_cmd": cmd,
        "version": version,
        "langs": _langs() if ok else None,
        "tessdata_prefix": os.environ.get("TESSDATA_PREFIX"),
    }
