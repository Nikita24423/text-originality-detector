"""
image_pipeline — обнаружение заимствования иллюстраций.

Библиотечный вариант модуля: только код, без веб-интерфейса, CLI и записи
файлов на диск. Алгоритм тот же, что описан в статье: PDF/DOCX → pHash →
поиск в корпусе по расстоянию Хэмминга (+ OCR-текст) → метрика P_img.

Зависимости: Pillow, PyMuPDF, imagehash. Tesseract (pytesseract) — по желанию.

    from image_pipeline import ImageBorrowingService

    svc = ImageBorrowingService("data/corpus.db")
    svc.add_to_corpus("methodichka.pdf", task_id="1", document_id="ref-01")

    result = svc.check("otchet.docx", task_id="2", document_id="stu-42")
    print(result.summary())
"""

from .config import DEFAULT_CONFIG, ImageCheckConfig
from .image_extractor import (
    UnsupportedFormat,
    extract_images,
    extract_images_from_bytes,
)
from .image_hasher import (
    compute_phash,
    compute_phash_bytes,
    hamming_distance,
    phash_from_hex,
    phash_to_hex,
)
from .image_matcher import find_matches
from .image_ocr import extract_text, ocr_available, ocr_status, reset_ocr_cache, text_similarity
from .models import (
    CorpusEntry,
    ImageBlob,
    ImageCheckResult,
    ImageMatch,
    ImageRecord,
)
from .pipeline import blobs_to_entries, check_bytes, index_bytes
from .service import ImageBorrowingService
from .store import CorpusBackend, InMemoryCorpus, SQLiteCorpus

__all__ = [
    # главное
    "ImageBorrowingService",
    "ImageCheckConfig",
    "DEFAULT_CONFIG",
    # результаты
    "ImageCheckResult",
    "ImageRecord",
    "ImageMatch",
    "ImageBlob",
    "CorpusEntry",
    # хранилище
    "CorpusBackend",
    "SQLiteCorpus",
    "InMemoryCorpus",
    # низкий уровень
    "extract_images",
    "extract_images_from_bytes",
    "UnsupportedFormat",
    "compute_phash",
    "compute_phash_bytes",
    "hamming_distance",
    "phash_to_hex",
    "phash_from_hex",
    "find_matches",
    "check_bytes",
    "index_bytes",
    "blobs_to_entries",
    # OCR
    "ocr_available",
    "ocr_status",
    "reset_ocr_cache",
    "extract_text",
    "text_similarity",
]

__version__ = "2.0.0"
