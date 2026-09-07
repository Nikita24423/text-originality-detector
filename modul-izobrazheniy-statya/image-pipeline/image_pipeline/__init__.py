"""
image_pipeline — модуль обнаружения заимствований изображений.

Не Moodle: pHash + OCR (Tesseract) + корпус + расстояние Хэмминга.

Быстрый старт::

    from image_pipeline import ImageBorrowingService

    svc = ImageBorrowingService()
    svc.add_to_corpus("etalon.pdf", task_id="1", document_id="ref")
    r = svc.check("student.docx", task_id="2", document_id="stu")
    print(r.p_img_percent)
"""

from .image_extractor import extract_images
from .image_hasher import compute_phash, hamming_distance, phash_from_hex, phash_to_hex
from .image_ocr import extract_text, ocr_available, text_similarity
from .models import CorpusEntry, DocumentImageRecord, ImageBlob, ImageMatch
from .pipeline import ImageCheckResult, index_document, process_document
from .report import render_html, write_report
from .service import ImageBorrowingService, DEFAULT_DB
from .store import CorpusStore

__all__ = [
    "ImageBorrowingService",
    "ImageCheckResult",
    "ImageBlob",
    "ImageMatch",
    "CorpusEntry",
    "DocumentImageRecord",
    "CorpusStore",
    "DEFAULT_DB",
    "extract_images",
    "compute_phash",
    "hamming_distance",
    "phash_to_hex",
    "phash_from_hex",
    "extract_text",
    "ocr_available",
    "text_similarity",
    "index_document",
    "process_document",
    "render_html",
    "write_report",
]

__version__ = "1.0.0"
