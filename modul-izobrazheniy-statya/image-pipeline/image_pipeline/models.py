from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ImageBlob:
    """Извлечённый фрагмент из PDF или DOCX."""

    data: bytes
    mime: str
    page: Optional[int] = None
    seq: int = 0
    width: int = 0
    height: int = 0
    sha256: str = ""


@dataclass
class CorpusEntry:
    phash64: int
    source_task_id: str
    source_document_id: str
    sha256: str = ""
    byte_size: int = 0
    thumb_path: str = ""
    ocr_text: str = ""


@dataclass
class ImageMatch:
    document_image_seq: int
    phash64: int
    hamming_distance: int
    source_task_id: str
    source_document_id: str
    low_confidence: bool = False
    thumb_path: str = ""
    match_via: str = "phash"  # phash | ocr | both
    text_similarity: float = 0.0
    source_ocr_text: str = ""


@dataclass
class DocumentImageRecord:
    seq: int
    phash64: int
    sha256: str
    width: int
    height: int
    thumb_path: str
    matches: list[ImageMatch] = field(default_factory=list)
    ocr_text: str = ""
