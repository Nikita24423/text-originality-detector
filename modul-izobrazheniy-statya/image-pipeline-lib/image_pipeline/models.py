"""Структуры данных модуля. Только dataclass-ы, без зависимостей."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ImageBlob:
    """Одна картинка, извлечённая из документа."""

    data: bytes
    mime: str
    page: Optional[int] = None
    seq: int = 0
    width: int = 0
    height: int = 0
    sha256: str = ""


@dataclass
class CorpusEntry:
    """Запись корпуса: хеш картинки и её происхождение."""

    phash64: int
    source_task_id: str
    source_document_id: str
    sha256: str = ""
    byte_size: int = 0
    ocr_text: str = ""


@dataclass
class ImageMatch:
    """Найденное совпадение картинки с записью корпуса."""

    document_image_seq: int
    phash64: int
    hamming_distance: int
    source_task_id: str
    source_document_id: str
    low_confidence: bool = False
    match_via: str = "phash"  # phash | ocr | both
    text_similarity: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "hamming_distance": self.hamming_distance,
            "source_task_id": self.source_task_id,
            "source_document_id": self.source_document_id,
            "low_confidence": self.low_confidence,
            "match_via": self.match_via,
            "text_similarity": self.text_similarity,
        }


@dataclass
class ImageRecord:
    """Картинка проверяемого документа вместе с её совпадениями."""

    seq: int
    phash64: int
    sha256: str
    width: int
    height: int
    page: Optional[int] = None
    ocr_text: str = ""
    matches: list[ImageMatch] = field(default_factory=list)

    @property
    def is_borrowed(self) -> bool:
        return bool(self.matches)

    @property
    def best_match(self) -> Optional[ImageMatch]:
        return self.matches[0] if self.matches else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "phash64": f"{self.phash64:016x}",
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "page": self.page,
            "ocr_text": self.ocr_text,
            "matches": [m.to_dict() for m in self.matches],
        }


@dataclass
class ImageCheckResult:
    """
    Результат проверки документа.

    p_img_percent — доля заимствованных иллюстраций:
        P_img = (совпадений / всего картинок) × 100 %.
    Для документа без картинок P_img = 0.0, а n_total = 0 — отличайте
    «нет заимствований» от «нечего проверять» именно по n_total.
    """

    task_id: str
    document_id: str
    source_name: str = ""
    images: list[ImageRecord] = field(default_factory=list)
    p_img_percent: float = 0.0
    n_total: int = 0
    n_match: int = 0
    tau: int = 10
    ocr_enabled: bool = False

    @property
    def has_images(self) -> bool:
        return self.n_total > 0

    def borrowed_images(self) -> list[ImageRecord]:
        return [img for img in self.images if img.is_borrowed]

    def summary(self) -> str:
        if not self.has_images:
            return "Иллюстраций не найдено"
        return (
            f"P_img = {self.p_img_percent} % "
            f"({self.n_match} из {self.n_total} иллюстраций, τ = {self.tau})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "document_id": self.document_id,
            "source_name": self.source_name,
            "p_img_percent": self.p_img_percent,
            "n_total": self.n_total,
            "n_match": self.n_match,
            "tau": self.tau,
            "ocr_enabled": self.ocr_enabled,
            "images": [img.to_dict() for img in self.images],
        }
