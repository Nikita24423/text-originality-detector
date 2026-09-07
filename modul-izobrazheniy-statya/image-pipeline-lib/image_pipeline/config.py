"""Параметры проверки — один объект вместо россыпи аргументов."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ImageCheckConfig:
    """
    Пороговые значения модуля (по умолчанию — как в статье).

    tau                 максимальное расстояние Хэмминга для визуального совпадения
    low_confidence_above совпадения с tau >= d_H > этого значения помечаются
                        как «низкая уверенность» и требуют глаз преподавателя
    min_area            минимальная площадь картинки в пикселях (64 × 64)
    use_ocr             распознавать текст на иллюстрациях (нужен Tesseract)
    text_tau            порог сходства OCR-текста для текстового совпадения
    min_ocr_chars       короче этого OCR-текст в сравнении не участвует
    """

    tau: int = 10
    low_confidence_above: int = 8
    min_area: int = 4096
    use_ocr: bool = True
    text_tau: float = 0.82
    min_ocr_chars: int = 12

    def __post_init__(self) -> None:
        if not 0 <= self.tau <= 64:
            raise ValueError("tau должно быть в диапазоне 0..64 (pHash — 64 бита)")
        if not 0.0 <= self.text_tau <= 1.0:
            raise ValueError("text_tau должно быть в диапазоне 0.0..1.0")
        if self.low_confidence_above > self.tau:
            raise ValueError("low_confidence_above не может быть больше tau")


DEFAULT_CONFIG = ImageCheckConfig()
