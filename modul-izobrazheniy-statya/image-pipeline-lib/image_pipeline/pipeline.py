"""
Конвейер: извлечение → pHash → OCR → поиск → P_img.

Функции ничего не пишут на диск: результат возвращается объектом,
что с ним делать — решает вызывающий код.
"""
from __future__ import annotations

from typing import Iterable

from .config import DEFAULT_CONFIG, ImageCheckConfig
from .image_extractor import extract_images_from_bytes
from .image_hasher import compute_phash
from .image_matcher import find_matches
from .image_ocr import extract_text, ocr_available
from .models import CorpusEntry, ImageBlob, ImageCheckResult, ImageRecord
from .store import CorpusBackend


def blobs_to_entries(
    blobs: Iterable[ImageBlob],
    *,
    task_id: str,
    document_id: str,
    config: ImageCheckConfig = DEFAULT_CONFIG,
) -> list[CorpusEntry]:
    """Картинки → записи корпуса (хеш + происхождение + текст с картинки)."""
    ocr_on = config.use_ocr and ocr_available()
    return [
        CorpusEntry(
            phash64=compute_phash(blob),
            source_task_id=task_id,
            source_document_id=document_id,
            sha256=blob.sha256,
            byte_size=len(blob.data),
            ocr_text=extract_text(blob) if ocr_on else "",
        )
        for blob in blobs
    ]


def index_bytes(
    content: bytes,
    filename: str,
    *,
    task_id: str,
    document_id: str,
    backend: CorpusBackend,
    config: ImageCheckConfig = DEFAULT_CONFIG,
) -> int:
    """Добавить иллюстрации документа в корпус. Возвращает число картинок."""
    blobs = extract_images_from_bytes(content, filename, min_area=config.min_area)
    entries = blobs_to_entries(
        blobs, task_id=task_id, document_id=document_id, config=config
    )
    return backend.add_many(entries)


def check_bytes(
    content: bytes,
    filename: str,
    *,
    task_id: str,
    document_id: str,
    backend: CorpusBackend,
    config: ImageCheckConfig = DEFAULT_CONFIG,
    index_after_check: bool = False,
) -> ImageCheckResult:
    """
    Проверить документ на заимствование иллюстраций.

    index_after_check=True добавляет проверенные картинки в корпус —
    так следующая работа по тому же заданию сравнится и с этой.
    """
    blobs = extract_images_from_bytes(content, filename, min_area=config.min_area)
    ocr_on = config.use_ocr and ocr_available()

    # Корпус читается один раз за документ: backend может отдавать генератор,
    # а сравнивать с ним нужно каждую картинку.
    corpus = list(backend.candidates(exclude_task_id=task_id))

    records: list[ImageRecord] = []
    entries: list[CorpusEntry] = []
    matched = 0

    for blob in blobs:
        phash64 = compute_phash(blob)
        ocr_text = extract_text(blob) if ocr_on else ""
        matches = find_matches(
            phash64, blob, corpus, ocr_text=ocr_text, config=config
        )
        if matches:
            matched += 1

        records.append(
            ImageRecord(
                seq=blob.seq,
                phash64=phash64,
                sha256=blob.sha256,
                width=blob.width,
                height=blob.height,
                page=blob.page,
                ocr_text=ocr_text,
                matches=matches,
            )
        )
        entries.append(
            CorpusEntry(
                phash64=phash64,
                source_task_id=task_id,
                source_document_id=document_id,
                sha256=blob.sha256,
                byte_size=len(blob.data),
                ocr_text=ocr_text,
            )
        )

    if index_after_check and entries:
        backend.add_many(entries)

    total = len(records)
    p_img = 0.0 if total == 0 else round(matched / total * 100.0, 1)

    return ImageCheckResult(
        task_id=task_id,
        document_id=document_id,
        source_name=filename,
        images=records,
        p_img_percent=p_img,
        n_total=total,
        n_match=matched,
        tau=config.tau,
        ocr_enabled=ocr_on,
    )
