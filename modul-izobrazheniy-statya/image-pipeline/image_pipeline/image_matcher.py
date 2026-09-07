"""Поиск близких дубликатов: pHash (визуально) + OCR-текст."""
from __future__ import annotations

from .image_hasher import hamming_distance
from .image_ocr import text_similarity
from .models import CorpusEntry, ImageBlob, ImageMatch

MIN_OCR_CHARS = 12
DEFAULT_TEXT_TAU = 0.82


def find_matches(
    phash64: int,
    blob: ImageBlob,
    corpus: list[CorpusEntry],
    *,
    tau: int = 10,
    low_confidence_above: int = 8,
    ocr_text: str = "",
    text_tau: float = DEFAULT_TEXT_TAU,
) -> list[ImageMatch]:
    """
    Кандидаты:
    - визуальные: d_H <= tau;
    - текстовые: сходство OCR >= text_tau (если на картинке есть текст).
    """
    by_doc: dict[str, ImageMatch] = {}

    for entry in corpus:
        d = hamming_distance(phash64, entry.phash64)
        visual = d <= tau
        if visual and d == 0 and entry.sha256 and blob.sha256 != entry.sha256:
            if entry.byte_size and len(blob.data) != entry.byte_size:
                visual = False

        sim = 0.0
        textual = False
        if ocr_text and entry.ocr_text and len(ocr_text) >= MIN_OCR_CHARS and len(entry.ocr_text) >= MIN_OCR_CHARS:
            sim = text_similarity(ocr_text, entry.ocr_text)
            textual = sim >= text_tau

        if not visual and not textual:
            continue

        if visual and textual:
            via = "both"
        elif visual:
            via = "phash"
        else:
            via = "ocr"
            d = 64  # нет визуального совпадения

        hit = ImageMatch(
            document_image_seq=blob.seq,
            phash64=phash64,
            hamming_distance=d if visual else 64,
            source_task_id=entry.source_task_id,
            source_document_id=entry.source_document_id,
            low_confidence=(via == "phash" and low_confidence_above < d <= tau)
            or (via == "ocr" and sim < 0.92),
            thumb_path=entry.thumb_path,
            match_via=via,
            text_similarity=round(sim, 3),
            source_ocr_text=entry.ocr_text[:500],
        )

        prev = by_doc.get(entry.source_document_id)
        if prev is None or _better(hit, prev):
            by_doc[entry.source_document_id] = hit

    hits = list(by_doc.values())
    hits.sort(key=lambda m: (0 if m.match_via == "both" else 1 if m.match_via == "phash" else 2, m.hamming_distance, -m.text_similarity))
    return hits


def _better(a: ImageMatch, b: ImageMatch) -> bool:
    rank = {"both": 0, "phash": 1, "ocr": 2}
    if rank.get(a.match_via, 9) != rank.get(b.match_via, 9):
        return rank.get(a.match_via, 9) < rank.get(b.match_via, 9)
    if a.hamming_distance != b.hamming_distance:
        return a.hamming_distance < b.hamming_distance
    return a.text_similarity > b.text_similarity
