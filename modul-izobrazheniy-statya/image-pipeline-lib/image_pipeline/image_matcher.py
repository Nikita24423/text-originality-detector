"""
Поиск заимствованных иллюстраций в корпусе.

Два независимых канала:
  визуальный — расстояние Хэмминга между pHash не больше tau;
  текстовый  — сходство текста, распознанного на картинках, не меньше text_tau.
Совпадение засчитывается по любому из них, приоритет — у совпавших по обоим.
"""
from __future__ import annotations

from typing import Iterable

from .config import ImageCheckConfig, DEFAULT_CONFIG
from .image_hasher import hamming_distance
from .image_ocr import text_similarity
from .models import CorpusEntry, ImageBlob, ImageMatch

NO_VISUAL_MATCH = 64  # расстояние Хэмминга для совпадений только по тексту
_HIGH_TEXT_CONFIDENCE = 0.92

# pHash однотонной заливки вырождается: у белого, красного и синего прямоугольников
# он одинаковый. Такие хеши совпадают у любых двух заливок, поэтому для них
# визуальное совпадение засчитывается только при полном совпадении файла (sha256).
DEGENERATE_PHASHES = frozenset(
    {
        0x0000000000000000,
        0x8000000000000000,
        0x7FFFFFFFFFFFFFFF,
        0xFFFFFFFFFFFFFFFF,
    }
)

_VIA_RANK = {"both": 0, "phash": 1, "ocr": 2}


def find_matches(
    phash64: int,
    blob: ImageBlob,
    corpus: Iterable[CorpusEntry],
    *,
    ocr_text: str = "",
    config: ImageCheckConfig = DEFAULT_CONFIG,
) -> list[ImageMatch]:
    """
    Возвращает по одному лучшему совпадению на документ-источник,
    отсортированные от самого надёжного к наименее надёжному.
    """
    best_per_document: dict[str, ImageMatch] = {}

    for entry in corpus:
        distance = hamming_distance(phash64, entry.phash64)
        visual = distance <= config.tau

        # Заливки и пустые бланки отсекаем, но только их: у пережатой копии
        # той же иллюстрации sha256 тоже другой, а это как раз заимствование.
        if visual and phash64 in DEGENERATE_PHASHES:
            if entry.sha256 and blob.sha256 != entry.sha256:
                visual = False

        similarity = 0.0
        textual = False
        if (
            ocr_text
            and entry.ocr_text
            and len(ocr_text) >= config.min_ocr_chars
            and len(entry.ocr_text) >= config.min_ocr_chars
        ):
            similarity = text_similarity(ocr_text, entry.ocr_text)
            textual = similarity >= config.text_tau

        if not visual and not textual:
            continue

        if visual and textual:
            via = "both"
        elif visual:
            via = "phash"
        else:
            via = "ocr"

        match = ImageMatch(
            document_image_seq=blob.seq,
            phash64=phash64,
            hamming_distance=distance if visual else NO_VISUAL_MATCH,
            source_task_id=entry.source_task_id,
            source_document_id=entry.source_document_id,
            low_confidence=_is_low_confidence(via, distance, similarity, config),
            match_via=via,
            text_similarity=round(similarity, 3),
        )

        previous = best_per_document.get(entry.source_document_id)
        if previous is None or _is_better(match, previous):
            best_per_document[entry.source_document_id] = match

    matches = list(best_per_document.values())
    matches.sort(
        key=lambda m: (
            _VIA_RANK.get(m.match_via, 9),
            m.hamming_distance,
            -m.text_similarity,
        )
    )
    return matches


def _is_low_confidence(
    via: str, distance: int, similarity: float, config: ImageCheckConfig
) -> bool:
    """Совпадение засчитано, но его стоит показать преподавателю на проверку."""
    if via == "phash":
        return config.low_confidence_above < distance <= config.tau
    if via == "ocr":
        return similarity < _HIGH_TEXT_CONFIDENCE
    return False  # via == "both": сошлось и визуально, и по тексту


def _is_better(candidate: ImageMatch, current: ImageMatch) -> bool:
    candidate_rank = _VIA_RANK.get(candidate.match_via, 9)
    current_rank = _VIA_RANK.get(current.match_via, 9)
    if candidate_rank != current_rank:
        return candidate_rank < current_rank
    if candidate.hamming_distance != current.hamming_distance:
        return candidate.hamming_distance < current.hamming_distance
    return candidate.text_similarity > current.text_similarity
