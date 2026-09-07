"""Конвейер: извлечение → pHash → OCR → поиск → метрика P_img."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .image_extractor import extract_images
from .image_hasher import compute_phash
from .image_matcher import find_matches
from .image_ocr import extract_text, ocr_available
from .models import CorpusEntry, DocumentImageRecord
from .store import CorpusStore


@dataclass
class ImageCheckResult:
    task_id: str
    document_id: str
    document_path: str
    images: list[DocumentImageRecord] = field(default_factory=list)
    p_img_percent: float = 100.0
    n_total: int = 0
    n_match: int = 0
    tau: int = 10
    ocr_enabled: bool = False

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "document_id": self.document_id,
            "document_path": self.document_path,
            "p_img_percent": self.p_img_percent,
            "n_total": self.n_total,
            "n_match": self.n_match,
            "tau": self.tau,
            "ocr_enabled": self.ocr_enabled,
            "images": [
                {
                    "seq": img.seq,
                    "phash64": f"{img.phash64:016x}",
                    "sha256": img.sha256,
                    "width": img.width,
                    "height": img.height,
                    "thumb_path": img.thumb_path,
                    "ocr_text": img.ocr_text,
                    "matches": [
                        {
                            "hamming_distance": m.hamming_distance,
                            "source_task_id": m.source_task_id,
                            "source_document_id": m.source_document_id,
                            "low_confidence": m.low_confidence,
                            "match_via": m.match_via,
                            "text_similarity": m.text_similarity,
                        }
                        for m in img.matches
                    ],
                }
                for img in self.images
            ],
        }


def _save_thumb(data: bytes, out_dir: Path, seq: int) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"img_{seq:03d}.jpg"
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        im.thumbnail((200, 200))
        im.save(path, "JPEG", quality=85)
    return str(path)


def process_document(
    path: str | Path,
    *,
    task_id: str,
    document_id: str,
    store: CorpusStore,
    tau: int = 10,
    thumb_dir: Path | None = None,
    index_to_corpus: bool = True,
    use_ocr: bool = True,
    text_tau: float = 0.82,
) -> ImageCheckResult:
    """
    Обработать один PDF/DOCX:
    1) извлечь изображения;
    2) вычислить pHash;
    3) OCR текста на картинке (если Tesseract доступен);
    4) найти совпадения в корпусе (визуальные и/или по тексту);
    5) опционально добавить в корпус.
    """
    p = Path(path)
    thumb_root = thumb_dir or (store.db_path.parent / "thumbs" / document_id)
    corpus = store.iter_entries(exclude_task_id=task_id)
    ocr_on = use_ocr and ocr_available()

    records: list[DocumentImageRecord] = []
    n_match = 0

    for blob in extract_images(p):
        phash64 = compute_phash(blob)
        thumb = _save_thumb(blob.data, thumb_root, blob.seq)
        ocr_text = extract_text(blob) if ocr_on else ""
        matches = find_matches(
            phash64, blob, corpus, tau=tau, ocr_text=ocr_text, text_tau=text_tau
        )

        if matches:
            n_match += 1

        records.append(
            DocumentImageRecord(
                seq=blob.seq,
                phash64=phash64,
                sha256=blob.sha256,
                width=blob.width,
                height=blob.height,
                thumb_path=thumb,
                matches=matches,
                ocr_text=ocr_text,
            )
        )

        if index_to_corpus:
            store.add_entry(
                CorpusEntry(
                    phash64=phash64,
                    source_task_id=task_id,
                    source_document_id=document_id,
                    sha256=blob.sha256,
                    byte_size=len(blob.data),
                    thumb_path=thumb,
                    ocr_text=ocr_text,
                )
            )

    n_total = len(records)
    p_img = 0.0 if n_total == 0 else (n_match / n_total) * 100.0

    return ImageCheckResult(
        task_id=task_id,
        document_id=document_id,
        document_path=str(p.resolve()),
        images=records,
        p_img_percent=round(p_img, 1),
        n_total=n_total,
        n_match=n_match,
        tau=tau,
        ocr_enabled=ocr_on,
    )


def index_document(
    path: str | Path,
    *,
    task_id: str,
    document_id: str,
    store: CorpusStore,
    thumb_dir: Path | None = None,
    use_ocr: bool = True,
) -> int:
    """Только индексация в корпус без поиска совпадений."""
    p = Path(path)
    thumb_root = thumb_dir or (store.db_path.parent / "thumbs" / document_id)
    ocr_on = use_ocr and ocr_available()
    count = 0
    for blob in extract_images(p):
        phash64 = compute_phash(blob)
        thumb = _save_thumb(blob.data, thumb_root, blob.seq)
        ocr_text = extract_text(blob) if ocr_on else ""
        store.add_entry(
            CorpusEntry(
                phash64=phash64,
                source_task_id=task_id,
                source_document_id=document_id,
                sha256=blob.sha256,
                byte_size=len(blob.data),
                thumb_path=thumb,
                ocr_text=ocr_text,
            )
        )
        count += 1
    return count
