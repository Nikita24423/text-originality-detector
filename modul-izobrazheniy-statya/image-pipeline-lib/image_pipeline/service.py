"""Главная точка входа модуля — то, что вызывает воркер антиплагиата."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .config import DEFAULT_CONFIG, ImageCheckConfig
from .image_ocr import ocr_available, ocr_status
from .models import ImageCheckResult
from .pipeline import check_bytes, index_bytes
from .store import CorpusBackend, SQLiteCorpus


class ImageBorrowingService:
    """
    Проверка заимствования иллюстраций.

    Простой случай — корпус в SQLite рядом с программой::

        svc = ImageBorrowingService("data/corpus.db")
        svc.add_to_corpus("methodichka.pdf", task_id="1", document_id="ref-01")
        result = svc.check("otchet.docx", task_id="2", document_id="stu-42")
        print(result.p_img_percent)

    Свой backend (PostgreSQL, общий пул соединений и т. п.)::

        svc = ImageBorrowingService(backend=MyPostgresCorpus(pool))

    Свои пороги::

        svc = ImageBorrowingService("data/corpus.db",
                                    config=ImageCheckConfig(tau=8, use_ocr=False))
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        backend: Optional[CorpusBackend] = None,
        config: ImageCheckConfig = DEFAULT_CONFIG,
    ):
        if backend is None and db_path is None:
            raise ValueError("Укажите db_path или передайте готовый backend")
        self.backend: CorpusBackend = backend or SQLiteCorpus(db_path)  # type: ignore[arg-type]
        self.config = config

    # ------------------------------------------------------------------
    # Состояние
    # ------------------------------------------------------------------
    def corpus_size(self) -> int:
        """Сколько хешей в корпусе."""
        return self.backend.count()

    @staticmethod
    def ocr_available() -> bool:
        """Установлен ли Tesseract. Без него работает только сравнение по pHash."""
        return ocr_available()

    @staticmethod
    def ocr_status() -> dict:
        """Подробности об OCR — удобно писать в лог при старте воркера."""
        return ocr_status()

    # ------------------------------------------------------------------
    # Индексация эталонов
    # ------------------------------------------------------------------
    def add_to_corpus(
        self, path: str | Path, *, task_id: str, document_id: str
    ) -> int:
        """Добавить документ с диска в корпус. Возвращает число картинок."""
        file_path = Path(path)
        return self.add_bytes_to_corpus(
            file_path.read_bytes(),
            file_path.name,
            task_id=task_id,
            document_id=document_id,
        )

    def add_bytes_to_corpus(
        self, content: bytes, filename: str, *, task_id: str, document_id: str
    ) -> int:
        """То же самое, но документ уже в памяти."""
        return index_bytes(
            content,
            filename,
            task_id=task_id,
            document_id=document_id,
            backend=self.backend,
            config=self.config,
        )

    # ------------------------------------------------------------------
    # Проверка
    # ------------------------------------------------------------------
    def check(
        self,
        path: str | Path,
        *,
        task_id: str,
        document_id: str,
        index_after_check: bool = False,
    ) -> ImageCheckResult:
        """Проверить документ с диска."""
        file_path = Path(path)
        return self.check_bytes(
            file_path.read_bytes(),
            file_path.name,
            task_id=task_id,
            document_id=document_id,
            index_after_check=index_after_check,
        )

    def check_bytes(
        self,
        content: bytes,
        filename: str,
        *,
        task_id: str,
        document_id: str,
        index_after_check: bool = False,
    ) -> ImageCheckResult:
        """
        Проверить документ, уже загруженный в память.

        Именно этот метод удобен в веб-воркере: файл прочитан из запроса,
        сохранять его во временный файл не нужно.
        """
        return check_bytes(
            content,
            filename,
            task_id=task_id,
            document_id=document_id,
            backend=self.backend,
            config=self.config,
            index_after_check=index_after_check,
        )
