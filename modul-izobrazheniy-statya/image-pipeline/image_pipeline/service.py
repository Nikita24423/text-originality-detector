"""Высокоуровневый API модуля — точка входа для worker антиплагиата."""
from __future__ import annotations

from pathlib import Path

from .pipeline import ImageCheckResult, index_document, process_document
from .report import write_report
from .store import CorpusStore

DEFAULT_DB = Path(__file__).resolve().parent.parent / "data" / "corpus.db"


class ImageBorrowingService:
    """
    Сервис проверки иллюстраций в документе.

    Пример:
        svc = ImageBorrowingService()
        svc.add_to_corpus("methodichka.pdf", task_id="1", document_id="ref-01")
        result = svc.check("student.docx", task_id="2", document_id="stu-42")
        print(result.p_img_percent)
    """

    def __init__(self, db_path: str | Path | None = None, tau: int = 10):
        self.db_path = Path(db_path or DEFAULT_DB)
        self.tau = tau
        self._store = CorpusStore(self.db_path)

    @property
    def store(self) -> CorpusStore:
        return self._store

    def corpus_size(self) -> int:
        return self._store.count()

    def add_to_corpus(
        self,
        path: str | Path,
        *,
        task_id: str,
        document_id: str,
        use_ocr: bool = True,
    ) -> int:
        """Индексировать документ в корпус (без поиска совпадений). Возвращает число картинок."""
        return index_document(
            path,
            task_id=task_id,
            document_id=document_id,
            store=self._store,
            use_ocr=use_ocr,
        )

    def check(
        self,
        path: str | Path,
        *,
        task_id: str,
        document_id: str,
        index_to_corpus: bool = False,
        tau: int | None = None,
        use_ocr: bool = True,
        text_tau: float = 0.82,
    ) -> ImageCheckResult:
        """Проверить документ на заимствования иллюстраций."""
        return process_document(
            path,
            task_id=task_id,
            document_id=document_id,
            store=self._store,
            tau=tau if tau is not None else self.tau,
            index_to_corpus=index_to_corpus,
            use_ocr=use_ocr,
            text_tau=text_tau,
        )

    def check_and_report(
        self,
        path: str | Path,
        report_path: str | Path,
        *,
        task_id: str,
        document_id: str,
        index_to_corpus: bool = False,
    ) -> ImageCheckResult:
        """Проверить и сохранить HTML-отчёт «Иллюстрации»."""
        result = self.check(
            path,
            task_id=task_id,
            document_id=document_id,
            index_to_corpus=index_to_corpus,
        )
        write_report(result, report_path)
        return result
