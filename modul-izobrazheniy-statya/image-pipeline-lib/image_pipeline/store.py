"""
Хранилище корпуса хешей.

CorpusBackend — протокол: модулю неважно, где лежит корпус. В комплекте
две реализации: SQLite (готова к работе) и оперативная память (для тестов).
Свой backend поверх PostgreSQL достаточно реализовать по этому же протоколу —
схема таблицы лежит в schema.postgresql.sql.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Iterator, Optional, Protocol, runtime_checkable

from .image_hasher import phash_from_hex, phash_to_hex
from .models import CorpusEntry


@runtime_checkable
class CorpusBackend(Protocol):
    """Минимум, который нужен модулю от хранилища корпуса."""

    def add(self, entry: CorpusEntry) -> None:
        """Добавить запись. Повторная вставка той же пары (хеш, документ) — не ошибка."""

    def add_many(self, entries: Iterable[CorpusEntry]) -> int:
        """Добавить пачку записей, вернуть их количество."""

    def candidates(self, *, exclude_task_id: Optional[str] = None) -> Iterable[CorpusEntry]:
        """Записи для сравнения; работы того же задания исключаются из выдачи."""

    def count(self) -> int:
        """Сколько записей в корпусе."""


SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS corpus_image_hash (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    phash64 TEXT NOT NULL,
    source_task_id TEXT NOT NULL,
    source_document_id TEXT NOT NULL,
    sha256 TEXT DEFAULT '',
    byte_size INTEGER DEFAULT 0,
    thumb_path TEXT DEFAULT '',
    ocr_text TEXT DEFAULT '',
    indexed_at TEXT DEFAULT (datetime('now')),
    UNIQUE (phash64, source_document_id)
);

CREATE INDEX IF NOT EXISTS idx_corpus_phash ON corpus_image_hash(phash64);
CREATE INDEX IF NOT EXISTS idx_corpus_task ON corpus_image_hash(source_task_id);
"""

_SELECT_COLUMNS = (
    "phash64, source_task_id, source_document_id, sha256, byte_size, ocr_text"
)


class SQLiteCorpus:
    """
    Корпус в одном файле SQLite. Схема совместима с корпусами,
    созданными исходной версией модуля (колонка thumb_path сохранена).
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SQLITE_SCHEMA)
            self._migrate(conn)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(corpus_image_hash)")}
        if "ocr_text" not in columns:
            conn.execute("ALTER TABLE corpus_image_hash ADD COLUMN ocr_text TEXT DEFAULT ''")

    def add(self, entry: CorpusEntry) -> None:
        self.add_many([entry])

    def add_many(self, entries: Iterable[CorpusEntry]) -> int:
        rows = [
            (
                phash_to_hex(e.phash64),
                e.source_task_id,
                e.source_document_id,
                e.sha256,
                e.byte_size,
                e.ocr_text or "",
            )
            for e in entries
        ]
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO corpus_image_hash
                    (phash64, source_task_id, source_document_id, sha256, byte_size, ocr_text)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def candidates(self, *, exclude_task_id: Optional[str] = None) -> Iterator[CorpusEntry]:
        query = f"SELECT {_SELECT_COLUMNS} FROM corpus_image_hash"
        params: tuple = ()
        if exclude_task_id:
            query += " WHERE source_task_id != ?"
            params = (exclude_task_id,)

        with self._connect() as conn:
            for row in conn.execute(query, params):
                yield CorpusEntry(
                    phash64=phash_from_hex(row["phash64"]),
                    source_task_id=row["source_task_id"],
                    source_document_id=row["source_document_id"],
                    sha256=row["sha256"] or "",
                    byte_size=row["byte_size"] or 0,
                    ocr_text=row["ocr_text"] or "",
                )

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM corpus_image_hash").fetchone()
        return int(row[0]) if row else 0


class InMemoryCorpus:
    """Корпус в памяти — для тестов и разовых сравнений «документ против документа»."""

    def __init__(self, entries: Iterable[CorpusEntry] | None = None):
        self._entries: list[CorpusEntry] = list(entries or [])
        self._keys = {(e.phash64, e.source_document_id) for e in self._entries}

    def add(self, entry: CorpusEntry) -> None:
        key = (entry.phash64, entry.source_document_id)
        if key in self._keys:
            return
        self._keys.add(key)
        self._entries.append(entry)

    def add_many(self, entries: Iterable[CorpusEntry]) -> int:
        added = 0
        for entry in entries:
            before = len(self._entries)
            self.add(entry)
            added += len(self._entries) - before
        return added

    def candidates(self, *, exclude_task_id: Optional[str] = None) -> Iterator[CorpusEntry]:
        for entry in self._entries:
            if exclude_task_id and entry.source_task_id == exclude_task_id:
                continue
            yield entry

    def count(self) -> int:
        return len(self._entries)
