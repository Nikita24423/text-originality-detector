"""Локальное хранилище корпуса (SQLite) — для стенда без PostgreSQL."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .image_hasher import phash_from_hex, phash_to_hex
from .models import CorpusEntry

SCHEMA = """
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
"""


class CorpusStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(SCHEMA)
            self._migrate(conn)

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(corpus_image_hash)").fetchall()}
        if "ocr_text" not in cols:
            conn.execute("ALTER TABLE corpus_image_hash ADD COLUMN ocr_text TEXT DEFAULT ''")

    def add_entry(self, entry: CorpusEntry) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO corpus_image_hash
                (phash64, source_task_id, source_document_id, sha256, byte_size, thumb_path, ocr_text)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    phash_to_hex(entry.phash64),
                    entry.source_task_id,
                    entry.source_document_id,
                    entry.sha256,
                    entry.byte_size,
                    entry.thumb_path,
                    entry.ocr_text or "",
                ),
            )

    def iter_entries(self, exclude_task_id: str | None = None) -> list[CorpusEntry]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if exclude_task_id:
                rows = conn.execute(
                    """
                    SELECT phash64, source_task_id, source_document_id, sha256, byte_size, thumb_path, ocr_text
                    FROM corpus_image_hash
                    WHERE source_task_id != ?
                    """,
                    (exclude_task_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT phash64, source_task_id, source_document_id, sha256, byte_size, thumb_path, ocr_text
                    FROM corpus_image_hash
                    """
                ).fetchall()
        return [
            CorpusEntry(
                phash64=phash_from_hex(r["phash64"]),
                source_task_id=r["source_task_id"],
                source_document_id=r["source_document_id"],
                sha256=r["sha256"] or "",
                byte_size=r["byte_size"] or 0,
                thumb_path=r["thumb_path"] or "",
                ocr_text=r["ocr_text"] or "",
            )
            for r in rows
        ]

    def count(self) -> int:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*) FROM corpus_image_hash").fetchone()
        return int(row[0]) if row else 0
