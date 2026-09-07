-- Схема для PostgreSQL (промышленный контур «Антиплагиат БГУИР»).
-- Библиотека из коробки работает с SQLite (image_pipeline/store.py);
-- для PostgreSQL достаточно реализовать CorpusBackend поверх этой таблицы
-- (пример есть в README, раздел «Свой backend»).

CREATE TABLE IF NOT EXISTS document_images (
    id              BIGSERIAL PRIMARY KEY,
    task_id         BIGINT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,
    phash64         BIGINT NOT NULL,
    sha256          CHAR(64) NOT NULL,
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    thumb_path      TEXT NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_document_images_task ON document_images(task_id);
CREATE INDEX IF NOT EXISTS idx_document_images_phash ON document_images(phash64);

CREATE TABLE IF NOT EXISTS corpus_image_hash (
    id                  BIGSERIAL PRIMARY KEY,
    phash64             BIGINT NOT NULL,
    source_task_id      BIGINT NOT NULL,
    source_document_id  TEXT NOT NULL,
    sha256              CHAR(64) DEFAULT '',
    byte_size           INTEGER DEFAULT 0,
    thumb_path          TEXT DEFAULT '',
    ocr_text            TEXT DEFAULT '',
    indexed_at          TIMESTAMPTZ DEFAULT now(),
    UNIQUE (phash64, source_document_id)
);

CREATE INDEX IF NOT EXISTS idx_corpus_phash ON corpus_image_hash(phash64);

CREATE TABLE IF NOT EXISTS document_image_match (
    id                  BIGSERIAL PRIMARY KEY,
    document_image_id   BIGINT NOT NULL REFERENCES document_images(id) ON DELETE CASCADE,
    corpus_hash_id      BIGINT NOT NULL REFERENCES corpus_image_hash(id) ON DELETE CASCADE,
    hamming_distance    SMALLINT NOT NULL,
    same_author_flag    BOOLEAN DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_match_document ON document_image_match(document_image_id);
