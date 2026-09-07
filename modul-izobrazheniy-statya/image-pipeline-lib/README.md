# image_pipeline — библиотечный вариант

Тот же модуль обнаружения заимствования иллюстраций, что и в `../image-pipeline/`,
но собранный как библиотека для встраивания: **только код**, без веб-интерфейса,
CLI и записи файлов на диск.

Алгоритм не изменился: PDF/DOCX → pHash → поиск в корпусе по расстоянию
Хэмминга (плюс OCR-текст вторым каналом) → метрика `P_img`.

## Что убрано и что добавлено

| Убрано | Почему |
| --- | --- |
| `web_app.py`, `test_ui.py` | веб-стенд на Flask — не нужен при встраивании |
| `cli.py`, `__main__.py` | командная строка |
| `report.py` | HTML-отчёт: представление, а не логика |
| миниатюры (`thumbs/`) | побочная запись на диск внутри проверки |
| зависимость `flask` | осталось три библиотеки вместо четырёх |

| Добавлено | Зачем |
| --- | --- |
| `CorpusBackend` (протокол) | корпус можно держать в PostgreSQL, а не только в SQLite |
| `check_bytes()` / `add_bytes_to_corpus()` | воркер уже держит файл в памяти — временный файл не нужен |
| `ImageCheckConfig` | все пороги одним объектом вместо семи аргументов |
| `InMemoryCorpus` | сравнение «документ против документа» и тесты без диска |
| `self_check.py` | самопроверка без внешних файлов |

## Установка

```powershell
pip install -r requirements.txt
python self_check.py
```

`pytesseract` и сам Tesseract нужны только для распознавания текста на
иллюстрациях. Без них модуль работает по одному pHash, а `ocr_available()`
вернёт `False`.

Отдельной установки пакета не требуется — скопируйте папку `image_pipeline/`
в свой проект.

## Быстрый старт

```python
from image_pipeline import ImageBorrowingService

svc = ImageBorrowingService("data/corpus.db")

# эталон в корпус
svc.add_to_corpus("methodichka.pdf", task_id="1", document_id="ref-001")

# проверка работы студента
result = svc.check("otchet.docx", task_id="2", document_id="stu-042")

print(result.summary())          # P_img = 40.0 % (2 из 5 иллюстраций, τ = 10)
print(result.p_img_percent)      # 40.0
print(result.n_match, result.n_total)

for image in result.borrowed_images():
    match = image.best_match
    print(f"картинка #{image.seq}: d_H={match.hamming_distance}, "
          f"источник={match.source_document_id}, канал={match.match_via}")
```

Работы одного задания не сравниваются между собой: `task_id` проверяемого
документа исключается из выдачи корпуса.

## Встраивание в воркер

Файл уже прочитан в память — сохранять его на диск не нужно:

```python
from image_pipeline import ImageBorrowingService, ImageCheckConfig, UnsupportedFormat

svc = ImageBorrowingService(
    "data/corpus.db",
    config=ImageCheckConfig(tau=10, use_ocr=True),
)

def analyze_images(content: bytes, filename: str, task) -> dict:
    try:
        result = svc.check_bytes(
            content, filename,
            task_id=str(task.id),
            document_id=task.document_id,
        )
    except UnsupportedFormat:
        return {"images_total": 0}          # .txt/.md — иллюстраций нет

    return {
        "image_borrowing_percent": result.p_img_percent,
        "images_total": result.n_total,
        "images_matched": result.n_match,
        "images": result.to_dict()["images"],
    }
```

`ImageBorrowingService` не хранит состояния между вызовами (кроме backend-а),
поэтому один экземпляр можно держать на весь процесс воркера.

Проверка синхронная и упирается в процессор: pHash считается для каждой
картинки, OCR — тем более. В асинхронном обработчике вызывайте её через
пул потоков (`run_in_threadpool`, `asyncio.to_thread`), иначе заблокируется
цикл событий.

## Свой backend (PostgreSQL)

Модулю от хранилища нужны четыре метода. Таблица — в `schema.postgresql.sql`:

```python
from image_pipeline import CorpusEntry, ImageBorrowingService

class PostgresCorpus:
    def __init__(self, pool):
        self.pool = pool

    def add(self, entry):
        self.add_many([entry])

    def add_many(self, entries):
        rows = [(e.phash64, e.source_task_id, e.source_document_id,
                 e.sha256, e.byte_size, e.ocr_text) for e in entries]
        if not rows:
            return 0
        with self.pool.connection() as conn:
            conn.cursor().executemany(
                """INSERT INTO corpus_image_hash
                   (phash64, source_task_id, source_document_id, sha256, byte_size, ocr_text)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (phash64, source_document_id) DO NOTHING""",
                rows,
            )
        return len(rows)

    def candidates(self, *, exclude_task_id=None):
        sql = """SELECT phash64, source_task_id, source_document_id,
                        sha256, byte_size, ocr_text FROM corpus_image_hash"""
        params = ()
        if exclude_task_id:
            sql += " WHERE source_task_id <> %s"
            params = (exclude_task_id,)
        with self.pool.connection() as conn:
            for row in conn.execute(sql, params):
                yield CorpusEntry(*row)

    def count(self):
        with self.pool.connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM corpus_image_hash").fetchone()[0]

svc = ImageBorrowingService(backend=PostgresCorpus(pool))
```

`candidates()` может возвращать генератор — конвейер материализует его
один раз за документ.

`phash64` — знаковый `BIGINT`, а pHash занимает все 64 бита, поэтому значения
выше 2⁶³ в PostgreSQL уедут в минус. Либо храните хеш строкой (как в SQLite),
либо приводите: `value - 2**64 if value >= 2**63 else value` при записи и
обратно при чтении.

## Параметры

`ImageCheckConfig` — значения по умолчанию соответствуют статье:

| Параметр | По умолчанию | Смысл |
| --- | --- | --- |
| `tau` | 10 | порог расстояния Хэмминга для визуального совпадения |
| `low_confidence_above` | 8 | при `8 < d_H ≤ 10` совпадение помечается `low_confidence` |
| `min_area` | 4096 | минимум 64 × 64 px, мельче — иконки и разделители |
| `use_ocr` | True | распознавать текст на иллюстрациях |
| `text_tau` | 0.82 | порог сходства OCR-текста |
| `min_ocr_chars` | 12 | короче — текст в сравнении не участвует |

## Состав

```
image_pipeline/
├── __init__.py           публичный API
├── config.py             ImageCheckConfig
├── models.py             ImageBlob, CorpusEntry, ImageMatch, ImageRecord, ImageCheckResult
├── image_extractor.py    PDF/DOCX → картинки (из пути или из байтов)
├── image_hasher.py       pHash, расстояние Хэмминга
├── image_ocr.py          Tesseract, нормализация и сравнение текста
├── image_matcher.py      поиск совпадений в корпусе
├── pipeline.py           конвейер и расчёт P_img
├── service.py            ImageBorrowingService
└── store.py              CorpusBackend, SQLiteCorpus, InMemoryCorpus
```

Корпус SQLite совместим с файлами `corpus.db` исходной версии.

## Исправление относительно исходной версии

В `../image-pipeline/image_pipeline/image_matcher.py` совпадение отбраковывалось
так:

```python
if visual and d == 0 and entry.sha256 and blob.sha256 != entry.sha256:
    if entry.byte_size and len(blob.data) != entry.byte_size:
        visual = False
```

Правило задумано против ложных совпадений однотонных заливок: pHash белого,
красного и синего прямоугольников одинаков (`8000000000000000`), и без защиты
любые два пустых бланка считались бы заимствованием.

Но условие срабатывало на **всех** точных совпадениях, а не только на
вырожденных. Пережатая копия той же иллюстрации даёт `d_H = 0` при другом
sha256 и другом размере файла — то есть самый очевидный случай заимствования
отбрасывался. На проверке «та же диаграмма, пересохранённая в JPEG»
исходная версия выдаёт `P_img = 0.0 %`.

Здесь правило сужено до вырожденных хешей — заливки по-прежнему не дают
ложных совпадений, а пережатые копии находятся:

```python
if visual and phash64 in DEGENERATE_PHASHES:
    if entry.sha256 and blob.sha256 != entry.sha256:
        visual = False
```

Оба случая закреплены в `self_check.py`.
