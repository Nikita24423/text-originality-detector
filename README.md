# Text Originality Detector

FastAPI-сервис проверки оригинальности студенческих работ:
сравнение с документами в PostgreSQL, глубокое заимствование (bge-m3),
копирование (TF-IDF + BM25 + ровно N общих слов подряд), детекция ИИ (rugpt3),
OCR таблиц/картинок через **Tesseract**.

## Состав

- `api/` — FastAPI (аналитика, задачи, файлы)
- `detector/` — ML-пайплайн (обёртки; предобработка в `front_matter.py`)
- `module_1_semantic/` — модуль 1: глубокое заимствование / перефраз + Qdrant (bge-m3)
- `module_2_lexical/` — модуль 2: дословное копирование
- `module_3_ai/` — модуль 3: детекция ИИ (rugpt3)
- см. также `MODULES.md`
- `workers/` — ML-воркеры очереди
- `database/` — PostgreSQL
- `services/` — модуль аналитики
- `sql/` — схема БД
- `templates/` — веб-UI
- `config/` — настройки
- `run.py` — точка входа

## Зависимости системы

### Tesseract OCR (обязательно для картинок в DOCX/PDF)

**Windows:** установите [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
с языками **Russian** и **English**, затем в `.env`:

```
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
OCR_LANG=rus+eng
```

Проверка: `tesseract --version`

### PostgreSQL

База `nikita2` (см. `DATABASE_URL` в `env.example`).

## Запуск (Windows)

1. PostgreSQL, база `nikita2`
2. `python -m venv .venv` и активация
3. `pip install -r requirements.txt`
4. скопировать `env.example` → `.env` и заполнить
5. API: `python -m uvicorn api.main:app --host 127.0.0.1 --port 8001`
6. воркеры: `python -m workers.supervisor`  
   (число процессов = `ML_WORKERS`, по умолчанию **CPU−1**)

UI: http://127.0.0.1:8001/

Или `ЗАПУСК_WINDOWS.bat`.

## Важные настройки

| Переменная | Смысл | Default |
|------------|--------|---------|
| `CORPUS_LIMIT` | Сколько последних работ того же типа сравнивать | 50 |
| `ML_WORKERS` | Процессов ML (очередь) | CPU−1 |
| `ANALYSIS_THREADS` | Потоки AI-скоринга внутри анализа | CPU−1 |
| `WORD_MATCH_N` | Ровно N слов подряд для «копирования» (3 мягче, 10 строже) | 3 |
| `ENABLE_AI` | Модуль 3 (rugpt3) | 0 при FAST_MODE |
| `TESSERACT_CMD` / `OCR_LANG` | Путь и языки OCR | авто / rus+eng |

Предобработка + три учебных модуля:

| Папка / файл | Алгоритм | Главная функция |
|--------------|----------|-----------------|
| `detector/front_matter.py` | эвристики заголовков (не модуль) | `clean_document` |
| `module_1_semantic/module1_semantic_detector.py` | bge-m3 + Qdrant | `detect_deep_borrow` |
| `module_2_lexical/module2_lexical_detector.py` | TF-IDF + BM25 + N слов | `detect_copy` |
| `module_3_ai/module3_ai_detector.py` | rugpt3 (p/m/c) | `detect_ai` |

В каждом `*_detector.py` у функций/методов — docstring на русском (что делает, зачем, что возвращает).
В проде пайплайн (`detector/pipeline.py`):
`front_matter` (prep) → semantic+qdrant (1) → lexical/borrowing (2) → `ai_rugpt` (3).
Подробности — `MODULES.md`.

## Тест параллелизма

```
python scripts/test_parallelism.py
```

## Демо (prep + модули 1–3)

```
python scripts/run_modules_demo.py
python scripts/run_modules_demo.py --with-ai
```
