# MODULES — три учебных модуля + предобработка

Предобработка **не** является модулем: очистка титула / содержания / задания / приложений
живёт в `detector/front_matter.py`.

| № | Папка | Назначение | Главная функция |
|---|--------|------------|-----------------|
| — | `detector/front_matter.py` | Предобработка: титул, TOC, задание, приложения | `strip_academic_front_matter` / `clean_document` |
| 1 | `module_1_semantic/` | Глубокое заимствование / семантика / перефраз + **Qdrant** | `detect_deep_borrow` |
| 2 | `module_2_lexical/` | Дословное копирование | `detect_copy` |
| 3 | `module_3_ai/` | Детекция ИИ-текста (rugpt3) | `detect_ai` |

## Код модулей (с комментариями)

В каждом модуле **один основной Python-файл**: у каждой функции/метода есть docstring на русском — что делает, зачем нужна, что возвращает. Константы (пороги, веса) тоже подписаны.

| Модуль | Файл алгоритма |
|--------|----------------|
| 1 | `module_1_semantic/module1_semantic_detector.py` |
| 2 | `module_2_lexical/module2_lexical_detector.py` |
| 3 | `module_3_ai/module3_ai_detector.py` |

Дополнительно в каждой папке: `README.md`, `ПРИНЦИП_РАБОТЫ.md`, `requirements.txt`.

## Связь со схемой

```
Предобработка  Очистка текста          →  detector/front_matter.py
ЭТАП 1         Векторизация + БД       →  модуль 1 (bge-m3 + Qdrant)
ЭТАП 2         Дословное копирование   →  модуль 2 (TF-IDF + BM25)
ЭТАП 3         Детекция ИИ             →  модуль 3 (rugpt3)
```

## Прод-пайплайн (`detector/`)

| Этап | Файл-обёртка | Источник алгоритма |
|------|--------------|--------------------|
| prep | `detector/front_matter.py` | сам файл (полная реализация) |
| 1 | `detector/semantic.py` + `services/qdrant_store.py` | эталон: `module_1_semantic` |
| 2 | `detector/lexical.py` + `borrowing_recognition.py` | `module_2_lexical` |
| 3 | `detector/ai_rugpt.py` | `module_3_ai` |

## Демо

```
python scripts/run_modules_demo.py
python scripts/run_modules_demo.py --with-qdrant
python scripts/run_modules_demo.py --with-ai
```
