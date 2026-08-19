"""Демо: предобработка + модули 1–3 на коротких текстах.

Запуск из корня репозитория:
  python scripts/run_modules_demo.py
  python scripts/run_modules_demo.py --with-ai
  python scripts/run_modules_demo.py --with-qdrant
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


RAW = (
    "МИНИСТЕРСТВО ОБРАЗОВАНИЯ РЕСПУБЛИКИ БЕЛАРУСЬ\n"
    "Пояснительная записка к курсовому проекту\n"
    "Выполнил студент Иванова\n\n"
    "СОДЕРЖАНИЕ\n"
    "Введение\t3\n"
    "1 Анализ\t5\n\n"
    "ЗАДАНИЕ НА КУРСОВОЙ ПРОЕКТ\n"
    "Разработать систему учёта.\n\n"
    "ВВЕДЕНИЕ\n"
    "В данной работе рассматривается система контроля посещаемости "
    "студентов и методы её реализации на практике.\n\n"
    "1 Анализ предметной области\n"
    "Система контроля посещаемости фиксирует вход студентов по карте "
    "и сохраняет данные в базе PostgreSQL для отчётов преподавателя.\n\n"
    "ПРИЛОЖЕНИЕ А\n"
    "Листинг исходного кода программы."
)

CORPUS = (
    "Система контроля посещаемости фиксирует вход студентов по карте "
    "и сохраняет данные в базе PostgreSQL для отчётов преподавателя."
)

PARAPHRASE_EXTRA = (
    "Учёт явки учащихся реализован через сканирование пропуска; "
    "результаты пишутся в реляционную СУБД и потом выводятся в журнале преподавателя."
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Демо: front_matter + модули 1–3")
    parser.add_argument("--with-ai", action="store_true", help="Запустить модуль 3 (rugpt3)")
    parser.add_argument(
        "--with-qdrant",
        action="store_true",
        help="Пробовать Qdrant в модуле 1 (иначе только память)",
    )
    args = parser.parse_args()

    print("=== Предобработка: front_matter ===")
    from detector.front_matter import clean_document

    cleaned = clean_document(RAW, doc_kind="coursework")
    text = cleaned["cleaned_text"]
    print(cleaned["note"] or "(без обрезки)")
    print(f"chars: {cleaned['original_chars']} -> {cleaned['cleaned_chars']}")
    print("appendix_gone:", "ПРИЛОЖЕНИЕ" not in text)
    print()

    print("=== Модуль 1: глубокое заимствование / перефраз ===")
    from module_1_semantic.module1_semantic_detector import detect_deep_borrow

    query_para = text + "\n\n" + PARAPHRASE_EXTRA
    deep_out = detect_deep_borrow(
        query_para,
        [CORPUS],
        ["КП оригинал"],
        use_reranker=False,
        use_qdrant=args.with_qdrant,
    )
    print(
        f"deep%={deep_out['deep_borrow_percent']} | "
        f"backend={deep_out['backend']} | {deep_out['verdict']}"
    )
    print()

    print("=== Модуль 2: дословное копирование ===")
    from module_2_lexical.module2_lexical_detector import detect_copy

    copy_query = text + "\n\n" + CORPUS
    copy_out = detect_copy(copy_query, [CORPUS], ["КП оригинал"])
    print(f"copy%={copy_out['copy_percent']} | {copy_out['verdict']}")
    print()

    if args.with_ai:
        print("=== Модуль 3: детекция ИИ ===")
        from module_3_ai.module3_ai_detector import detect_ai

        ai_out = detect_ai(text)
        print(f"AI%={ai_out['ai_percent']} | {ai_out['verdict']}")
    else:
        print("=== Модуль 3: пропущен (добавьте --with-ai) ===")

    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
