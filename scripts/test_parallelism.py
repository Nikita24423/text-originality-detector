"""Smoke-тест параллелизма: CPU−1 workers / threads и word-match."""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import get_settings
from detector.utils import has_shared_word_ngram


def _cpu_job(n: int = 200_000) -> int:
    s = 0
    for i in range(n):
        s += i * i
    return s


def main() -> int:
    settings = get_settings()
    cores = os.cpu_count() or 2
    print(f"cpu_count          = {cores}")
    print(f"ml_workers         = {settings.ml_workers}  (ожидание ~ {max(1, cores - 1)})")
    print(f"analysis_threads   = {settings.analysis_threads}")
    print(f"corpus_limit       = {settings.corpus_limit}")
    print(f"WORD_MATCH_N       = {settings.word_match_n}  (3 мягче, 10 строже)")
    print(f"enable_ai          = {settings.enable_ai}")
    print(f"tesseract_cmd      = {settings.tesseract_cmd or '(auto)'}")
    print(f"ocr_lang           = {settings.ocr_lang}")

    try:
        from detector.document_extractor import ocr_available

        print(f"ocr_available      = {ocr_available()}")
    except Exception as exc:
        print(f"ocr_available      = error: {exc}")

    n = settings.word_match_n
    a = "алгоритм сортировки массива чисел пузырьком работает за квадратичное время"
    b = "алгоритм сортировки массива чисел пузырьком часто изучают в курсе"
    ok3 = has_shared_word_ngram(a, b, n=3)
    ok10 = has_shared_word_ngram(a, b, n=10)
    print(f"word_match n=3     = {ok3} (expect True)")
    print(f"word_match n=10    = {ok10} (expect False — общее короче 10 слов)")
    assert ok3
    assert not ok10

    no = has_shared_word_ngram("один два три четыре", "пять шесть семь восемь", n=3)
    print(f"word_match empty   = {no} (expect False)")
    assert not no

    # Thread pool smoke (CPU−1)
    workers = max(1, settings.analysis_threads)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_cpu_job) for _ in range(workers * 2)]
        results = [f.result() for f in as_completed(futs)]
    elapsed = time.perf_counter() - t0
    print(f"thread_pool jobs   = {len(results)}, workers={workers}, {elapsed:.3f}s")

    # Lab front-matter smoke
    from detector.front_matter import strip_academic_front_matter

    lab = """
Министерство образования
Лабораторная работа № 5
Выполнил студент Иванов

Цель работы
Изучить протокол HTTP

Задание
1. Настроить сервер
2. Снять дамп

Ход работы
Сначала был установлен nginx. Затем выполнены запросы curl к эндпоинту API.
Результаты сохранены в таблице. Повторили эксперимент три раза.
"""
    cleaned, stats = strip_academic_front_matter(lab, doc_kind="lab")
    print(f"lab_strip          = removed={stats.removed_chars}, marker={stats.body_start_marker!r}")
    assert "ход работы" in cleaned.lower() or "nginx" in cleaned.lower()
    assert "цель работы" not in cleaned.lower() or stats.removed_chars > 0

    print("OK: parallelism + word-match + lab front-matter")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
