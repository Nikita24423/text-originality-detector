"""
==============================================================================
МОДУЛЬ 2 — дословное копирование
Один файл = весь алгоритм.

Методы:  TF-IDF + BM25 + совпадение N слов подряд
Запуск:  python module2_lexical_detector.py
Зависимости: pip install -r requirements.txt

------------------------------------------------------------------------------
ИДЕЯ АЛГОРИТМА (простыми словами)

1. Режем проверяемый текст и корпус на сегменты (абзацы / предложения).
2. Считаем TF-IDF сходство (какие слова общие и насколько важны).
3. Считаем BM25 сходство (насколько корпус «отвечает» на запрос-сегмент).
4. Смешиваем: score = 0.60·TF-IDF + 0.40·BM25.
5. Дополнительный фильтр: есть ли общая цепочка из N слов подряд.
6. Если score высокий и слова совпали — это дословное копирование.

Итог документа:
  copy_percent = доля сегментов с копированием × 100
==============================================================================
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- веса гибрида ---
TFIDF_WEIGHT = 0.60   # вклад TF-IDF в итоговый score
BM25_WEIGHT = 0.40    # вклад BM25

# --- пороги ---
COPY_THRESHOLD = 0.75   # комбинированный score для «копирование»
WORD_MATCH_N = 3        # длина общей цепочки слов (3 мягче, 10 строже)
MIN_SEGMENT_CHARS = 20  # короче — сегмент не сравниваем

_tfidf = None  # зарезервировано (векторизатор создаётся локально в функциях)


def tokenize(text: str) -> list[str]:
    """
    Разбивает текст на слова в нижнем регистре.

    Используется и в TF-IDF (analyzer), и в BM25, и в проверке N-грамм.
    Учитывает unicode-буквы (в т.ч. кириллицу).
    """
    return re.findall(r"\b\w+\b", (text or "").lower(), flags=re.UNICODE)


def split_into_segments(text: str, min_length: int = MIN_SEGMENT_CHARS) -> list[str]:
    """
    Делит текст на сегменты для лексического сравнения.

    Если есть несколько абзацев (пустая строка между ними) — берём абзацы.
    Если абзац один — режем по предложениям (. ! ? …).
    Сегменты короче min_length отбрасываются.
    """
    text = (text or "").strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) > 1:
        return [p for p in paragraphs if len(p) >= min_length]

    sentences = re.split(r"(?<=[.!?…])\s+", text)
    segments = [s.strip() for s in sentences if len(s.strip()) >= min_length]
    return segments if segments else [text]


def has_shared_word_ngram(text_a: str, text_b: str, n: int = WORD_MATCH_N) -> bool:
    """
    Проверяет, есть ли общая последовательность ровно из n слов подряд.

    Нужна как фильтр ложных срабатываний: одно только тематическое
    пересечение терминов без общей фразы не считается копированием.

    n=3 — мягче; n=10 — строже (нужен длинный общий кусок).
    """
    if n < 1:
        return False
    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)
    if len(tokens_a) < n or len(tokens_b) < n:
        return False

    def ngrams(tokens: list[str]) -> set[tuple[str, ...]]:
        """Строит множество всех подряд идущих n-грамм из списка токенов."""
        return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}

    return bool(ngrams(tokens_a) & ngrams(tokens_b))


def compute_tfidf_matrix(query_segments: list[str], corpus_segments: list[str]) -> np.ndarray:
    """
    Строит матрицу cosine TF-IDF: строки = query, столбцы = corpus.

    Высокий score → много общих «важных» слов/терминов между сегментами.
    Пустые входы → нулевая матрица нужного размера.
    """
    if not query_segments or not corpus_segments:
        return np.zeros((len(query_segments), len(corpus_segments)), dtype=np.float64)

    vectorizer = TfidfVectorizer(analyzer=tokenize, min_df=1, sublinear_tf=True)
    all_texts = query_segments + corpus_segments
    matrix = vectorizer.fit_transform(all_texts)
    query_m = matrix[: len(query_segments)]
    corpus_m = matrix[len(query_segments) :]
    return cosine_similarity(query_m, corpus_m)


def compute_bm25_matrix(query_segments: list[str], corpus_segments: list[str]) -> np.ndarray:
    """
    Строит матрицу нормализованного BM25: query × corpus, значения в 0…1.

    BM25 хорошо ловит совпадение ключевых слов запроса с документом.
    Нормализация: каждая строка делится на свой max.

    На крошечном корпусе (1 документ) IDF часто ≤ 0 → сырой BM25 бесполезен;
    тогда используем долю пересечения уникальных токенов запроса с корпусом.
    """
    n_q, n_c = len(query_segments), len(corpus_segments)
    if n_q == 0 or n_c == 0:
        return np.zeros((n_q, n_c), dtype=np.float64)

    tokenized_corpus = [tokenize(seg) for seg in corpus_segments]
    bm25 = BM25Okapi(tokenized_corpus)
    out = np.zeros((n_q, n_c), dtype=np.float64)
    for i, segment in enumerate(query_segments):
        q_tok = tokenize(segment)
        scores = np.asarray(bm25.get_scores(q_tok), dtype=np.float64)
        mx = float(scores.max()) if scores.size else 0.0
        if mx > 1e-9:
            out[i] = scores / mx
            continue
        # fallback: доля слов запроса, которые есть в корпусном сегменте
        q_set = set(q_tok)
        if not q_set:
            continue
        for j, corp in enumerate(tokenized_corpus):
            c_set = set(corp)
            if not c_set:
                continue
            out[i, j] = len(q_set & c_set) / len(q_set)
    return out


def hybrid_matrix(tfidf_sim: np.ndarray, bm25_sim: np.ndarray) -> np.ndarray:
    """
    Смешивает TF-IDF и BM25: 0.60·TF-IDF + 0.40·BM25, обрезает в [0, 1].

    Если BM25 везде ≈ 0 (вырожденный корпус) — возвращает чистый TF-IDF,
    иначе гибрид был бы занижен (например 0.6 вместо 1.0).
    """
    if bm25_sim.size == 0 or float(np.nanmax(bm25_sim)) <= 1e-9:
        return np.clip(tfidf_sim, 0.0, 1.0)
    return np.clip(TFIDF_WEIGHT * tfidf_sim + BM25_WEIGHT * bm25_sim, 0.0, 1.0)


def score_segment_against_corpus(
    segment: str,
    corpus_segments: list[str],
    corpus_labels: list[str],
    tfidf_row: np.ndarray,
    bm25_row: np.ndarray,
    combined_row: np.ndarray,
    word_n: int = WORD_MATCH_N,
    threshold: float = COPY_THRESHOLD,
) -> dict:
    """
    Находит лучший лексический матч для одного сегмента запроса.

    Берёт argmax по combined_row, проверяет цепочку из N слов с источником.
    Копирование = combined ≥ threshold И word_match=True.

    Возвращает: tfidf/bm25/combined scores, is_copy, source_*, word_match.
    """
    if combined_row.size == 0:
        return {
            "tfidf_score": 0.0,
            "bm25_score": 0.0,
            "combined_score": 0.0,
            "is_copy": False,
            "source_text": "",
            "source_label": "",
            "word_match": False,
        }

    best_j = int(np.argmax(combined_row))
    tfidf_score = float(np.clip(tfidf_row[best_j], 0.0, 1.0))
    bm25_score = float(np.clip(bm25_row[best_j], 0.0, 1.0))
    combined = float(combined_row[best_j])
    source = corpus_segments[best_j]
    word_ok = has_shared_word_ngram(segment, source, n=word_n)
    is_copy = combined >= threshold and word_ok

    return {
        "tfidf_score": round(tfidf_score, 4),
        "bm25_score": round(bm25_score, 4),
        "combined_score": round(combined, 4),
        "is_copy": is_copy,
        "source_text": source if is_copy else "",
        "source_label": (corpus_labels[best_j] if is_copy and corpus_labels else ""),
        "word_match": word_ok,
    }


def detect_copy(
    text: str,
    corpus_texts: list[str],
    corpus_labels: Optional[list[str]] = None,
    word_n: int = WORD_MATCH_N,
    threshold: float = COPY_THRESHOLD,
) -> dict:
    """
    Главная функция модуля 2: документ + корпус → % дословного копирования.

    Шаги:
      1) нарезать текст и корпус на сегменты;
      2) посчитать матрицы TF-IDF и BM25;
      3) смешать в hybrid;
      4) для каждого сегмента — лучший матч + фильтр N слов;
      5) copy_percent = доля is_copy × 100.

    Возвращает: copy_percent, originality_percent, verdict, segments.
    """
    query_segments = split_into_segments(text)
    if not query_segments:
        return {
            "copy_percent": 0.0,
            "originality_percent": 100.0,
            "verdict": "Текст пуст или слишком короткий",
            "matching_mode": "TF-IDF + BM25",
            "segments": [],
        }

    labels = list(corpus_labels) if corpus_labels else [
        f"Источник {i + 1}" for i in range(len(corpus_texts))
    ]

    corpus_segments: list[str] = []
    corpus_seg_labels: list[str] = []
    for i, ref in enumerate(corpus_texts):
        label = labels[i] if i < len(labels) else f"Источник {i + 1}"
        for piece in split_into_segments(ref):
            corpus_segments.append(piece)
            corpus_seg_labels.append(label)

    if not corpus_segments:
        return {
            "copy_percent": 0.0,
            "originality_percent": 100.0,
            "verdict": "Корпус пуст — сравнивать не с чем",
            "matching_mode": "TF-IDF + BM25",
            "segments": [],
        }

    tfidf_sim = compute_tfidf_matrix(query_segments, corpus_segments)
    bm25_sim = compute_bm25_matrix(query_segments, corpus_segments)
    combined = hybrid_matrix(tfidf_sim, bm25_sim)

    segments = []
    copy_count = 0
    for i, segment in enumerate(query_segments):
        info = score_segment_against_corpus(
            segment,
            corpus_segments,
            corpus_seg_labels,
            tfidf_sim[i],
            bm25_sim[i],
            combined[i],
            word_n=word_n,
            threshold=threshold,
        )
        if info["is_copy"]:
            copy_count += 1
        segments.append(
            {
                "index": i,
                "tfidf_score": info["tfidf_score"],
                "bm25_score": info["bm25_score"],
                "combined_score": info["combined_score"],
                "is_copy": info["is_copy"],
                "word_match": info["word_match"],
                "source_label": info["source_label"],
                "preview": segment[:120] + ("…" if len(segment) > 120 else ""),
            }
        )

    copy_percent = round(copy_count / len(query_segments) * 100.0, 2)
    if copy_percent >= 40:
        verdict = "Высокая доля лексического копирования"
    elif copy_percent >= 15:
        verdict = "Есть признаки копирования фрагментов"
    else:
        verdict = "Лексическое копирование почти не обнаружено"

    return {
        "copy_percent": copy_percent,
        "originality_percent": round(100.0 - copy_percent, 2),
        "verdict": verdict,
        "matching_mode": "TF-IDF + BM25",
        "word_match_n": word_n,
        "threshold": threshold,
        "segments": segments,
    }


if __name__ == "__main__":
    # Демо: почти дословное копирование vs перефраз (лексика слабее)
    source = (
        "Система контроля посещаемости фиксирует вход студентов по карте "
        "и сохраняет данные в базе PostgreSQL для отчётов преподавателя."
    )
    copied = (
        "Система контроля посещаемости фиксирует вход студентов по карте "
        "и сохраняет данные в базе PostgreSQL для отчётов преподавателя. "
        "Дополнительно строится график опозданий."
    )
    rewritten = (
        "Учёт явки учащихся реализован через сканирование пропуска; "
        "результаты пишутся в реляционную СУБД и потом выводятся в журнале."
    )

    print("=== почти дословное копирование ===")
    out = detect_copy(copied, [source], ["КП оригинал"])
    print("copy%  :", out["copy_percent"])
    print("Verdict:", out["verdict"])
    for seg in out["segments"]:
        print(
            f"  seg {seg['index']}: combined={seg['combined_score']} "
            f"word_match={seg['word_match']} is_copy={seg['is_copy']}"
        )

    print("\n=== перефраз (лексика слабее) ===")
    out2 = detect_copy(rewritten, [source], ["КП оригинал"])
    print("copy%  :", out2["copy_percent"])
    print("Verdict:", out2["verdict"])
