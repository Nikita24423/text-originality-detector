"""
Лексическое сравнение текстов: TF-IDF + BM25 (дословное копирование).

Эталон алгоритма: module_2_lexical.
Здесь — класс LexicalMatcher для совместимости с BorrowingRecognizer / pipeline.
"""
from typing import List, Tuple

import numpy as np

from module_2_lexical.module2_lexical_detector import (
    BM25_WEIGHT as DEFAULT_BM25_WEIGHT,
    TFIDF_WEIGHT as DEFAULT_TFIDF_WEIGHT,
    compute_bm25_matrix,
    compute_tfidf_matrix,
)

from .utils import normalize_score


class LexicalMatcher:
    """Матрицы лексического сходства между фрагментами запроса и корпуса."""

    def __init__(
        self,
        tfidf_weight: float = DEFAULT_TFIDF_WEIGHT,
        bm25_weight: float = DEFAULT_BM25_WEIGHT,
    ):
        self.tfidf_weight = tfidf_weight
        self.bm25_weight = bm25_weight

    def compute_matrices(
        self, query_segments: List[str], corpus_segments: List[str]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Строит две матрицы сходства размером (n_query × n_corpus).

        Делегирует в module_2_lexical.
        """
        tfidf_sim = compute_tfidf_matrix(query_segments, corpus_segments)
        bm25_sim = compute_bm25_matrix(query_segments, corpus_segments)
        return tfidf_sim, bm25_sim

    def hybrid_score(self, tfidf: float, bm25: float) -> float:
        """Итоговый лексический score."""
        return normalize_score(self.tfidf_weight * tfidf + self.bm25_weight * bm25)
