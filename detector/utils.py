"""
Вспомогательные функции: сегментация текста, токенизация, нормализация score.

Токенизация / N-граммы слов для копирования совпадают с module_2_lexical.
"""
import re
from typing import List

from module_2_lexical.module2_lexical_detector import (
    has_shared_word_ngram as _module2_has_shared_word_ngram,
    tokenize as _module2_tokenize,
)


def split_into_segments(text: str, min_length: int = 20) -> List[str]:
    """
    Разбивает текст на фрагменты для попарного сравнения.

    Сначала пробует разбить по абзацам (пустая строка между блоками).
    Если абзац один — разбивает по предложениям (. ! ? …).
    Фрагменты короче min_length символов отбрасываются.
    """
    text = text.strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) > 1:
        return [p for p in paragraphs if len(p) >= min_length]

    sentences = re.split(r"(?<=[.!?…])\s+", text)
    segments = [s.strip() for s in sentences if len(s.strip()) >= min_length]
    return segments if segments else [text]


def tokenize(text: str) -> List[str]:
    """Разбивает текст на слова (для TF-IDF и BM25)."""
    return _module2_tokenize(text)


def normalize_score(value: float) -> float:
    """Ограничивает значение сходства диапазоном [0, 1]."""
    return max(0.0, min(1.0, float(value)))


def has_shared_word_ngram(text_a: str, text_b: str, n: int = 3) -> bool:
    """
    True, если есть общая последовательность ровно из n слов подряд.

    Делегирует в module_2_lexical.
    """
    return _module2_has_shared_word_ngram(text_a, text_b, n=n)
