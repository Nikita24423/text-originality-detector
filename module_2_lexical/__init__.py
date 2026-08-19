"""Публичный API модуля 2 — дословное копирование."""

from __future__ import annotations

__all__ = [
    "COPY_THRESHOLD",
    "WORD_MATCH_N",
    "detect_copy",
    "has_shared_word_ngram",
    "split_into_segments",
]


def __getattr__(name: str):
    if name in __all__:
        from . import module2_lexical_detector as m

        return getattr(m, name)
    raise AttributeError(f"module 'module_2_lexical' has no attribute {name!r}")
