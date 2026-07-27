"""Публичный API модуля 1 — глубокое заимствование / семантика / перефраз (+ Qdrant)."""

from __future__ import annotations

__all__ = [
    "EMBED_MODEL",
    "QdrantIndex",
    "detect_deep_borrow",
    "detect_paraphrase",
    "encode_texts",
    "split_into_chunks",
]


def __getattr__(name: str):
    if name in __all__:
        from . import module1_semantic_detector as m

        return getattr(m, name)
    raise AttributeError(f"module 'module_1_semantic' has no attribute {name!r}")
