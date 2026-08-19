"""Публичный API модуля 3 — детекция ИИ."""

from __future__ import annotations

__all__ = [
    "AI_THRESHOLD",
    "MODEL_NAME",
    "WEIGHT_C",
    "WEIGHT_M",
    "WEIGHT_P",
    "detect_ai",
    "feature_c",
    "feature_m",
    "feature_p",
    "load_model",
    "score_chunk",
    "split_into_chunks",
    "token_ranks",
]


def __getattr__(name: str):
    if name in __all__:
        from . import module3_ai_detector as m

        return getattr(m, name)
    raise AttributeError(f"module 'module_3_ai' has no attribute {name!r}")
