"""
Обёртка пайплайна над модулем 3 (детекция ИИ).

Алгоритм живёт в module_3_ai/module3_ai_detector.py.
Здесь — ThreadPool для воркеров и совместимость с AnalysisPipeline.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

from module_3_ai.module3_ai_detector import (
    MODEL_NAME,
    load_model,
    score_chunk as _score_chunk,
)


class RuGPTAIDetector:
    """Тонкий адаптер: score_chunk → module_3_ai."""

    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu"):
        self.device = device
        self._model_name = model_name or MODEL_NAME

    def _ensure_loaded(self) -> None:
        load_model(self.device)

    def score_chunk(self, text: str) -> float:
        """Оценка фрагмента [0, 1] — делегирует в module 3."""
        return _score_chunk(text, device=self.device)

    def score_document(self, chunks: List[str]) -> float:
        scores = [self.score_chunk(c) for c in chunks if len(c.strip()) > 100]
        if not scores:
            return 0.0
        return round(sum(scores) / len(scores) * 100, 2)

    def score_chunks_parallel(
        self,
        chunks: List[str],
        max_workers: int = 1,
    ) -> List[float]:
        """Параллельный скоринг чанков (ThreadPool; модель на CPU)."""
        if not chunks:
            return []
        workers = max(1, min(max_workers, len(chunks)))
        if workers == 1:
            return [
                self.score_chunk(c) if len(c.strip()) > 100 else 0.0 for c in chunks
            ]

        self._ensure_loaded()
        scores = [0.0] * len(chunks)

        def _job(idx: int, text: str) -> tuple[int, float]:
            if len(text.strip()) <= 100:
                return idx, 0.0
            return idx, self.score_chunk(text)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_job, i, c) for i, c in enumerate(chunks)]
            for fut in as_completed(futures):
                idx, score = fut.result()
                scores[idx] = score
        return scores
