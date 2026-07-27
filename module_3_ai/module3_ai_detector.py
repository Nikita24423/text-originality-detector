"""
==============================================================================
МОДУЛЬ 3 — детекция текста, сгенерированного ИИ
Один файл = весь алгоритм.

Модель:  sberbank-ai/rugpt3small_based_on_gpt2
Запуск:  python module3_ai_detector.py
Зависимости: pip install -r requirements.txt

------------------------------------------------------------------------------
ИДЕЯ АЛГОРИТМА (простыми словами)

1. Кормим текст модели rugpt3 по фрагментам.
2. Смотрим ранги реальных следующих токенов.
3. Считаем признаки p (предсказуемость), m (мало сюрпризов), c (сжимаемость).
4. score = 0.60·p + 0.30·m + 0.10·c
5. AI% = среднее score по фрагментам × 100
==============================================================================
"""

from __future__ import annotations

import math
import re
import zlib

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "sberbank-ai/rugpt3small_based_on_gpt2"

CHUNK_SIZE = 800
MIN_CHUNK_CHARS = 50

RANK_EASY = 50
RANK_SURPRISE = 1000

P_RATIO_CENTER = 0.85
M_RATIO_CENTER = 0.01
C_RATIO_CENTER = 0.45

WEIGHT_P = 0.60
WEIGHT_M = 0.30
WEIGHT_C = 0.10

MAX_TOKENS = 1024
AI_THRESHOLD = 0.55

_tokenizer = None
_model = None


def sigmoid(x: float, steepness: float = 1.0) -> float:
    """Нормализация сырой величины в диапазон 0…1."""
    return 1.0 / (1.0 + math.exp(-steepness * x))


def split_into_chunks(text: str, size: int = CHUNK_SIZE) -> list[str]:
    """Делит документ на фрагменты (сначала по абзацам)."""
    text = (text or "").strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()] or [text]
    chunks: list[str] = []
    buf = ""

    for para in paragraphs:
        if len(buf) + len(para) + 1 <= size:
            buf = f"{buf}\n\n{para}".strip() if buf else para
            continue

        if buf:
            chunks.append(buf)

        if len(para) > size:
            for i in range(0, len(para), size):
                piece = para[i : i + size].strip()
                if piece:
                    chunks.append(piece)
            buf = ""
        else:
            buf = para

    if buf:
        chunks.append(buf)
    return chunks


def load_model(device: str = "cpu"):
    """Лениво загружает rugpt3."""
    global _tokenizer, _model
    if _model is not None:
        return _tokenizer, _model
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    _model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    _model.eval()
    return _tokenizer, _model


def token_ranks(text: str, device: str = "cpu") -> np.ndarray:
    """Ранги реальных следующих токенов по предсказаниям rugpt3."""
    tokenizer, model = load_model(device)
    ids = tokenizer.encode(
        text, return_tensors="pt", max_length=MAX_TOKENS, truncation=True
    ).to(device)
    if ids.shape[1] < 2:
        return np.array([], dtype=np.int64)

    with torch.no_grad():
        logits = model(ids).logits[0, :-1, :]
        real_next = ids[0, 1:].unsqueeze(-1)
        order = torch.argsort(logits, dim=-1, descending=True)
        ranks = (order == real_next).nonzero(as_tuple=True)[1].cpu().numpy() + 1

    return ranks


def feature_p(ranks: np.ndarray) -> float:
    """p — доля «лёгких» токенов (ранг ≤ 50)."""
    if len(ranks) == 0:
        return 0.0
    ratio = float(np.sum(ranks <= RANK_EASY) / len(ranks))
    return sigmoid(ratio - P_RATIO_CENTER, steepness=20.0)


def feature_m(ranks: np.ndarray) -> float:
    """m — мало сюрпризов (ранг > 1000)."""
    if len(ranks) == 0:
        return 0.0
    ratio = float(np.sum(ranks > RANK_SURPRISE) / len(ranks))
    return sigmoid(M_RATIO_CENTER - ratio, steepness=300.0)


def feature_c(text: str) -> float:
    """c — сжимаемость zlib (шаблонный текст сжимается лучше)."""
    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    ratio = len(zlib.compress(raw)) / len(raw)
    base = sigmoid(C_RATIO_CENTER - ratio, steepness=15.0)
    length_factor = min(1.0, len(raw) / 1000.0)
    return base * length_factor


def score_chunk(text: str, device: str = "cpu") -> float:
    """Оценка одного фрагмента: 0.60·p + 0.30·m + 0.10·c."""
    text = (text or "").strip()
    if len(text) < MIN_CHUNK_CHARS:
        return 0.0

    ranks = token_ranks(text, device=device)
    if len(ranks) == 0:
        return 0.0

    p = feature_p(ranks)
    m = feature_m(ranks)
    c = feature_c(text)
    score = WEIGHT_P * p + WEIGHT_M * m + WEIGHT_C * c
    return max(0.0, min(1.0, score))


def detect_ai(text: str, device: str = "cpu") -> dict:
    """
    Главная функция модуля 3: документ → AI%.

    Возвращает ai_percent, human_percent, verdict, model, segments.
    """
    chunks = split_into_chunks(text)
    scores = [score_chunk(ch, device=device) for ch in chunks]
    useful = [s for s in scores if s > 0.0]

    ai_percent = round(sum(useful) / len(useful) * 100.0, 2) if useful else 0.0

    if ai_percent >= 70:
        verdict = "Высокая вероятность генерации ИИ"
    elif ai_percent >= 50:
        verdict = "Возможно частично сгенерирован ИИ"
    elif ai_percent >= 30:
        verdict = "Преимущественно человеческий текст"
    else:
        verdict = "Скорее всего написан человеком"

    segments = []
    for i, (chunk, s) in enumerate(zip(chunks, scores)):
        if s <= 0.0:
            continue
        segments.append(
            {
                "index": i,
                "ai_percent": round(s * 100.0, 1),
                "is_ai": s >= AI_THRESHOLD,
                "preview": chunk[:120] + ("…" if len(chunk) > 120 else ""),
            }
        )

    return {
        "ai_percent": ai_percent,
        "human_percent": round(100.0 - ai_percent, 2),
        "verdict": verdict,
        "model": MODEL_NAME,
        "segments": segments,
    }


if __name__ == "__main__":
    sample = (
        "Искусственный интеллект применяется в образовании для проверки работ "
        "и персонализации обучения. Языковые модели генерируют связный текст, "
        "поэтому важно оценивать вероятность машинного происхождения работ."
    )
    out = detect_ai(sample)
    print("AI%    :", out["ai_percent"])
    print("Human% :", out["human_percent"])
    print("Verdict:", out["verdict"])
    for seg in out["segments"]:
        print(f"  фрагмент {seg['index']}: {seg['ai_percent']}%  is_ai={seg['is_ai']}")
