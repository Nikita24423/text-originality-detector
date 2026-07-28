"""
==============================================================================
МОДУЛЬ 1 — глубокое заимствование / семантика / перефраз (+ Qdrant)
Один файл = весь алгоритм.

Модели:  BAAI/bge-m3  (+ опционально BAAI/bge-reranker-v2-m3)
Векторное хранилище: Qdrant (опционально; без него — поиск в памяти)
Запуск:  python module1_semantic_detector.py
Зависимости: pip install -r requirements.txt

------------------------------------------------------------------------------
ИДЕЯ АЛГОРИТМА (простыми словами)

1. Режем проверяемый текст и корпус на фрагменты (~1000 символов).
2. Каждый фрагмент → вектор смысла (bge-m3).
3. Сохраняем / ищем похожие векторы:
   - если задан Qdrant → ANN-поиск в коллекции;
   - иначе → cosine по всем векторам в памяти.
4. Опционально уточняем reranker-ом.
5. Если сходство выше порога — глубокое / смысловое заимствование (перефраз).

Итог документа:
  deep_borrow_percent = доля фрагментов с deep-совпадением × 100
==============================================================================
"""

from __future__ import annotations

import hashlib
import re
import socket
from typing import Any, Optional
from urllib.parse import urlparse
from uuid import uuid5, UUID

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

# --- модели ---
EMBED_MODEL = "BAAI/bge-m3"              # модель эмбеддингов смысла
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"  # уточнение лучших кандидатов
EMBED_DIM = 1024                         # размерность вектора bge-m3

# --- разбиение текста ---
CHUNK_SIZE = 1000       # целевой размер фрагмента (символы)
CHUNK_OVERLAP = 50      # перекрытие при жёсткой нарезке длинного абзаца
MIN_CHUNK_CHARS = 40    # короче — не сравниваем

# --- пороги ---
SEMANTIC_TOP_K = 2                 # сколько ближайших кандидатов брать
DEEP_SEMANTIC_THRESHOLD = 0.82     # порог cosine для deep
DEEP_RERANK_THRESHOLD = 0.65       # порог rerank (после sigmoid)
USE_RERANKER = True

# --- Qdrant по умолчанию ---
DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
DEFAULT_COLLECTION = "module1_deep_bge"

# кэш моделей в памяти процесса (загружаются один раз)
_encoder = None
_reranker = None

# стабильный namespace UUID для id точек Qdrant
_NS = UUID("a3b1c2d0-4e5f-6789-abcd-ef0123456789")


def split_into_chunks(
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Делит текст на фрагменты для семантического сравнения.

    Сначала склеивает абзацы, пока не превышен size.
    Если абзац длиннее size — режет по длине с перекрытием overlap.
    Слишком короткие куски (< MIN_CHUNK_CHARS) отбрасывает.

    Возвращает: список строк-фрагментов.
    """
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
            step = max(1, size - overlap)
            for i in range(0, len(para), step):
                piece = para[i : i + size].strip()
                if piece and len(piece) >= MIN_CHUNK_CHARS:
                    chunks.append(piece)
            buf = ""
        else:
            buf = para

    if buf and len(buf) >= MIN_CHUNK_CHARS:
        chunks.append(buf)
    elif buf and not chunks:
        chunks.append(buf)
    return chunks


def load_encoder(device: str = "cpu") -> SentenceTransformer:
    """
    Лениво загружает модель эмбеддингов bge-m3.

    При первом вызове скачивает/поднимает модель, дальше отдаёт из кэша _encoder.
    device: 'cpu' или 'cuda'.
    """
    global _encoder
    if _encoder is None:
        _encoder = SentenceTransformer(EMBED_MODEL, device=device)
    return _encoder


def load_reranker(device: str = "cpu") -> CrossEncoder:
    """
    Лениво загружает CrossEncoder-reranker.

    Нужен, чтобы уточнить: какой из top-k кандидатов ближе к запросу по смыслу.
    """
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL, device=device)
    return _reranker


def encode_texts(texts: list[str], device: str = "cpu", batch_size: int = 8) -> np.ndarray:
    """
    Превращает список текстов в матрицу нормализованных векторов смысла.

    normalize_embeddings=True → cosine similarity = скалярное произведение.
    Пустой список → матрица shape (0, 1024).
    """
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    model = load_encoder(device)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def cosine_top_k(
    query_vec: np.ndarray,
    corpus_vecs: np.ndarray,
    k: int = SEMANTIC_TOP_K,
) -> list[tuple[int, float]]:
    """
    Находит k ближайших векторов корпуса к query_vec (поиск в памяти).

    Возвращает список пар (индекс_в_корпусе, cosine_score), по убыванию score.
    """
    if corpus_vecs.size == 0 or query_vec.size == 0:
        return []
    sims = corpus_vecs @ query_vec
    k = max(1, min(k, len(sims)))
    order = np.argsort(sims)[-k:][::-1]
    return [(int(i), float(sims[int(i)])) for i in order]


def normalize_rerank(score: float) -> float:
    """
    Переводит сырой score CrossEncoder в диапазон 0…1 через sigmoid.

    Нужно, чтобы сравнивать rerank с порогом DEEP_RERANK_THRESHOLD.
    """
    return float(1.0 / (1.0 + np.exp(-float(score))))


def rerank_best(query: str, candidates: list[str], device: str = "cpu") -> tuple[float, str, int]:
    """
    Среди кандидатов выбирает самый близкий к query по смыслу (reranker).

    Возвращает: (сырой_score, лучший_текст, индекс_в_списке_кандидатов).
    Если кандидатов нет — (0.0, '', -1).
    """
    if not candidates or not query.strip():
        return 0.0, "", -1
    model = load_reranker(device)
    pairs = [[query, cand] for cand in candidates]
    scores = model.predict(pairs)
    best_idx = int(max(range(len(scores)), key=lambda i: float(scores[i])))
    return float(scores[best_idx]), candidates[best_idx], best_idx


def is_deep_match(semantic_score: float, rerank_score: float, use_reranker: bool) -> bool:
    """
    Решает, считать ли пару фрагментов глубоким (смысловым) заимствованием.

    С reranker: cosine ≥ 0.82 и norm(rerank) ≥ 0.65,
    либо очень высокий rerank (≥ 0.75).
    Без reranker: достаточно cosine ≥ 0.82.
    """
    if use_reranker:
        norm = normalize_rerank(rerank_score)
        return (
            semantic_score >= DEEP_SEMANTIC_THRESHOLD and norm >= DEEP_RERANK_THRESHOLD
        ) or norm >= (DEEP_RERANK_THRESHOLD + 0.1)
    return semantic_score >= DEEP_SEMANTIC_THRESHOLD


def _host_reachable(url: str, timeout: float = 1.0) -> bool:
    """
    Быстрая проверка: открывается ли TCP-порт Qdrant (по URL).

    Если нет — модуль работает без БД, только в памяти.
    """
    try:
        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 6333
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _point_id(source_id: str, chunk_index: int) -> str:
    """
    Строит стабильный UUID точки Qdrant из source_id и номера фрагмента.

    Один и тот же фрагмент всегда получает один и тот же id (удобно для upsert).
    """
    raw = f"{source_id}::{chunk_index}"
    return str(uuid5(_NS, hashlib.sha1(raw.encode("utf-8")).hexdigest()))


class QdrantIndex:
    """
    Обёртка над Qdrant для модуля 1: создать коллекцию, upsert, ANN-поиск.

    Если сервер недоступен — available=False, вызывающий код уходит в память.
    """

    def __init__(
        self,
        url: str = DEFAULT_QDRANT_URL,
        collection: str = DEFAULT_COLLECTION,
        enabled: bool = True,
    ):
        """
        Подключается к Qdrant и при необходимости создаёт коллекцию векторов.

        enabled=False или недоступный хост → клиент не создаётся.
        """
        self.url = url
        self.collection = collection
        self._client = None
        self._available = False

        if not enabled or not _host_reachable(url):
            return
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            client = QdrantClient(url=url, prefer_grpc=False, timeout=5.0)
            client.get_collections()
            names = {c.name for c in client.get_collections().collections}
            if collection not in names:
                client.create_collection(
                    collection_name=collection,
                    vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
                )
            self._client = client
            self._available = True
        except Exception:
            self._client = None
            self._available = False

    @property
    def available(self) -> bool:
        """True, если клиент подключён и коллекция готова к работе."""
        return self._available and self._client is not None

    def upsert_chunks(
        self,
        texts: list[str],
        vectors: np.ndarray,
        labels: list[str],
        source_id: str = "corpus",
    ) -> int:
        """
        Записывает (или обновляет) фрагменты корпуса в коллекцию Qdrant.

        В payload кладёт текст, метку источника и индекс фрагмента.
        Возвращает число записанных точек (0, если Qdrant недоступен).
        """
        if not self.available or not texts:
            return 0
        from qdrant_client.models import PointStruct

        points = []
        for i, (text, label) in enumerate(zip(texts, labels)):
            points.append(
                PointStruct(
                    id=_point_id(source_id, i),
                    vector=vectors[i].tolist(),
                    payload={
                        "text": text,
                        "label": label,
                        "source_id": source_id,
                        "chunk_index": i,
                    },
                )
            )
        self._client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def search(
        self,
        vector: np.ndarray,
        limit: int = SEMANTIC_TOP_K,
        score_threshold: float = 0.55,
    ) -> list[dict[str, Any]]:
        """
        ANN-поиск похожих фрагментов в Qdrant по вектору запроса.

        Возвращает список словарей: content, label, score (cosine).
        При ошибке или недоступности — пустой список.
        """
        if not self.available:
            return []
        try:
            hits = self._client.search(
                collection_name=self.collection,
                query_vector=vector.tolist(),
                limit=limit,
                score_threshold=score_threshold,
            )
            return [
                {
                    "content": (hit.payload or {}).get("text", ""),
                    "label": (hit.payload or {}).get("label", ""),
                    "score": float(hit.score),
                }
                for hit in hits
            ]
        except Exception:
            return []


def score_chunk_against_hits(
    chunk: str,
    hits: list[dict[str, Any]],
    device: str = "cpu",
    use_reranker: bool = USE_RERANKER,
) -> dict:
    """
    Оценивает один фрагмент запроса по списку найденных кандидатов.

    Берёт лучший cosine из hits, опционально уточняет reranker-ом,
    решает is_deep через is_deep_match.

    Возвращает: semantic_score, rerank_score, deep_score, is_deep,
    source_text, source_label.
    """
    if not hits:
        return {
            "semantic_score": 0.0,
            "rerank_score": 0.0,
            "deep_score": 0.0,
            "is_deep": False,
            "source_text": "",
            "source_label": "",
        }

    semantic_score = float(hits[0]["score"])
    cand_texts = [h["content"] for h in hits]
    best_source = cand_texts[0]
    best_label = hits[0].get("label", "")
    rerank_score = 0.0

    if use_reranker and semantic_score >= 0.55 and cand_texts:
        rerank_score, best_source, local_idx = rerank_best(chunk, cand_texts, device=device)
        if local_idx >= 0:
            best_label = hits[local_idx].get("label", "")

    deep = is_deep_match(semantic_score, rerank_score, use_reranker)
    deep_score = max(semantic_score, normalize_rerank(rerank_score) if use_reranker else 0.0)

    return {
        "semantic_score": round(semantic_score, 4),
        "rerank_score": round(float(rerank_score), 4),
        "deep_score": round(deep_score, 4),
        "is_deep": deep,
        "source_text": best_source if deep else "",
        "source_label": best_label if deep else "",
    }


def detect_deep_borrow(
    text: str,
    corpus_texts: list[str],
    corpus_labels: Optional[list[str]] = None,
    device: str = "cpu",
    use_reranker: bool = USE_RERANKER,
    qdrant_url: Optional[str] = None,
    qdrant_collection: str = DEFAULT_COLLECTION,
    use_qdrant: bool = True,
) -> dict:
    """
    Главная функция модуля 1: документ + корпус → % глубокого заимствования.

    Шаги:
      1) нарезать query и корпус на чанки;
      2) посчитать эмбеддинги bge-m3;
      3) искать похожие (Qdrant или cosine в RAM);
      4) опционально rerank;
      5) посчитать deep_borrow_percent и verdict.

    Возвращает словарь с deep_borrow_percent, originality_percent,
    verdict, backend ('qdrant'|'memory'|'none'), segments.
    """
    query_chunks = split_into_chunks(text)
    if not query_chunks:
        return {
            "deep_borrow_percent": 0.0,
            "paraphrase_percent": 0.0,
            "originality_percent": 100.0,
            "verdict": "Текст пуст или слишком короткий",
            "model": EMBED_MODEL,
            "backend": "none",
            "segments": [],
        }

    labels = list(corpus_labels) if corpus_labels else [
        f"Источник {i + 1}" for i in range(len(corpus_texts))
    ]

    corpus_chunks: list[str] = []
    corpus_chunk_labels: list[str] = []
    for i, ref in enumerate(corpus_texts):
        label = labels[i] if i < len(labels) else f"Источник {i + 1}"
        for piece in split_into_chunks(ref):
            corpus_chunks.append(piece)
            corpus_chunk_labels.append(label)

    if not corpus_chunks:
        return {
            "deep_borrow_percent": 0.0,
            "paraphrase_percent": 0.0,
            "originality_percent": 100.0,
            "verdict": "Корпус пуст — сравнивать не с чем",
            "model": EMBED_MODEL,
            "backend": "none",
            "segments": [],
        }

    query_vecs = encode_texts(query_chunks, device=device)
    corpus_vecs = encode_texts(corpus_chunks, device=device)

    qdrant: Optional[QdrantIndex] = None
    backend = "memory"
    if use_qdrant:
        qdrant = QdrantIndex(
            url=qdrant_url or DEFAULT_QDRANT_URL,
            collection=qdrant_collection,
            enabled=True,
        )
        if qdrant.available:
            qdrant.upsert_chunks(corpus_chunks, corpus_vecs, corpus_chunk_labels)
            backend = "qdrant"

    segments = []
    deep_count = 0
    for i, chunk in enumerate(query_chunks):
        if backend == "qdrant" and qdrant is not None:
            hits = qdrant.search(query_vecs[i], limit=SEMANTIC_TOP_K)
        else:
            top = cosine_top_k(query_vecs[i], corpus_vecs, k=SEMANTIC_TOP_K)
            hits = [
                {
                    "content": corpus_chunks[idx],
                    "label": corpus_chunk_labels[idx],
                    "score": score,
                }
                for idx, score in top
            ]

        info = score_chunk_against_hits(
            chunk, hits, device=device, use_reranker=use_reranker
        )
        if info["is_deep"]:
            deep_count += 1
        segments.append(
            {
                "index": i,
                "deep_score": info["deep_score"],
                "semantic_score": info["semantic_score"],
                "rerank_score": info["rerank_score"],
                "is_deep": info["is_deep"],
                "source_label": info["source_label"],
                "preview": chunk[:120] + ("…" if len(chunk) > 120 else ""),
            }
        )

    deep_percent = round(deep_count / len(query_chunks) * 100.0, 2)
    if deep_percent >= 40:
        verdict = "Высокая доля смыслового заимствования (перефраз)"
    elif deep_percent >= 15:
        verdict = "Есть признаки перефразирования"
    else:
        verdict = "Смысловое заимствование почти не обнаружено"

    return {
        "deep_borrow_percent": deep_percent,
        "paraphrase_percent": deep_percent,  # алиас для совместимости
        "originality_percent": round(100.0 - deep_percent, 2),
        "verdict": verdict,
        "model": EMBED_MODEL,
        "reranker": RERANKER_MODEL if use_reranker else None,
        "backend": backend,
        "segments": segments,
    }


def detect_paraphrase(*args, **kwargs) -> dict:
    """
    Алиас главной функции: то же, что detect_deep_borrow.

    Имя удобно, когда говорят «перефраз», а не «глубокое заимствование».
    """
    return detect_deep_borrow(*args, **kwargs)


if __name__ == "__main__":
    # Демо без Qdrant и без reranker: перефраз vs несвязанный текст
    original = (
        "Методы машинного обучения применяются для автоматической "
        "классификации документов и поиска похожих фрагментов текста."
    )
    paraphrase = (
        "Алгоритмы машинного обучения используют, чтобы автоматически "
        "группировать документы и находить сходные отрывки текста."
    )
    unrelated = (
        "Погода сегодня солнечная, температура около двадцати градусов, "
        "ветер слабый северо-западный."
    )

    print("=== оригинал vs перефраз (memory) ===")
    out = detect_deep_borrow(
        paraphrase, [original], ["источник"], use_reranker=False, use_qdrant=False
    )
    print("deep% :", out["deep_borrow_percent"], "| backend:", out["backend"])
    print("Verdict:", out["verdict"])

    print("\n=== оригинал vs несвязанный ===")
    out2 = detect_deep_borrow(
        unrelated, [original], ["источник"], use_reranker=False, use_qdrant=False
    )
    print("deep% :", out2["deep_borrow_percent"], "| backend:", out2["backend"])
    print("Verdict:", out2["verdict"])
