# Модуль 1 — глубокое заимствование / семантика / перефраз (+ Qdrant)

Самодостаточная папка. Векторизация (bge-m3) → поиск похожих (Qdrant или память) → оценка сходства.

## Что делает

1. Режет текст на фрагменты.
2. Строит эмбеддинги **bge-m3**.
3. Ищет похожие фрагменты:
   - **Qdrant** (если сервер доступен) — ANN, коллекция `module1_deep_bge`;
   - иначе cosine **в памяти**.
4. Опционально уточняет **reranker**.
5. Считает `deep_borrow_percent` (алиас: `paraphrase_percent`).

## Запуск

```bash
cd module_1_semantic
pip install -r requirements.txt
# опционально: docker run -p 6333:6333 qdrant/qdrant
python module1_semantic_detector.py
```

```python
from module1_semantic_detector import detect_deep_borrow

out = detect_deep_borrow(
    "проверяемый текст",
    corpus_texts=["текст источника"],
    corpus_labels=["источник"],
    use_qdrant=True,
    qdrant_url="http://127.0.0.1:6333",
)
print(out["deep_borrow_percent"], out["backend"], out["verdict"])
```

## Код

Алгоритм и комментарии к каждой функции: `module1_semantic_detector.py`  
(docstring на русском: что делает, зачем, что возвращает).  
Принцип работы: `ПРИНЦИП_РАБОТЫ.md`.
