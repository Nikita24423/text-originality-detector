# Модуль 2 — дословное копирование

Самодостаточная папка. Без нейросетей и без Qdrant.

Прод: `detector/lexical.py` и `detector/utils.py` берут матрицы/N-граммы из этого модуля.


## Запуск

```bash
cd module_2_lexical
pip install -r requirements.txt
python module2_lexical_detector.py
```

```python
from module2_lexical_detector import detect_copy

result = detect_copy(
    "проверяемый текст",
    corpus_texts=["текст источника"],
    corpus_labels=["источник"],
    word_n=3,  # 3 мягче, 10 строже
)
print(result["copy_percent"], result["verdict"])
```

## Формула

```
score = 0.60·TF-IDF + 0.40·BM25
is_copy = score ≥ 0.75  И  есть общая цепочка из N слов
copy%   = доля copy-сегментов × 100
```

## Код

Алгоритм и комментарии к каждой функции: `module2_lexical_detector.py`  
(docstring на русском: что делает, зачем, что возвращает).  
Принцип работы: `ПРИНЦИП_РАБОТЫ.md`.
