# Модуль 3 — детекция ИИ-текста

Самодостаточная папка. Модель: `sberbank-ai/rugpt3small_based_on_gpt2`.

## Запуск

```bash
cd module_3_ai
pip install -r requirements.txt
python module3_ai_detector.py
```

```python
from module3_ai_detector import detect_ai

print(detect_ai("текст...")["ai_percent"])
```

```
score = 0.60·p + 0.30·m + 0.10·c
AI%   = среднее(score) × 100
```

## Код

Алгоритм и комментарии к каждой функции: `module3_ai_detector.py`  
(docstring на русском: что делает, зачем, что возвращает).  
Принцип работы: `ПРИНЦИП_РАБОТЫ.md`.
