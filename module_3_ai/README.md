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

Подробности: `ПРИНЦИП_РАБОТЫ.md`.  
Pilot: `Module_3_AI_Pilot.html`.
