#!/usr/bin/env python3
"""
Минимальный тестовый интерфейс модуля image_pipeline.

Автономный стенд: без Moodle, без API антиплагиата, без PostgreSQL.
Только локальный SQLite-корпус и загрузка PDF/DOCX через браузер.

  cd image-pipeline
  pip install -r requirements.txt
  python test_ui.py
"""
from web_app import main

if __name__ == "__main__":
    main()
