#!/usr/bin/env bash
# OCR-стенд: распознавание изображений (macOS / Linux)
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"

if [ ! -x ".venv-demo/bin/python" ]; then
    echo "Создание виртуального окружения .venv-demo..."
    python3 -m venv .venv-demo
fi

PY=".venv-demo/bin/python"

if [ ! -f ".venv-demo/.installed" ]; then
    echo "Установка зависимостей стенда (~2-5 мин)..."
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install -r demo/requirements-demo.txt
    touch ".venv-demo/.installed"
fi

echo
echo "============================================"
echo "  http://127.0.0.1:8010"
echo "  Тестовые файлы: demo/samples/"
echo "  Остановка: Ctrl+C"
echo "============================================"
echo

exec "$PY" demo/ocr_demo.py
