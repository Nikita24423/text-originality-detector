@echo off
chcp 65001 >nul
title OCR-стенд — распознавание изображений

cd /d "%~dp0.."
set PYTHONPATH=%CD%

echo ============================================
echo   OCR-стенд: распознавание изображений
echo   Без PostgreSQL, Qdrant и torch
echo ============================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ОШИБКА] Python не найден.
    echo Установите Python 3.10+ с https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".venv-demo\Scripts\python.exe" (
    echo [1/2] Создание виртуального окружения .venv-demo...
    python -m venv .venv-demo
    if errorlevel 1 (
        echo [ОШИБКА] Не удалось создать .venv-demo
        pause
        exit /b 1
    )
    del ".venv-demo\.installed" 2>nul
)

set PYTHON=".venv-demo\Scripts\python.exe"

if not exist ".venv-demo\.installed" (
    echo [2/2] Установка зависимостей стенда (~2-5 мин)...
    %PYTHON% -m pip install --upgrade pip
    %PYTHON% -m pip install -r demo\requirements-demo.txt
    if errorlevel 1 (
        echo [ОШИБКА] Не удалось установить зависимости.
        pause
        exit /b 1
    )
    echo. > ".venv-demo\.installed"
) else (
    echo Зависимости уже установлены.
)

echo.
echo ============================================
echo   http://127.0.0.1:8010
echo   Тестовые файлы: demo\samples\
echo   Остановка: Ctrl+C
echo ============================================
echo.

%PYTHON% demo\ocr_demo.py

echo.
echo Стенд остановлен.
pause
