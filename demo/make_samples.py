"""
Генератор тестовых файлов для OCR-стенда.

Создаёт в demo/samples/ четыре файла, покрывающих разные ветки модуля:

  scan_page.png        — картинка с текстом (прямой вызов OCR)
  with_image.docx      — абзацы + таблица + картинка с текстом + мелкая иконка
  scan_only.pdf        — страница-скан без текстового слоя (OCR срабатывает)
  text_and_image.pdf   — текстовый слой + картинка на той же странице
                         (модуль такую картинку НЕ распознаёт)

Запуск:  python demo/make_samples.py
Готовые файлы уже лежат в репозитории — скрипт нужен, чтобы их пересобрать.
"""
from __future__ import annotations

import sys
from pathlib import Path

SAMPLES = Path(__file__).resolve().parent / "samples"

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
]

IMAGE_LINES = [
    "Методы распознавания текста",
    "на изображениях документов",
    "",
    "OCR engine: RapidOCR / PP-OCR",
    "Точность на кириллице: проверяется",
]


def _font_path() -> str:
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            return path
    raise SystemExit(
        "Не найден TTF-шрифт с кириллицей. Укажите путь вручную в FONT_CANDIDATES."
    )


def make_text_image(path: Path, lines: list[str], size=(1000, 460)) -> Path:
    """Картинка с текстом — имитация скана/скриншота внутри документа."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(_font_path(), 40)

    y = 50
    for line in lines:
        draw.text((50, y), line, fill="black", font=font)
        y += 70

    draw.rectangle([20, 20, size[0] - 20, size[1] - 20], outline="black", width=3)
    image.save(path)
    return path


def make_small_icon(path: Path) -> Path:
    """Иконка 40×40 — модуль отбросит её фильтром min_size=80."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (40, 40), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse([5, 5, 35, 35], outline="black", width=3)
    image.save(path)
    return path


def make_docx(path: Path, picture: Path, icon: Path) -> Path:
    """DOCX: абзацы + таблица + две картинки."""
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    doc.add_heading("Исследование методов проверки оригинальности", level=1)
    doc.add_paragraph(
        "Первый абзац обычного текста. Он извлекается напрямую через python-docx "
        "и попадает в статистику как paragraphs."
    )
    doc.add_paragraph(
        "Второй абзац. Ниже — таблица, она собирается в текст построчно "
        "через разделитель «|»."
    )

    table = doc.add_table(rows=3, cols=3)
    table.style = "Table Grid"
    data = [
        ["Метод", "Метрика", "Значение"],
        ["TF-IDF + BM25", "F1", "0.81"],
        ["bge-m3 + reranker", "F1", "0.89"],
    ]
    for row_index, row in enumerate(data):
        for col_index, value in enumerate(row):
            table.cell(row_index, col_index).text = value

    doc.add_paragraph("Рисунок 1 — текст на изображении:")
    doc.add_picture(str(picture), width=Inches(5.5))
    doc.add_paragraph("Ниже — маленькая иконка, которую OCR должен отбросить:")
    doc.add_picture(str(icon))

    doc.save(path)
    return path


def make_scan_pdf(path: Path, picture: Path) -> Path:
    """PDF без текстового слоя: страница целиком — картинка."""
    from PIL import Image

    with Image.open(picture) as img:
        img.convert("RGB").save(path, "PDF", resolution=150.0)
    return path


def make_mixed_pdf(path: Path, picture: Path) -> Path:
    """PDF со слоем текста И картинкой на той же странице."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    pdfmetrics.registerFont(TTFont("Demo", _font_path()))
    width, height = A4

    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Demo", 16)
    pdf.drawString(60, height - 80, "Страница с текстовым слоем и рисунком")
    pdf.setFont("Demo", 11)
    pdf.drawString(60, height - 110, "Этот текст извлекается напрямую, без OCR.")
    pdf.drawString(60, height - 130, "А текст на картинке ниже модуль не увидит:")
    pdf.drawImage(str(picture), 60, height - 400, width=460, height=210)
    pdf.showPage()
    pdf.save()
    return path


def main() -> int:
    SAMPLES.mkdir(parents=True, exist_ok=True)

    picture = make_text_image(SAMPLES / "scan_page.png", IMAGE_LINES)
    icon = make_small_icon(SAMPLES / "_icon.png")
    make_docx(SAMPLES / "with_image.docx", picture, icon)
    make_scan_pdf(SAMPLES / "scan_only.pdf", picture)
    make_mixed_pdf(SAMPLES / "text_and_image.pdf", picture)
    icon.unlink(missing_ok=True)

    print("Готово, файлы в", SAMPLES)
    for item in sorted(SAMPLES.iterdir()):
        print(f"  {item.name:24} {item.stat().st_size // 1024} КБ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
