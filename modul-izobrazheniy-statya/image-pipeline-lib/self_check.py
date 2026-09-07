"""
Самопроверка библиотеки без внешних файлов и без веб-интерфейса.

Собирает PDF в памяти, кладёт его в корпус и проверяет три случая:
та же картинка после пережатия в JPEG (ожидаем совпадение), посторонняя
картинка и однотонная заливка другого цвета (ожидаем P_img = 0).

    python self_check.py
"""
from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from image_pipeline import (  # noqa: E402
    ImageBorrowingService,
    ImageCheckConfig,
    InMemoryCorpus,
    __version__,
)


def make_chart_image(seed: int, size=(900, 600)) -> Image.Image:
    """Псевдо-диаграмма: несколько столбцов и рамка."""
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([10, 10, size[0] - 10, size[1] - 10], outline="black", width=4)

    heights = [(seed * (i + 3) * 37) % 380 + 60 for i in range(6)]
    x = 80
    for height in heights:
        draw.rectangle([x, size[1] - 60 - height, x + 90, size[1] - 60], fill="black")
        x += 130
    return image


def image_to_pdf_bytes(image: Image.Image) -> bytes:
    """Одностраничный PDF, в котором лежит эта картинка."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "PDF", resolution=150.0)
    return buffer.getvalue()


def recompress(image: Image.Image, quality: int = 55) -> Image.Image:
    """Имитация «студент вставил ту же картинку»: пережатие и лёгкий ресайз."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as jpeg:
        return jpeg.resize((int(jpeg.width * 0.92), int(jpeg.height * 0.92)))


def main() -> int:
    print(f"image_pipeline {__version__}")
    print(f"OCR доступен: {ImageBorrowingService.ocr_available()}")
    print()

    original = make_chart_image(seed=1)
    borrowed = recompress(original)
    unrelated = make_chart_image(seed=9)

    with tempfile.TemporaryDirectory() as tmp:
        svc = ImageBorrowingService(Path(tmp) / "corpus.db")

        added = svc.add_bytes_to_corpus(
            image_to_pdf_bytes(original),
            "methodichka.pdf",
            task_id="1",
            document_id="ref-001",
        )
        print(f"В корпус добавлено картинок: {added}, всего в корпусе: {svc.corpus_size()}")

        checks = [
            ("та же картинка, пережата в JPEG", borrowed, True),
            ("посторонняя картинка", unrelated, False),
        ]

        # Однотонные заливки дают одинаковый вырожденный pHash при разном
        # содержимом — ложным совпадением это считаться не должно.
        svc.add_bytes_to_corpus(
            image_to_pdf_bytes(Image.new("RGB", (500, 400), "white")),
            "blank_ref.pdf",
            task_id="1",
            document_id="ref-blank",
        )
        checks.append(
            ("однотонная заливка другого цвета", Image.new("RGB", (500, 400), (200, 30, 30)), False)
        )
        failures = 0

        for title, image, expect_match in checks:
            result = svc.check_bytes(
                image_to_pdf_bytes(image),
                "otchet.pdf",
                task_id="2",
                document_id="stu-042",
            )
            best = result.images[0].best_match if result.images else None
            distance = best.hamming_distance if best else "—"
            ok = bool(result.n_match) == expect_match
            failures += 0 if ok else 1

            print(f"\n{title}")
            print(f"  {result.summary()}")
            print(f"  расстояние Хэмминга до ближайшего эталона: {distance}")
            print(f"  ожидалось совпадение: {expect_match} → {'OK' if ok else 'ОШИБКА'}")

        # Тот же корпус, но в памяти — backend подменяется одной строкой.
        memory_svc = ImageBorrowingService(
            backend=InMemoryCorpus(), config=ImageCheckConfig(tau=8, use_ocr=False)
        )
        memory_svc.add_bytes_to_corpus(
            image_to_pdf_bytes(original), "ref.pdf", task_id="1", document_id="ref-mem"
        )
        memory_result = memory_svc.check_bytes(
            image_to_pdf_bytes(borrowed), "stu.pdf", task_id="2", document_id="stu-mem"
        )
        print("\nInMemoryCorpus, τ = 8, OCR выключен")
        print(f"  {memory_result.summary()}")

        print("\nПроверок провалено:", failures)
        return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
