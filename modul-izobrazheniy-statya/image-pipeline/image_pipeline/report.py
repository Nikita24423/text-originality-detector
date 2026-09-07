"""Простой HTML-отчёт блока «Иллюстрации»."""
from __future__ import annotations

from html import escape
from pathlib import Path

from .pipeline import ImageCheckResult

_VIA = {"phash": "визуально (pHash)", "ocr": "по тексту (OCR)", "both": "визуально + OCR"}


def render_html(result: ImageCheckResult) -> str:
    rows = []
    for img in result.images:
        if img.matches:
            best = img.matches[0]
            status = "заимствование"
            if best.low_confidence:
                status += " (низкая уверенность)"
            via = _VIA.get(best.match_via, best.match_via)
            match_cell = f"{via}; источник: {escape(best.source_document_id)}"
            if best.match_via in ("phash", "both") and best.hamming_distance <= 63:
                match_cell += f"; d_H = {best.hamming_distance}"
            if best.text_similarity:
                match_cell += f"; сходство текста = {best.text_similarity:.2f}"
        else:
            status = "оригинал (похожих не найдено)"
            match_cell = "—"

        ocr_cell = escape(img.ocr_text[:200]) if img.ocr_text else "—"
        thumb = escape(img.thumb_path)
        rows.append(
            f"<tr>"
            f"<td><img src=\"{thumb}\" width=\"120\" alt=\"#{img.seq}\"></td>"
            f"<td>{img.seq}</td>"
            f"<td>{img.width}×{img.height}</td>"
            f"<td>{status}</td>"
            f"<td>{match_cell}</td>"
            f"<td><small>{ocr_cell}</small></td>"
            f"</tr>"
        )

    body_rows = "\n".join(rows) if rows else "<tr><td colspan=\"6\">Изображений не извлечено</td></tr>"
    ocr_flag = "вкл." if result.ocr_enabled else "выкл. (установите Tesseract OCR)"

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>Иллюстрации — {escape(result.document_id)}</title>
  <style>
    body {{ font-family: Times New Roman, serif; margin: 2em; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #333; padding: 8px; text-align: left; vertical-align: top; }}
    th {{ background: #143A5C; color: #fff; }}
    .summary {{ margin-bottom: 1.5em; }}
  </style>
</head>
<body>
  <h1>Блок «Иллюстрации»</h1>
  <div class="summary">
    <p><b>Документ:</b> {escape(result.document_path)}</p>
    <p><b>Доля заимствованных иллюстраций P_img:</b> {result.p_img_percent} %</p>
    <p><b>Извлечено:</b> {result.n_total}; <b>с совпадениями:</b> {result.n_match}</p>
    <p><b>Порог τ:</b> {result.tau}; <b>OCR:</b> {ocr_flag}</p>
  </div>
  <table>
    <thead>
      <tr>
        <th>Миниатюра</th>
        <th>№</th>
        <th>Размер</th>
        <th>Статус</th>
        <th>Лучшее совпадение</th>
        <th>Текст с картинки (OCR)</th>
      </tr>
    </thead>
    <tbody>
      {body_rows}
    </tbody>
  </table>
</body>
</html>
"""


def write_report(result: ImageCheckResult, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(result), encoding="utf-8")
    return path
