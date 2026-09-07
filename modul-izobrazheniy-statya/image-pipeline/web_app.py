"""
Минимальный тестовый интерфейс модуля image_pipeline.

Запуск:
  cd image-pipeline
  python test_ui.py
Откройте http://127.0.0.1:7860

Не требует Moodle, API антиплагиата или PostgreSQL — только локальный SQLite.
"""
from __future__ import annotations

import io
import shutil
import time
import uuid
import zipfile
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request, send_from_directory, url_for
from PIL import Image, ImageDraw
from werkzeug.utils import secure_filename

from image_pipeline.image_hasher import hamming_distance, phash_to_hex
from image_pipeline.image_ocr import ocr_status
from image_pipeline.service import DEFAULT_DB, ImageBorrowingService

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
UPLOADS = DATA / "uploads"
DB_PATH = DEFAULT_DB

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

PAGE = r"""
<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Тестовый стенд · image_pipeline</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #eef2f6;
      --ink: #1c2430;
      --muted: #5c6b7a;
      --card: #ffffff;
      --line: #d5dee8;
      --accent: #0f6e6a;
      --accent-hover: #0c5a57;
      --accent2: #3b6ea5;
      --ok: #0f6e6a;
      --bad: #b42318;
      --radius: 14px;
      --radius-sm: 10px;
      --shadow: 0 1px 2px rgba(28, 36, 48, 0.04), 0 8px 24px rgba(28, 36, 48, 0.05);
      --font: "Manrope", "Segoe UI", sans-serif;
      --mono: "JetBrains Mono", Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--font);
      font-size: 15px;
      font-weight: 500;
      line-height: 1.5;
      color: var(--ink);
      background:
        radial-gradient(ellipse 70% 45% at 0% 0%, #d9ebe9 0%, transparent 55%),
        radial-gradient(ellipse 55% 40% at 100% 8%, #d8e4f2 0%, transparent 50%),
        linear-gradient(180deg, #f5f8fb 0%, var(--bg) 40%, #e8edf3 100%);
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
    }
    .wrap { max-width: 1080px; margin: 0 auto; padding: 2rem 1.25rem 4rem; }
    header { margin-bottom: 1.5rem; }
    h1, h2, .metric b, .how strong, .card h2 {
      font-family: var(--font);
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--ink);
    }
    h1 {
      font-size: clamp(1.65rem, 3vw, 2.05rem);
      margin: 0 0 0.35rem;
      line-height: 1.2;
    }
    h2, .card h2 {
      font-size: 1.05rem;
      margin: 0 0 0.85rem;
      line-height: 1.3;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      margin-top: 0.7rem;
      margin-right: 0.4rem;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--accent);
      border: 1px solid #b7d4d1;
      background: #eef8f7;
      padding: 0.28rem 0.7rem;
      border-radius: var(--radius-sm);
    }
    .badge.off { color: var(--bad); border-color: #f0c4c0; background: #fff5f4; }
    .how {
      display: grid;
      gap: 0.65rem;
      grid-template-columns: 1fr;
      margin: 0 0 1.25rem;
    }
    @media (min-width: 860px) {
      .how { grid-template-columns: repeat(4, 1fr); }
    }
    .how .step {
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.88);
      padding: 0.85rem 0.95rem;
      font-size: 0.88rem;
      font-weight: 500;
      color: var(--muted);
      border-radius: var(--radius-sm);
      box-shadow: var(--shadow);
      line-height: 1.4;
    }
    .how strong {
      display: block;
      margin-bottom: 0.25rem;
      font-size: 0.92rem;
      letter-spacing: -0.01em;
    }
    .tag {
      display: inline-block;
      font-size: 0.72rem;
      font-weight: 600;
      padding: 0.18rem 0.5rem;
      border: 1px solid var(--line);
      background: #f0f4f8;
      margin-right: 0.3rem;
      border-radius: 8px;
      vertical-align: middle;
    }
    .ocr-box {
      margin-top: 0.6rem;
      padding: 0.7rem 0.85rem;
      border: 1px solid #cfe3e1;
      border-left: 3px solid var(--accent);
      background: #f4faf9;
      font-size: 0.9rem;
      font-weight: 500;
      line-height: 1.45;
      border-radius: var(--radius-sm);
    }
    .ocr-box.source {
      border-color: #c9daf0;
      border-left-color: var(--accent2);
      background: #f5f8fc;
    }
    .grid { display: grid; gap: 1rem; grid-template-columns: 1fr; }
    @media (min-width: 860px) {
      .grid-main { grid-template-columns: 1.05fr 0.95fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--line);
      padding: 1.2rem 1.3rem;
      border-radius: var(--radius);
      box-shadow: var(--shadow);
    }
    .card + .card-gap, .stack { margin-top: 1rem; }
    label {
      display: block;
      font-size: 0.86rem;
      font-weight: 600;
      margin: 0.75rem 0 0.35rem;
      color: var(--muted);
    }
    input[type=file], input[type=text], input[type=number] {
      width: 100%;
      padding: 0.62rem 0.75rem;
      border: 1px solid var(--line);
      background: #f8fafc;
      font: inherit;
      font-weight: 500;
      color: var(--ink);
      border-radius: var(--radius-sm);
      transition: border-color 0.15s ease, background 0.15s ease;
    }
    input[type=file]:hover, input[type=text]:hover, input[type=number]:hover,
    input[type=file]:focus, input[type=text]:focus, input[type=number]:focus {
      outline: none;
      border-color: #9bb8b6;
      background: #fff;
    }
    .row { display: flex; gap: 0.75rem; flex-wrap: wrap; align-items: end; }
    .row > * { flex: 1; min-width: 140px; }
    button {
      cursor: pointer;
      border: none;
      background: var(--accent);
      color: #fff;
      padding: 0.68rem 1.15rem;
      font: inherit;
      font-weight: 600;
      border-radius: var(--radius-sm);
      transition: background 0.15s ease, transform 0.1s ease;
    }
    button:hover { background: var(--accent-hover); }
    button:active { transform: translateY(1px); }
    button.secondary { background: #4a5a6a; }
    button.secondary:hover { background: #3d4b59; }
    button.warn { background: var(--accent2); }
    button.warn:hover { background: #325f8f; }
    .actions { margin-top: 1rem; display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; }
    .metrics {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 0.65rem;
      margin: 1rem 0;
    }
    @media (min-width: 640px) {
      .metrics { grid-template-columns: repeat(4, 1fr); }
    }
    .metric {
      border: 1px solid var(--line);
      background: #f7fafc;
      padding: 0.85rem 0.7rem;
      text-align: center;
      border-radius: var(--radius-sm);
    }
    .metric b {
      display: block;
      font-size: 1.35rem;
      margin-bottom: 0.15rem;
    }
    .metric span {
      color: var(--muted);
      font-size: 0.78rem;
      font-weight: 600;
    }
    .item {
      display: grid;
      grid-template-columns: 1fr;
      gap: 1rem;
      border-top: 1px solid var(--line);
      padding: 1.15rem 0;
    }
    .item:first-of-type { border-top: none; padding-top: 0.35rem; }
    @media (min-width: 720px) {
      .item { grid-template-columns: 300px 1fr; }
    }
    .thumbs {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.6rem;
    }
    .thumbs figure { margin: 0; }
    .thumbs img {
      width: 100%;
      border: 1px solid var(--line);
      background: #fff;
      display: block;
      border-radius: var(--radius-sm);
    }
    .thumbs .placeholder {
      padding: 1rem;
      border: 1px dashed var(--line);
      border-radius: var(--radius-sm);
      background: #f8fafc;
      min-height: 72px;
      display: flex;
      align-items: center;
      justify-content: center;
      text-align: center;
    }
    .thumbs figcaption {
      font-size: 0.75rem;
      font-weight: 600;
      color: var(--muted);
      margin-top: 0.35rem;
      text-align: center;
    }
    .meta-line {
      font-size: 0.92rem;
      font-weight: 600;
      margin-bottom: 0.25rem;
    }
    .ok { color: var(--ok); font-weight: 700; }
    .bad { color: var(--bad); font-weight: 700; }
    code {
      font-family: var(--mono);
      font-size: 0.78rem;
      font-weight: 500;
      background: #eef2f7;
      padding: 0.18rem 0.45rem;
      border-radius: 6px;
      color: #334155;
    }
    .flash {
      padding: 0.85rem 1rem;
      margin-bottom: 1rem;
      border: 1px solid var(--line);
      background: #fff;
      border-radius: var(--radius-sm);
      font-weight: 600;
      box-shadow: var(--shadow);
    }
    .flash.err { border-color: #f0c4c0; background: #fff5f4; color: var(--bad); }
    .flash.ok { border-color: #b7d4d1; background: #eef8f7; color: var(--accent); }
    .corpus-list { display: grid; gap: 0.75rem; }
    .corpus-item {
      display: flex;
      gap: 0.9rem;
      align-items: center;
      border: 1px solid var(--line);
      background: #f8fafc;
      padding: 0.75rem;
      border-radius: var(--radius-sm);
    }
    .corpus-item img {
      width: 72px;
      height: 72px;
      object-fit: cover;
      border: 1px solid var(--line);
      border-radius: 8px;
      flex-shrink: 0;
    }
    .hint {
      color: var(--muted);
      font-size: 0.9rem;
      font-weight: 500;
      line-height: 1.45;
      margin: 0;
    }
    .checkrow {
      display: flex;
      gap: 0.45rem;
      align-items: center;
      color: var(--ink);
      margin-top: 0.85rem;
      font-size: 0.9rem;
      font-weight: 500;
    }
    .checkrow input { accent-color: var(--accent); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>Главная страница</h1>
    </header>

    {% if message %}
    <div class="flash {{ 'err' if error else 'ok' }}">{{ message }}</div>
    {% endif %}

    <div class="grid grid-main">
      <div class="card">
        <h2>1. Добавить эталон</h2>
        <form action="{{ url_for('do_index') }}" method="post" enctype="multipart/form-data">
          <label>Файл PDF или DOCX</label>
          <input type="file" name="file" accept=".pdf,.docx" required>
          <div class="actions">
            <button type="submit">Добавить</button>
          </div>
        </form>
      </div>

      <div class="card">
        <h2>2. Проверить работу</h2>
        <form action="{{ url_for('do_check') }}" method="post" enctype="multipart/form-data">
          <label>Файл PDF или DOCX</label>
          <input type="file" name="file" accept=".pdf,.docx" required>
          <div class="actions">
            <button type="submit">Запустить проверку</button>
          </div>
        </form>
      </div>
    </div>

    <div class="card stack">
      <h2>Пример работы</h2>
      <p class="hint">Создаёт два DOCX с похожими схемами и надписями, добавляет эталон и проверяет «работу студента» (pHash + OCR).</p>
      <div class="actions">
        <form action="{{ url_for('do_demo') }}" method="post">
          <button type="submit" class="warn">Создать и прогнать демо</button>
        </form>
        <form action="{{ url_for('clear_corpus') }}" method="post"
              onsubmit="return confirm('Очистить сохранённые образцы?');">
          <button type="submit" class="secondary">Очистить образцы</button>
        </form>
      </div>
    </div>

    {% if result %}
    <div class="card stack">
      <h2>Результат проверки</h2>
      <div class="metrics">
        <div class="metric"><b>{{ result.n_total }}</b><span>извлечено</span></div>
        <div class="metric"><b>{{ result.n_match }}</b><span>с совпадениями</span></div>
        <div class="metric"><b>{{ result.p_img_percent }} %</b><span>P_img</span></div>
        <div class="metric"><b>{{ elapsed_ms }} мс</b><span>время</span></div>
      </div>
      {% if result.ocr_enabled is defined %}
      <p class="hint">OCR при проверке: {{ 'включён' if result.ocr_enabled else 'выключен' }} · τ = {{ tau }}{% if result.ocr_enabled %} · θ = {{ text_tau }}{% endif %}</p>
      {% endif %}
      {% for img in result.images %}
      <div class="item">
        <div class="thumbs">
          <figure>
            {% if img.thumb_url %}
            <img src="{{ img.thumb_url }}" alt="#{{ img.seq }}">
            {% endif %}
            <figcaption>Проверяемая</figcaption>
          </figure>
          {% if img.matches and img.source_thumb_url %}
          <figure>
            <img src="{{ img.source_thumb_url }}" alt="эталон">
            <figcaption>Образец в базе</figcaption>
          </figure>
          {% elif img.matches %}
          <figure>
            <div class="placeholder hint">миниатюра эталона недоступна</div>
            <figcaption>Образец в базе</figcaption>
          </figure>
          {% endif %}
        </div>
        <div>
          <div class="meta-line">№ {{ img.seq }} · {{ img.width }}×{{ img.height }}</div>
          <div style="margin:0.35rem 0"><code>{{ img.phash_hex }}</code></div>
          {% if img.matches %}
            <div class="bad">
              Заимствование
              {% if img.matches[0].match_via == 'both' %}
                <span class="tag">визуально + текст</span>
              {% elif img.matches[0].match_via == 'ocr' %}
                <span class="tag">OCR</span>
              {% else %}
                <span class="tag">pHash</span>
              {% endif %}
              {% if img.matches[0].low_confidence %} (низкая уверенность){% endif %}
            </div>
            <div class="hint" style="margin-top:0.35rem">Источник: <code>{{ img.matches[0].source_document_id }}</code></div>
          {% else %}
            <div class="ok">Похожих не найдено — оригинал</div>
          {% endif %}
          {% if img.ocr_text %}
            <div class="ocr-box"><b>Текст проверяемой (OCR):</b> {{ img.ocr_text }}</div>
          {% elif ocr.available %}
            <p class="hint" style="margin-top:0.5rem">Текст на картинке не распознан</p>
          {% endif %}
          {% if img.matches and img.source_ocr_text %}
            <div class="ocr-box source"><b>Текст образца (OCR):</b> {{ img.source_ocr_text }}</div>
          {% endif %}
        </div>
      </div>
      {% endfor %}
    </div>
    {% endif %}

    <div class="card stack">
      <h2>Сохранённые образцы</h2>
      {% if not corpus %}
        <p class="hint">Пока пусто — добавьте эталон или запустите пример работы.</p>
      {% else %}
      <div class="corpus-list">
        {% for e in corpus %}
        <div class="corpus-item">
          {% if e.thumb_url %}
          <img src="{{ e.thumb_url }}" alt="">
          {% endif %}
          <div>
            <div class="meta-line">{{ e.source_document_id }}</div>
            <div><code>{{ e.phash_hex }}</code></div>
            {% if e.ocr_text %}
            <p class="hint" style="margin-top:0.3rem">OCR: {{ e.ocr_text[:120] }}{% if e.ocr_text|length > 120 %}…{% endif %}</p>
            {% endif %}
          </div>
        </div>
        {% endfor %}
      </div>
      {% endif %}
    </div>

  </div>
</body>
</html>
"""


def get_service(tau: int = 10) -> ImageBorrowingService:
    return ImageBorrowingService(db_path=DB_PATH, tau=tau)


def save_upload(file_storage) -> Path:
    UPLOADS.mkdir(parents=True, exist_ok=True)
    name = secure_filename(file_storage.filename or "upload.bin")
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        raise ValueError("Нужен файл .pdf или .docx")
    path = UPLOADS / f"{uuid.uuid4().hex[:10]}{suffix}"
    file_storage.save(path)
    return path


def thumb_url(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    try:
        rel = p.resolve().relative_to(DATA.resolve())
    except ValueError:
        return None
    return url_for("data_file", relpath=str(rel).replace("\\", "/"))


def enrich_result(result, svc: ImageBorrowingService) -> list[dict]:
    rows = []
    for img in result.images:
        source_thumb = None
        source_ocr = ""
        if img.matches:
            best = img.matches[0]
            source_thumb = thumb_url(best.thumb_path) if best.thumb_path else None
            source_ocr = best.source_ocr_text or ""
            if not source_thumb:
                for e in svc.store.iter_entries():
                    if e.source_document_id == best.source_document_id and (
                        hamming_distance(img.phash64, e.phash64) == best.hamming_distance
                        or (best.match_via == "ocr" and e.ocr_text)
                    ):
                        source_thumb = thumb_url(e.thumb_path)
                        if not source_ocr:
                            source_ocr = e.ocr_text or ""
                        break
        rows.append(
            {
                "seq": img.seq,
                "width": img.width,
                "height": img.height,
                "phash_hex": phash_to_hex(img.phash64),
                "thumb_url": thumb_url(img.thumb_path),
                "matches": img.matches,
                "source_thumb_url": source_thumb,
                "ocr_text": img.ocr_text,
                "source_ocr_text": source_ocr,
            }
        )
    return rows


def corpus_view(svc: ImageBorrowingService) -> list[dict]:
    out = []
    for e in svc.store.iter_entries()[:80]:
        out.append(
            {
                "source_document_id": e.source_document_id,
                "phash_hex": phash_to_hex(e.phash64),
                "byte_size": e.byte_size,
                "thumb_url": thumb_url(e.thumb_path),
                "ocr_text": e.ocr_text or "",
            }
        )
    return out


def make_png(color: tuple[int, int, int], label: str, size: int = 420) -> bytes:
    from PIL import ImageFont

    im = Image.new("RGB", (size, size // 2), color)
    draw = ImageDraw.Draw(im)
    draw.rectangle((16, 16, size - 16, size // 2 - 16), outline=(255, 255, 255), width=3)
    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    draw.text((28, size // 4 - 18), label, fill=(255, 255, 255), font=font)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def make_docx_with_images(images: list[bytes], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""
    document = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:t>Demo</w:t></w:r></w:p></w:body>
</w:document>"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", document)
        for i, png in enumerate(images, start=1):
            zf.writestr(f"word/media/image{i}.png", png)


def render_page(*, message=None, error=False, result=None, elapsed_ms=None, tau=10, text_tau=0.82):
    svc = get_service(tau=tau)
    return render_template_string(
        PAGE,
        message=message,
        error=error,
        result=result,
        elapsed_ms=elapsed_ms,
        tau=tau,
        text_tau=text_tau,
        corpus_count=svc.corpus_size(),
        corpus=corpus_view(svc),
        ocr=ocr_status(),
    )


@app.get("/")
def home():
    return render_page()


@app.get("/data/<path:relpath>")
def data_file(relpath: str):
    return send_from_directory(DATA, relpath)


@app.post("/index")
def do_index():
    try:
        f = request.files.get("file")
        if not f or not f.filename:
            raise ValueError("Выберите файл")
        doc_id = f"ref-{uuid.uuid4().hex[:6]}"
        path = save_upload(f)
        svc = get_service()
        n = svc.add_to_corpus(path, task_id=f"task-{doc_id}", document_id=doc_id, use_ocr=True)
        return render_page(message=f"Добавлено изображений: {n}")
    except Exception as exc:
        return render_page(message=str(exc), error=True)


@app.post("/check")
def do_check():
    try:
        f = request.files.get("file")
        if not f or not f.filename:
            raise ValueError("Выберите файл")
        doc_id = f"stu-{uuid.uuid4().hex[:6]}"
        tau = 10
        text_tau = 0.82
        path = save_upload(f)
        svc = get_service(tau=tau)
        if svc.corpus_size() == 0:
            return render_page(
                message="Пока нет сохранённых образцов. Сначала добавьте эталон или запустите пример работы.",
                error=True,
                tau=tau,
                text_tau=text_tau,
            )
        t0 = time.perf_counter()
        result = svc.check(
            path,
            task_id=f"task-{doc_id}",
            document_id=doc_id,
            index_to_corpus=False,
            tau=tau,
            use_ocr=True,
            text_tau=text_tau,
        )
        elapsed = int((time.perf_counter() - t0) * 1000)
        view = type("R", (), {})()
        view.n_total = result.n_total
        view.n_match = result.n_match
        view.p_img_percent = result.p_img_percent
        view.ocr_enabled = result.ocr_enabled
        view.images = enrich_result(result, svc)
        return render_page(
            message=f"Проверка завершена · P_img = {result.p_img_percent} %",
            result=view,
            elapsed_ms=elapsed,
            tau=tau,
            text_tau=text_tau,
        )
    except Exception as exc:
        return render_page(message=str(exc), error=True)


@app.post("/demo")
def do_demo():
    try:
        demo = DATA / "demo_ui"
        demo.mkdir(parents=True, exist_ok=True)
        ref = demo / "reference.docx"
        query = demo / "student.docx"
        make_docx_with_images(
            [
                make_png((40, 90, 160), "SCHEME ALGORITHM A"),
                make_png((180, 60, 40), "GRAPH RESULT 1"),
            ],
            ref,
        )
        make_docx_with_images(
            [
                make_png((40, 90, 160), "SCHEME ALGORITHM A"),
                make_png((30, 140, 80), "MY PHOTO ONLY"),
            ],
            query,
        )
        if DB_PATH.exists():
            DB_PATH.unlink()
        thumbs = DATA / "thumbs"
        if thumbs.exists():
            shutil.rmtree(thumbs, ignore_errors=True)

        svc = get_service()
        svc.add_to_corpus(ref, task_id="task-ref", document_id="reference", use_ocr=True)
        t0 = time.perf_counter()
        result = svc.check(
            query,
            task_id="task-stu",
            document_id="student",
            index_to_corpus=False,
            tau=10,
            use_ocr=True,
        )
        elapsed = int((time.perf_counter() - t0) * 1000)
        view = type("R", (), {})()
        view.n_total = result.n_total
        view.n_match = result.n_match
        view.p_img_percent = result.p_img_percent
        view.ocr_enabled = result.ocr_enabled
        view.images = enrich_result(result, svc)
        return render_page(
            message=(
                f"Пример: эталон добавлен, работа проверена. "
                f"P_img = {result.p_img_percent} % · OCR={'вкл.' if result.ocr_enabled else 'выкл.'}."
            ),
            result=view,
            elapsed_ms=elapsed,
            tau=10,
        )
    except Exception as exc:
        return render_page(message=str(exc), error=True)


@app.post("/clear")
def clear_corpus():
    if DB_PATH.exists():
        DB_PATH.unlink()
    thumbs = DATA / "thumbs"
    if thumbs.exists():
        shutil.rmtree(thumbs, ignore_errors=True)
    return render_page(message="Сохранённые образцы очищены")


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "corpus": get_service().corpus_size(), "ocr": ocr_status()})


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    print("Минимальный тестовый интерфейс image_pipeline")
    print("Откройте http://127.0.0.1:7860")
    app.run(host="127.0.0.1", port=7860, debug=False)


if __name__ == "__main__":
    main()
