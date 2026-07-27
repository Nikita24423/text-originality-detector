"""
Предобработка документа перед модулями 1–3.

Снимает титульный лист, содержание, задание, приложения
(+ реферат/аннотацию и т.п. до начала основной части).

Это не отдельный учебный модуль — только подготовка текста.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Literal, Optional

DocKind = Literal["auto", "coursework", "lab"]

MIN_BODY_CHARS = 200

PAGE_MARKER_RE = re.compile(r"^---\s*Страница\s+\d+\s*---\s*$", re.IGNORECASE)
TABLE_MARKER_RE = re.compile(r"^\[Таблица\s+\d+\]", re.IGNORECASE)
SECTION_HEADER_RE = re.compile(
    r"^(?:"
    r"реферат|аннотация|содержание|оглавление|задание|введение|"
    r"перечень условных|перечень сокращений|"
    r"цель работы|теоретические сведения|ход работы|выполнение|"
    r"практическая часть|лабораторная|"
    r"приложение|приложения|"
    r"1(?:\s+|\.\s+)\S"
    r")",
    re.IGNORECASE,
)

SERVICE_HEADERS = (
    "реферат",
    "аннотация",
    "содержание",
    "оглавление",
    "задание",
    "задание на курсовой проект",
    "задание на курсовую работу",
    "задание на дипломный проект",
    "перечень условных обозначений",
    "перечень сокращений",
    "перечень условных обозначений, символов и терминов",
    "цель работы",
    "цели работы",
    "теоретические сведения",
    "краткие теоретические сведения",
)

APPENDIX_HEADERS = (
    "приложение",
    "приложения",
    "приложение а",
    "приложение б",
    "приложение в",
    "приложение г",
    "приложение д",
    "приложение 1",
    "приложение 2",
)

TITLE_PHRASES = (
    "министерство образования",
    "к защите допустить",
    "пояснительная записка",
    "к курсовому проекту",
    "к курсовой работе",
    "выполнил студент",
    "бгуир кп",
    "учреждение образования",
    "факультет ",
    "кафедра ",
)

LAB_TITLE_PHRASES = (
    "лабораторная работа",
    "лабораторной работы",
    "лр №",
    "лр no",
    "лр n",
    "отчёт по лабораторной",
    "отчет по лабораторной",
    "выполнил студент",
    "проверил",
    "кафедра ",
    "факультет ",
    "министерство образования",
    "учреждение образования",
)

LAB_ASSIGNMENT_HEADERS = (
    "цель работы",
    "цели работы",
    "задание",
    "теоретические сведения",
    "краткие теоретические сведения",
    "исходные данные",
    "постановка задачи",
)

LAB_BODY_MARKERS = (
    "ход работы",
    "выполнение работы",
    "выполнение",
    "практическая часть",
    "ход выполнения",
    "описание выполнения",
    "порядок выполнения",
)


@dataclass
class FrontMatterStats:
    """Статистика очистки служебных разделов (предобработка)."""

    removed_chars: int = 0
    body_start_marker: str = ""
    doc_kind: str = "coursework"
    appendix_removed: bool = False

    @property
    def was_stripped(self) -> bool:
        return self.removed_chars > 0

    def format_note(self) -> str:
        if not self.was_stripped:
            return ""
        note = (
            f"[{self.doc_kind}] удалено {self.removed_chars} симв., "
            f"начало с «{self.body_start_marker}»"
        )
        if self.appendix_removed:
            note += ", приложения вырезаны"
        return note


# алиас для совместимости со старым именем
CleanupStats = FrontMatterStats


def normalize(line: str) -> str:
    """Нормализация строки для сравнения заголовков."""
    return re.sub(r"\s+", " ", line.strip().lower())


def is_noise_line(line: str) -> bool:
    """Служебные маркеры страниц/таблиц OCR — не считаем содержимым."""
    stripped = line.strip()
    if not stripped:
        return True
    if PAGE_MARKER_RE.match(stripped):
        return True
    if TABLE_MARKER_RE.match(stripped):
        return True
    return False


def meaningful_lines(paragraph: str) -> list[str]:
    """Строки абзаца без пустых и шумовых."""
    return [
        line.strip()
        for line in paragraph.split("\n")
        if line.strip() and not is_noise_line(line)
    ]


def detect_doc_kind(text: str, hint: Optional[str] = None) -> str:
    """
    Определяет тип документа: lab | coursework.

    Нужно, потому что у ЛР и КП разное «начало основной части».
    """
    if hint in ("lab", "laboratory", "лр"):
        return "lab"
    if hint in ("coursework", "курсовая", "kp", "кр"):
        return "coursework"
    sample = (text or "")[:4000].lower()
    lab_hits = sum(1 for p in LAB_TITLE_PHRASES if p in sample)
    if "лабораторн" in sample or "лр №" in sample or "лр no" in sample or lab_hits >= 2:
        return "lab"
    return "coursework"


def is_toc_line(line: str) -> bool:
    """Строка содержания вида «Введение ..... 5»."""
    line = line.strip()
    if not line or is_noise_line(line):
        return False
    if re.search(r"\t\d+\s*$", line):
        return True
    parts = line.rsplit(None, 1)
    return len(parts) == 2 and parts[1].isdigit() and len(parts[0]) > 2


def is_service_header(text: str) -> bool:
    """Заголовок служебного раздела (реферат, содержание, задание…)."""
    norm = normalize(text)
    return any(norm == header or norm.startswith(header) for header in SERVICE_HEADERS)


def is_appendix_header(text: str) -> bool:
    """Заголовок приложения."""
    norm = normalize(text)
    if any(norm == h or norm.startswith(h + " ") or norm.startswith(h + ".") for h in APPENDIX_HEADERS):
        return True
    return bool(re.match(r"^приложение\s*[а-яa-z0-9]", norm))


def is_title_page(paragraph: str, doc_kind: str = "coursework") -> bool:
    """Титульный лист по типичным фразам вуза."""
    lines = meaningful_lines(paragraph)
    if not lines:
        return False
    sample = " ".join(lines[:8]).lower()
    phrases = LAB_TITLE_PHRASES if doc_kind == "lab" else TITLE_PHRASES
    return any(phrase in sample for phrase in phrases)


def is_toc_paragraph(paragraph: str) -> bool:
    """Абзац содержания / оглавления."""
    lines = meaningful_lines(paragraph)
    if not lines:
        return False
    if is_service_header(lines[0]):
        return True
    toc_lines = [line for line in lines if is_toc_line(line)]
    return len(toc_lines) >= 2 or (
        len(toc_lines) == 1 and normalize(lines[0]) in ("содержание", "оглавление")
    )


def is_lab_assignment(paragraph: str) -> bool:
    """Блок задания / цели / теории у лабораторной."""
    lines = meaningful_lines(paragraph)
    if not lines:
        return False
    first = normalize(lines[0])
    return any(first == h or first.startswith(h) for h in LAB_ASSIGNMENT_HEADERS)


def is_lab_body_start(paragraph: str) -> bool:
    """Начало основной части ЛР."""
    lines = meaningful_lines(paragraph)
    for index, line in enumerate(lines):
        norm = normalize(line)
        for marker in LAB_BODY_MARKERS:
            if norm == marker or norm.startswith(marker + " ") or norm.startswith(marker + "."):
                rest = "\n".join(lines[index:])
                if len(rest) >= 40 or index + 1 < len(lines):
                    return True
    return False


def is_introduction(paragraph: str) -> bool:
    """Начало основной части КП/КР — Введение."""
    lines = meaningful_lines(paragraph)
    for index, line in enumerate(lines):
        if normalize(line) != "введение":
            continue
        if index + 1 >= len(lines):
            return True
        return len(lines[index + 1]) >= 40
    return False


def is_chapter_one(paragraph: str) -> bool:
    """Начало основной части — глава 1."""
    lines = meaningful_lines(paragraph)
    for index, line in enumerate(lines):
        if not re.match(r"^1(\s+|\.\s+)(?!\d)", line):
            continue
        if is_toc_line(line):
            continue
        rest = lines[index:]
        if len(rest) == 1:
            return len(line) >= 50
        if len(rest[1]) >= 30:
            return True
        return len("\n".join(rest)) >= 100
    return False


def extract_body_from_paragraph(
    paragraph: str, doc_kind: str = "coursework"
) -> tuple[Optional[str], str]:
    """Если внутри абзаца уже начинается тело — вернуть хвост абзаца."""
    lines = meaningful_lines(paragraph)
    for index, line in enumerate(lines):
        subsection = "\n".join(lines[index:])
        if doc_kind == "lab":
            norm = normalize(line)
            for marker in LAB_BODY_MARKERS:
                if norm == marker or norm.startswith(marker + " ") or norm.startswith(marker + "."):
                    if is_lab_body_start(subsection):
                        return subsection, line[:60]
        else:
            if normalize(line) == "введение" and is_introduction(subsection):
                return subsection, "Введение"
            if re.match(r"^1(\s+|\.\s+)(?!\d)", line) and is_chapter_one(subsection):
                return subsection, line[:60]
    return None, ""


def should_skip_before_body(paragraph: str, doc_kind: str = "coursework") -> bool:
    """Абзац до начала тела: титул / содержание / задание — пропускаем."""
    lines = meaningful_lines(paragraph)
    if not lines:
        return True
    first_line = lines[0]
    if is_service_header(first_line) or is_service_header(paragraph[:120]):
        return True
    if is_title_page(paragraph, doc_kind=doc_kind) or is_toc_paragraph(paragraph):
        return True
    if doc_kind == "lab" and is_lab_assignment(paragraph):
        return True
    return True


def _group_lines_into_paragraphs(lines: list[str]) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []
    all_title = TITLE_PHRASES + LAB_TITLE_PHRASES

    for line in lines:
        norm = normalize(line)
        is_header = (
            SECTION_HEADER_RE.match(norm) is not None
            or is_toc_line(line)
            or is_noise_line(line)
            or (
                len(line) < 120
                and any(phrase in line.lower() for phrase in all_title)
            )
        )
        if is_header and current:
            chunks.append("\n".join(current))
            current = [line]
        else:
            current.append(line)

    if current:
        chunks.append("\n".join(current))
    return chunks if len(chunks) > 1 else ["\n".join(lines)]


def split_paragraphs(text: str) -> list[str]:
    """Делит документ на абзацы (или эвристически группирует строки)."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    if len(paragraphs) > 1:
        return paragraphs
    if len(paragraphs) == 1 and "\n" in paragraphs[0]:
        raw_lines = [line.strip() for line in paragraphs[0].split("\n") if line.strip()]
        if len(raw_lines) >= 8:
            return _group_lines_into_paragraphs(raw_lines)
    return paragraphs


def _strip_noise_lines(text: str) -> str:
    kept = [line for line in text.split("\n") if line.strip() and not is_noise_line(line)]
    return "\n".join(kept).strip()


def strip_appendices(text: str) -> tuple[str, bool]:
    """
    Обрезает документ с первого заголовка «Приложение…».

    Всё после приложений не участвует в проверке оригинальности.
    """
    paragraphs = split_paragraphs(text)
    kept: list[str] = []
    removed = False
    for paragraph in paragraphs:
        lines = meaningful_lines(paragraph)
        if lines and is_appendix_header(lines[0]):
            removed = True
            break
        kept.append(paragraph)
    result = "\n\n".join(kept).strip()
    return (result if result else text), removed


def clean_document(
    text: str,
    doc_kind: DocKind = "auto",
    category: Optional[str] = None,
) -> dict:
    """
    Предобработка: убирает титул, содержание, задание, приложения.

    Возвращает:
      cleaned_text — текст без служебных разделов
      stats — что удалили
      note — короткая текстовая пометка
    """
    if not text or not text.strip():
        stats = FrontMatterStats()
        return {
            "cleaned_text": text or "",
            "stats": asdict(stats),
            "note": "",
            "original_chars": 0,
            "cleaned_chars": 0,
        }

    kind = detect_doc_kind(text, hint=category if doc_kind == "auto" else doc_kind)
    if doc_kind in ("lab", "coursework"):
        kind = doc_kind

    paragraphs = split_paragraphs(text)
    kept: list[str] = []
    in_body = False
    marker = ""
    appendix_removed = False

    for paragraph in paragraphs:
        if not in_body:
            extracted, found_marker = extract_body_from_paragraph(paragraph, doc_kind=kind)
            if extracted:
                in_body = True
                marker = found_marker
                kept.append(extracted)
                continue
            if kind == "lab":
                if is_lab_body_start(paragraph):
                    in_body = True
                    lines = meaningful_lines(paragraph)
                    marker = lines[0][:60] if lines else "Ход работы"
                    kept.append(_strip_noise_lines(paragraph))
                    continue
            else:
                if is_introduction(paragraph):
                    in_body = True
                    marker = "Введение"
                    kept.append(_strip_noise_lines(paragraph))
                    continue
                if is_chapter_one(paragraph):
                    in_body = True
                    marker = meaningful_lines(paragraph)[0][:60]
                    kept.append(_strip_noise_lines(paragraph))
                    continue
            if should_skip_before_body(paragraph, doc_kind=kind):
                continue
            continue

        # уже в теле — приложения отсекаем
        lines = meaningful_lines(paragraph)
        if lines and is_appendix_header(lines[0]):
            appendix_removed = True
            break
        if is_toc_paragraph(paragraph) or is_title_page(paragraph, doc_kind=kind):
            continue
        if kind == "lab" and is_lab_assignment(paragraph):
            continue
        if not lines:
            continue
        if is_service_header(lines[0]):
            continue
        kept.append(_strip_noise_lines(paragraph))

    result = "\n\n".join(kept).strip()
    if result:
        result, stripped_more = strip_appendices(result)
        appendix_removed = appendix_removed or stripped_more

    min_chars = 80 if kind == "lab" else MIN_BODY_CHARS
    if len(result) < min_chars:
        # слишком агрессивно обрезали — возвращаем исходник
        stats = FrontMatterStats(doc_kind=kind)
        return {
            "cleaned_text": text,
            "stats": asdict(stats),
            "note": "",
            "original_chars": len(text),
            "cleaned_chars": len(text),
        }

    stats = FrontMatterStats(
        removed_chars=len(text) - len(result),
        body_start_marker=marker,
        doc_kind=kind,
        appendix_removed=appendix_removed,
    )
    return {
        "cleaned_text": result,
        "stats": asdict(stats),
        "note": stats.format_note(),
        "original_chars": len(text),
        "cleaned_chars": len(result),
    }


def strip_academic_front_matter(
    text: str,
    doc_kind: DocKind = "auto",
    category: Optional[str] = None,
):
    """Обёртка: (cleaned_text, FrontMatterStats) — для прод-пайплайна."""
    out = clean_document(text, doc_kind=doc_kind, category=category)
    stats = FrontMatterStats(**out["stats"])
    return out["cleaned_text"], stats
