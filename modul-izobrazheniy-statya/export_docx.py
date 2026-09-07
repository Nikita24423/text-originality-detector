"""Сборка черновика .docx для переноса в шаблон «Доклады БГУИР»."""
from pathlib import Path
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, Inches
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
MD = ROOT / "статья.md"
OUT = ROOT / "статья.docx"


def set_run_font(run, size=11, bold=False, italic=False):
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    run.font.name = "Times New Roman"
    r = run._element
    rPr = r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        from lxml import etree
        rFonts = etree.SubElement(rPr, qn("w:rFonts"))
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:cs"), "Times New Roman")
    rFonts.set(qn("w:eastAsia"), "Times New Roman")


def add_text(p, text, size=11, bold=False, italic=False, center=False):
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.space_after = Pt(4)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic)
    return p


def unlatex(text: str) -> str:
    """LaTeX из черновика → символы журнала."""

    def one(s: str) -> str:
        s = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1) / (\2)", s)
        s = re.sub(r"\\mathrm\{([^}]+)\}", r"\1", s)
        s = re.sub(r"\\text\{([^}]+)\}", r"\1", s)
        s = re.sub(r"\\tag\{([^}]+)\}", r" (\1)", s)
        s = s.replace(r"\leq", "≤").replace(r"\geq", "≥")
        s = s.replace(r"\eta", "η").replace(r"\Delta", "Δ")
        s = s.replace(r"\approx", "≈").replace(r"\times", "×")
        s = s.replace(r"\cdot", "·").replace(r"\in", "∈")
        s = s.replace(r"\qquad", "    ").replace(r"\,", " ").replace(r"~", " ")
        s = s.replace(r"\bigl|", "|").replace(r"\bigr|", "|")
        s = s.replace(r"\|", " ‖ ")
        s = re.sub(r"_\{([^}]+)\}", r"_\1", s)
        s = re.sub(r"\^\{([^}]+)\}", r"^\1", s)
        s = s.replace(r"\_", "_").replace(r"\%", "%")
        s = s.replace("{", "").replace("}", "")
        s = s.replace("\\", "")
        return re.sub(r" {2,}", " ", s).strip()

    text = re.sub(r"\$\$(.+?)\$\$", lambda m: one(m.group(1)), text, flags=re.S)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: one(m.group(1)), text)
    if re.search(r"\\(mathrm|leq|geq|frac|times|cdot|in|tag|text|bigl|qquad|Delta|eta|tau)", text):
        text = one(text)
    return text


def parse_table(lines):
    rows = []
    for line in lines:
        if re.match(r"^\|?\s*-+", line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


def main():
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2)
        section.bottom_margin = Cm(2)
        section.left_margin = Cm(2)
        section.right_margin = Cm(2)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    text = MD.read_text(encoding="utf-8")
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                i += 1
            i += 1
            continue
        if line.startswith("$$") or (line.startswith("$") and line.endswith("$") and len(line) > 2):
            p = doc.add_paragraph()
            add_text(p, unlatex(line.replace("$$", "").strip()), italic=True, center=True)
            i += 1
            continue
        m_img = re.match(r"!\[(.*?)\]\((.*?)\)", line)
        if m_img:
            img = ROOT / m_img.group(2).replace("\\", "/")
            if img.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(img), width=Inches(6.3))
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            rows = parse_table(block)
            if rows:
                table = doc.add_table(rows=len(rows), cols=len(rows[0]))
                table.style = "Table Grid"
                for r_i, row in enumerate(rows):
                    for c_i, cell in enumerate(row):
                        cell_p = table.rows[r_i].cells[c_i].paragraphs[0]
                        add_text(cell_p, unlatex(re.sub(r"\*+", "", cell)), size=9, bold=(r_i == 0))
            continue
        if not line.strip() or re.match(r"^-{3,}\s*$", line):
            i += 1
            continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            add_text(p, line[2:].strip(), size=14, bold=True, center=True)
        elif line.startswith("## "):
            p = doc.add_paragraph()
            add_text(p, line[3:].strip(), size=12, bold=True)
        elif line.startswith("### "):
            p = doc.add_paragraph()
            add_text(p, line[4:].strip(), size=11, bold=True)
        elif line.startswith("**") and line.endswith("**") and line.count("**") == 2:
            p = doc.add_paragraph()
            add_text(p, line.strip("*"), size=11, bold=True)
        elif line.startswith("*") and line.endswith("*") and not line.startswith("**"):
            p = doc.add_paragraph()
            add_text(p, unlatex(line.strip("*")), size=10, italic=True, center=True)
        else:
            clean = unlatex(line)
            clean = re.sub(r"\*\*(.+?)\*\*", r"\1", clean)
            clean = re.sub(r"`([^`]+)`", r"\1", clean)
            clean = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\1", clean)
            p = doc.add_paragraph()
            add_text(p, clean)
        i += 1

    doc.save(OUT)
    print("wrote", OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
