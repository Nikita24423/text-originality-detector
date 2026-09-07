"""Печатные рисунки статьи об изображениях: 400 dpi, Times New Roman."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "рисунки"
OUT.mkdir(exist_ok=True)

NAVY = "#143A5C"
LINE = "#1B3A57"
MUTED = "#5A6A7A"
BOX = "#FFFFFF"
ZONE1 = "#E8F1FA"
ZONE2 = "#F6F0E4"
ZONE3 = "#E6F3EA"
ZONE4 = "#F0EAF8"
SHADOW = "#C9D0D8"
ACCENT = "#2E6B8A"
GREEN = "#E8F5EC"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "text.antialiased": True,
    "axes.unicode_minus": False,
})


def save(fig, stem):
    kw = dict(dpi=400, bbox_inches="tight", facecolor="white", pad_inches=0.22)
    fig.savefig(OUT / f"{stem}.jpg", **kw, pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(fig)
    jpg = OUT / f"{stem}.jpg"
    print("wrote", jpg.name, f"{jpg.stat().st_size / 1024:.0f} KB")


def shadow(ax, x, y, w, h, radius=0.09):
    ax.add_patch(FancyBboxPatch(
        (x + 0.055, y - 0.05), w, h,
        boxstyle=f"round,pad=0.01,rounding_size={radius}",
        facecolor=SHADOW, edgecolor="none", lw=0, zorder=2, alpha=0.55,
    ))


def rounded(ax, x, y, w, h, fc=BOX, ec=NAVY, lw=1.45, radius=0.09, z=3, drop=True):
    if drop:
        shadow(ax, x, y, w, h, radius)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(p)
    return p


def label(ax, x, y, text, size=9.5, color=NAVY, weight="normal", ha="center", va="center", z=5):
    ax.text(x, y, text, ha=ha, va=va, color=color, fontsize=size,
            fontweight=weight, zorder=z, linespacing=1.28)


def arrow_h(ax, x1, x2, y, color=LINE):
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.35,
                                shrinkA=2, shrinkB=2), zorder=4)


def arrow_v(ax, x, y1, y2, color=LINE):
    ax.annotate("", xy=(x, y2), xytext=(x, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.35,
                                shrinkA=2, shrinkB=2), zorder=4)


def fig1():
    fig, ax = plt.subplots(figsize=(12.2, 5.9))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    ax.add_patch(Rectangle((0.15, 0.35), 11.7, 5.3, facecolor=ZONE1, edgecolor="#7E8FA4",
                           lw=1.1, linestyle=(0, (5, 3)), zorder=0))
    label(ax, 6.0, 5.45, "Модуль изображений: pHash + OCR (Python)", size=11.2, weight="bold")

    # Input
    rounded(ax, 0.3, 3.55, 1.35, 1.2, fc=ZONE2)
    label(ax, 0.97, 4.35, "PDF /", weight="bold", size=9.5)
    label(ax, 0.97, 4.0, "DOCX", weight="bold", size=9.5)
    label(ax, 0.97, 3.7, "работа", size=8.5, color=MUTED)

    # Extract
    rounded(ax, 1.95, 3.55, 1.55, 1.2, fc=BOX)
    label(ax, 2.72, 4.35, "extractor", weight="bold", size=9.2)
    label(ax, 2.72, 3.95, "PyMuPDF", size=8.2, color=MUTED)
    label(ax, 2.72, 3.7, "/ ZIP", size=8.2, color=MUTED)

    # Hash
    rounded(ax, 3.8, 3.55, 1.5, 1.2, fc=BOX)
    label(ax, 4.55, 4.35, "hasher", weight="bold", size=9.5)
    label(ax, 4.55, 3.9, "pHash", size=8.5, color=MUTED)
    label(ax, 4.55, 3.65, "64 bit", size=8.2, color=MUTED)

    # OCR
    rounded(ax, 5.6, 3.55, 1.55, 1.2, fc="#FFF4E8", ec="#B8860B")
    label(ax, 6.37, 4.35, "OCR", weight="bold", size=10)
    label(ax, 6.37, 3.95, "Tesseract", size=8.2, color=MUTED)
    label(ax, 6.37, 3.7, "rus+eng", size=8.2, color=MUTED)

    # Match
    rounded(ax, 7.45, 3.55, 1.7, 1.2, fc=BOX)
    label(ax, 8.3, 4.35, "matcher", weight="bold", size=9.5)
    label(ax, 8.3, 3.95, "d_H ≤ τ", size=8.2, color=MUTED)
    label(ax, 8.3, 3.7, "S_text ≥ θ", size=8.2, color=MUTED)

    # Report
    rounded(ax, 9.5, 3.6, 1.55, 1.1, fc=GREEN)
    label(ax, 10.27, 4.35, "HTML-", weight="bold", size=10)
    label(ax, 10.27, 3.95, "отчёт", weight="bold", size=10)

    arrow_h(ax, 1.65, 1.95, 4.15)
    arrow_h(ax, 3.5, 3.8, 4.15)
    arrow_h(ax, 5.3, 5.6, 4.15)
    arrow_h(ax, 7.15, 7.45, 4.15)
    arrow_h(ax, 9.15, 9.5, 4.15)

    # Corpus DB
    rounded(ax, 6.3, 1.5, 3.4, 1.35, fc=ZONE3, ec=ACCENT)
    label(ax, 8.0, 2.5, "SQLite (стенд)", weight="bold", size=10.5)
    label(ax, 8.0, 2.1, "corpus_image_hash", size=9, color=MUTED)
    label(ax, 8.0, 1.75, "phash64 + ocr_text", size=8.2, color=MUTED)

    ax.annotate("", xy=(8.3, 2.85), xytext=(8.3, 3.55),
                arrowprops=dict(arrowstyle="<->", color=LINE, lw=1.2), zorder=4)
    label(ax, 8.85, 3.2, "поиск", size=8.5, color=MUTED, ha="left")

    # Test UI
    rounded(ax, 0.45, 1.45, 2.5, 1.1, fc=ZONE4)
    label(ax, 1.7, 2.2, "test_ui", weight="bold", size=10)
    label(ax, 1.7, 1.8, "эталон · проверка · OCR", size=8.2, color=MUTED)
    arrow_h(ax, 2.95, 3.8, 2.0)
    label(ax, 3.35, 2.25, "без LMS / API", size=8, color=MUTED, ha="left")

    # Metrics box
    rounded(ax, 10.0, 1.5, 1.55, 1.0, fc="#FFF8EC", ec="#B8860B")
    label(ax, 10.77, 2.15, "P_img", weight="bold", size=10)
    label(ax, 10.77, 1.75, "формула (5)", size=8.5, color=MUTED)

    save(fig, "рис-1-архитектура")


def fig2():
    fig, ax = plt.subplots(figsize=(11.2, 3.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.5)
    ax.axis("off")

    steps = [
        (0.3, "I\nRGB", ZONE2),
        (2.05, "Grayscale\n32×32", BOX),
        (3.8, "2D-DCT\n8×8 low-freq", BOX),
        (5.55, "Медиана\nпорог", BOX),
        (7.3, "h in {0,1}^64\npHash", GREEN),
        (9.05, "d_H(h₁,h₂)\nформула (1)", "#FFF8EC"),
    ]
    w, h = 1.45, 1.35
    y = 1.1
    for i, (x, txt, fc) in enumerate(steps):
        rounded(ax, x, y, w, h, fc=fc)
        label(ax, x + w / 2, y + h / 2, txt, size=9.2)
        if i < len(steps) - 1:
            arrow_h(ax, x + w + 0.02, steps[i + 1][0] - 0.02, y + h / 2)

    label(ax, 5.5, 2.85, "Вычисление перцептивного хеша pHash", size=11, weight="bold")
    label(ax, 5.5, 0.45, "Совпадение при d_H ≤ τ  (формула 2)", size=9.5, color=MUTED)

    save(fig, "рис-2-phash")


def table_box(ax, x, y, w, h, title, rows, pk=None, idx=None):
    rounded(ax, x, y, w, h, fc=BOX, radius=0.06, drop=True)
    ax.add_patch(Rectangle((x, y + h - 0.38), w, 0.38, facecolor=NAVY, edgecolor=NAVY, zorder=4))
    label(ax, x + w / 2, y + h - 0.19, title, size=9.5, weight="bold", color="white")
    dy = 0.32
    cy = y + h - 0.55
    for row in rows:
        cy -= dy
        label(ax, x + 0.12, cy, row, size=8.2, ha="left", color=NAVY)
    if pk:
        label(ax, x + w - 0.12, y + h - 0.55 - dy, "PK", size=7.5, ha="right", color="#C0392B", weight="bold")
    if idx:
        label(ax, x + w - 0.12, y + 0.15, "IDX", size=7.5, ha="right", color=ACCENT, weight="bold")


def fig3():
    fig, ax = plt.subplots(figsize=(11.2, 5.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    table_box(ax, 0.4, 2.5, 3.0, 2.3, "document_images", [
        "id  ·  task_id",
        "seq  ·  phash64",
        "sha256  ·  width/height",
        "thumb_path",
    ], pk=True, idx=True)

    table_box(ax, 4.0, 2.5, 3.0, 2.3, "corpus_image_hash", [
        "id  ·  phash64",
        "source_document_id",
        "ocr_text",
        "indexed_at",
    ], pk=True, idx=True)

    table_box(ax, 7.6, 2.5, 3.0, 2.3, "document_image_match", [
        "id",
        "document_image_id  FK",
        "corpus_hash_id  FK",
        "hamming_distance",
        "match_via · S_text",
    ], pk=True)

    # SQLite stand-alone
    rounded(ax, 3.8, 0.55, 3.4, 1.15, fc="#F4F5F7", ec=MUTED, lw=1.2)
    label(ax, 5.5, 1.25, "corpus.db (SQLite)", weight="bold", size=10, color=MUTED)
    label(ax, 5.5, 0.85, "стенд без PostgreSQL", size=8.5, color=MUTED)

    ax.plot([1.9, 1.9, 5.5, 5.5], [2.5, 1.7, 1.7, 1.7], color=LINE, lw=1.2, zorder=3)
    ax.annotate("", xy=(5.5, 1.7), xytext=(1.9, 1.7),
                arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.2), zorder=4)

    ax.plot([5.5, 5.5], [2.5, 1.7], color=LINE, lw=1.2, zorder=3)
    ax.annotate("", xy=(5.5, 1.7), xytext=(5.5, 2.5),
                arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.2), zorder=4)

    # FK arrows between tables
    ax.annotate("", xy=(4.0, 3.5), xytext=(3.4, 3.5),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.1,
                                connectionstyle="arc3,rad=0"), zorder=4)
    ax.annotate("", xy=(7.6, 3.5), xytext=(7.0, 3.5),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.1), zorder=4)

    # Legend
    rounded(ax, 0.4, 4.85, 4.5, 0.45, fc="#FAFAFA", ec=MUTED, lw=0.9, drop=False)
    label(ax, 0.65, 5.12, "PK — первичный ключ", size=8.5, ha="left", color="#C0392B", weight="bold")
    label(ax, 2.65, 5.12, "IDX — индекс (phash64, task_id)", size=8.5, ha="left", color=ACCENT, weight="bold")
    label(ax, 5.1, 5.12, "FK — внешний ключ", size=8.5, ha="left", color=MUTED)

    save(fig, "рис-3-бд")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
