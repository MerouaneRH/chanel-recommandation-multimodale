"""Shared data, formatting helpers and styles for the PDF report (scripts/build_report.py)."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

OUT = ROOT / "reports" / "rapport_projet_chanel.pdf"
FIG = ROOT / "reports" / "figures"
FONT_DIR = Path("/System/Library/Fonts/Supplemental")

# ----------------------------------------------------------------------------- data
V = json.loads((ROOT / "artifacts/metrics/visual.json").read_text())
T = json.loads((ROOT / "artifacts/metrics/text.json").read_text())
F = json.loads((ROOT / "artifacts/metrics/fusion.json").read_text())
I = json.loads((ROOT / "artifacts/metrics/improvements.json").read_text())
H = json.loads((ROOT / "artifacts/vision/resnet50_ft_history.json").read_text())
P = pd.read_parquet(ROOT / "data/processed/products.parquet")
VM, TM, FC, TF = V["methods"], T["methods"], F["combined"], F["text_fusion"]
C1, C2 = "category1_code", "category2_code"


def fr(x: float, d: int = 3) -> str:
    """French decimal format."""
    return f"{x:.{d}f}".replace(".", ",")


def pct(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}".replace(".", ",") + " %"


def n(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def vp(m, lab=C1, key="precision@k"):
    return VM[m][lab][key]


def tp(m, v="text_enriched", lab=C1, key="precision@k"):
    x = TM[f"{m}|{v}"][lab]
    return x[key] if not isinstance(key, tuple) else x[key[0]][key[1]]


# ----------------------------------------------------------------------------- styles
for name, file in [("Arial", "Arial.ttf"), ("Arial-Bold", "Arial Bold.ttf"),
                   ("Arial-Italic", "Arial Italic.ttf"), ("Arial-BoldItalic", "Arial Bold Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic",
                              boldItalic="Arial-BoldItalic")

INK, INK2, MUTED, RULE, ACCENT = (colors.HexColor(c) for c in ("#111111", "#4a4946", "#7d7b75", "#d9d7cf", "#8a6d3b"))
BODY = ParagraphStyle("body", fontName="Arial", fontSize=10.2, leading=14.6, textColor=INK,
                      alignment=TA_JUSTIFY, spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.2, leading=10.6, textColor=INK2, alignment=0)
CAP = ParagraphStyle("cap", parent=SMALL, fontName="Arial-Italic", alignment=TA_CENTER, spaceBefore=2, spaceAfter=9)
H1 = ParagraphStyle("h1", fontName="Arial-Bold", fontSize=13.5, leading=17, textColor=INK, spaceBefore=12, spaceAfter=6,
                    keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="Arial-Bold", fontSize=10.6, leading=14, textColor=INK2, spaceBefore=8, spaceAfter=3,
                    keepWithNext=1)
TITLE = ParagraphStyle("title", fontName="Arial-Bold", fontSize=20, leading=24, textColor=INK, alignment=TA_CENTER)
SUB = ParagraphStyle("sub", fontName="Arial", fontSize=11, leading=15, textColor=INK2, alignment=TA_CENTER)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
CELL = ParagraphStyle("cell", fontName="Arial", fontSize=8, leading=10, textColor=INK)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Arial-Bold")


def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def figure(name: str, width_cm: float, caption: str):
    path = FIG / name
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    width = width_cm * cm
    img = Image(str(path), width=width, height=width * h / w)
    return KeepTogether([img, Paragraph(caption, CAP)])


def table(rows, widths, header_rows=1, align_right_from=1, highlight_rows=()):
    data = [[Paragraph(str(c), CELLB if i < header_rows else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=header_rows, hAlign="CENTER")
    style = [("LINEABOVE", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, INK),
             ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    for r in highlight_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f3efe6")))
    t.setStyle(TableStyle(style))
    return t


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Arial", 7.5)
    canvas.setFillColor(MUTED)
    if doc.page > 1:
        canvas.drawString(2 * cm, A4[1] - 1.2 * cm, "Système multimodal de recommandation de produits Chanel — M2 Big Data")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.restoreState()


