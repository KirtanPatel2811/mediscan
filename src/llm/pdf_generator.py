"""
src/llm/pdf_generator.py
------------------------
Generates a clean, patient-friendly PDF report from MediScan output.

Input  : structured report dict + SummaryResult
Output : PDF file saved to data/processed/report.pdf

Run standalone:
    python -m src.llm.pdf_generator
"""

import sys
from pathlib import Path
from datetime import datetime
from dataclasses import asdict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    KeepTogether,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT


# ── Colour palette ────────────────────────────────────────────────────────────

C_BG = colors.HexColor("#0F1117")
C_SURFACE = colors.HexColor("#1A1D27")
C_ACCENT = colors.HexColor("#4FC3F7")
C_ACCENT2 = colors.HexColor("#7C83FD")
C_SUCCESS = colors.HexColor("#4CAF82")
C_WARNING = colors.HexColor("#F5A623")
C_DANGER = colors.HexColor("#F05A5A")
C_CRITICAL = colors.HexColor("#FF3B30")
C_TEXT = colors.HexColor("#1A1D27")
C_TEXT_LIGHT = colors.HexColor("#555870")
C_WHITE = colors.white
C_LIGHT_GREY = colors.HexColor("#F5F6FA")
C_BORDER = colors.HexColor("#DDE0EF")

PAGE_W, PAGE_H = A4
MARGIN = 1.8 * cm


# ── Flag helpers ──────────────────────────────────────────────────────────────


def flag_color(flag: str) -> colors.Color:
    if "CRITICAL" in flag:
        return C_CRITICAL
    if flag == "HIGH":
        return C_DANGER
    if flag == "LOW":
        return C_WARNING
    return C_SUCCESS


def flag_emoji(flag: str) -> str:
    if "CRITICAL" in flag:
        return "⚠ CRITICAL"
    if flag == "HIGH":
        return "▲ HIGH"
    if flag == "LOW":
        return "▼ LOW"
    return "✓ NORMAL"


def flag_bg(flag: str) -> colors.Color:
    if "CRITICAL" in flag:
        return colors.HexColor("#FFF0EE")
    if flag == "HIGH":
        return colors.HexColor("#FFF3F3")
    if flag == "LOW":
        return colors.HexColor("#FFFBF0")
    return colors.HexColor("#F0FAF5")


# ── Style builder ─────────────────────────────────────────────────────────────


def build_styles() -> dict:
    base = getSampleStyleSheet()

    styles = {
        "title": ParagraphStyle(
            "title",
            fontSize=26,
            fontName="Helvetica-Bold",
            textColor=C_TEXT,
            alignment=TA_CENTER,
            spaceAfter=4,
            leading=30,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            fontSize=11,
            fontName="Helvetica",
            textColor=C_TEXT_LIGHT,
            alignment=TA_CENTER,
            spaceAfter=2,
        ),
        "section_header": ParagraphStyle(
            "section_header",
            fontSize=10,
            fontName="Helvetica-Bold",
            textColor=C_WHITE,
            alignment=TA_LEFT,
            spaceAfter=0,
            spaceBefore=0,
            leftIndent=8,
            leading=14,
        ),
        "patient_label": ParagraphStyle(
            "patient_label",
            fontSize=8,
            fontName="Helvetica",
            textColor=C_TEXT_LIGHT,
            alignment=TA_LEFT,
            spaceAfter=1,
            leading=10,
        ),
        "patient_value": ParagraphStyle(
            "patient_value",
            fontSize=11,
            fontName="Helvetica-Bold",
            textColor=C_TEXT,
            alignment=TA_LEFT,
            spaceAfter=0,
            leading=14,
        ),
        "body": ParagraphStyle(
            "body",
            fontSize=10,
            fontName="Helvetica",
            textColor=C_TEXT,
            alignment=TA_LEFT,
            spaceAfter=4,
            leading=15,
        ),
        "body_muted": ParagraphStyle(
            "body_muted",
            fontSize=9,
            fontName="Helvetica",
            textColor=C_TEXT_LIGHT,
            alignment=TA_LEFT,
            spaceAfter=2,
            leading=13,
        ),
        "finding_title": ParagraphStyle(
            "finding_title",
            fontSize=11,
            fontName="Helvetica-Bold",
            textColor=C_TEXT,
            alignment=TA_LEFT,
            spaceAfter=2,
            leading=14,
        ),
        "finding_body": ParagraphStyle(
            "finding_body",
            fontSize=9,
            fontName="Helvetica",
            textColor=C_TEXT_LIGHT,
            alignment=TA_LEFT,
            spaceAfter=2,
            leading=13,
        ),
        "action": ParagraphStyle(
            "action",
            fontSize=9,
            fontName="Helvetica-Oblique",
            textColor=colors.HexColor("#2C7BE5"),
            alignment=TA_LEFT,
            spaceAfter=0,
            leading=13,
        ),
        "rec": ParagraphStyle(
            "rec",
            fontSize=10,
            fontName="Helvetica",
            textColor=C_TEXT,
            alignment=TA_LEFT,
            spaceAfter=3,
            leading=14,
            leftIndent=16,
        ),
        "disclaimer": ParagraphStyle(
            "disclaimer",
            fontSize=8,
            fontName="Helvetica",
            textColor=C_TEXT_LIGHT,
            alignment=TA_CENTER,
            spaceAfter=0,
            leading=12,
        ),
        "urgent": ParagraphStyle(
            "urgent",
            fontSize=10,
            fontName="Helvetica-Bold",
            textColor=C_CRITICAL,
            alignment=TA_LEFT,
            spaceAfter=0,
            leading=14,
        ),
    }
    return styles


# ── Section header block ──────────────────────────────────────────────────────


def section_header(text: str, styles: dict, color=None) -> list:
    bg = color or C_SURFACE
    tbl = Table(
        [[Paragraph(text, styles["section_header"])]], colWidths=[PAGE_W - 2 * MARGIN]
    )
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("ROUNDEDCORNERS", [6]),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    return [Spacer(1, 10), tbl, Spacer(1, 8)]


# ── Patient info block ────────────────────────────────────────────────────────


def patient_block(patient: dict, styles: dict) -> list:
    fields = [
        ("Patient Name", patient.get("name", "Unknown")),
        ("Gender", patient.get("gender", "Unknown").title()),
        ("Age", patient.get("age", "Unknown")),
        ("Test Date", patient.get("date", "Unknown")),
        ("Laboratory", patient.get("lab_name", "Unknown")),
        ("Generated", datetime.now().strftime("%d %b %Y, %I:%M %p")),
    ]

    # Build 2-column layout
    row1 = fields[:3]
    row2 = fields[3:]

    def make_cell(label, value):
        return [
            Paragraph(label.upper(), styles["patient_label"]),
            Paragraph(value, styles["patient_value"]),
        ]

    data = [
        [make_cell(r1[0], r1[1]), make_cell(r2[0], r2[1])] for r1, r2 in zip(row1, row2)
    ]

    # Flatten into table rows
    flat = []
    for r1, r2 in zip(row1, row2):
        flat.append(
            [
                Paragraph(r1[0].upper(), styles["patient_label"]),
                Paragraph(r1[1], styles["patient_value"]),
                Paragraph(r2[0].upper(), styles["patient_label"]),
                Paragraph(r2[1], styles["patient_value"]),
            ]
        )

    col_w = (PAGE_W - 2 * MARGIN) / 4
    tbl = Table(flat, colWidths=[col_w * 0.8, col_w * 1.2, col_w * 0.8, col_w * 1.2])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), C_LIGHT_GREY),
                ("GRID", (0, 0), (-1, -1), 0.3, C_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [C_WHITE, C_LIGHT_GREY]),
            ]
        )
    )
    return [tbl, Spacer(1, 6)]


# ── Stats summary bar ─────────────────────────────────────────────────────────


def stats_block(stats: dict, styles: dict) -> list:
    labels = [
        (str(stats["total"]), "TOTAL", C_TEXT),
        (str(stats["normal"]), "NORMAL", C_SUCCESS),
        (str(stats["low"] + stats["high"]), "ABNORMAL", C_WARNING),
        (str(stats["critical"]), "CRITICAL", C_CRITICAL),
    ]

    cells = []
    for num, label, color in labels:
        cell = Table(
            [
                [
                    Paragraph(
                        f'<font size="20" color="{color.hexval()}">'
                        f"<b>{num}</b></font>"
                    )
                ],
                [
                    Paragraph(
                        f'<font size="8" color="{C_TEXT_LIGHT.hexval()}">'
                        f"{label}</font>"
                    )
                ],
            ],
            colWidths=[(PAGE_W - 2 * MARGIN) / 4 - 4],
        )
        cell.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("BACKGROUND", (0, 0), (-1, -1), C_WHITE),
                    ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
                    ("TOPPADDING", (0, 0), (-1, -1), 10),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        cells.append(cell)

    row_tbl = Table([cells], colWidths=[(PAGE_W - 2 * MARGIN) / 4] * 4)
    row_tbl.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return [row_tbl, Spacer(1, 10)]


# ── Test results table ────────────────────────────────────────────────────────


def test_results_block(tests: list, styles: dict) -> list:
    elements = []
    from collections import defaultdict

    by_cat = defaultdict(list)
    for t in tests:
        by_cat[t["category"]].append(t)

    for cat, cat_tests in by_cat.items():
        # Category sub-header
        sub = Table(
            [
                [
                    Paragraph(
                        cat.upper(),
                        ParagraphStyle(
                            "cat",
                            fontSize=8,
                            fontName="Helvetica-Bold",
                            textColor=C_TEXT_LIGHT,
                        ),
                    )
                ]
            ],
            colWidths=[PAGE_W - 2 * MARGIN],
        )
        sub.setStyle(
            TableStyle(
                [
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.5, C_BORDER),
                ]
            )
        )
        elements.append(sub)
        elements.append(Spacer(1, 4))

        # Test rows
        header = [
            Paragraph("<b>TEST</b>", styles["body_muted"]),
            Paragraph("<b>RESULT</b>", styles["body_muted"]),
            Paragraph("<b>STATUS</b>", styles["body_muted"]),
            Paragraph("<b>REFERENCE RANGE</b>", styles["body_muted"]),
        ]
        rows = [header]
        colors_map = []

        for i, t in enumerate(cat_tests):
            flag = t["flag"]
            fc = flag_color(flag)
            fbg = flag_bg(flag)
            ref = (
                f"{t['ref_min']} – {t['ref_max']} {t['unit']}"
                if t["ref_min"] is not None
                else "—"
            )

            flag_p = Paragraph(
                f'<font color="{fc.hexval()}"><b>{flag_emoji(flag)}</b></font>',
                styles["body"],
            )
            rows.append(
                [
                    Paragraph(t["name"], styles["body"]),
                    Paragraph(f'<b>{t["value"]} {t["unit"]}</b>', styles["body"]),
                    flag_p,
                    Paragraph(ref, styles["body_muted"]),
                ]
            )
            colors_map.append((flag, i + 1))

        col_w = PAGE_W - 2 * MARGIN
        tbl = Table(
            rows, colWidths=[col_w * 0.35, col_w * 0.22, col_w * 0.2, col_w * 0.23]
        )
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), C_LIGHT_GREY),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, C_BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, C_LIGHT_GREY]),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, C_BORDER),
        ]
        # Highlight abnormal rows
        for flag, row_idx in colors_map:
            if flag != "NORMAL":
                style_cmds.append(
                    ("BACKGROUND", (0, row_idx), (-1, row_idx), flag_bg(flag))
                )
        tbl.setStyle(TableStyle(style_cmds))
        elements.append(KeepTogether([tbl, Spacer(1, 10)]))

    return elements


# ── AI Summary block ──────────────────────────────────────────────────────────


def summary_block(summary_dict: dict, styles: dict) -> list:
    elements = []

    # Overview
    elements.append(Paragraph(summary_dict.get("patient_summary", ""), styles["body"]))
    elements.append(Spacer(1, 8))

    # Findings
    findings = summary_dict.get("abnormal_findings", [])
    if findings:
        for f in findings:
            flag = f.get("flag", "")
            fc = flag_color(flag)
            border = flag_color(flag)

            inner = [
                Paragraph(
                    f'<font color="{fc.hexval()}">● </font><b>{f.get("test","")}</b>'
                    f' — {f.get("value","")}',
                    styles["finding_title"],
                ),
                Paragraph(f.get("plain_explanation", ""), styles["finding_body"]),
            ]
            if f.get("action"):
                inner.append(Paragraph(f'→ {f.get("action","")}', styles["action"]))

            cell_tbl = Table([[inner]], colWidths=[PAGE_W - 2 * MARGIN - 12])
            cell_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), flag_bg(flag)),
                        ("LINEBELOW", (0, 0), (-1, -1), 0, C_BORDER),
                        ("LEFTPADDING", (0, 0), (-1, -1), 12),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                        ("TOPPADDING", (0, 0), (-1, -1), 10),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                        ("LINEONSIDES", (0, 0), (0, -1), 3, fc),
                    ]
                )
            )
            elements.append(KeepTogether([cell_tbl, Spacer(1, 6)]))

    # What's good
    normal_sum = summary_dict.get("normal_summary", "")
    if normal_sum:
        good_tbl = Table(
            [
                [
                    Paragraph(
                        f'<font color="{C_SUCCESS.hexval()}">✓ </font>{normal_sum}',
                        styles["body"],
                    )
                ]
            ],
            colWidths=[PAGE_W - 2 * MARGIN],
        )
        good_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0FAF5")),
                    ("TOPPADDING", (0, 0), (-1, -1), 10),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                    ("LEFTPADDING", (0, 0), (-1, -1), 12),
                    ("LINEBEFORE", (0, 0), (0, -1), 3, C_SUCCESS),
                ]
            )
        )
        elements.append(good_tbl)
        elements.append(Spacer(1, 8))

    return elements


# ── Recommendations block ─────────────────────────────────────────────────────


def recommendations_block(recs: list, styles: dict) -> list:
    elements = []
    for i, rec in enumerate(recs, 1):
        elements.append(Paragraph(f"{i}.  {rec}", styles["rec"]))
    return elements


# ── Main PDF builder ──────────────────────────────────────────────────────────


def generate_pdf(
    report: dict,
    summary: object,
    output_path: str | Path = "data/processed/mediscan_report.pdf",
) -> Path:
    """
    Generate a patient-friendly PDF from structured report + AI summary.

    Args:
        report      : structured dict from src/nlp/ner.py
        summary     : SummaryResult from src/llm/summariser.py
        output_path : where to save the PDF

    Returns:
        Path to the generated PDF
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary_dict = asdict(summary) if not isinstance(summary, dict) else summary

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
    )

    styles = build_styles()
    elements = []

    # ── Header ────────────────────────────────────────────────────────────────
    elements.append(Spacer(1, 6))
    elements.append(Paragraph("🩺 MediScan", styles["title"]))
    elements.append(Paragraph("AI Medical Report Analyser", styles["subtitle"]))
    elements.append(
        Paragraph(
            "For informational purposes only · Not a medical diagnosis",
            styles["disclaimer"],
        )
    )
    elements.append(Spacer(1, 10))
    elements.append(
        HRFlowable(width="100%", thickness=1.5, color=C_ACCENT, spaceAfter=12)
    )

    # ── Patient info ──────────────────────────────────────────────────────────
    elements += section_header("PATIENT INFORMATION", styles, C_TEXT)
    elements += patient_block(report["patient"], styles)

    # ── Stats ──────────────────────────────────────────────────────────────────
    elements += section_header("REPORT SUMMARY", styles, C_TEXT)
    elements += stats_block(report["summary_stats"], styles)

    # ── Urgent banner ─────────────────────────────────────────────────────────
    if report.get("has_critical") and summary_dict.get("urgent_message"):
        urgent_tbl = Table(
            [
                [
                    Paragraph(
                        f'⚠  URGENT: {summary_dict["urgent_message"]}', styles["urgent"]
                    )
                ]
            ],
            colWidths=[PAGE_W - 2 * MARGIN],
        )
        urgent_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF0EE")),
                    ("LINEBEFORE", (0, 0), (0, -1), 4, C_CRITICAL),
                    ("TOPPADDING", (0, 0), (-1, -1), 12),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
                    ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ]
            )
        )
        elements.append(urgent_tbl)
        elements.append(Spacer(1, 10))

    # ── Test results ──────────────────────────────────────────────────────────
    elements += section_header("TEST RESULTS", styles, C_TEXT)
    elements += test_results_block(report["tests"], styles)

    # ── AI Summary ────────────────────────────────────────────────────────────
    elements += section_header(
        "AI SUMMARY — PLAIN ENGLISH EXPLANATION", styles, colors.HexColor("#1A2744")
    )
    elements += summary_block(summary_dict, styles)

    # ── Recommendations ───────────────────────────────────────────────────────
    recs = summary_dict.get("recommendations", [])
    if recs:
        elements += section_header(
            "RECOMMENDED NEXT STEPS", styles, colors.HexColor("#1A3030")
        )
        elements += recommendations_block(recs, styles)
        elements.append(Spacer(1, 10))

    # ── Footer ────────────────────────────────────────────────────────────────
    elements.append(Spacer(1, 16))
    elements.append(
        HRFlowable(width="100%", thickness=0.5, color=C_BORDER, spaceAfter=8)
    )
    elements.append(
        Paragraph(
            "This report was generated by MediScan and is for informational purposes only. "
            "It does not constitute medical advice or a diagnosis. "
            "Always consult a qualified healthcare professional before making any medical decisions.",
            styles["disclaimer"],
        )
    )
    elements.append(Spacer(1, 4))
    elements.append(
        Paragraph(
            f"Generated on {datetime.now().strftime('%d %b %Y at %I:%M %p')}  ·  "
            f"MediScan v1.0  ·  github.com/KirtanPatel2811/mediscan",
            styles["disclaimer"],
        )
    )

    doc.build(elements)
    print(f"  PDF saved → {output_path}")
    return output_path


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Sample data matching what our pipeline produces
    sample_report = {
        "patient": {
            "name": "Ketan Chavan",
            "gender": "male",
            "age": "29 Years",
            "date": "12-Aug-2011",
            "lab_name": "Crystal Data Inc.",
        },
        "tests": [
            {
                "name": "Haemoglobin",
                "value": 15.0,
                "unit": "g/dL",
                "flag": "NORMAL",
                "ref_min": 13.5,
                "ref_max": 17.5,
                "category": "CBC",
                "meaning": "",
            },
            {
                "name": "RBC Count",
                "value": 5.0,
                "unit": "million/µL",
                "flag": "NORMAL",
                "ref_min": 4.5,
                "ref_max": 6.1,
                "category": "CBC",
                "meaning": "",
            },
            {
                "name": "PCV",
                "value": 36.0,
                "unit": "%",
                "flag": "LOW",
                "ref_min": 40.0,
                "ref_max": 52.0,
                "category": "CBC",
                "meaning": "Low haematocrit — consistent with anaemia.",
            },
            {
                "name": "MCV",
                "value": 72.0,
                "unit": "fL",
                "flag": "LOW",
                "ref_min": 80.0,
                "ref_max": 100.0,
                "category": "CBC",
                "meaning": "Small red blood cells — often indicates iron deficiency anaemia.",
            },
            {
                "name": "MCH",
                "value": 30.0,
                "unit": "pg",
                "flag": "NORMAL",
                "ref_min": 27.0,
                "ref_max": 33.0,
                "category": "CBC",
                "meaning": "",
            },
            {
                "name": "MCHC",
                "value": 41.67,
                "unit": "%",
                "flag": "HIGH",
                "ref_min": 31.5,
                "ref_max": 36.0,
                "category": "CBC",
                "meaning": "High MCHC — may indicate hereditary spherocytosis.",
            },
            {
                "name": "RDW",
                "value": 10.0,
                "unit": "%",
                "flag": "LOW",
                "ref_min": 11.5,
                "ref_max": 14.5,
                "category": "CBC",
                "meaning": "Low RDW — uncommon, usually not clinically significant.",
            },
            {
                "name": "Total WBC Count",
                "value": 5500.0,
                "unit": "/cu.mm",
                "flag": "NORMAL",
                "ref_min": 4000.0,
                "ref_max": 11000.0,
                "category": "CBC",
                "meaning": "",
            },
            {
                "name": "Platelet Count",
                "value": 1550000.0,
                "unit": "/cu.mm",
                "flag": "CRITICAL HIGH",
                "ref_min": 150000.0,
                "ref_max": 450000.0,
                "category": "CBC",
                "meaning": "High platelet count — may indicate infection, inflammation.",
            },
            {
                "name": "Neutrophils",
                "value": 60.0,
                "unit": "%",
                "flag": "NORMAL",
                "ref_min": 40.0,
                "ref_max": 75.0,
                "category": "CBC - Differential",
                "meaning": "",
            },
            {
                "name": "Lymphocytes",
                "value": 30.0,
                "unit": "%",
                "flag": "NORMAL",
                "ref_min": 20.0,
                "ref_max": 45.0,
                "category": "CBC - Differential",
                "meaning": "",
            },
            {
                "name": "Eosinophils",
                "value": 5.0,
                "unit": "%",
                "flag": "NORMAL",
                "ref_min": 0.0,
                "ref_max": 6.0,
                "category": "CBC - Differential",
                "meaning": "",
            },
            {
                "name": "Monocytes",
                "value": 5.0,
                "unit": "%",
                "flag": "NORMAL",
                "ref_min": 0.0,
                "ref_max": 10.0,
                "category": "CBC - Differential",
                "meaning": "",
            },
            {
                "name": "Basophils",
                "value": 0.0,
                "unit": "%",
                "flag": "NORMAL",
                "ref_min": 0.0,
                "ref_max": 1.0,
                "category": "CBC - Differential",
                "meaning": "",
            },
        ],
        "summary_stats": {"total": 14, "normal": 9, "low": 3, "high": 1, "critical": 1},
        "categories_found": ["CBC", "CBC - Differential"],
        "has_critical": True,
    }

    sample_summary = {
        "patient_name": "Ketan Chavan",
        "report_date": "12-Aug-2011",
        "patient_summary": "Your blood report shows mostly normal results, but there are a few values that need your doctor's attention. Your platelet count is critically high and several red blood cell indicators suggest possible anaemia.",
        "abnormal_findings": [
            {
                "test": "Platelet Count",
                "value": "1550000.0 /cu.mm",
                "flag": "CRITICAL HIGH",
                "plain_explanation": "Your platelet count is much higher than normal. This can increase the risk of blood clots and needs immediate medical attention.",
                "action": "See a doctor as soon as possible. Do not delay.",
            },
            {
                "test": "PCV",
                "value": "36.0 %",
                "flag": "LOW",
                "plain_explanation": "Your PCV (packed cell volume) is slightly below the normal range for adult males. This suggests your blood may be carrying slightly less oxygen than ideal.",
                "action": "Ask your doctor about an iron panel and haemoglobin electrophoresis.",
            },
            {
                "test": "MCV",
                "value": "72.0 fL",
                "flag": "LOW",
                "plain_explanation": "Your red blood cells are smaller than normal. This pattern is commonly seen in iron deficiency.",
                "action": "Discuss iron supplementation with your doctor.",
            },
        ],
        "normal_summary": "Your haemoglobin, white blood cell count, and differential counts are all within normal range.",
        "recommendations": [
            "Consult a haematologist about the critically high platelet count.",
            "Get an iron panel test to investigate possible iron deficiency.",
            "Repeat the CBC in 4–6 weeks after starting any treatment.",
        ],
        "urgent_flag": True,
        "urgent_message": "Critically high platelet count detected. Please seek medical attention promptly.",
        "total_tests": 14,
        "abnormal_count": 5,
    }

    print("Generating sample PDF...")
    out = generate_pdf(sample_report, sample_summary)
    print(f"Done — open: {out}")
