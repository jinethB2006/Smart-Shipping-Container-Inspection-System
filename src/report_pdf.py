"""Generate structured Markdown and ReportLab PDF inspection reports."""

from io import BytesIO
from pathlib import Path


def report_to_markdown(report: dict) -> str:
    meta = report["metadata"]
    c = report["container"]
    cov = report["coverage"]
    s = report["summary"]

    lines = [
        "# Shipping Container Inspection Report",
        "",
        f"- **Inspection ID:** `{meta['inspection_id']}`",
        f"- **Timestamp:** {meta['timestamp_utc']}",
        f"- **Input Type:** {meta['input_type']} ({', '.join(meta['input_files'])})",
        f"- **Model / Threshold:** `{meta['model_weights']}` (`conf >= {meta['conf_threshold']}`)",
        "",
        "## 1. ISO 6346 Container Details",
        f"- **Container ID:** `{c['id'] or 'UNREADABLE'}` (**{c['status']}**)",
        f"- **Owner Code / Name:** `{c['owner_code']}` — {c['owner_name']}",
        f"- **Equipment Category:** `{c['category_code']}` ({c['category_desc']})",
        f"- **Serial Number:** `{c['serial_number']}`",
        f"- **Check Digit:** `{c['check_digit']}` (Valid: `{c['check_digit_passed']}`)",
        f"- **Size / Type Code:** `{c['size_type_code']}` ({c['size_type_desc']})",
        f"- **OCR Backend:** `{c['backend']}`",
        "",
        "## 2. Side Coverage",
        f"- **Inspected:** {', '.join(cov['inspected_sides'])}",
        f"- **Not Inspected:** {', '.join(cov['not_inspected_sides'])}",
        "",
        "## 3. Damage Summary",
        f"- **Overall Severity Estimate:** **{s['overall_severity']}**",
        f"- **Human Review Recommended:** {'Yes' if s['requires_human_review'] else 'No'}",
        f"- **Total Findings:** {s['total_findings']} "
        f"(Dent: {s['counts_by_class']['dent']}, Hole: {s['counts_by_class']['hole']}, Rust: {s['counts_by_class']['rust']})",
        "",
        "## 4. Detailed Findings",
    ]

    if not report["findings"]:
        lines.append("No visible surface defects detected above the confidence threshold.")
    else:
        lines.extend([
            "| ID | Class | Side | Source | Conf | Area % | Severity |",
            "|---|---|---|---|---:|---:|---|",
        ])
        for f in report["findings"]:
            lines.append(
                f"| {f['finding_id']} | {f['class_name']} | {f['side']} | {f['source']} | "
                f"{f['confidence']:.2f} | {f['area_percent']:.2f}% | {f['severity_label']} |"
            )

    lines.extend(["", "## 5. Limitations & Disclaimer"])
    for lim in report["limitations"]:
        lines.append(f"- {lim}")

    return "\n".join(lines) + "\n"


def generate_pdf_bytes(report: dict) -> bytes:
    """Render a clean PDF inspection report using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as RLImage, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    styles = getSampleStyleSheet()
    cell_style = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=8.5, leading=10.5)
    story = []

    meta = report["metadata"]
    c = report["container"]
    cov = report["coverage"]
    s = report["summary"]

    story.append(Paragraph("<b>Shipping Container Inspection Report</b>", styles["Title"]))
    story.append(Paragraph(
        f"Inspection ID: <b>{meta['inspection_id']}</b> | Date: {meta['timestamp_utc']}<br/>"
        f"Input: {meta['input_type']} ({', '.join(meta['input_files'])}) | Model: {meta['model_weights']} (conf &ge; {meta['conf_threshold']})",
        styles["Normal"],
    ))
    story.append(Spacer(1, 0.35 * cm))

    # Section 1: Container ISO Details
    story.append(Paragraph("<b>1. ISO 6346 Container Details</b>", styles["Heading2"]))
    id_display = f"{c['id']} (VALID)" if c["status"] == "VALID" else f"UNREADABLE (raw: {c['best_raw'] or 'none'})"
    iso_rows = [
        [Paragraph("Container Number", cell_style), Paragraph(id_display, cell_style), Paragraph("Size / Type", cell_style), Paragraph(f"{c['size_type_code']} ({c['size_type_desc']})", cell_style)],
        [Paragraph("Owner Code", cell_style), Paragraph(f"{c['owner_code']} — {c['owner_name']}", cell_style), Paragraph("Category", cell_style), Paragraph(f"{c['category_code']} ({c['category_desc']})", cell_style)],
        [Paragraph("Serial Number", cell_style), Paragraph(str(c["serial_number"]), cell_style), Paragraph("Check Digit", cell_style), Paragraph(f"{c['check_digit']} (Passed: {c['check_digit_passed']})", cell_style)],
    ]
    iso_table = Table(iso_rows, colWidths=[3.3 * cm, 5.7 * cm, 3.0 * cm, 6.0 * cm])
    iso_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F8")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F0F4F8")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(iso_table)
    story.append(Spacer(1, 0.35 * cm))

    # Section 2: Coverage & Summary
    story.append(Paragraph("<b>2. Coverage & Damage Summary</b>", styles["Heading2"]))
    counts = s["counts_by_class"]
    sum_rows = [
        ["Sides Inspected", ", ".join(cov["inspected_sides"])],
        ["Sides Not Inspected", ", ".join(cov["not_inspected_sides"])],
        ["Defect Counts", f"Dent: {counts['dent']}   |   Hole: {counts['hole']}   |   Rust: {counts['rust']}   (Total: {s['total_findings']})"],
        ["Overall Severity", f"{s['overall_severity']}   (Human Review Recommended: {'Yes' if s['requires_human_review'] else 'No'})"],
    ]
    sum_table = Table(sum_rows, colWidths=[4.2 * cm, 13.8 * cm])
    sum_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F4F8")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(sum_table)
    story.append(Spacer(1, 0.35 * cm))

    # Section 3: Detailed Findings
    story.append(Paragraph("<b>3. Detailed Findings</b>", styles["Heading2"]))
    if not report["findings"]:
        story.append(Paragraph("No visible defects detected above the confidence threshold.", styles["Normal"]))
    else:
        f_rows = [["ID", "Class", "Side", "Source", "Conf", "Area %", "Severity"]]
        for f in report["findings"][:30]:
            f_rows.append([
                f["finding_id"], f["class_name"], f["side"], f["source"][:26],
                f"{f['confidence']:.2f}", f"{f['area_percent']:.2f}%", f["severity_label"],
            ])
        f_table = Table(f_rows, colWidths=[1.6 * cm, 1.8 * cm, 2.7 * cm, 5.5 * cm, 1.8 * cm, 2.0 * cm, 2.6 * cm])
        f_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(f_table)
    story.append(Spacer(1, 0.35 * cm))

    # Section 4: Annotated Evidence Images
    story.append(Paragraph("<b>4. Annotated Evidence Images</b>", styles["Heading2"]))
    for ev in report["evidence_images"][:6]:
        img_path = Path(ev["path"])
        if img_path.exists():
            story.append(KeepTogether([
                Paragraph(f"{ev['label']} — {ev['detections']} detection(s)", styles["Normal"]),
                RLImage(str(img_path), width=13 * cm, height=8 * cm, kind="proportional"),
                Spacer(1, 0.25 * cm),
            ]))

    # Section 5: Limitations
    story.append(Paragraph("<b>5. Limitations & Disclaimer</b>", styles["Heading2"]))
    for lim in report["limitations"]:
        story.append(Paragraph(f"&bull; {lim}", styles["Normal"]))

    doc.build(story)
    return buf.getvalue()
