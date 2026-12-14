"""
Professional Report Generation Module (PDF, JSON, CSV).

Generates executive-ready PDF reports using ReportLab, structured JSON payloads,
and tabular CSV exports strictly honoring conditional output visibility rules.
"""

from __future__ import annotations

import base64
import csv
import io
import json
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _decode_data_uri_to_bytes(data_uri: str | None) -> bytes | None:
    if not data_uri or "," not in data_uri:
        return None
    try:
        _, b64 = data_uri.split(",", 1)
        return base64.b64decode(b64)
    except Exception:
        return None


def generate_json_report(analysis_record: Dict[str, Any]) -> bytes:
    """Serialize an analysis session into clean, indented JSON (excluding bulky inline previews)."""
    exportable = {
        "application": "NEXUS VISION AI – Intelligent Image Analysis System",
        "analysis_id": analysis_record.get("analysis_id"),
        "timestamp_utc": analysis_record.get("timestamp_utc"),
        "image_metadata": analysis_record.get("image_metadata"),
        "face_detector": analysis_record.get("face_detector"),
        "faces_detected": analysis_record.get("faces_detected"),
        "processing_time_ms": analysis_record.get("processing_time_ms"),
        "policy": analysis_record.get("policy"),
        "verified_nationality": analysis_record.get("verified_nationality"),
        "faces": [],
        "responsible_ai_notice": (
            "Nationality is sourced strictly from verified user or dataset metadata and is "
            "never inferred from facial appearance or skin tone. Age estimates are approximate "
            "and facial expression outputs reflect visible cues only."
        ),
    }
    for face in analysis_record.get("faces", []):
        clean_face = {k: v for k, v in face.items() if k != "face_crop_uri"}
        if "dress_colour" in clean_face and isinstance(clean_face["dress_colour"], dict):
            clean_face["dress_colour"] = {
                k: v for k, v in clean_face["dress_colour"].items() if k != "roi_preview_uri"
            }
        exportable["faces"].append(clean_face)

    return json.dumps(exportable, indent=2, ensure_ascii=False).encode("utf-8")


def generate_csv_report(analysis_record: Dict[str, Any]) -> bytes:
    """Export detected face results into a clean CSV spreadsheet honoring conditional fields."""
    output = io.StringIO()
    policy = analysis_record.get("policy", {})
    show_age = bool(policy.get("show_age", False))
    show_dress = bool(policy.get("show_dress_colour", False))

    headers = [
        "analysis_id",
        "timestamp_utc",
        "filename",
        "face_id",
        "detection_confidence",
        "nationality_label",
        "nationality_verification_source",
        "policy_code",
        "predicted_emotion",
        "emotion_confidence_pct",
    ]
    if show_age:
        headers.extend(["estimated_age_approx", "age_range", "age_top_bracket"])
    if show_dress:
        headers.extend(["dominant_dress_colour", "dress_colour_hex", "dress_colour_rgb", "pattern_summary"])

    writer = csv.DictWriter(output, fieldnames=headers)
    writer.writeheader()

    faces = analysis_record.get("faces", [])
    if not faces:
        row: Dict[str, Any] = {
            "analysis_id": analysis_record.get("analysis_id", ""),
            "timestamp_utc": analysis_record.get("timestamp_utc", ""),
            "filename": analysis_record.get("image_metadata", {}).get("filename", ""),
            "face_id": "NONE",
            "detection_confidence": 0.0,
            "nationality_label": analysis_record.get("verified_nationality", {}).get("display_label", ""),
            "nationality_verification_source": analysis_record.get("verified_nationality", {}).get("verification_source", ""),
            "policy_code": policy.get("policy_code", ""),
            "predicted_emotion": "N/A (No face detected)",
            "emotion_confidence_pct": "",
        }
        writer.writerow(row)
    else:
        for face in faces:
            nat = face.get("nationality", {})
            emo = face.get("emotion", {})
            row = {
                "analysis_id": analysis_record.get("analysis_id", ""),
                "timestamp_utc": analysis_record.get("timestamp_utc", ""),
                "filename": analysis_record.get("image_metadata", {}).get("filename", ""),
                "face_id": face.get("face_id", ""),
                "detection_confidence": face.get("detection_confidence", ""),
                "nationality_label": nat.get("display_label", ""),
                "nationality_verification_source": nat.get("verification_source", ""),
                "policy_code": face.get("policy_code", ""),
                "predicted_emotion": emo.get("predicted_emotion", ""),
                "emotion_confidence_pct": emo.get("confidence", ""),
            }
            if show_age and "age" in face:
                age = face["age"]
                row["estimated_age_approx"] = age.get("estimated_age", "")
                row["age_range"] = age.get("age_range", "")
                row["age_top_bracket"] = age.get("top_bracket", "")
            if show_dress and "dress_colour" in face:
                dress = face["dress_colour"]
                row["dominant_dress_colour"] = dress.get("dominant_color_name", "")
                row["dress_colour_hex"] = dress.get("hex", "")
                row["dress_colour_rgb"] = str(dress.get("rgb", ""))
                row["pattern_summary"] = dress.get("pattern_summary", "")
            writer.writerow(row)

    return output.getvalue().encode("utf-8")


def generate_pdf_report(analysis_record: Dict[str, Any]) -> bytes:
    """
    Generate a clean, branded PDF analysis report using ReportLab.
    Includes embedded annotated preview, conditional metrics, colour swatches,
    and Responsible AI disclosures.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"NEXUS VISION AI Report - {analysis_record.get('analysis_id', '')}",
        author="NEXUS VISION AI",
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#0B1120")
    purple = colors.HexColor("#6D28D9")
    cyan = colors.HexColor("#0891B2")
    slate = colors.HexColor("#475569")
    light_bg = colors.HexColor("#F1F5F9")
    border_col = colors.HexColor("#CBD5E1")

    title_style = ParagraphStyle(
        "NexusTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=colors.white,
        leading=22,
    )
    subtitle_style = ParagraphStyle(
        "NexusSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=colors.HexColor("#CBD5E1"),
        leading=13,
    )
    h2_style = ParagraphStyle(
        "NexusH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=navy,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "NexusBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=colors.HexColor("#1E293B"),
        leading=13.5,
    )
    small_muted = ParagraphStyle(
        "NexusMuted",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.2,
        textColor=slate,
        leading=11.5,
    )

    story: List[Any] = []

    # Header Banner Table
    header_table = Table(
        [
            [
                Paragraph("NEXUS VISION AI", title_style),
                Paragraph(
                    f"<b>Report ID:</b> {analysis_record.get('analysis_id', 'N/A')}<br/>"
                    f"<b>Generated (UTC):</b> {analysis_record.get('timestamp_utc', 'N/A')}",
                    ParagraphStyle("HdrRight", parent=subtitle_style, alignment=2),
                ),
            ],
            [
                Paragraph(
                    "Intelligent Image Analysis System — Conditional Computer Vision Report",
                    subtitle_style,
                ),
                Paragraph(
                    f"<b>Policy:</b> {analysis_record.get('policy', {}).get('policy_code', 'N/A')}",
                    ParagraphStyle("HdrRight2", parent=subtitle_style, alignment=2),
                ),
            ],
        ],
        colWidths=[112 * mm, 62 * mm],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), navy),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, 1), (-1, 1), 2.5, purple),
            ]
        )
    )
    story.append(header_table)
    story.append(Spacer(1, 8))

    # Session Metadata Summary
    img_meta = analysis_record.get("image_metadata", {})
    nat_meta = analysis_record.get("verified_nationality", {})
    policy = analysis_record.get("policy", {})

    story.append(Paragraph("1. Session Overview & Active Policy", h2_style))
    meta_rows = [
        ["Input Filename", str(img_meta.get("filename", "N/A")), "Dimensions", str(img_meta.get("dimensions", "N/A"))],
        ["File Size", str(img_meta.get("size_human", "N/A")), "Faces Detected", str(analysis_record.get("faces_detected", 0))],
        [
            nat_meta.get("field_heading", "Nationality"),
            str(nat_meta.get("display_label", "Nationality unknown")),
            "Verification Source",
            str(nat_meta.get("verification_source", "Not Provided")),
        ],
        [
            "Face Detector",
            str(analysis_record.get("face_detector", "OpenCV")),
            "Processing Time",
            f"{analysis_record.get('processing_time_ms', 0)} ms",
        ],
    ]
    meta_table = Table(meta_rows, colWidths=[34 * mm, 53 * mm, 36 * mm, 51 * mm])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), light_bg),
                ("BACKGROUND", (2, 0), (2, -1), light_bg),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 5))
    story.append(Paragraph(f"<b>Active Decision Rule:</b> {policy.get('policy_description', '')}", body_style))
    story.append(Spacer(1, 6))

    # Visual Preview (Annotated Image if present)
    annotated_bytes = _decode_data_uri_to_bytes(analysis_record.get("annotated_image_uri"))
    if annotated_bytes:
        story.append(Paragraph("2. Annotated Visual Inspection", h2_style))
        rl_img = RLImage(io.BytesIO(annotated_bytes))
        max_w, max_h = 150 * mm, 76 * mm
        iw, ih = rl_img.imageWidth, rl_img.imageHeight
        scale = min(max_w / max(1, iw), max_h / max(1, ih))
        rl_img.drawWidth = iw * scale
        rl_img.drawHeight = ih * scale
        img_box = Table([[rl_img]], colWidths=[174 * mm])
        img_box.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0F172A")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("BOX", (0, 0), (-1, -1), 1, cyan),
                ]
            )
        )
        story.append(img_box)
        story.append(Spacer(1, 8))

    # Per-Face Conditional Results
    story.append(Paragraph("3. Conditional Analysis Results", h2_style))
    faces = analysis_record.get("faces", [])
    if not faces:
        story.append(
            Paragraph(
                "No human faces were detected in the uploaded image. Verify lighting, resolution, and framing.",
                body_style,
            )
        )
    else:
        for face in faces:
            fid = face.get("face_id", 1)
            conf = face.get("detection_confidence", 0.0) * 100.0
            story.append(
                Paragraph(
                    f"<b>Face #{fid}</b> — Detection Confidence: {conf:.1f}% | Bounding Box: {face.get('bbox')}",
                    ParagraphStyle("FaceHdr", parent=body_style, textColor=purple, spaceBefore=4, spaceAfter=3),
                )
            )

            rows: List[List[Any]] = [["Attribute", "Result", "Details / Metadata"]]

            # Nationality (Always displayed with verification status)
            fnat = face.get("nationality", {})
            rows.append(
                [
                    fnat.get("field_heading", "Nationality"),
                    fnat.get("display_label", "Nationality unknown"),
                    f"Source: {fnat.get('verification_source', 'Not Provided')}",
                ]
            )

            # Age (Conditionally rendered ONLY if present per decision engine)
            if "age" in face:
                age = face["age"]
                rows.append(
                    [
                        "Estimated Age (Approx.)",
                        f"~{age.get('estimated_age')} years ({age.get('age_range')})",
                        f"Top Bracket: {age.get('top_bracket')} ({age.get('top_bracket_confidence')}%) | Certainty: {age.get('confidence_band')}",
                    ]
                )

            # Emotion (Always supported)
            emo = face.get("emotion", {})
            top3 = ", ".join(
                f"{p['label']} {p['percentage']}%" for p in emo.get("probabilities", [])[:3]
            )
            rows.append(
                [
                    "Apparent Expression",
                    f"{emo.get('predicted_emotion', 'N/A')} ({emo.get('confidence', 0)}%)",
                    f"Top Scores: {top3}",
                ]
            )

            # Dress Colour (Conditionally rendered ONLY if present per decision engine)
            swatch_row_idx = None
            swatch_color = None
            if "dress_colour" in face:
                dress = face["dress_colour"]
                swatch_row_idx = len(rows)
                try:
                    swatch_color = colors.HexColor(dress.get("hex", "#475569"))
                except Exception:
                    swatch_color = colors.HexColor("#475569")
                rgb_str = ", ".join(str(c) for c in dress.get("rgb", [0, 0, 0]))
                rows.append(
                    [
                        "Dress Colour",
                        f"{dress.get('dominant_color_name', 'N/A')} ({dress.get('hex', '')})",
                        f"RGB({rgb_str}) | {dress.get('pattern_summary', '')}",
                    ]
                )

            ftable = Table(rows, colWidths=[38 * mm, 52 * mm, 84 * mm])
            tstyle = [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
            if swatch_row_idx is not None and swatch_color is not None:
                tstyle.append(("LINEBEFORE", (1, swatch_row_idx), (1, swatch_row_idx), 5, swatch_color))
            ftable.setStyle(TableStyle(tstyle))
            story.append(ftable)
            story.append(Spacer(1, 6))

    # Responsible AI Footer
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.8, color=border_col))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "<b>Responsible AI & Privacy Disclosure:</b> Nationality is never predicted or inferred "
            "from facial appearance or skin tone; it reflects explicitly provided verified metadata only. "
            "Facial expression predictions estimate visible cues rather than internal emotional states. "
            "Age estimation is approximate and carries inherent uncertainty. Uploaded photographs are "
            "processed locally in memory and are not permanently retained without explicit user consent.",
            small_muted,
        )
    )

    doc.build(story)
    return buf.getvalue()
