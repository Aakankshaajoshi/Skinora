"""One- to two-page PDF report for one check-in."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

BRAND, INK, MUTED, LINE = colors.HexColor("#2b1f66"), colors.HexColor("#1e1838"), colors.HexColor("#5e5876"), colors.HexColor("#dedce7")
ALERT = {"emergency": "#8f2414", "urgent": "#8f2414", "priority": "#8a4b12", "clinic": "#6b5a12", "routine": "#1f6b45"}


def _fonts() -> tuple[str, str]:
    """DejaVu covers names in most scripts; fall back to Helvetica when it is not installed."""
    for d in (Path("/usr/share/fonts/truetype/dejavu"), Path("C:/Windows/Fonts"), Path("/Library/Fonts")):
        for r, b in (("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"), ("arial.ttf", "arialbd.ttf"), ("Arial.ttf", "Arial Bold.ttf")):
            if (d / r).exists() and (d / b).exists():
                if "SkBody" not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont("SkBody", str(d / r)))
                    pdfmetrics.registerFont(TTFont("SkBold", str(d / b)))
                return "SkBody", "SkBold"
    return "Helvetica", "Helvetica-Bold"


def build(result: dict, name: str, when: str, images: dict[str, str] | None = None, reviews: list[dict] | None = None) -> bytes:
    body, bold = _fonts()
    p = ParagraphStyle("p", fontName=body, fontSize=9.5, leading=13.5, textColor=INK)
    small = ParagraphStyle("s", parent=p, fontSize=8, leading=11, textColor=MUTED)
    h1 = ParagraphStyle("h1", parent=p, fontName=bold, fontSize=20, leading=24, textColor=BRAND)
    h2 = ParagraphStyle("h2", parent=p, fontName=bold, fontSize=12, leading=16, spaceBefore=9, spaceAfter=3, textColor=BRAND)

    def P(t, s=p):
        return Paragraph(escape(str(t)), s)

    def bullets(items):
        return [Paragraph("•&nbsp;&nbsp;" + escape(i), ParagraphStyle("b", parent=p, leftIndent=11, firstLineIndent=-11)) for i in items]

    plan, photo, a = result["plan"], result.get("photo"), result["answers"]
    s = [P("SKINORA skin check-in", h1), P(f"{name or 'User'} · {when}", small), Spacer(1, 5)]
    t = plan["triage"]
    box = Table([[[P(t["title"], ParagraphStyle("t", parent=p, fontName=bold, fontSize=12, leading=16, textColor=colors.HexColor(ALERT[t["level"]]))), P(t["action"])] + bullets(t["reasons"])]], colWidths=[174 * mm])
    box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1, colors.HexColor(ALERT[t["level"]])), ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    s.append(box)
    s += [P("Your answers", h2), P(f"Skin type: {a['skin_type']}. Age range: {a['age_range']}. Reacts easily: {a['sensitivity'].lower()}. Concern level: {a['concern_score']} of 5. Tracking: {', '.join(a['concerns']) or 'nothing selected'}.")]
    if photo:
        s.append(P("Photo analysis", h2))
        rows = [["Photo quality", photo["quality"]["quality"]]]
        c, ac, le = photo.get("conditions"), photo.get("acne"), photo.get("lesions")
        if c:
            tops = ", ".join(f"{x['name']} {x['probability']:.0%}" for x in c["top"])
            rows.append(["Closest patterns", ("" if c["confident"] else "No confident match. Nearest: ") + tops])
        if ac:
            rows.append(["Acne grade", f"{ac['grade'].replace('_', ' ').capitalize()} ({ac['confidence']:.0%} confidence" + (")" if ac["confident"] else ", low)")])
        if le:
            rows.append(["Spots detected", str(le["count"])])
        for x in photo.get("attributes", []):
            rows.append([x["name"], f"{x['percentile']}th percentile of the reference photos".replace("1th", "1st").replace("2th", "2nd").replace("3th", "3rd").replace("11st", "11th").replace("12nd", "12th").replace("13rd", "13th")])
        tb = Table([[P(k, ParagraphStyle("k", parent=p, fontName=bold)), P(v)] for k, v in rows], colWidths=[42 * mm, 132 * mm])
        tb.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        s.append(tb)
        cells = []
        for key, cap in (("view", "Analysed area"), ("condition_heatmap", "What the condition model looked at"), ("lesions", "Detected spots")):
            if images and key in images:
                im = Image(io.BytesIO(base64.b64decode(images[key].split(",", 1)[1])))
                k = min(54 * mm / im.imageWidth, 54 * mm / im.imageHeight)
                im.drawWidth, im.drawHeight = im.imageWidth * k, im.imageHeight * k
                cells.append([im, P(cap, small)])
        if cells:
            s += [Spacer(1, 6), Table([cells], colWidths=[58 * mm] * len(cells), hAlign="LEFT", style=[("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")])]
    ci = plan.get("condition_info")
    if ci:
        s.append(KeepTogether([P("About the closest match", h2), P(ci["about"])] + bullets(ci["care"])))
        s.append(KeepTogether([P("What to avoid", h2)] + bullets(ci["avoid"])))
    if reviews:
        s.append(KeepTogether([P("Second opinions", h2)] + bullets([f"{x['reviewer']} ({x['role']}, identity not checked by SKINORA): {x['condition_name']}. {x['level_name']}." + (f" {x['note']}" if x["note"] else "") for x in reviews])))
    r = plan["routine"]
    s.append(KeepTogether([P("Morning", h2)] + bullets(r["morning"])))
    s.append(KeepTogether([P("Evening", h2)] + bullets(r["evening"])))
    s.append(KeepTogether([P("Notes for you", h2)] + bullets([f"{n['name']}: {n['reason']}" for n in plan["recommendations"]])))
    for k in ("conventional", "ayurvedic", "homeopathic"):
        x = plan["approaches"][k]
        s.append(KeepTogether([P(x["title"], h2)] + bullets(x["items"]) + [P(x["note"], small)]))
    s += [Spacer(1, 8), P("Sources: " + " ".join(plan["sources"]), small), Spacer(1, 4), P(plan["disclaimer"], small)]

    def foot(c, d):
        c.setFont(body, 7.5)
        c.setFillColor(MUTED)
        c.drawString(18 * mm, 10 * mm, "Educational use only. Not a diagnosis.")
        c.drawRightString(192 * mm, 10 * mm, f"Page {d.page}")

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm, title="SKINORA check-in", author="SKINORA").build(s, onFirstPage=foot, onLaterPages=foot)
    return buf.getvalue()
