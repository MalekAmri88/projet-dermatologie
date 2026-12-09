"""Rapport PDF côté serveur (ReportLab)."""
import base64
import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

RISK_COLORS = {"bénin": colors.HexColor("#2e9d4f"), "précancéreux": colors.HexColor("#e08a00"),
               "malin": colors.HexColor("#d63031")}
DISCLAIMER = ("Cet outil est une aide à la décision. Il ne remplace pas l'avis d'un médecin "
              "dermatologue. Tout résultat doit être confirmé par un professionnel de santé.")


def _rl_image(pil_img, width_cm):
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    w, h = pil_img.size
    return RLImage(buf, width=width_cm * cm, height=width_cm * cm * h / w)


def build_pdf(img, result: dict, classes: list[dict]) -> bytes:
    from PIL import Image
    st = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Rapport d'analyse dermatologique")
    risk_color = RISK_COLORS.get(result["risk"], colors.black)
    story = [
        Paragraph("Rapport d'analyse dermatologique", st["Title"]),
        Paragraph(f"Date : {datetime.now():%d/%m/%Y %H:%M}", st["Normal"]),
        Spacer(1, 0.5 * cm),
        Paragraph(f"<b>Prédiction :</b> {result['label']} ({result['class_code']})", st["Heading3"]),
        Paragraph(f"<b>Niveau de risque :</b> <font color='{risk_color.hexval().replace('0x', '#')}'>"
                  f"{result['risk'].upper()}</font>", st["Normal"]),
        Paragraph(f"<b>Confiance :</b> {result['confidence'] * 100:.1f} %", st["Normal"]),
    ]
    if result["uncertain"]:
        story.append(Paragraph("<font color='#d63031'><b>Attention : résultat incertain</b> "
                               "(confiance inférieure à 60 %). Avis médical indispensable.</font>", st["Normal"]))
    for w in result.get("quality_warnings", []):
        story.append(Paragraph(f"<font color='#e08a00'><b>Qualité de l'image :</b> {w['message']}</font>", st["Normal"]))
    story.append(Spacer(1, 0.4 * cm))

    heat = Image.open(io.BytesIO(base64.b64decode(result["heatmap"])))
    pics = Table([[_rl_image(img, 7.5), _rl_image(heat, 7.5)],
                  ["Image analysée", "Zone ayant guidé la décision (Grad-CAM)"]], colWidths=[8.5 * cm, 8.5 * cm])
    pics.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("FONTSIZE", (0, 1), (-1, 1), 9)]))
    story += [pics, Spacer(1, 0.5 * cm), Paragraph("Probabilités par classe", st["Heading3"])]

    rows = [["Classe", "Risque", "Probabilité"]]
    for c in classes:
        rows.append([c["label"], c["risk"], f"{result['probabilities'][c['code']] * 100:.1f} %"])
    t = Table(rows, colWidths=[9 * cm, 4 * cm, 4 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d2b3a")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f9")])]))
    story += [t, Spacer(1, 0.6 * cm), Paragraph(f"<i>{DISCLAIMER}</i>", st["Normal"])]
    doc.build(story)
    return buf.getvalue()