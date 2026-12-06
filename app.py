import base64
import io
import os
from datetime import datetime

import requests
import streamlit as st
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# Noms et ordre issus de classes.json (M1)
NOMS = {
    "akiec": "Kératose actinique / carcinome intra-épithélial",
    "bcc": "Carcinome basocellulaire",
    "bkl": "Kératose bénigne",
    "df": "Dermatofibrome",
    "mel": "Mélanome",
    "nv": "Naevus mélanocytaire",
    "vasc": "Lésion vasculaire",
}
COULEUR_RISQUE = {"bénin": "#2E8B57", "précancéreux": "#D98E04", "malin": "#C8203C"}

st.set_page_config(page_title="Analyse de lésions cutanées", layout="wide")

st.markdown("""
<style>
.stApp { background:#F7F9FC; }
.block-container { padding-top:2rem; max-width:1400px; }
h1, h2, h3 { font-family:Cambria, Georgia, serif; color:#0F1F3F; }
h1 { font-weight:700; }
[data-testid="stSidebar"] { background:#E9EEF7; }
[data-testid="stFileUploader"] section {
    background:#fff; border:2px dashed #1E4FD8; border-radius:12px; }
[data-testid="stImage"] img { border-radius:10px; }
.stDownloadButton button {
    background:#C8203C; color:#fff; border:none; border-radius:8px;
    padding:0.6rem 1.4rem; font-weight:600; }
.stDownloadButton button:hover { background:#A31A30; color:#fff; }
.carte {
    background:#fff; border-radius:14px; padding:1.2rem 1.5rem;
    border-left:8px solid var(--c); margin-bottom:1rem;
    box-shadow:0 2px 8px rgba(15,31,63,.08); }
.carte .titre {
    font-family:Cambria, Georgia, serif; font-size:1.7rem;
    font-weight:700; color:#0F1F3F; margin-bottom:.4rem; }
.badge {
    display:inline-block; padding:.25rem .8rem; border-radius:999px;
    color:#fff; font-weight:700; font-size:.85rem; background:var(--c); }
.confiance { color:#64748B; margin-top:.5rem; }
.nomligne {
    display:flex; justify-content:space-between;
    color:#0F1F3F; font-size:.95rem; margin-top:.6rem; }
.fond { background:#E3E9F3; border-radius:999px; height:10px; }
.rempli { background:#1E4FD8; height:10px; border-radius:999px; }
</style>
""", unsafe_allow_html=True)


def carte_resultat(lesion, risque, confiance):
    c = COULEUR_RISQUE.get(risque, "#64748B")
    st.markdown(
        f'<div class="carte" style="--c:{c}">'
        f'<div class="titre">{lesion}</div>'
        f'<span class="badge">RISQUE {risque.upper()}</span>'
        f'<div class="confiance">Confiance du modèle : {confiance:.0%}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def barre(nom, p):
    st.markdown(
        f'<div class="nomligne"><span>{nom}</span><b>{p:.1%}</b></div>'
        f'<div class="fond"><div class="rempli" style="width:{p * 100:.1f}%"></div></div>',
        unsafe_allow_html=True,
    )


def creer_pdf(original, heat, res):
    """Fabrique le rapport PDF et renvoie son contenu."""
    tampon = io.BytesIO()
    c = canvas.Canvas(tampon, pagesize=A4)
    largeur, hauteur = A4

    c.setFont("Helvetica-Bold", 18)
    c.drawString(50, hauteur - 50, "Rapport d'analyse de lésion cutanée")
    c.setFont("Helvetica", 10)
    c.drawString(50, hauteur - 70, "Date : " + datetime.now().strftime("%d/%m/%Y %H:%M"))

    c.drawImage(ImageReader(original), 50, hauteur - 340, width=230, height=230,
                preserveAspectRatio=True)
    if heat is not None:
        c.drawImage(ImageReader(heat), 310, hauteur - 340, width=230, height=230,
                    preserveAspectRatio=True)
        c.drawString(310, hauteur - 355, "Heatmap Grad-CAM")
    c.drawString(50, hauteur - 355, "Image analysée")

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, hauteur - 395, "Résultat le plus probable : " + res["lesion"])
    c.drawString(50, hauteur - 415, "Niveau de risque : " + res["risque"].upper())
    if res["alerte_incertitude"]:
        c.setFont("Helvetica", 11)
        c.drawString(50, hauteur - 435, "Attention : confiance faible, résultat incertain.")

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, hauteur - 465, "Probabilités par classe :")
    c.setFont("Helvetica", 11)
    y = hauteur - 485
    for code, p in sorted(res["probabilites"].items(), key=lambda x: -x[1]):
        c.drawString(60, y, NOMS.get(code, code) + " : " + format(p, ".0%"))
        y -= 16

    c.setFont("Helvetica-Oblique", 10)
    c.drawString(50, 50, "Outil pédagogique, ne constitue pas un dispositif médical ni un diagnostic.")

    c.save()
    return tampon.getvalue()


st.title("Analyse de lésions cutanées")
st.warning("⚠️ Outil pédagogique, ne constitue pas un dispositif médical ni un diagnostic.")

fichier = st.file_uploader("Importer une image", type=["jpg", "jpeg", "png", "tif", "tiff"])

if fichier is not None:
    try:
        reponse = requests.post(
            f"{API_URL}/predict",
            files={"file": (fichier.name, fichier.getvalue(), fichier.type)},
            timeout=30,
        )
    except requests.exceptions.ConnectionError:
        st.error("API indisponible. Vérifiez qu'elle est lancée, puis réessayez.")
        st.stop()
    except requests.exceptions.Timeout:
        st.error("L'analyse prend trop de temps. Réessayez avec une autre image.")
        st.stop()

    if reponse.status_code != 200:
        try:
            message = reponse.json().get("detail", "Erreur inconnue.")
        except ValueError:
            message = "Erreur inconnue."
        st.error(f"Image refusée : {message}")
        st.stop()

    res = reponse.json()

    # 1) Résultat principal
    carte_resultat(res["lesion"], res["risque"], max(res["probabilites"].values()))

    # 2) Alerte d'incertitude
    if res["alerte_incertitude"]:
        st.warning("Confiance faible : le résultat est incertain.")

    # 3) Image, heatmap et image superposée
    original = Image.open(fichier).convert("RGB")
    heat = None

    if res["heatmap_base64"]:
        heat = Image.open(io.BytesIO(base64.b64decode(res["heatmap_base64"]))).convert("RGB")
        heat = heat.resize(original.size)

        transparence = st.slider("Transparence de la heatmap", 0, 100, 50) / 100
        superposee = Image.blend(original, heat, transparence)

        col1, col2, col3 = st.columns(3)
        col1.image(original, caption="Image importée", use_container_width=True)
        col2.image(heat, caption="Heatmap Grad-CAM", use_container_width=True)
        col3.image(superposee, caption="Image + heatmap", use_container_width=True)
    else:
        st.image(original, caption="Image importée", width=500)
        st.info("Heatmap pas encore disponible.")

    # 4) Les 7 probabilités
    st.subheader("Probabilités par classe")
    for code, p in sorted(res["probabilites"].items(), key=lambda x: -x[1]):
        barre(NOMS.get(code, code), float(p))

    # 5) Rapport PDF
    st.write("")
    pdf = creer_pdf(original, heat, res)
    st.download_button(
        "📄 Télécharger le rapport PDF",
        data=pdf,
        file_name="rapport_analyse.pdf",
        mime="application/pdf",
    )

with st.sidebar:
    st.header("Mode d'emploi")
    st.markdown(
        "1. Importez une image dermoscopique\n"
        "2. Lisez le résultat et le niveau de risque\n"
        "3. Réglez la transparence de la heatmap\n"
        "4. Téléchargez le rapport PDF"
    )
    st.markdown(
        "<div class='carte' style='--c:#C8203C'>Outil pédagogique : ne constitue "
        "pas un dispositif médical ni un diagnostic.</div>",
        unsafe_allow_html=True,
    )