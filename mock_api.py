import base64
import io
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageDraw, ImageFilter, ImageOps

app = FastAPI(title="Mock API - dermatologie")

NOMS = {
    "akiec": "Kératose actinique / carcinome intra-épithélial",
    "bcc": "Carcinome basocellulaire",
    "bkl": "Kératose bénigne",
    "df": "Dermatofibrome",
    "mel": "Mélanome",
    "nv": "Naevus mélanocytaire",
    "vasc": "Lésion vasculaire",
}
RISQUES = {
    "akiec": "précancéreux",
    "bcc": "malin",
    "bkl": "bénin",
    "df": "bénin",
    "mel": "malin",
    "nv": "bénin",
    "vasc": "bénin",
}

# Scénarios de test : le nom du fichier envoyé choisit le cas.
# Exemple : "test_benin.jpg", "test_malin.jpg", "test_incertain.jpg", "test_seuil.jpg"
SCENARIOS = {
    "benin": {
        "classe": "nv",
        "probabilites": {"nv": 0.88, "bkl": 0.06, "mel": 0.03, "df": 0.01,
                         "bcc": 0.01, "akiec": 0.01, "vasc": 0.00},
    },
    "precancereux": {
        "classe": "akiec",
        "probabilites": {"akiec": 0.74, "bkl": 0.12, "bcc": 0.08, "nv": 0.03,
                         "mel": 0.02, "df": 0.01, "vasc": 0.00},
    },
    "malin": {
        "classe": "mel",
        "probabilites": {"mel": 0.81, "nv": 0.10, "bkl": 0.05, "bcc": 0.02,
                         "akiec": 0.01, "vasc": 0.01, "df": 0.00},
    },
    "incertain": {
        "classe": "nv",
        "probabilites": {"nv": 0.42, "bkl": 0.30, "mel": 0.09, "bcc": 0.08,
                         "akiec": 0.06, "df": 0.03, "vasc": 0.02},
    },
    # Seuil mel : "mel" est annoncé (proba >= 0,1) alors que "nv" est plus probable
    "seuil": {
        "classe": "mel",
        "probabilites": {"nv": 0.60, "mel": 0.20, "bkl": 0.10, "bcc": 0.05,
                         "akiec": 0.03, "df": 0.01, "vasc": 0.01},
    },
}


def fausse_heatmap(image):
    """Fabrique une fausse heatmap : une tache rouge au centre."""
    w, h = image.size
    masque = Image.new("L", (w, h), 0)
    dessin = ImageDraw.Draw(masque)
    dessin.ellipse((w * 0.3, h * 0.3, w * 0.7, h * 0.7), fill=255)
    masque = masque.filter(ImageFilter.GaussianBlur(max(1, min(w, h) // 8)))
    heat = ImageOps.colorize(masque, black="blue", white="red")
    tampon = io.BytesIO()
    heat.save(tampon, format="PNG")
    return base64.b64encode(tampon.getvalue()).decode()


def choisir_scenario(nom_fichier):
    nom = (nom_fichier or "").lower()
    for cle in SCENARIOS:
        if cle in nom:
            return SCENARIOS[cle]
    return SCENARIOS["malin"]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    debut = time.time()

    if file.content_type not in ("image/jpeg", "image/png", "image/tiff"):
        raise HTTPException(status_code=400, detail="Format refusé : utilisez JPG, PNG ou TIFF.")

    contenu = await file.read()
    try:
        image = Image.open(io.BytesIO(contenu)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Image illisible ou corrompue.")

    cas = choisir_scenario(file.filename)
    classe = cas["classe"]
    probas = cas["probabilites"]

    return {
        "lesion": NOMS[classe],
        "classe": classe,
        "probabilites": probas,
        "risque": RISQUES[classe],
        "alerte_incertitude": max(probas.values()) < 0.6,
        "heatmap_base64": fausse_heatmap(image),
        "temps_secondes": round(time.time() - debut, 3),
    }
