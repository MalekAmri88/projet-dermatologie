"""
robustesse_modele.py : test de robustesse de TON modèle, avec les dégradations de M1 (copiées de son notebook
m1-s3-robustesse, mêmes paramètres, même graine). Évalué sur la VALIDATION (jamais sur le test).

  python robustesse_modele.py                      # modèle final : export/ (config.json + modele_final.pth)
  python robustesse_modele.py --essai e10_robust   # un autre essai : runs/e10_robust/best.pth
  python robustesse_modele.py --baseline-csv robustesse_resultats.csv   # + comparaison avec la baseline de M1

Deux jeux d'images :
  val    : toute la validation (1 532 images) = le résultat pour TON modèle
  propre : les 471 images de val_propre.csv = EXACTEMENT les mêmes images que M1 (comparaison avec sa baseline)
Écrit dans figures/robustesse/<nom>/ : tableaux CSV (sans seuil / avec seuil), graphiques, probabilités.
"""
import os, sys, json, time, argparse
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import numpy as np
import pandas as pd
import cv2
import torch
import timm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

from common import creer_modele, choisir_appareil, appliquer_seuil, DOSSIERS, DATA

HERE = os.path.dirname(os.path.abspath(__file__))

# ======================================================================================================
# Dégradations de M1 : copiées de son notebook (cellules 1 et 3), aucun paramètre modifié
# ======================================================================================================
rng = np.random.default_rng(0)

def flou(img):        return cv2.GaussianBlur(img, (0, 0), sigmaX=3)
def sombre(img):      return np.clip(img.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
def trop_clair(img):  return (255 * (img / 255.0) ** 0.6).astype(np.uint8)   # éclaircit sans brûler la peau
def bruit(img):       return np.clip(img + rng.normal(0, 20, img.shape), 0, 255).astype(np.uint8)

def jpeg(img, qualite=10):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, qualite])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

def poils(img, n=25):
    """Ajoute n poils synthétiques : courbes fines et sombres."""
    out = img.copy(); h, w = out.shape[:2]
    for _ in range(n):
        x0, y0 = rng.integers(0, w), rng.integers(0, h)
        ang = rng.uniform(0, np.pi); long = rng.integers(h // 3, h)
        courbe = rng.uniform(-0.3, 0.3)
        pts = [(int(x0 + t * long * np.cos(ang + courbe * t)), int(y0 + t * long * np.sin(ang + courbe * t)))
               for t in np.linspace(0, 1, 12)]
        v = int(rng.integers(15, 60)); couleur = (v, int(v * 0.8), int(v * 0.65))   # brun-gris foncé
        cv2.polylines(out, [np.array(pts, np.int32)], False, couleur, int(rng.integers(1, 3)), cv2.LINE_AA)
    return out

_LINES = {}
def line_kernels(length=25, n_angles=12):
    if (length, n_angles) not in _LINES:
        ks = []
        for a in np.arange(0, 180, 180 / n_angles):
            k = np.zeros((length, length), np.uint8); c = length // 2
            dx, dy = np.cos(np.deg2rad(a)) * c, np.sin(np.deg2rad(a)) * c
            cv2.line(k, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1, 1)
            ks.append(k)
        _LINES[(length, n_angles)] = ks
    return _LINES[(length, n_angles)]

def hair_mask(img, kernel=17, thresh=20, line_len=25, min_len=70):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    _, m = cv2.threshold(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k), thresh, 255, cv2.THRESH_BINARY)
    lines = np.zeros_like(m)
    for lk in line_kernels(line_len):
        lines = np.maximum(lines, cv2.morphologyEx(m, cv2.MORPH_OPEN, lk))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lines, 8)
    keep = np.zeros(n, bool); keep[1:] = np.maximum(stats[1:, 2], stats[1:, 3]) >= min_len
    return cv2.dilate(keep[lab].astype(np.uint8) * 255, np.ones((3, 3), np.uint8))

def enlever_poils(img):
    """Même réglage qu'en semaine 2 : image ramenée à 300 px sur le petit côté, puis inpainting."""
    h, w = img.shape[:2]; s = 300 / min(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.inpaint(img, hair_mask(img), 5, cv2.INPAINT_TELEA)

DEGRADATIONS = {"normale": lambda x: x, "flou": flou, "sombre": sombre, "trop clair": trop_clair,
                "bruit": bruit, "JPEG fort": jpeg, "poils": poils,
                "poils + ma suppression": lambda im: enlever_poils(poils(im))}

def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

def reinitialiser_hasard():
    """Comme dans le notebook de M1 : on remet le hasard à zéro avant l'évaluation d'un jeu."""
    global rng
    rng = np.random.default_rng(0)
# ======================================================================================================


def mesures(y, pred, mel):
    """Mêmes définitions que dans le notebook de M1."""
    return {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro"), "recall_mel": recall_score(y == mel, pred == mel)}


def construire_tableau(probs, y, mel, seuil=None):
    lignes = []
    for nom, P in probs.items():
        pred = appliquer_seuil(P, mel, seuil) if seuil is not None else P.argmax(1)
        lignes.append({"condition": nom, **mesures(y, pred, mel),
                       "melanomes_detectes": int(((pred == mel) & (y == mel)).sum()), "n_melanomes": int((y == mel).sum())})
    res = pd.DataFrame(lignes).set_index("condition")
    res["perte_f1 (points)"] = (100 * (res.loc["normale", "f1_macro"] - res["f1_macro"])).round(1)
    return res[["accuracy", "balanced_accuracy", "f1_macro", "recall_mel", "perte_f1 (points)",
                "melanomes_detectes", "n_melanomes"]]


def graphique(res, titre, chemin):
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    cond = res.index.tolist()
    couleurs = ["#5b7db1" if c == "normale" else ("#c8453c" if res.loc[c, "perte_f1 (points)"] > 5 else "#e0a030")
                for c in cond]
    barres = ax.bar(cond, res["f1_macro"], color=couleurs)
    ax.bar_label(barres, labels=[f"{v:.2f}" for v in res["f1_macro"]], fontsize=9)
    ax.axhline(res.loc["normale", "f1_macro"], color="#5b7db1", ls="--", lw=1)
    ax.set_ylabel("F1 macro"); ax.set_ylim(0, 1); ax.set_title(titre + "\n(rouge : perte de plus de 5 points)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout(); plt.savefig(chemin, dpi=200); plt.close()


def comparaison(res_modele, csv_baseline, nom_modele, chemin):
    base = pd.read_csv(csv_baseline, index_col=0)
    base.columns = [c.strip() for c in base.columns]
    base.index = [str(i).strip() for i in base.index]
    cond = [c for c in res_modele.index if c in base.index]
    x = np.arange(len(cond)); w = 0.38
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for a, col, titre in [(ax[0], "f1_macro", "F1 macro"), (ax[1], "recall_mel", "Recall mel")]:
        b1 = a.bar(x - w / 2, base.loc[cond, col], w, label="baseline andy279 (M1)", color="#9aa5b1")
        b2 = a.bar(x + w / 2, res_modele.loc[cond, col], w, label=nom_modele, color="#5b7db1")
        a.bar_label(b1, fmt="%.2f", fontsize=7); a.bar_label(b2, fmt="%.2f", fontsize=7)
        a.set_xticks(x, cond, rotation=25, ha="right"); a.set_ylim(0, 1.05); a.set_title(titre); a.grid(axis="y", alpha=.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("Robustesse sur les 471 mêmes images de validation (hors fuite), sans seuil")
    plt.tight_layout(); plt.savefig(chemin, dpi=200); plt.close()


def charger_modele(a, device):
    if a.essai:
        run = f"{HERE}/runs/{a.essai}"
        meta = json.load(open(f"{run}/meta.json", encoding="utf-8")); args = meta["args"]
        model, data_cfg = creer_modele(args["init"], device, args.get("arch"))
        model.load_state_dict(torch.load(f"{run}/best.pth", map_location=device))
        taille = args.get("size") or data_cfg["input_size"][-1]
        mean, std = data_cfg["mean"], data_cfg["std"]
        noms = meta["classes_ordre_officiel"]
        seuil = json.load(open(f"{run}/seuil.json"))["seuil_mel"] if os.path.exists(f"{run}/seuil.json") else None
        return model.eval(), taille, mean, std, noms, seuil, a.essai
    dossier = a.export or f"{HERE}/export"
    cfg = json.load(open(f"{dossier}/config.json", encoding="utf-8"))
    model = timm.create_model(cfg["architecture"], pretrained=False, num_classes=cfg["num_classes"])
    model.load_state_dict(torch.load(f"{dossier}/{cfg['fichier_poids']}", map_location=device))
    return (model.to(device).eval(), cfg["input_size"][-1], cfg["normalisation"]["mean"], cfg["normalisation"]["std"],
            cfg["classes_ordre_officiel"], cfg["seuil_mel"], "modele_final")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--essai", default=None, help="un essai de runs/ (sinon : le modèle final de export/)")
    p.add_argument("--export", default=None, help="dossier d'export (défaut : export/)")
    p.add_argument("--jeux", nargs="+", default=["val", "propre"], choices=["val", "propre"])
    p.add_argument("--baseline-csv", default=None, help="robustesse_resultats.csv de M1 (pour la comparaison)")
    p.add_argument("--seuil", type=float, default=None, help="remplace le seuil de mel lu dans les fichiers")
    p.add_argument("--limit", type=int, default=0, help="test rapide : nombre d'images")
    a = p.parse_args()

    device = choisir_appareil()
    model, taille, mean, std, noms, seuil, nom = charger_modele(a, device)
    model = model.to(device)
    if a.seuil is not None:
        seuil = a.seuil
    mean, std = np.array(mean, np.float32), np.array(std, np.float32)
    mel = noms.index("mel")
    print(f"=== Robustesse de « {nom} » | {device} | entrée {taille}x{taille} | seuil mel : {seuil} ===")

    @torch.no_grad()
    def predire_lot(images):
        # même prétraitement que l'entraînement : redimensionnement direct en carré, puis normalisation
        arr = np.stack([cv2.resize(im, (taille, taille), interpolation=cv2.INTER_LINEAR) for im in images]).astype(np.float32)
        arr = (arr / 255.0 - mean) / std
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(x)
        return torch.softmax(logits.float(), 1).cpu().numpy()

    df = pd.read_csv(f"{DATA}/splits.csv", skipinitialspace=True)
    val = df[df["split"] == "val"]
    img_dir = DOSSIERS["orig"]                         # les dégradations s'appliquent aux images ORIGINALES
    sortie = f"{HERE}/figures/robustesse/{nom}"
    os.makedirs(sortie, exist_ok=True)

    for jeu_nom in a.jeux:
        jeu = val
        if jeu_nom == "propre":
            chemin_propre = f"{HERE}/val_propre.csv"
            if not os.path.exists(chemin_propre):
                print(f"[propre] {chemin_propre} introuvable : lance d'abord python exporter_val_propre.py"); continue
            jeu = val[val["image_id"].isin(set(pd.read_csv(chemin_propre)["image_id"]))]
        jeu = jeu.reset_index(drop=True)
        if a.limit:
            jeu = jeu.iloc[:a.limit]
        assert (jeu["dx"].str.lower().values == np.array([noms[l] for l in jeu["label"]])).all(), "label et dx incohérents"
        chemins = [f"{img_dir}/{i}.jpg" for i in jeu["image_id"]]
        y = jeu["label"].to_numpy()
        print(f"\n--- jeu « {jeu_nom} » : {len(jeu)} images, {int((y == mel).sum())} mélanomes ---")

        reinitialiser_hasard()
        probs, t0 = {}, time.time()
        for cond, f in DEGRADATIONS.items():
            P, lot = [], []
            for c in chemins:
                lot.append(f(read_rgb(c)))
                if len(lot) == 64:
                    P.append(predire_lot(lot)); lot = []
            if lot:
                P.append(predire_lot(lot))
            probs[cond] = np.concatenate(P)
            print(f"  {cond:<24} terminé ({time.time() - t0:.0f} s)", flush=True)
        np.savez_compressed(f"{sortie}/probs_{jeu_nom}.npz", y=y, **{k.replace(" ", "_"): v for k, v in probs.items()})

        modes = [("sans_seuil", None)] + ([("avec_seuil", seuil)] if seuil is not None else [])
        for mode, s in modes:
            res = construire_tableau(probs, y, mel, s)
            res.to_csv(f"{sortie}/robustesse_{jeu_nom}_{mode}.csv")
            titre = f"Robustesse de {nom} ({jeu_nom}, {len(jeu)} images, {'seuil mel ' + str(s) if s else 'sans seuil'})"
            graphique(res, titre, f"{sortie}/robustesse_{jeu_nom}_{mode}.png")
            print(f"\n{titre}")
            print(res.round(3).to_string())
            pire = res.drop("normale")["perte_f1 (points)"].idxmax()
            print(f"Dégradation la plus gênante : {pire} ({res.loc[pire, 'perte_f1 (points)']} points de F1 macro)")
            if jeu_nom == "propre" and mode == "sans_seuil" and a.baseline_csv:
                comparaison(res, a.baseline_csv, nom, f"{sortie}/comparaison_baseline.png")
                print("Comparaison avec la baseline de M1 écrite : comparaison_baseline.png")
    print(f"\nFichiers écrits dans {sortie}")


if __name__ == "__main__":
    main()
