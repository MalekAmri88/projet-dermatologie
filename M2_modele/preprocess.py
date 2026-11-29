"""
preprocess.py : prépare un dossier d'images PLAT (un seul dossier, fichiers <image_id>.jpg),
avec les fonctions de prétraitement de M1 (copiées telles quelles de son notebook).

Trois variantes, pour pouvoir mesurer l'effet de chaque étape séparément :
  orig    : images originales (liens vers les fichiers, rien n'est modifié)      -> data/ham_orig
  dr      : redimensionnement (petit côté 300 px) + DullRazor (suppression des poils) -> data/ham_dr
  drcolor : dr + normalisation des couleurs (Shades of Gray) = pipeline complet de M1 -> data/ham_drcolor

Utilisation :
  python preprocess.py --mode orig
  python preprocess.py --mode dr --workers 6
  python preprocess.py --mode drcolor --workers 6
On peut relancer la commande sans tout refaire : les images déjà faites sont sautées.
"""
import os, glob, argparse, time
import numpy as np
import pandas as pd
import cv2
from concurrent.futures import ProcessPoolExecutor

cv2.setNumThreads(1)                       # évite que les processus parallèles se gênent

DATA = os.path.expanduser("~/projet/data")
HAM = f"{DATA}/ham"
DOSSIERS = {"orig": f"{DATA}/ham_orig", "dr": f"{DATA}/ham_dr", "drcolor": f"{DATA}/ham_drcolor"}


# ------------------------------------------------------------------ fonctions de M1 (inchangées)
def resize_short(img, short=300):
    """Redimensionne pour que le plus petit côté fasse `short` pixels (garde les proportions)."""
    h, w = img.shape[:2]
    s = short / min(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)

_LINES = {}
def line_kernels(length=25, n_angles=12):
    """Segments droits de `length` pixels dans 12 directions (0°, 15°, 30°, ...)."""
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
    """Détecte les poils : black-hat + seuillage, ouverture par segments orientés (on ne garde que
    les LIGNES), puis on ne garde que les lignes assez LONGUES (>= min_len pixels)."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
    _, m = cv2.threshold(blackhat, thresh, 255, cv2.THRESH_BINARY)
    lines = np.zeros_like(m)
    for lk in line_kernels(line_len):
        lines = np.maximum(lines, cv2.morphologyEx(m, cv2.MORPH_OPEN, lk))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(lines, 8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(stats[1:, 2], stats[1:, 3]) >= min_len
    mask = keep[lab].astype(np.uint8) * 255
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))

def dullrazor(img, **kw):
    """Supprime les poils : masque des poils -> inpainting. Renvoie (image nettoyée, masque)."""
    mask = hair_mask(img, **kw)
    clean = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    return clean, mask

def shades_of_gray(img, p=6):
    """Normalisation des couleurs (constance des couleurs, norme de Minkowski p=6)."""
    x = img.astype(np.float32)
    norm = np.power(np.mean(np.power(x, p), axis=(0, 1)), 1 / p)
    gain = norm.mean() / (norm + 1e-6)
    return np.clip(x * gain, 0, 255).astype(np.uint8)

def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
# ------------------------------------------------------------------ fin des fonctions de M1


def traiter(item):
    """Traite UNE image. Écrit d'abord dans un fichier temporaire puis renomme : un arrêt en cours de route
    ne laisse jamais d'image à moitié écrite."""
    src, dst, mode = item
    if os.path.exists(dst):
        return 0
    img = resize_short(read_rgb(src), 300)
    img, _ = dullrazor(img)
    if mode == "drcolor":
        img = shades_of_gray(img)
    tmp = dst[:-4] + "_tmp.jpg"
    cv2.imwrite(tmp, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    os.replace(tmp, dst)
    return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["orig", "dr", "drcolor"])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                   help="nombre de processus (laisse 1-2 coeurs libres pour le reste)")
    p.add_argument("--limit", type=int, default=0, help="test : ne traiter que N images")
    a = p.parse_args()

    ids = pd.read_csv(f"{DATA}/splits.csv")["image_id"].astype(str).tolist()
    if a.limit:
        ids = ids[:a.limit]
    sources = {}
    for f in glob.glob(f"{HAM}/**/*.jpg", recursive=True):
        sources.setdefault(os.path.splitext(os.path.basename(f))[0], f)
    manque = [i for i in ids if i not in sources]
    assert not manque, f"{len(manque)} images introuvables dans {HAM}, par ex. {manque[:3]}"

    out = DOSSIERS[a.mode]
    os.makedirs(out, exist_ok=True)
    for t in glob.glob(f"{out}/*_tmp.jpg"):
        os.remove(t)                                    # restes d'un arrêt précédent

    if a.mode == "orig":                                # simples liens : instantané, aucune copie
        for i in ids:
            lien = f"{out}/{i}.jpg"
            if not os.path.lexists(lien):
                os.symlink(sources[i], lien)
        print(f"{len(ids)} liens créés dans {out}")
        return

    todo = [(sources[i], f"{out}/{i}.jpg", a.mode) for i in ids if not os.path.exists(f"{out}/{i}.jpg")]
    print(f"{a.mode} : déjà faites {len(ids)-len(todo)} | restantes {len(todo)} | processus {a.workers}", flush=True)
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for n, _ in enumerate(ex.map(traiter, todo, chunksize=16), 1):
                if n % 500 == 0:
                    ecoule = time.time() - t0
                    print(f"  {n}/{len(todo)}  ({ecoule/60:.1f} min, reste ~{ecoule/n*(len(todo)-n)/60:.0f} min)", flush=True)

    # vérification : chaque image doit s'ouvrir (sinon on la supprime, il suffit de relancer la commande)
    mauvaises = [i for i in ids if cv2.imread(f"{out}/{i}.jpg") is None]
    for i in mauvaises:
        os.remove(f"{out}/{i}.jpg")
    print(f"Terminé : {len(ids)-len(mauvaises)}/{len(ids)} images lisibles dans {out}"
          + (f" | {len(mauvaises)} supprimées : relance la commande" if mauvaises else ""))


if __name__ == "__main__":      # obligatoire avec Python 3.14 pour le calcul en parallèle
    main()
