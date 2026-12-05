"""
common.py : tout ce qui est partagé entre les essais (données, classes, modèle, évaluation).
Les images sont lues par ham_dataset.py (module de M1) ; ici on prépare le tableau de données et le modèle.
"""
import os, json, random
import numpy as np
import pandas as pd
import torch
import timm
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, confusion_matrix)

DATA = os.path.expanduser("~/projet/data")      # splits.csv, classes.json, dossiers d'images
DOSSIERS = {                                    # variantes d'images créées par preprocess.py
    "orig": f"{DATA}/ham_orig",                 #   images originales
    "dr": f"{DATA}/ham_dr",                     #   + suppression des poils (DullRazor)
    "drcolor": f"{DATA}/ham_drcolor",           #   + normalisation des couleurs (pipeline complet de M1)
}
ARCH = "convnext_tiny.fb_in22k_ft_in1k"          # modèle de départ pré-entraîné (ImageNet)
REPO_ANDY = "andy279/convnext-tiny-ham10000-lesion-disjoint"

ALIAS = {
    "actinic keratoses": "akiec", "actinic keratosis": "akiec",
    "basal cell carcinoma": "bcc",
    "benign keratosis-like lesions": "bkl", "benign keratosis": "bkl",
    "dermatofibroma": "df", "melanoma": "mel",
    "melanocytic nevi": "nv", "melanocytic nevus": "nv", "nevus": "nv",
    "vascular lesions": "vasc",
}


# ----------------------------------------------------------------------------- utilitaires
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def choisir_appareil():
    if torch.cuda.is_available():
        try:
            (torch.zeros(8, device="cuda") + 1).sum().item()
            return "cuda"
        except Exception as e:
            print("GPU visible mais inutilisable, passage en CPU :", e)
    return "cpu"


def lire_classes(d):
    """Renvoie {nom_en_minuscules: indice} quel que soit le format du JSON."""
    if isinstance(d, dict) and isinstance(d.get("id2label"), dict):
        d = d["id2label"]
    elif isinstance(d, dict) and isinstance(d.get("label_index"), dict):
        d = d["label_index"]
    elif isinstance(d, dict) and isinstance(d.get("codes"), list):
        d = d["codes"]
    if isinstance(d, list) and all(isinstance(x, str) for x in d):
        res = {x.lower().strip(): i for i, x in enumerate(d)}
    elif isinstance(d, dict) and all(isinstance(v, (int, np.integer)) or (isinstance(v, str) and v.isdigit()) for v in d.values()):
        res = {k.lower().strip(): int(v) for k, v in d.items()}
    elif isinstance(d, dict) and all(str(k).isdigit() for k in d) and all(isinstance(v, str) for v in d.values()):
        res = {v.lower().strip(): int(k) for k, v in d.items()}
    else:
        raise ValueError("Format de classes non reconnu : " + str(d)[:300])
    return {ALIAS.get(k.replace("_", " "), k): v for k, v in res.items()}


# ----------------------------------------------------------------------------- données
def charger_donnees(img_dir):
    """Renvoie (df, noms_officiel). df = splits.csv + colonne _y (classe officielle 0-6).
    img_dir = dossier plat contenant <image_id>.jpg pour TOUTES les images."""
    df = pd.read_csv(f"{DATA}/splits.csv")
    officiel = lire_classes(json.load(open(f"{DATA}/classes.json")))
    noms = [n for n, _ in sorted(officiel.items(), key=lambda x: x[1])]

    df["image_id"] = df["image_id"].astype(str).str.replace(r"\.(jpg|jpeg|png)$", "", regex=True, case=False)
    df["_y"] = df["label"].astype(int)
    verif = df["dx"].str.lower().map(officiel)           # contrôle : label et dx doivent être cohérents
    assert (verif == df["_y"]).all(), "Les colonnes label et dx ne correspondent pas à classes.json !"

    manque = [i for i in df["image_id"] if not os.path.exists(f"{img_dir}/{i}.jpg")]
    assert not manque, (f"{len(manque)} images introuvables dans {img_dir} (ex. {manque[:3]}). "
                        f"Lance d'abord : python preprocess.py --mode <orig|dr|drcolor>")
    return df, noms


def poids_classes(y_train, n_classes=7, puissance=1.0):
    """Poids inversement proportionnels à la fréquence : une erreur sur une classe rare coûte plus cher."""
    comptes = np.maximum(np.bincount(y_train, minlength=n_classes).astype(float), 1)
    w = (len(y_train) / (n_classes * comptes)) ** puissance
    return torch.tensor(w, dtype=torch.float32)


# ----------------------------------------------------------------------------- modèle
def creer_modele(init, device, arch=None):
    """init = 'imagenet' : modèle pré-entraîné sur ImageNet, nouvelle tête de 7 classes (ordre officiel).
       init = 'andy279'  : le modèle existant HAM10000, tête remise dans l'ordre officiel."""
    if init == "imagenet":
        model = timm.create_model(arch or ARCH, pretrained=True, num_classes=7)
    elif init == "andy279":
        from huggingface_hub import hf_hub_download
        labels = json.load(open(hf_hub_download(REPO_ANDY, "label_map.json")))
        cfg = json.load(open(hf_hub_download(REPO_ANDY, "run_config.json")))
        modele = lire_classes(labels)
        officiel = lire_classes(json.load(open(f"{DATA}/classes.json")))
        perm = [None] * len(modele)
        for nom, i_mod in modele.items():
            perm[i_mod] = officiel[nom]
        model = timm.create_model(cfg["model_name"], pretrained=False, num_classes=7)
        sd = torch.load(hf_hub_download(REPO_ANDY, "backbone.pt"), map_location="cpu")
        model.load_state_dict(sd)
        inv = torch.as_tensor(np.argsort(perm))  # on réordonne la dernière couche : sortie j = classe officielle j
        head = model.get_classifier()
        with torch.no_grad():
            head.weight.copy_(head.weight[inv]); head.bias.copy_(head.bias[inv])
    else:
        raise ValueError("init doit être 'imagenet' ou 'andy279'")
    data_cfg = timm.data.resolve_model_data_config(model)
    return model.to(device), data_cfg


def masque_propre(df_eval):
    """Images dont la LÉSION n'a pas servi à entraîner le modèle andy279 (évaluation sans fuite)."""
    from huggingface_hub import hf_hub_download
    man = json.load(open(hf_hub_download(REPO_ANDY, "split_manifest.json")))
    return (~df_eval["lesion_id"].isin(set(man["train_lesion_ids"]))).values


# ----------------------------------------------------------------------------- évaluation
@torch.no_grad()
def predire(model, loader, device):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(x.to(device, non_blocking=True))
        P.append(torch.softmax(logits.float(), 1).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def metriques(y, pred, noms):
    i_mel = noms.index("mel")
    cm = confusion_matrix(y, pred, labels=range(len(noms)))
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "balanced_acc": round(float(balanced_accuracy_score(y, pred)), 4),
        "f1_macro": round(float(f1_score(y, pred, average="macro", labels=range(len(noms)), zero_division=0)), 4),
        "recall_mel": round(float(cm[i_mel, i_mel] / max(cm[i_mel].sum(), 1)), 4),
    }


# ----------------------------------------------------------------------------- tableau d'ablation
def decrire_essai(a):
    """Phrase qui résume les réglages d'un essai (a = dictionnaire des arguments).
    Fonctionne aussi pour les anciens essais, qui n'avaient pas arch / size / robust_aug."""
    arch = (a.get("arch") or ARCH).split(".")[0]
    return (f"init={a['init']} arch={arch} size={a.get('size') or 224} images={a['images']} phase={a['phase']} "
            f"lr={a['lr']} ep={a['epochs']} aug={a['augment']} robust_aug={a.get('robust_aug', False)} "
            f"balanced={a['balanced']} loss={a['loss']} poids={a['poids']}(pow {a['wpow']}) (val)")


def ajouter_ligne_ablation(chemin, ligne):
    """Ajoute (ou remplace) la ligne d'un essai dans ablation.csv.
    Tolère un fichier « aligné » par un éditeur (espaces ajoutés autour des valeurs) et le remet au propre.
    Si le fichier est vraiment illisible, il est mis de côté (.abime) au lieu de faire échouer l'essai."""
    ancien = pd.DataFrame()
    if os.path.exists(chemin) and os.path.getsize(chemin) > 0:
        try:
            ancien = pd.read_csv(chemin, encoding="utf-8-sig", skipinitialspace=True)
            ancien.columns = [str(c).strip().lstrip("\ufeff") for c in ancien.columns]
            if "essai" not in ancien.columns:
                raise ValueError("colonne 'essai' absente, colonnes trouvées : " + str(list(ancien.columns))[:150])
            for c in ancien.columns:                       # enlève les espaces parasites dans les textes
                if not pd.api.types.is_numeric_dtype(ancien[c]):
                    col = ancien[c].astype("object").map(lambda v: v.strip().strip('"').strip() if isinstance(v, str) else v)
                    try:
                        col = pd.to_numeric(col)           # les colonnes de chiffres redeviennent des nombres
                    except (ValueError, TypeError):
                        pass
                    ancien[c] = col
        except Exception as e:
            sauvegarde = chemin + ".abime"
            os.replace(chemin, sauvegarde)
            print(f"ATTENTION : ablation.csv illisible ({e}).\n  Copie conservée dans {sauvegarde} ; un nouveau fichier est créé.")
            ancien = pd.DataFrame()
    if len(ancien):
        ancien = ancien[ancien["essai"] != ligne["essai"]]
    pd.concat([ancien, pd.DataFrame([ligne])], ignore_index=True).to_csv(chemin, index=False)


# ----------------------------------------------------------------------------- seuil de décision pour « mel »
def appliquer_seuil(P, i_mel, seuil):
    """Règle de décision : si la probabilité de « mel » atteint le seuil, on répond « mel » ;
    sinon on répond la classe de plus grande probabilité. seuil bas = on détecte plus de mélanomes
    (recall plus haut) mais on fait plus de fausses alertes."""
    pred = np.asarray(P).argmax(1).copy()
    pred[np.asarray(P)[:, i_mel] >= seuil] = i_mel
    return pred


def ic_bootstrap(y, pred, noms, n=1000, seed=0):
    """Intervalle de confiance à 95 % (par ré-échantillonnage) du F1 macro et du recall de « mel » :
    il dit à quel point le chiffre est incertain avec si peu d'images."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    i_mel = noms.index("mel")
    f1s, recs = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yy, pp = y[idx], pred[idx]
        f1s.append(f1_score(yy, pp, average="macro", labels=range(len(noms)), zero_division=0))
        m = yy == i_mel
        recs.append(((pp == i_mel) & m).sum() / max(m.sum(), 1))
    ic = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return {"f1_macro": ic(f1s), "recall_mel": ic(recs)}


# ----------------------------------------------------------------------------- augmentations « robustes »
def ajouter_degradations(tf_aug, p=0.3):
    """Ajoute aux augmentations de M1 des dégradations réalistes (flou, bruit, compression JPEG), AVANT la
    normalisation : le modèle apprend à rester fiable sur des images de moins bonne qualité."""
    import albumentations as A

    def essayer(*constructeurs):           # les noms des paramètres changent selon la version d'albumentations
        derniere = None
        for c in constructeurs:
            try:
                return c()
            except Exception as e:
                derniere = e
        raise derniere

    flou = A.OneOf([A.GaussianBlur(blur_limit=(3, 9)), A.MotionBlur(blur_limit=(3, 9))], p=p)
    bruit = essayer(lambda: A.GaussNoise(std_range=(0.02, 0.10), p=p),
                    lambda: A.GaussNoise(var_limit=(10.0, 80.0), p=p))
    jpeg = essayer(lambda: A.ImageCompression(quality_range=(30, 90), p=p),
                   lambda: A.ImageCompression(quality_lower=30, quality_upper=90, p=p))
    *avant, normalisation = tf_aug.transforms
    return A.Compose(list(avant) + [flou, bruit, jpeg, normalisation])
