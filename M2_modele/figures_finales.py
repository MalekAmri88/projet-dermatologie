"""
figures_finales.py : fabrique les figures et tableaux du rapport (partie Modèles et résultats) à partir de fichiers
DÉJÀ enregistrés. Pas de GPU, le test n'est pas "reconsommé" : on relit seulement les prédictions de finaliser.py.

  python figures_finales.py --essai e4_balanced
Écrit dans figures/ :
  courbes_apprentissage.png, ablation.png, matrice_confusion_test.png, recall_precision_par_classe.png,
  risque_test.png, tableau_ablation.md / .csv, verification_cahier_des_charges.txt
"""
import argparse, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from common import metriques, appliquer_seuil

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/projet/data")
OUT = f"{HERE}/figures"

CHANGEMENT = {  # texte lisible pour le tableau d'ablation
    "baseline_convnext_tiny_andy279": "Baseline : modèle andy279 non modifié (fuite possible)",
    "baseline_convnext_tiny_andy279_propre": "Baseline andy279, images hors fuite seulement",
    "e1_tete": "E1 : ImageNet, dernière couche seule",
    "e2_finetune": "E2 : fine-tuning complet",
    "e3_augment": "E3 : E2 + augmentations (M1)",
    "e4_balanced": "E4 : E3 + rééquilibrage des classes (M1)",
    "e5_m1": "E5 : E4 + prétraitement M1 (poils, couleurs)",
    "e6_size288": "E6 : E4 + résolution 288",
    "e7_wce": "E7 : E3 + perte pondérée",
    "e8_focal": "E8 : E3 + Focal Loss",
    "e9_resnet50": "E9 : E4 avec ResNet50",
    "e10_robust": "E10 : E4 + flou/bruit/JPEG à l'entraînement",
}


def bootstrap_recall(y_vrai, y_pred, ensemble_vrai, n=1000, seed=0):
    """IC 95 % du recall d'un groupe de classes (ex. les lésions malignes)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_vrai), len(y_vrai))
        yv, yp = y_vrai[idx], y_pred[idx]
        m = np.isin(yv, ensemble_vrai)
        if m.sum():
            vals.append(np.isin(yp[m], ensemble_vrai).mean())
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--essai", default="e4_balanced")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    run = f"{HERE}/runs/{a.essai}"
    meta = json.load(open(f"{run}/meta.json", encoding="utf-8"))
    noms = meta["classes_ordre_officiel"]
    i_mel = noms.index("mel")

    # ------------------------------------------------------------ 1. courbes d'apprentissage
    logs = {}
    for d in sorted(os.listdir(f"{HERE}/runs")):
        f = f"{HERE}/runs/{d}/log.csv"
        if d != "test" and os.path.exists(f):
            logs[d] = pd.read_csv(f)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for nom, lg in logs.items():
        lab = CHANGEMENT.get(nom, nom).split(":")[0]
        ax[0, 0].plot(lg["epoque"], lg["perte_train"], label=lab)
        ax[0, 1].plot(lg["epoque"], lg["perte_val"], label=lab)
        ax[1, 0].plot(lg["epoque"], lg["f1_macro"], label=lab)
        ax[1, 1].plot(lg["epoque"], lg["recall_mel"], label=lab)
    for axe, t in zip(ax.ravel(), ["Perte d'entraînement", "Perte de validation", "F1 macro (validation)", "Recall mel (validation)"]):
        axe.set_title(t); axe.set_xlabel("époque"); axe.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Courbes d'apprentissage des essais (validation)")
    plt.tight_layout(); plt.savefig(f"{OUT}/courbes_apprentissage.png", dpi=200); plt.close()

    # ------------------------------------------------------------ 2. ablation (tableau + graphique)
    abl = pd.read_csv(f"{HERE}/ablation.csv", skipinitialspace=True)
    abl.columns = [c.strip() for c in abl.columns]
    abl["essai"] = abl["essai"].astype(str).str.strip()
    abl["Changement"] = abl["essai"].map(lambda e: CHANGEMENT.get(e, e))
    cols = ["Changement", "f1_macro", "balanced_acc", "recall_mel", "accuracy"]
    tab = abl[cols].rename(columns={"f1_macro": "F1 macro", "balanced_acc": "Balanced acc.", "recall_mel": "Recall mel",
                                    "accuracy": "Accuracy"})
    tab.to_csv(f"{OUT}/tableau_ablation.csv", index=False)
    with open(f"{OUT}/tableau_ablation.md", "w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(tab.columns) + " |\n|" + "---|" * len(tab.columns) + "\n")
        for _, r in tab.iterrows():
            fh.write(f"| {r['Changement']} | " + " | ".join(f"{r[c]:.3f}" for c in tab.columns[1:]) + " |\n")
    essais = abl[abl["essai"].str.match(r"^e\d")]
    if len(essais):
        x = np.arange(len(essais)); w = 0.27
        fig, axe = plt.subplots(figsize=(9, 4.8))
        for k, (col, lab) in enumerate([("f1_macro", "F1 macro"), ("balanced_acc", "Balanced acc."), ("recall_mel", "Recall mel")]):
            b = axe.bar(x + (k - 1) * w, essais[col], w, label=lab)
            axe.bar_label(b, fmt="%.2f", fontsize=7)
        axe.set_xticks(x, [e.split("_")[0].upper() for e in essais["essai"]]); axe.set_ylim(0, 1)
        axe.set_title("Tableau d'ablation (validation) : effet de chaque changement"); axe.legend(); axe.grid(axis="y", alpha=.3)
        plt.tight_layout(); plt.savefig(f"{OUT}/ablation.png", dpi=200); plt.close()

    # ------------------------------------------------------------ 3. test : matrice de confusion et par classe
    P, Y = np.load(f"{run}/test_probs.npy"), np.load(f"{run}/test_y.npy")
    res = json.load(open(f"{run}/resultats_test.json", encoding="utf-8"))
    seuil = res["seuil_mel"]
    pred = appliquer_seuil(P, i_mel, seuil)
    cm = confusion_matrix(Y, pred, labels=range(len(noms)))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for axe, mat, titre, fmt in [(ax[0], cm, "Nombre d'images", "{:d}"), (ax[1], cmn, "Part de chaque classe réelle (= recall)", "{:.2f}")]:
        axe.imshow(mat, cmap="Blues")
        axe.set_xticks(range(len(noms)), noms, rotation=45); axe.set_yticks(range(len(noms)), noms)
        axe.set_xlabel("Prédit"); axe.set_ylabel("Réel"); axe.set_title(titre)
        for i in range(len(noms)):
            for j in range(len(noms)):
                axe.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=8,
                         color="white" if mat[i, j] > mat.max() / 2 else "black")
    fig.suptitle(f"Test (1 utilisation) : matrice de confusion, seuil mel = {seuil}")
    plt.tight_layout(); plt.savefig(f"{OUT}/matrice_confusion_test.png", dpi=200); plt.close()

    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    fig, axe = plt.subplots(figsize=(9, 4.5)); x = np.arange(len(noms))
    b1 = axe.bar(x - 0.2, rec, 0.4, label="recall"); b2 = axe.bar(x + 0.2, prec, 0.4, label="précision")
    axe.bar_label(b1, fmt="%.2f", fontsize=7); axe.bar_label(b2, fmt="%.2f", fontsize=7)
    axe.set_xticks(x, [f"{n}\n(n={int(cm.sum(1)[i])})" for i, n in enumerate(noms)]); axe.set_ylim(0, 1.1)
    axe.set_title("Test : recall et précision par classe (n = images réelles de la classe)"); axe.legend(); axe.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/recall_precision_par_classe.png", dpi=200); plt.close()

    # ------------------------------------------------------------ 4. niveau de risque (cahier des charges : recall des malins)
    sp = pd.read_csv(f"{DATA}/splits.csv", skipinitialspace=True)
    risque = sp.drop_duplicates("dx").set_index("dx")["risque"].str.strip().to_dict()
    assert sp.groupby("dx")["risque"].nunique().max() == 1, "un même dx a plusieurs niveaux de risque ?"
    ordre = [r for r in ["bénin", "précancéreux", "malin"] if r in set(risque.values())]
    ordre += sorted(set(risque.values()) - set(ordre))
    r_de = np.array([ordre.index(risque[n]) for n in noms])        # classe -> niveau de risque
    cm_r = confusion_matrix(r_de[Y], r_de[pred], labels=range(len(ordre)))
    fig, axe = plt.subplots(figsize=(5.5, 4.5))
    axe.imshow(cm_r, cmap="Blues"); axe.set_xticks(range(len(ordre)), ordre, rotation=30); axe.set_yticks(range(len(ordre)), ordre)
    axe.set_xlabel("Risque prédit"); axe.set_ylabel("Risque réel"); axe.set_title("Test : niveau de risque")
    for i in range(len(ordre)):
        for j in range(len(ordre)):
            axe.text(j, i, cm_r[i, j], ha="center", va="center", color="white" if cm_r[i, j] > cm_r.max() / 2 else "black")
    plt.tight_layout(); plt.savefig(f"{OUT}/risque_test.png", dpi=200); plt.close()

    lignes = ["VÉRIFICATION DU CAHIER DES CHARGES (modèle final sur le test, 1 seule utilisation)", ""]
    m = metriques(Y, pred, noms)
    ok = lambda b: "OK " if b else "NON"
    lignes.append(f"[{ok(m['accuracy'] >= .88)}] Accuracy >= 0.88                : {m['accuracy']:.3f}")
    ic = res.get("intervalle_confiance_95", {})
    lignes.append(f"[{ok(m['recall_mel'] >= .85)}] Recall mel >= 0.85              : {m['recall_mel']:.3f}  (IC 95 % {ic.get('recall_mel')})")
    if "malin" in ordre:
        i_m = ordre.index("malin")
        cl_malins = [i for i, n in enumerate(noms) if r_de[i] == i_m]
        vrais = np.isin(Y, cl_malins)
        rec_risque = float(np.isin(pred[vrais], cl_malins).mean())
        rec_classe = float((pred[vrais] == Y[vrais]).mean())
        ic_m = bootstrap_recall(Y, pred, cl_malins)
        lignes.append(f"[{ok(rec_risque >= .90)}] Recall des malins >= 0.90        : {rec_risque:.3f} au niveau du risque (IC 95 % {ic_m}) ; "
                      f"{rec_classe:.3f} si la classe exacte doit être trouvée ; classes malignes = {[noms[i] for i in cl_malins]}, {int(vrais.sum())} images")
    cfg = f"{HERE}/export/config.json"
    if os.path.exists(cfg):
        c = json.load(open(cfg, encoding="utf-8"))
        t = c["temps_cpu_secondes"]
        lignes.append(f"[{ok(c['taille_fichier_mo'] <= 250)}] Taille <= 250 Mo                 : {c['taille_fichier_mo']} Mo")
        lignes.append(f"[{ok(t['modele'] + t['pretraitement'] <= 3)}] Inférence CPU <= 3 s (modèle seul) : {t['modele'] + t['pretraitement']:.2f} s")
    lignes += ["", "Remarque : si un seuil n'est pas atteint, on le dit tel quel dans la discussion (avec l'intervalle de confiance)",
               "et on explique pourquoi. Le test est déjà utilisé : on ne modifie plus le modèle ni le seuil."]
    texte = "\n".join(lignes)
    open(f"{OUT}/verification_cahier_des_charges.txt", "w", encoding="utf-8").write(texte)
    print(texte)
    print(f"\nFichiers écrits dans {OUT} :", ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
