"""
comparer_propre.py : compare ton modèle final à la baseline andy279 sur les MÊMES images du test :
celles dont la lésion n'a PAS servi à entraîner andy279 (comparaison sans fuite).
N'utilise que les prédictions DÉJÀ calculées par finaliser.py : le test n'est pas "reconsommé" et rien ne doit
être modifié à partir de ces chiffres (modèle et seuil sont figés).

  python comparer_propre.py --essai e4_balanced
"""
import argparse, os, json
import numpy as np
import pandas as pd

from common import metriques, appliquer_seuil, ic_bootstrap, masque_propre

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/projet/data")

p = argparse.ArgumentParser()
p.add_argument("--essai", required=True)
a = p.parse_args()
run = f"{HERE}/runs/{a.essai}"

res = json.load(open(f"{run}/resultats_test.json", encoding="utf-8"))
meta = json.load(open(f"{run}/meta.json", encoding="utf-8"))
noms = meta["classes_ordre_officiel"]; i_mel = noms.index("mel")
P, Y = np.load(f"{run}/test_probs.npy"), np.load(f"{run}/test_y.npy")
seuil = res["seuil_mel"]

test = pd.read_csv(f"{DATA}/splits.csv")
test = test[test["split"] == "test"].reset_index(drop=True)          # même ordre que dans finaliser.py
assert len(test) == len(Y) and (test["label"].values == Y).all(), "Ordre des images du test différent : stop."

propre = masque_propre(test)
pred = appliquer_seuil(P, i_mel, seuil)
print(f"Modèle {a.essai} (seuil mel {seuil}) :")
for nom, masque in [("TOUT le test", np.ones(len(Y), bool)),
                    ("images HORS fuite (lésion jamais vue par andy279)", propre),
                    ("images dont la lésion a été vue par andy279", ~propre)]:
    if masque.sum() == 0:
        print(f"  {nom} : aucune image")
        continue
    m = metriques(Y[masque], pred[masque], noms)
    print(f"  {nom} : {int(masque.sum())} images, {int((Y[masque] == i_mel).sum())} mélanomes -> {m}")
if propre.sum() > 0:
    print("  IC 95 % sur les images hors fuite :", ic_bootstrap(Y[propre], pred[propre], noms))

print("\nBaseline andy279 sur les mêmes images (chiffres de finaliser.py) :")
print("  tout le test           :", res.get("baseline_andy279_test"))
print("  hors fuite             :", res.get("baseline_andy279_test_hors_fuite"))
print("\nSeule la ligne « HORS fuite » compare les deux modèles à armes égales.")
