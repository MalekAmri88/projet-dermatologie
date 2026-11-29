"""
ajouter_essai.py : ajoute à ablation.csv la ligne d'un essai DÉJÀ terminé (sans le relancer),
à partir de runs/<essai>/meta.json et log.csv.   Exemple :  python ajouter_essai.py e2_finetune
"""
import os, sys, json
import pandas as pd
from common import decrire_essai, ajouter_ligne_ablation

HERE = os.path.dirname(os.path.abspath(__file__))
essai = sys.argv[1]
run = f"{HERE}/runs/{essai}"
meta = json.load(open(f"{run}/meta.json", encoding="utf-8"))
ligne = {"essai": essai, "description": decrire_essai(meta["args"]), **meta["metriques_val"],
         "best_epoch": meta["meilleure_epoque"]}
if os.path.exists(f"{run}/log.csv"):
    ligne["minutes"] = round(pd.read_csv(f"{run}/log.csv")["secondes"].sum() / 60, 1)
ajouter_ligne_ablation(f"{HERE}/ablation.csv", ligne)
print("Ligne ajoutée :", {k: ligne[k] for k in ("essai", "accuracy", "balanced_acc", "f1_macro", "recall_mel", "best_epoch")})
