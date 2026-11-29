"""
exporter_val_propre.py : crée val_propre.csv = les images de VALIDATION dont la LÉSION n'a pas servi à entraîner
le modèle andy279 (celles qui permettent de l'évaluer sans fuite). Pas besoin de GPU.

  python exporter_val_propre.py
Écrit val_propre.csv à côté du script (mêmes colonnes que splits.csv).
"""
import os, sys, json
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/projet/data")
REPO = "andy279/convnext-tiny-ham10000-lesion-disjoint"

chemin_manifest = sys.argv[1] if len(sys.argv) > 1 else None          # option : chemin local de split_manifest.json
if chemin_manifest is None:
    from huggingface_hub import hf_hub_download
    chemin_manifest = hf_hub_download(REPO, "split_manifest.json")
man = json.load(open(chemin_manifest, encoding="utf-8"))
lesions_train_modele = set(man["train_lesion_ids"])

splits = pd.read_csv(f"{DATA}/splits.csv")
val = splits[splits["split"] == "val"]
propre = val[~val["lesion_id"].isin(lesions_train_modele)].copy()
propre.to_csv(f"{HERE}/val_propre.csv", index=False)

print(f"val_propre.csv écrit : {len(propre)} images sur {len(val)} de validation ({100*len(propre)/len(val):.1f} %)")
print("lésions distinctes :", propre["lesion_id"].nunique())
print("images par classe :\n", propre["dx"].value_counts().to_string())
print("\nContrôle : on doit retrouver 471 images (valeur obtenue dans le notebook de la S1).")
