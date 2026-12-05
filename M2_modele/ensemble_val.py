"""
ensemble_val.py : ENSEMBLE de plusieurs essais = moyenne de leurs probabilités de validation. Aucun GPU, aucun
réentraînement : on réutilise les fichiers runs/<essai>/val_probs.npy déjà enregistrés. Le test n'est pas utilisé.

  python ensemble_val.py --essais e4_balanced e9_resnet50
Crée runs/ens_<essais>/ ; ensuite  python seuil_mel.py --essai ens_e4_balanced_e9_resnet50
"""
import argparse, os, json
import numpy as np

from common import metriques, ajouter_ligne_ablation

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--essais", nargs="+", required=True, help="au moins deux essais")
    a = p.parse_args()
    assert len(a.essais) >= 2, "Il faut au moins deux essais."

    Ps, Y, noms = [], None, None
    for e in a.essais:
        run = f"{HERE}/runs/{e}"
        meta = json.load(open(f"{run}/meta.json", encoding="utf-8"))
        y = np.load(f"{run}/val_y.npy")
        if Y is None:
            Y, noms = y, meta["classes_ordre_officiel"]
        assert len(y) == len(Y) and (y == Y).all(), f"{e} : les images de validation ne sont pas dans le même ordre."
        assert meta["classes_ordre_officiel"] == noms, f"{e} : ordre des classes différent."
        Ps.append(np.load(f"{run}/val_probs.npy"))
        print(f"  {e:22s} F1 macro {metriques(Y, Ps[-1].argmax(1), noms)['f1_macro']:.4f}")

    P = np.mean(Ps, axis=0)
    m = metriques(Y, P.argmax(1), noms)
    print(f"Ensemble ({len(Ps)} modèles) : {m}")

    nom = "ens_" + "_".join(a.essais)
    sortie = f"{HERE}/runs/{nom}"
    os.makedirs(sortie, exist_ok=True)
    np.save(f"{sortie}/val_probs.npy", P); np.save(f"{sortie}/val_y.npy", Y)
    json.dump({"classes_ordre_officiel": noms, "metriques_val": m, "essais": a.essais, "meilleure_epoque": None,
               "args": {"note": "ensemble"}}, open(f"{sortie}/meta.json", "w"), indent=2, ensure_ascii=False)
    ajouter_ligne_ablation(f"{HERE}/ablation.csv",
                           {"essai": nom, "description": "ensemble (moyenne des probabilités) : " + " + ".join(a.essais) + " (val)", **m})
    print(f"Écrit : {sortie} et ligne ajoutée à ablation.csv")


if __name__ == "__main__":
    main()
