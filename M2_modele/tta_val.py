"""
tta_val.py : Test-Time Augmentation (TTA) sur la VALIDATION. Pour chaque image, le modèle regarde 4 versions
(originale, retournée gauche-droite, retournée haut-bas, les deux) et on fait la MOYENNE des probabilités.
Le modèle n'est pas réentraîné. Le test n'est pas utilisé.

  python tta_val.py --essai e4_balanced
Crée runs/tta_<essai>/ (probabilités de validation) : on peut ensuite lancer
  python seuil_mel.py --essai tta_e4_balanced
et la ligne apparaît dans ablation.csv.
"""
import argparse, os, json
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import numpy as np
import torch

from common import (charger_donnees, creer_modele, choisir_appareil, metriques, DOSSIERS,
                    decrire_essai, ajouter_ligne_ablation)
from ham_dataset import HAMDataset, get_transforms

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def predire_tta(model, loader, device):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            vues = [x, x.flip(3), x.flip(2), x.flip(2).flip(3)]      # originale, miroir G-D, miroir H-B, les deux
            probs = [torch.softmax(model(v).float(), 1) for v in vues]
        P.append(torch.stack(probs).mean(0).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--essai", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    run = f"{HERE}/runs/{a.essai}"
    meta = json.load(open(f"{run}/meta.json", encoding="utf-8"))
    args = meta["args"]
    noms = meta["classes_ordre_officiel"]
    device = choisir_appareil()
    img_dir = DOSSIERS.get(args["images"], os.path.expanduser(args["images"]))

    df, _ = charger_donnees(img_dir)
    val = df[df["split"] == "val"].reset_index(drop=True)
    model, data_cfg = creer_modele(args["init"], device, args.get("arch"))
    model.load_state_dict(torch.load(f"{run}/best.pth", map_location=device))
    taille = args.get("size") or data_cfg["input_size"][-1]
    _, tf_eval = get_transforms(taille)
    dl = torch.utils.data.DataLoader(HAMDataset(val, img_dir, tf_eval), 64, shuffle=False, num_workers=a.workers,
                                     pin_memory=(device == "cuda"), persistent_workers=a.workers > 0)

    P, Y = predire_tta(model, dl, device)
    m_tta = metriques(Y, P.argmax(1), noms)
    m_base = metriques(Y, np.load(f"{run}/val_probs.npy").argmax(1), noms)
    print(f"Validation, sans TTA : {m_base}")
    print(f"Validation, avec TTA : {m_tta}")
    print("Différence de F1 macro :", round(m_tta["f1_macro"] - m_base["f1_macro"], 4),
          "(moins de 0.02 = dans le bruit)")

    nom = f"tta_{a.essai}"
    sortie = f"{HERE}/runs/{nom}"
    os.makedirs(sortie, exist_ok=True)
    np.save(f"{sortie}/val_probs.npy", P); np.save(f"{sortie}/val_y.npy", Y)
    json.dump({"args": args, "classes_ordre_officiel": noms, "metriques_val": m_tta,
               "meilleure_epoque": meta.get("meilleure_epoque"), "note": f"{a.essai} + TTA 4 vues (validation)"},
              open(f"{sortie}/meta.json", "w"), indent=2, ensure_ascii=False)
    ajouter_ligne_ablation(f"{HERE}/ablation.csv",
                           {"essai": nom, "description": f"{a.essai} + TTA (4 vues : original, miroirs) (val)", **m_tta,
                            "best_epoch": meta.get("meilleure_epoque")})
    print(f"Écrit : {sortie} et ligne ajoutée à ablation.csv")


if __name__ == "__main__":
    main()
