"""
train.py : UN essai d'entraînement = UNE commande. Exemples (dans le dossier M2_modele) :

  # 0) test rapide du code (200 images, 1 époque, rien n'est enregistré dans ablation.csv)
  python train.py --essai test --phase head --epochs 1 --limit 200

  # E1) on n'entraîne que la dernière couche
  python train.py --essai e1_tete --phase head --epochs 5 --lr 1e-3

  # E2) on entraîne tout le réseau (fine-tuning), sur les images originales
  python train.py --essai e2_finetune --phase full --epochs 12 --lr 1e-4

  # E3) + augmentations de M1        E4) + classes rééquilibrées (sampler de M1)
  # E5) + suppression des poils      E6) + couleurs normalisées
  python train.py --essai e5_dr --images dr --augment --balanced --epochs 12

Chaque essai écrit : runs/<essai>/best.pth, log.csv, val_probs.npy, meta.json
et ajoute une ligne à ablation.csv.
"""
import argparse, os, time, json, math
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")   # évite le test de version (lent avec une connexion faible)
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (charger_donnees, creer_modele, poids_classes, predire, metriques,
                    set_seed, choisir_appareil, masque_propre, DOSSIERS, decrire_essai, ajouter_ligne_ablation, ajouter_degradations)
from ham_dataset import HAMDataset, get_transforms     # module livré par M1 (même dossier)

cv2.setNumThreads(1)                                    # un seul fil OpenCV par worker
HERE = os.path.dirname(os.path.abspath(__file__))


class FocalLoss(nn.Module):
    """Perte qui accorde moins d'importance aux exemples déjà faciles (bien classés)
    et se concentre sur les difficiles. gamma=0 revient à la cross-entropy normale."""
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma, self.weight = gamma, weight
    def forward(self, logits, y):
        ce = F.cross_entropy(logits, y, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, y, reduction="none"))
        return (((1 - pt) ** self.gamma) * ce).mean()


def lire_arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--essai", required=True, help="nom de l'essai, ex: e2_finetune")
    p.add_argument("--images", default="orig",
                   help="orig | dr | drcolor (voir preprocess.py), ou un chemin de dossier")
    p.add_argument("--init", default="imagenet", choices=["imagenet", "andy279"],
                   help="modèle de départ : imagenet (sans fuite) ou andy279 (a déjà vu ~70 %% de nos lésions)")
    p.add_argument("--arch", default=None, help="architecture timm (défaut : convnext_tiny), ex. resnet50")
    p.add_argument("--size", type=int, default=0, help="résolution d'entrée (défaut : 224), ex. 288 ou 384")
    p.add_argument("--robust-aug", action="store_true", help="ajoute flou, bruit et compression JPEG aux augmentations")
    p.add_argument("--phase", default="full", choices=["head", "full"], help="head = dernière couche seulement")
    p.add_argument("--epochs", type=int, default=10, help="0 = on évalue seulement le modèle de départ")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-mult", type=float, default=10.0, help="la dernière couche apprend plus vite (lr x ce facteur)")
    p.add_argument("--wd", type=float, default=0.05, help="weight decay (régularisation)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--augment", action="store_true", help="augmentations d'images de M1 (entraînement seulement)")
    p.add_argument("--balanced", action="store_true", help="rééquilibrage des classes par échantillonnage (sampler de M1)")
    p.add_argument("--loss", default="ce", choices=["ce", "focal"])
    p.add_argument("--gamma", type=float, default=2.0, help="gamma de la focal loss")
    p.add_argument("--poids", action="store_true", help="perte pondérée par classe (classes rares = plus de poids)")
    p.add_argument("--wpow", type=float, default=1.0, help="puissance des poids (0.5 = racine carrée, plus doux)")
    p.add_argument("--patience", type=int, default=4, help="arrêt si le F1 de validation ne progresse plus")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="test rapide : nombre d'images d'entraînement")
    return p.parse_args()


def main():
    a = lire_arguments()
    set_seed(a.seed)
    device = choisir_appareil()
    cuda = device == "cuda"
    img_dir = DOSSIERS.get(a.images, os.path.expanduser(a.images))
    print(f"=== Essai {a.essai} | appareil : {device} | images : {img_dir} ===")
    if not cuda and a.phase == "full" and a.epochs > 0:
        print("ATTENTION : fine-tuning complet sur CPU = très lent (plusieurs dizaines de minutes par époque).")
    if a.balanced and a.poids:
        print("ATTENTION : --balanced ET --poids corrigent deux fois le déséquilibre : à tester séparément.")

    df, noms = charger_donnees(img_dir)
    train = df[df["split"] == "train"].reset_index(drop=True)
    val = df[df["split"] == "val"].reset_index(drop=True)      # le TEST n'est jamais utilisé ici
    if a.limit:
        train = train.sample(min(a.limit, len(train)), random_state=a.seed).reset_index(drop=True)
        val = val.sample(min(max(a.limit // 2, 64), len(val)), random_state=a.seed).reset_index(drop=True)
    print(f"train : {len(train)} images | val : {len(val)} images")

    model, data_cfg = creer_modele(a.init, device, a.arch)
    taille = a.size or data_cfg["input_size"][-1]
    if a.robust_aug:
        a.augment = True
    tf_aug, tf_eval = get_transforms(taille)                   # transformations de M1
    if a.robust_aug:
        tf_aug = ajouter_degradations(tf_aug)
    train_ds = HAMDataset(train, img_dir, tf_aug if a.augment else tf_eval)
    val_ds = HAMDataset(val, img_dir, tf_eval)

    kw = dict(num_workers=a.workers, pin_memory=cuda, persistent_workers=a.workers > 0)
    drop = len(train) >= a.batch
    if a.balanced:                                             # chaque classe est vue à peu près aussi souvent
        cnt = train["_y"].value_counts()
        wts = train["_y"].map(lambda c: 1.0 / cnt[c]).values
        sampler = torch.utils.data.WeightedRandomSampler(torch.DoubleTensor(wts), len(wts), replacement=True)
        train_dl = torch.utils.data.DataLoader(train_ds, a.batch, sampler=sampler, drop_last=drop, **kw)
    else:
        train_dl = torch.utils.data.DataLoader(train_ds, a.batch, shuffle=True, drop_last=drop, **kw)
    val_dl = torch.utils.data.DataLoader(val_ds, 64, shuffle=False, **kw)

    # --- quelles couches apprennent ?
    head = model.get_classifier()
    if a.phase == "head":
        for p in model.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True
    head_ids = {id(p) for p in head.parameters()}
    groupes = []
    corps = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    if corps:
        groupes.append({"params": corps, "lr": a.lr})
    groupes.append({"params": list(head.parameters()), "lr": a.lr * a.head_mult})
    n_apprend = sum(p.numel() for g in groupes for p in g["params"])
    print(f"paramètres qui apprennent : {n_apprend/1e6:.3f} M sur {sum(p.numel() for p in model.parameters())/1e6:.2f} M")

    # --- fonction de perte
    w = poids_classes(train["_y"].values, len(noms), a.wpow).to(device) if a.poids else None
    if w is not None:
        print("poids des classes :", {n: round(float(x), 2) for n, x in zip(noms, w.cpu())})
    crit = FocalLoss(a.gamma, w) if a.loss == "focal" else nn.CrossEntropyLoss(weight=w)

    opt = torch.optim.AdamW(groupes, weight_decay=a.wd)
    total = max(a.epochs * len(train_dl), 1)
    warm = max(1, int(0.05 * total))
    base_lrs = [g["lr"] for g in opt.param_groups]
    def regler_lr(step):                       # montée progressive puis descente en cosinus
        f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * f

    run_dir = f"{HERE}/runs/{a.essai}"
    os.makedirs(run_dir, exist_ok=True)
    log, meilleur, meilleur_ep, sans_progres = [], -1.0, 0, 0
    best_P = best_Y = None
    t_debut = time.time()
    step = 0

    if a.epochs == 0:                          # évaluation seule du modèle de départ
        best_P, best_Y = predire(model, val_dl, device)
        torch.save(model.state_dict(), f"{run_dir}/best.pth")

    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time(); somme = 0.0; vus = 0
        for b, (x, y) in enumerate(train_dl):
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            regler_lr(step); step += 1
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cuda):
                logits = model(x)
            loss = crit(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groupes for p in g["params"]], 1.0)
            opt.step()
            somme += loss.item() * len(y); vus += len(y)
            if b % 50 == 0:
                print(f"  ep {ep} lot {b+1}/{len(train_dl)}  perte {loss.item():.3f}", flush=True)

        P, Y = predire(model, val_dl, device)
        m = metriques(Y, P.argmax(1), noms)
        perte_val = float(-np.log(P[np.arange(len(Y)), Y] + 1e-9).mean())
        ligne = {"epoque": ep, "perte_train": round(somme / vus, 4), "perte_val": round(perte_val, 4), **m,
                 "secondes": round(time.time() - t0)}
        log.append(ligne)
        pd.DataFrame(log).to_csv(f"{run_dir}/log.csv", index=False)
        print(f"ep {ep}/{a.epochs} | perte train {ligne['perte_train']:.3f} | perte val {ligne['perte_val']:.3f} | "
              f"F1 macro {m['f1_macro']:.3f} | bal.acc {m['balanced_acc']:.3f} | recall mel {m['recall_mel']:.3f} | {ligne['secondes']} s",
              flush=True)

        if m["f1_macro"] > meilleur:           # on garde le MEILLEUR modèle sur la validation
            meilleur, meilleur_ep, sans_progres = m["f1_macro"], ep, 0
            best_P, best_Y = P, Y
            torch.save(model.state_dict(), f"{run_dir}/best.pth")
        else:
            sans_progres += 1
            if sans_progres >= a.patience:
                print(f"Arrêt anticipé : pas de progrès depuis {a.patience} époques.")
                break

    # --- bilan de l'essai (calculé sur le meilleur modèle)
    pred = best_P.argmax(1)
    m = metriques(best_Y, pred, noms)
    np.save(f"{run_dir}/val_probs.npy", best_P); np.save(f"{run_dir}/val_y.npy", best_Y)
    ligne = {"essai": a.essai,
             "description": decrire_essai(vars(a)),
             **m, "best_epoch": meilleur_ep, "minutes": round((time.time() - t_debut) / 60, 1)}
    if a.init == "andy279":                    # ce modèle a déjà vu ~70 % de nos lésions : on mesure aussi hors fuite
        propre = masque_propre(val)
        mp = metriques(best_Y[propre], pred[propre], noms)
        ligne["f1_macro_propre"], ligne["recall_mel_propre"] = mp["f1_macro"], mp["recall_mel"]
        print(f"(hors fuite : {propre.sum()} images) F1 macro {mp['f1_macro']} | recall mel {mp['recall_mel']}")

    # meta.json : tout ce dont M3 aura besoin pour reproduire le même traitement à l'identique
    json.dump({"args": vars(a), "classes_ordre_officiel": noms, "input_size": [3, taille, taille],
               "pretraitement_images": a.images,
               "transformation_eval": f"albumentations : Resize({taille},{taille}) puis Normalize(moyenne/ecart-type ImageNet) "
                                      f"= ham_dataset.get_transforms (M1)",
               "meilleure_epoque": meilleur_ep, "metriques_val": m},
              open(f"{run_dir}/meta.json", "w"), indent=2, ensure_ascii=False)

    print("\nRÉSULTAT :", {k: ligne[k] for k in ("accuracy", "balanced_acc", "f1_macro", "recall_mel", "best_epoch", "minutes")})
    if a.limit:
        print("(test rapide : ablation.csv n'est pas modifié)")
    else:
        ajouter_ligne_ablation(f"{HERE}/ablation.csv", ligne)
        print("Ligne ajoutée à ablation.csv")


if __name__ == "__main__":      # obligatoire avec Python 3.14 quand le DataLoader utilise des workers
    main()
