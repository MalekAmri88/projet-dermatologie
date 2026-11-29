"""
finaliser.py : (1) évalue le modèle choisi UNE SEULE FOIS sur le TEST, (2) prépare le dossier export/ pour M3.

  python seuil_mel.py --essai e4_balanced            # d'abord : seuil de mel (validation uniquement)
  python finaliser.py --essai e4_balanced --baseline # ensuite : test + export (+ baseline andy279 sur le même test)

Le test est protégé : une fois utilisé, un fichier TEST_DEJA_UTILISE.json est écrit et le script refuse de recommencer
(sauf --force, à éviter : relancer le test pour "améliorer" le score le rend inutilisable).
"""
import argparse, os, json, time, shutil
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from common import (charger_donnees, creer_modele, predire, metriques, choisir_appareil, DOSSIERS, ARCH,
                    appliquer_seuil, ic_bootstrap, masque_propre)
from ham_dataset import HAMDataset, get_transforms

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))


def evaluer(model, test, img_dir, tf_eval, device, workers):
    dl = torch.utils.data.DataLoader(HAMDataset(test, img_dir, tf_eval), 64, shuffle=False, num_workers=workers,
                                     pin_memory=(device == "cuda"), persistent_workers=workers > 0)
    return predire(model, dl, device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--essai", required=True, help="l'essai choisi sur la validation, ex: e4_balanced")
    p.add_argument("--seuil", type=float, default=None, help="par défaut : lu dans runs/<essai>/seuil.json")
    p.add_argument("--baseline", action="store_true", help="évalue aussi la baseline andy279 sur le même test")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true", help="autorise un 2e passage sur le test (déconseillé)")
    a = p.parse_args()

    run = f"{HERE}/runs/{a.essai}"
    meta = json.load(open(f"{run}/meta.json", encoding="utf-8"))
    args_run = meta["args"]
    verrou = f"{run}/TEST_DEJA_UTILISE.json"
    if os.path.exists(verrou) and not a.force:
        print(f"STOP : le test a déjà été utilisé pour cet essai ({verrou}).\n"
              f"Les résultats sont dans {run}/resultats_test.json. Ne relance pas le test pour changer le score.")
        return
    seuil = a.seuil
    if seuil is None:
        assert os.path.exists(f"{run}/seuil.json"), f"Lance d'abord : python seuil_mel.py --essai {a.essai}"
        seuil = json.load(open(f"{run}/seuil.json"))["seuil_mel"]

    device = choisir_appareil()
    img_dir = DOSSIERS.get(args_run["images"], os.path.expanduser(args_run["images"]))
    print(f"=== Évaluation FINALE sur le test | essai {a.essai} | seuil mel {seuil} | images {img_dir} | {device} ===")

    df, noms = charger_donnees(img_dir)
    test = df[df["split"] == "test"].reset_index(drop=True)
    i_mel = noms.index("mel")
    print(f"{len(test)} images de test dont {int((test['_y'] == i_mel).sum())} mélanomes")

    model, data_cfg = creer_modele(args_run["init"], device)
    model.load_state_dict(torch.load(f"{run}/best.pth", map_location=device))
    taille = data_cfg["input_size"][-1]
    _, tf_eval = get_transforms(taille)

    P, Y = evaluer(model, test, img_dir, tf_eval, device, a.workers)
    pred_arg = P.argmax(1)
    pred = appliquer_seuil(P, i_mel, seuil)
    m_arg, m_seuil = metriques(Y, pred_arg, noms), metriques(Y, pred, noms)
    ic = ic_bootstrap(Y, pred, noms)
    cm = confusion_matrix(Y, pred, labels=range(len(noms)))
    rapport = classification_report(Y, pred, labels=range(len(noms)), target_names=noms, digits=3, zero_division=0)

    print("\nSans seuil :", m_arg)
    print("AVEC seuil :", m_seuil)
    print("Intervalles de confiance à 95 % (avec seuil) :", ic)
    print("\n" + rapport)
    print("Matrice de confusion (lignes = réel, colonnes = prédit) :\n", cm)

    np.save(f"{run}/test_probs.npy", P); np.save(f"{run}/test_y.npy", Y)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(noms)), noms, rotation=45); ax.set_yticks(range(len(noms)), noms)
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel"); ax.set_title(f"Test – {a.essai} (seuil mel {seuil})")
    for i in range(len(noms)):
        for j in range(len(noms)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout(); plt.savefig(f"{run}/confusion_test.png", dpi=150); plt.close()

    resultats = {"essai": a.essai, "seuil_mel": seuil, "n_test": int(len(Y)), "n_mel_test": int((Y == i_mel).sum()),
                 "test_sans_seuil": m_arg, "test_avec_seuil": m_seuil, "intervalle_confiance_95": ic,
                 "validation": meta["metriques_val"], "date": time.strftime("%Y-%m-%d %H:%M")}

    if a.baseline:
        print("\n=== Baseline andy279 sur le MÊME test ===")
        base, _ = creer_modele("andy279", device)
        Pb, Yb = evaluer(base, test, img_dir, tf_eval, device, a.workers)
        mb = metriques(Yb, Pb.argmax(1), noms)
        propre = masque_propre(test)
        mbp = metriques(Yb[propre], Pb.argmax(1)[propre], noms)
        print("baseline (tout le test)        :", mb)
        print(f"baseline (hors fuite, {int(propre.sum())} images) :", mbp)
        resultats["baseline_andy279_test"] = mb
        resultats["baseline_andy279_test_hors_fuite"] = {"n_images": int(propre.sum()), **mbp}
        del base

    json.dump(resultats, open(f"{run}/resultats_test.json", "w"), indent=2, ensure_ascii=False)
    json.dump({"utilise_le": resultats["date"], "essai": a.essai}, open(verrou, "w"))

    # ------------------------------------------------------------------ export pour M3
    exp = f"{HERE}/export"
    os.makedirs(exp, exist_ok=True)
    model = model.cpu().eval()
    torch.save(model.state_dict(), f"{exp}/modele_final.pth")
    taille_mo = os.path.getsize(f"{exp}/modele_final.pth") / 1e6

    img0 = cv2.cvtColor(cv2.imread(f"{img_dir}/{test['image_id'][0]}.jpg"), cv2.COLOR_BGR2RGB)
    t0 = time.time()
    for _ in range(10):
        arr = tf_eval(image=img0)["image"]
    t_prep = (time.time() - t0) / 10
    x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)
    with torch.inference_mode():
        for _ in range(2): model(x)
        t0 = time.time()
        for _ in range(10): model(x)
        t_mod = (time.time() - t0) / 10

    conf = {
        "architecture": ARCH, "num_classes": len(noms), "fichier_poids": "modele_final.pth",
        "classes_ordre_officiel": noms,
        "ordre_des_sorties": "la sortie numéro j du modèle = classe officielle j (aucune permutation à faire)",
        "pretraitement_images": args_run["images"],
        "pretraitement_remarque": ("'orig' = aucune étape de nettoyage : l'API envoie l'image telle quelle au modèle"
                                   if args_run["images"] == "orig" else
                                   "ces images ont subi DullRazor (+ couleurs si drcolor) : l'API doit appliquer les mêmes étapes (preprocess.py)"),
        "lecture_image": "RGB (cv2.imread donne du BGR : convertir avec cv2.cvtColor)",
        "redimensionnement": f"cv2.resize en {taille}x{taille} (carré, sans recadrage), interpolation INTER_LINEAR",
        "normalisation": {"mean": [float(v) for v in data_cfg["mean"]], "std": [float(v) for v in data_cfg["std"]],
                          "formule": "(pixel/255 - mean) / std, canal par canal"},
        "input_size": list(data_cfg["input_size"]),
        "seuil_mel": seuil,
        "regle_decision": "si proba(mel) >= seuil_mel -> réponse 'mel' ; sinon classe de plus grande probabilité",
        "metriques_test": {"avec_seuil": m_seuil, "sans_seuil": m_arg, "intervalle_confiance_95": ic},
        "metriques_validation": meta["metriques_val"],
        "taille_fichier_mo": round(taille_mo, 1),
        "temps_cpu_secondes": {"modele": round(t_mod, 3), "pretraitement": round(t_prep, 3)},
        "gradcam_couche_suggeree": "model.stages[-1]",
        "avertissement": "Outil pédagogique : ne constitue pas un dispositif médical ni un diagnostic.",
    }
    json.dump(conf, open(f"{exp}/config.json", "w"), indent=2, ensure_ascii=False)
    exemple = f"{HERE}/exemple_inference.py"
    if os.path.exists(exemple):
        shutil.copy(exemple, f"{exp}/exemple_inference.py")

    print(f"\nExport prêt dans {exp} : modele_final.pth ({taille_mo:.1f} Mo, limite 250), config.json, exemple_inference.py")
    print(f"Temps CPU : modèle {t_mod:.2f} s + prétraitement {t_prep:.2f} s par image (limite 3 s)")
    print("Le test est maintenant utilisé : ne le relance pas pour changer le score.")


if __name__ == "__main__":
    main()
