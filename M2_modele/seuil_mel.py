"""
seuil_mel.py : choisit le seuil de probabilité à partir duquel on répond « mélanome ».
Utilise UNIQUEMENT les probabilités de VALIDATION de l'essai (rien du test). Pas besoin de GPU.

  python seuil_mel.py --essai e4_balanced              # cible : recall de mel >= 0.85
  python seuil_mel.py --essai e4_balanced --cible 0.80
Écrit runs/<essai>/seuil.json et seuil_mel.png.
"""
import argparse, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import metriques, appliquer_seuil

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--essai", required=True)
    p.add_argument("--cible", type=float, default=0.85, help="recall de mel visé sur la validation")
    a = p.parse_args()

    run = f"{HERE}/runs/{a.essai}"
    meta = json.load(open(f"{run}/meta.json", encoding="utf-8"))
    noms = meta["classes_ordre_officiel"]
    i_mel = noms.index("mel")
    P, Y = np.load(f"{run}/val_probs.npy"), np.load(f"{run}/val_y.npy")
    base = metriques(Y, P.argmax(1), noms)
    n_mel = int((Y == i_mel).sum())
    print(f"Essai {a.essai} : {len(Y)} images de validation dont {n_mel} mélanomes")
    print(f"Sans seuil (réponse = classe la plus probable) : {base}\n")

    lignes = []
    for t in np.round(np.arange(0.02, 0.99, 0.02), 2):
        pred = appliquer_seuil(P, i_mel, t)
        m = metriques(Y, pred, noms)
        tp = int(((pred == i_mel) & (Y == i_mel)).sum()); n_pred = int((pred == i_mel).sum())
        lignes.append({"seuil": float(t), **m, "precision_mel": round(tp / max(n_pred, 1), 4), "mel_predits": n_pred})

    ok = [l for l in lignes if l["recall_mel"] >= a.cible]
    if ok:                                          # on garde, parmi les seuils qui atteignent la cible, le meilleur F1
        choix = max(ok, key=lambda l: (l["f1_macro"], l["seuil"]))
        atteint = True
    else:                                           # cible inatteignable : on maximise le recall sans trop sacrifier le F1
        perm = [l for l in lignes if l["f1_macro"] >= base["f1_macro"] - 0.05] or lignes
        choix = max(perm, key=lambda l: (l["recall_mel"], l["seuil"]))
        atteint = False

    print(f"{'seuil':>6} {'recall mel':>11} {'précision mel':>14} {'mel prédits':>12} {'F1 macro':>9} {'bal.acc':>8}")
    for l in lignes:
        if abs(l["seuil"] * 100 % 10) < 1e-6 or l["seuil"] == choix["seuil"]:
            marque = "  <-- choix" if l["seuil"] == choix["seuil"] else ""
            print(f"{l['seuil']:>6.2f} {l['recall_mel']:>11.3f} {l['precision_mel']:>14.3f} {l['mel_predits']:>12d} "
                  f"{l['f1_macro']:>9.3f} {l['balanced_acc']:>8.3f}{marque}")

    print(f"\nSeuil choisi : {choix['seuil']:.2f}")
    print(f"  recall mel {choix['recall_mel']:.3f} (sans seuil : {base['recall_mel']:.3f}) | "
          f"précision mel {choix['precision_mel']:.3f} | F1 macro {choix['f1_macro']:.3f} (sans seuil : {base['f1_macro']:.3f})")
    if not atteint:
        print(f"  ATTENTION : la cible de recall {a.cible} n'est atteinte par aucun seuil sur la validation.")
    print("  Rappel : ce seuil est ajusté sur la validation ; c'est le TEST (une seule fois) qui dira s'il tient.")

    json.dump({"seuil_mel": choix["seuil"], "cible_recall_mel": a.cible, "cible_atteinte_en_validation": atteint,
               "validation_avec_seuil": choix, "validation_sans_seuil": base},
              open(f"{run}/seuil.json", "w"), indent=2, ensure_ascii=False)

    ts = [l["seuil"] for l in lignes]
    plt.figure(figsize=(7, 4.5))
    plt.plot(ts, [l["recall_mel"] for l in lignes], label="recall mel")
    plt.plot(ts, [l["precision_mel"] for l in lignes], label="précision mel")
    plt.plot(ts, [l["f1_macro"] for l in lignes], label="F1 macro")
    plt.axhline(a.cible, color="gray", ls=":", label=f"cible recall {a.cible}")
    plt.axvline(choix["seuil"], color="red", ls="--", label=f"seuil choisi {choix['seuil']:.2f}")
    plt.xlabel("seuil sur la probabilité de « mel »"); plt.ylabel("valeur (validation)"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{run}/seuil_mel.png", dpi=150)
    print(f"\nFichiers écrits : {run}/seuil.json et seuil_mel.png")


if __name__ == "__main__":
    main()
