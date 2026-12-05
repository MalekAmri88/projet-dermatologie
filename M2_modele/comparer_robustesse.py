"""
comparer_robustesse.py : figure qui compare la robustesse de deux modèles (par défaut le modèle final et E10),
à partir des tableaux déjà créés par robustesse_modele.py (jeu « val », 1 532 images).

  python comparer_robustesse.py                          # modele_final (E4) contre e10_robust
  python comparer_robustesse.py --a modele_final --b e10_robust
Écrit figures/robustesse/comparaison_<a>_<b>.png et affiche un tableau.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def lire(nom, mode):
    f = f"{HERE}/figures/robustesse/{nom}/robustesse_val_{mode}.csv"
    assert os.path.exists(f), f"{f} introuvable : lance d'abord python robustesse_modele.py (--essai {nom} si ce n'est pas le modèle final)"
    return pd.read_csv(f, index_col=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", default="modele_final")
    p.add_argument("--b", default="e10_robust")
    a = p.parse_args()

    A_sans, B_sans = lire(a.a, "sans_seuil"), lire(a.b, "sans_seuil")
    A_avec, B_avec = lire(a.a, "avec_seuil"), lire(a.b, "avec_seuil")
    cond = A_sans.index.tolist()
    n_mel = int(A_sans["n_melanomes"].iloc[0])

    tab = pd.DataFrame({
        f"F1 {a.a}": A_sans["f1_macro"], f"F1 {a.b}": B_sans["f1_macro"],
        f"mel {a.a}": A_sans["melanomes_detectes"], f"mel {a.b}": B_sans["melanomes_detectes"],
        f"mel+seuil {a.a}": A_avec["melanomes_detectes"], f"mel+seuil {a.b}": B_avec["melanomes_detectes"]})
    print(f"Mélanomes détectés sur {n_mel} (« mel » = sans seuil, « mel+seuil » = avec le seuil de chaque modèle)")
    print(tab.round(3).to_string())

    x = np.arange(len(cond)); w = 0.38
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    panneaux = [(ax[0], A_sans["f1_macro"], B_sans["f1_macro"], "F1 macro (sans seuil)", "%.2f", 1.0),
                (ax[1], A_sans["melanomes_detectes"], B_sans["melanomes_detectes"], f"Mélanomes détectés sur {n_mel} (sans seuil)", "%d", n_mel * 1.1),
                (ax[2], A_avec["melanomes_detectes"], B_avec["melanomes_detectes"], f"Mélanomes détectés sur {n_mel} (avec le seuil de chaque modèle)", "%d", n_mel * 1.1)]
    for axe, va, vb, titre, fmt, ymax in panneaux:
        b1 = axe.bar(x - w / 2, va, w, label=a.a, color="#5b7db1"); b2 = axe.bar(x + w / 2, vb, w, label=a.b, color="#e0a030")
        axe.bar_label(b1, fmt=fmt, fontsize=7); axe.bar_label(b2, fmt=fmt, fontsize=7)
        axe.set_xticks(x, cond, rotation=30, ha="right"); axe.set_ylim(0, ymax); axe.set_title(titre, fontsize=10); axe.grid(axis="y", alpha=.3)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"Robustesse : {a.a} contre {a.b} (validation complète)")
    plt.tight_layout()
    sortie = f"{HERE}/figures/robustesse/comparaison_{a.a}_{a.b}.png"
    plt.savefig(sortie, dpi=200); plt.close()
    print("Figure écrite :", sortie)


if __name__ == "__main__":
    main()
