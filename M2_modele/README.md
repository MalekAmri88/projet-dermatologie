# M2 : modèle de classification des lésions cutanées (HAM10000)

Classification d'images dermoscopiques en 7 types de lésions (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).
Modèle final : **ConvNeXt-Tiny** pré-entraîné sur ImageNet, ajusté sur nos données (essai **E4**), avec un seuil de
décision pour le mélanome. Outil pédagogique : ne constitue pas un dispositif médical.

## Résultats (jeu de test, utilisé une seule fois, 1 481 images dont 165 mélanomes)

| Mesure | Valeur |
|---|---|
| F1 macro | 0,765 (IC 95 % : 0,72 à 0,80) |
| Balanced accuracy | 0,787 |
| Accuracy | 0,831 |
| Recall mélanome (seuil 0,10) | 0,824 (IC 95 % : 0,77 à 0,88) |
| Précision mélanome | 0,50 |
| Recall des lésions malignes (`bcc` + `mel`) | 0,831 |
| Taille du modèle / inférence CPU | 111,4 Mo / 0,06 s par image |

Objectifs du cahier des charges **non atteints** : accuracy ≥ 0,88, recall mélanome ≥ 0,85, recall des malins ≥ 0,90.
Détails, tableau d'ablation et limites : voir le rapport et `figures/`.

## Contenu du dossier

| Fichier | Rôle |
|---|---|
| `common.py` | Fonctions partagées : données, modèle, métriques, seuil, intervalles de confiance |
| `train.py` | Un essai d'entraînement par commande ; ajoute une ligne à `ablation.csv` |
| `ham_dataset.py` | Chargeur et augmentations de M1 |
| `preprocess.py` | Crée les dossiers d'images (originales, sans poils, sans poils + couleurs) avec le code de M1 |
| `seuil_mel.py` | Choisit le seuil du mélanome sur la **validation** |
| `finaliser.py` | Évaluation **unique** sur le test et export pour M3 (protégé : refuse de recommencer) |
| `comparer_propre.py` | Compare le modèle à la baseline sur les images hors fuite |
| `exporter_val_propre.py` | Crée `val_propre.csv` (validation sans lésions vues par la baseline) |
| `robustesse_modele.py`, `comparer_robustesse.py` | Test de robustesse avec les dégradations de M1 |
| `tta_val.py`, `ensemble_val.py` | TTA et ensemble (validation uniquement) |
| `figures_finales.py` | Figures du rapport et vérification du cahier des charges |
| `ajouter_essai.py` | Ajoute à `ablation.csv` un essai déjà terminé |
| `exemple_inference.py` | Exemple d'utilisation du modèle final (pour l'API) |
| `ablation.csv` | Tableau d'ablation (baselines, E1 à E10, TTA, ensemble) |
| `figures/` | Courbes d'apprentissage, matrice de confusion, ablation, robustesse |

**Hors Git** (trop lourds ou générés) : `modele_final.pth` (partagé par Drive), `export/`, `runs/`, `*.npy`, `*.npz`,
`data/`, `.venv/`.

## Utiliser le modèle final

Les fichiers `modele_final.pth`, `config.json` et `exemple_inference.py` sont dans le dossier `export/` (Drive).
`config.json` contient l'ordre des classes (la sortie `j` du modèle est la classe officielle `j`), le prétraitement
exact, le seuil du mélanome et les métriques.

```bash
pip install torch torchvision timm numpy opencv-python-headless
cd export
python exemple_inference.py chemin/vers/image.jpg
```

Prétraitement : lecture RGB, redimensionnement direct en 224×224 (`cv2.INTER_LINEAR`), normalisation
`(pixel/255 - moyenne) / écart-type` (moyenne `[0.485, 0.456, 0.406]`, écart-type `[0.229, 0.224, 0.225]`).
Aucun nettoyage d'image n'est nécessaire. Règle de décision : si la probabilité de `mel` atteint `seuil_mel`, la réponse
est `mel`, sinon la classe de plus grande probabilité.

## Reproduire les résultats

Prérequis : Python 3.12 ou plus, GPU conseillé, et dans `~/projet/data` : `splits.csv`, `classes.json`,
`class_weights.csv` et les images HAM10000 (dossier `ham/`).

```bash
pip install torch torchvision timm albumentations opencv-python-headless scikit-learn pandas matplotlib huggingface_hub

python preprocess.py --mode orig                       # dossier d'images plat (liens)
python preprocess.py --mode drcolor                    # facultatif : images prétraitées (E5)

# essais (une graine : 42)
python train.py --essai e1_tete --phase head --epochs 5 --lr 1e-3
python train.py --essai e2_finetune --phase full --epochs 12 --lr 1e-4
python train.py --essai e3_augment --epochs 12 --augment
python train.py --essai e4_balanced --epochs 12 --augment --balanced        # modèle final
python train.py --essai e5_m1 --epochs 12 --augment --balanced --images drcolor

python seuil_mel.py --essai e4_balanced                # seuil du mélanome (validation)
python finaliser.py --essai e4_balanced --baseline     # test + export : À NE LANCER QU'UNE FOIS
python comparer_propre.py --essai e4_balanced
python figures_finales.py --essai e4_balanced

python exporter_val_propre.py                          # puis la robustesse
python robustesse_modele.py --baseline-csv robustesse_resultats.csv
```

Les essais E6 à E10 (résolution, pertes, ResNet50, dégradations à l'entraînement) utilisent les options
`--size`, `--poids`, `--loss focal`, `--arch`, `--robust-aug` de `train.py` (voir son en-tête).

## Règles suivies

- Découpage par lésion (fichier de M1) ; toutes les décisions sont prises sur la validation.
- Le jeu de test n'est utilisé qu'une fois, pour le modèle final.
- Les essais sont comparés un changement à la fois ; un écart de F1 macro inférieur à environ 0,02 est considéré comme du bruit
  (une seule graine par essai).

## Limites

Images dermoscopiques uniquement ; peaux claires majoritaires dans HAM10000 ; peu de mélanomes (165 au test) ;
classes `df` et `vasc` très rares ; la moitié des mélanomes annoncés sont de fausses alertes (précision 0,50) ;
une seule graine par essai ; baseline évaluée avec une fuite de données (environ 70 % de lésions déjà vues).
