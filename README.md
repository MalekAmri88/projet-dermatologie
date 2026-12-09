# API Dermatologie (M3) : classification, Grad-CAM, rapport PDF

API FastAPI du projet « dermatologie » : elle reçoit une image dermoscopique, renvoie le type de lésion
parmi 7 classes, un niveau de risque, un indice de confiance, la zone de l'image qui a guidé la décision
(Grad-CAM) et peut produire un rapport PDF.

> **Outil pédagogique d'aide à la décision. Il ne constitue pas un dispositif médical et ne remplace pas
> l'avis d'un médecin.**

## Structure

```
M3_api/
├── main.py              API : routes /health, /predict, /report, pipeline d'analyse
├── model_loader.py      chargement du modèle de M2 (timm), prétraitement, ordre des classes
├── gradcam.py           carte Grad-CAM + superposition (PNG base64)
├── quality.py           avertissement qualité d'image (flou, JPEG très compressé)
├── report.py            rapport PDF (ReportLab)
├── classes.json         classes officielles, noms français, niveau de risque (M1)
├── model_config.json    configuration du modèle final (M2) et seuils
├── models/              y placer modele_final.pth (NON versionné)
├── tools/               outils de mesure (voir plus bas)
└── tests/test_api.py    tests pytest
```

## Installation et lancement

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows (PowerShell)   |   source .venv/bin/activate (Mac/Linux)
pip install -r requirements.txt
```
1. Copier `modele_final.pth` (Drive de M2) dans `models/`. **Ne jamais le publier sur GitHub.**
2. Lancer : `uvicorn main:app --reload`
3. Ouvrir http://localhost:8000/health : il doit afficher `"model":"real"`. Avec `"dummy"`, l'API renvoie
   des résultats **factices** (poids introuvables).
4. Tester sur http://localhost:8000/docs.

Pour Docker, installer PyTorch en version CPU : `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

## Routes

| Route | Entrée | Sortie |
|---|---|---|
| `GET /health` | | `{"status":"ok","model":"real"\|"dummy"}` |
| `POST /predict` | image (champ `file`, JPG/PNG/TIFF, 15 Mo max) | JSON ci-dessous |
| `POST /report` | image (champ `file`) | PDF (image, prédiction, risque, probabilités, heatmap, date, avertissement) |

Erreurs : `415` format refusé ou fichier illisible, `413` fichier trop gros.

## Format JSON de `/predict`

| Champ | Type | Contenu |
|---|---|---|
| `class_id` | entier 0-6 | numéro officiel de la classe prédite |
| `class_code` | texte | code HAM10000 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) |
| `label` | texte | nom français |
| `risk` | texte | `bénin`, `précancéreux` ou `malin` |
| `confidence` | 0-1 | probabilité de la classe retenue |
| `probabilities` | objet | 7 probabilités, clés = codes de classes |
| `uncertain` | booléen | `true` si `confidence` < 0,6 |
| `mel_threshold_triggered` | booléen | `true` si « mélanome » est retenu grâce au seuil de M2 |
| `quality_warnings` | liste | avertissements `{"code","message","value"}` : `blur`, `jpeg_compressed` (liste vide si RAS) |
| `heatmap` | texte | PNG en base64 (sans préfixe `data:`) : Grad-CAM superposé à l'image |
| `inference_time_ms` | entier | temps de traitement |

Le format ne change plus sans accord de M3 et M4.

## Règles de décision

- **Prétraitement** (identique à l'entraînement de M2) : RGB, `cv2.resize` 224×224 `INTER_LINEAR`, normalisation ImageNet.
  Aucun nettoyage d'image : le modèle final travaille sur les images originales.
- **Classes** : l'ordre vient uniquement de `classes.json`. La sortie `j` du modèle est la classe officielle `j`.
- **Seuil mélanome** : si P(mel) ≥ 0,10, l'API répond « mélanome » (choisi par M2 sur la validation pour détecter
  davantage de mélanomes) ; sinon, classe de plus forte probabilité.
- **Incertitude** : alerte si la probabilité de la classe retenue est < 0,6. Avec le seuil mélanome, une réponse
  « mélanome » peut avoir une faible confiance : c'est volontaire, elle s'accompagne alors de l'alerte.
- **Qualité d'image** : M2 et M1 ont mesuré une forte perte de fiabilité sur images floues, bruitées ou très compressées.
  L'API avertit (sans bloquer) si l'image est floue (variance du Laplacien < `blur_threshold`) ou très compressée
  (qualité JPEG estimée < `jpeg_quality_min`). Le bruit n'est pas détecté. Seuils réglables dans `model_config.json`
  (`python tools/calibrate_quality.py --images <dossier>`).
- **Confidentialité** : les métadonnées EXIF sont supprimées dès la lecture de l'image.

## Grad-CAM

`pytorch-grad-cam` appliqué à la dernière couche convolutive du ConvNeXt (`model.stages[-1]`), pour la classe
**retenue**. La carte est grossière (7×7 zones agrandies) : elle indique où le modèle regarde, pas pourquoi.

## Outils de mesure (`tools/`)

| Commande | Mesure |
|---|---|
| `python tools/bench_inference.py --images <dossier> --n 50` | temps d'inférence sur CPU (objectif ≤ 3 s) |
| `python tools/check_exif.py --images <dossier> --n 50` | EXIF supprimé, temps ≤ 3 s |
| `python tools/gradcam_gallery.py --images <dossier> --n 20` | galerie photo / heatmap |
| `python tools/eval_gradcam.py --eval-dir gradcam_eval` | `hot_in_lesion` : part de la zone chaude dans la lésion (objectif ≥ 90 %), avec le jeu et la fonction de M1 (`tools/gradcam_eval.py`) |
| `python tools/gradcam_examples.py --eval-dir gradcam_eval --n 3` | photo / Grad-CAM / masque pour le rapport |
| `python tools/calibrate_quality.py --images <dossier>` | seuils d'avertissement flou / JPEG |

Tests : `pytest tests`.

## Résultats (à compléter avec les mesures réelles)

| Mesure | Valeur | Objectif |
|---|---|---|
| Score Grad-CAM `hot_in_lesion` moyen | [__] % sur [__] images | ≥ 90 % |
| Temps de réponse moyen de `/predict` | [__] s (CPU : [__]) | ≤ 3 s |
| EXIF supprimé | [oui / non], vérifié sur [__] images | oui |

## Limites

- Images dermoscopiques uniquement ; peaux claires majoritaires dans HAM10000.
- Le modèle perd en fiabilité sur les images floues, bruitées ou très compressées (voir `quality_warnings`).
- Grad-CAM n'est pas une preuve : une carte bien placée ne garantit pas une prédiction juste.
- Ne pas publier de poids de modèle ni de jeu d'images dans ce dépôt.