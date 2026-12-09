# Vidéo de démo M3 : 2 à 3 minutes (vidéo de secours)

Enregistrer l'écran (Xbox Game Bar : Win+G, ou OBS), micro activé. API lancée avec le vrai modèle.

| Temps | Écran | Ce que je dis |
|---|---|---|
| 0:00 – 0:15 | Terminal : `uvicorn main:app`, puis http://localhost:8000/health | « Voici l'API du projet. Elle tourne avec le modèle final de M2 : `model` vaut `real`. » |
| 0:15 – 1:00 | `/docs`, `POST /predict`, envoi d'une image (bénin) | « J'envoie une image dermoscopique. L'API vérifie le format, supprime l'EXIF, puis renvoie la classe, le niveau de risque, les 7 probabilités et la heatmap Grad-CAM. » Montrer le JSON. |
| 1:00 – 1:30 | Une image de mélanome ou à faible confiance | « Ici, la probabilité de mélanome dépasse le seuil de 0,1 fixé par M2 : l'API répond mélanome, avec l'alerte d'incertitude, car la confiance est faible. » |
| 1:30 – 2:00 | Une image floue ou très compressée | « Sur une image floue, l'API signale que le modèle est moins fiable : champ `quality_warnings`. » |
| 2:00 – 2:30 | `POST /report`, ouverture du PDF | « `/report` produit le rapport PDF : image, prédiction, risque, probabilités, heatmap, date et avertissement médical. » |
| 2:30 – 3:00 | Interface de M4 (si prête) ou `pytest tests` | « L'interface de M4 appelle cette API. Les tests automatiques vérifient les routes, l'EXIF et le seuil. Cet outil aide à la décision, il ne remplace pas un médecin. » |

Choisir 4 images : un bénin, un précancéreux, un malin, un cas incertain (comme pour la démo en direct de M4).