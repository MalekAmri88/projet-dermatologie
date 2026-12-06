# Projet Dermatologie : aide à la classification des lésions cutanées

Prototype qui analyse une image dermoscopique (HAM10000), identifie le type de
lésion parmi 7 classes, indique un niveau de risque et les probabilités de
chaque classe, montre une heatmap Grad-CAM et exporte un rapport PDF.

> ⚠️ Outil pédagogique, ne constitue pas un dispositif médical ni un diagnostic.

## Équipe

| Rôle | Membre |
|---|---|
| M1 : Données | Ons |
| M2 : Modèle | ... |
| M3 : Grad-CAM et API | ... |
| M4 : Interface et Docker | Malek |

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit |
| `mock_api.py` | Fausse API de test (réponse fixe), à remplacer par l'API de M3 |
| `Dockerfile` | Image de l'interface |
| `Dockerfile.api` | Image de l'API |
| `docker-compose.yml` | Lance l'API et l'interface ensemble |
| `requirements.txt` | Dépendances de l'interface |
| `requirements_api.txt` | Dépendances de la fausse API |
| `m2_fichiers/` | Fichiers fournis par M2 et M1 (classes, configuration) |

## Installation

### Prérequis

- Docker Desktop installé et démarré
- Git

### Étapes

1. Récupérer le projet :
   ```
   git clone <adresse-du-depot>
   cd projet_dermatologie_Interface
   ```
2. Lancer l'application :
   ```
   docker compose up --build
   ```
3. Ouvrir le navigateur sur http://localhost:8501
4. Pour tout arrêter : `Ctrl + C`, puis
   ```
   docker compose down
   ```

## Utilisation

1. Importer une image (JPG, PNG ou TIFF).
2. Lire le résultat : lésion la plus probable, niveau de risque
   (vert : bénin, orange : précancéreux, rouge : malin) et alerte si la
   confiance est faible.
3. Ajuster la transparence de la heatmap avec le curseur.
4. Consulter les probabilités des 7 classes.
5. Cliquer sur « Télécharger le rapport PDF ».

## Lancement sans Docker (pour développer)

```
python -m pip install -r requirements.txt -r requirements_api.txt
python -m uvicorn mock_api:app --reload
python -m streamlit run app.py
```

Lancer chaque commande `uvicorn` et `streamlit` dans un terminal différent.

## État actuel

L'interface est complète (résultat, risque, heatmap superposée avec curseur,
probabilités, rapport PDF, gestion des erreurs). Elle tourne pour l'instant
avec une **fausse API** qui renvoie toujours le même résultat. Elle sera
branchée sur l'API réelle (modèle de M2, Grad-CAM de M3).