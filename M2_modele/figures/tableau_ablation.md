| Changement | F1 macro | Balanced acc. | Recall mel | Accuracy |
|---|---|---|---|---|
| Baseline : modèle andy279 non modifié (fuite possible) | 0.884 | 0.934 | 0.859 | 0.884 |
| Baseline andy279, images hors fuite seulement | 0.786 | 0.866 | 0.692 | 0.798 |
| E1 : ImageNet, dernière couche seule | 0.607 | 0.597 | 0.465 | 0.787 |
| E2 : fine-tuning complet | 0.723 | 0.709 | 0.606 | 0.870 |
| E3 : E2 + augmentations (M1) | 0.736 | 0.696 | 0.665 | 0.858 |
| E4 : E3 + rééquilibrage des classes (M1) | 0.751 | 0.744 | 0.747 | 0.831 |
| E5 : E4 + prétraitement M1 (poils, couleurs) | 0.711 | 0.711 | 0.647 | 0.815 |
| E10 : E4 + flou/bruit/JPEG à l'entraînement | 0.684 | 0.678 | 0.682 | 0.798 |
| E6 : E4 + résolution 288 | 0.734 | 0.743 | 0.753 | 0.851 |
| E9 : E4 avec ResNet50 | 0.601 | 0.698 | 0.688 | 0.683 |
| E7 : E3 + perte pondérée | 0.743 | 0.738 | 0.647 | 0.852 |
| E8 : E3 + Focal Loss | 0.737 | 0.704 | 0.618 | 0.853 |
| tta_e4_balanced | 0.759 | 0.756 | 0.747 | 0.842 |
| ens_e4_balanced_e9_resnet50 | 0.759 | 0.768 | 0.759 | 0.830 |
