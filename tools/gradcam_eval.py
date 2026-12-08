"""Évaluation de Grad-CAM avec les masques de lésion (préparé par M1).

Utilisation (M3) :
    from gradcam_eval import load_pair, hot_in_lesion
    img, mask = load_pair("gradcam_eval", "ISIC_0024306", size=224)
    score = hot_in_lesion(heatmap, mask)   # heatmap : tableau 224x224 de valeurs >= 0
"""
import cv2, numpy as np


def load_pair(eval_dir, image_id, size=224):
    """Image RGB et masque (0/1) en size x size, alignés pixel par pixel avec ce que voit le modèle."""
    img = cv2.cvtColor(cv2.imread(f"{eval_dir}/images/{image_id}.jpg"), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.imread(f"{eval_dir}/masques/{image_id}.png", cv2.IMREAD_GRAYSCALE)
    mask = (cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    return img, mask


def hot_in_lesion(heatmap, mask, seuil=0.5):
    """Part (0 à 1) de la zone chaude de la heatmap qui se trouve dans la lésion.
    Zone chaude = pixels au-dessus de `seuil` x le maximum. Objectif du cahier des charges : >= 0.90."""
    h = np.asarray(heatmap, dtype=np.float32)
    if h.shape != mask.shape:
        h = cv2.resize(h, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR)
    if h.max() <= 0:
        return 0.0
    chaud = h >= seuil * h.max()
    return float((chaud & (mask > 0)).sum() / chaud.sum())
