"""
exemple_inference.py : comment utiliser le modèle final (pour M3, API et Grad-CAM).
Dépendances : torch, timm, numpy, opencv-python-headless. Fichiers nécessaires à côté : modele_final.pth et config.json.

  python exemple_inference.py chemin/vers/image.jpg
"""
import json, sys
import numpy as np
import cv2
import torch
import timm


def charger(dossier="."):
    cfg = json.load(open(f"{dossier}/config.json", encoding="utf-8"))
    model = timm.create_model(cfg["architecture"], pretrained=False, num_classes=cfg["num_classes"])
    model.load_state_dict(torch.load(f"{dossier}/{cfg['fichier_poids']}", map_location="cpu"))
    return model.eval(), cfg


def preparer(image, cfg):
    """image = chemin du fichier OU tableau BGR (cv2). Reproduit EXACTEMENT le traitement d'entraînement."""
    if isinstance(image, str):
        image = cv2.imread(image)
        assert image is not None, "image illisible"
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    _, h, w = cfg["input_size"]
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    mean = np.array(cfg["normalisation"]["mean"], np.float32)
    std = np.array(cfg["normalisation"]["std"], np.float32)
    x = (rgb.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0)


def predire(image, model, cfg):
    x = preparer(image, cfg)
    with torch.inference_mode():
        probs = torch.softmax(model(x).float(), 1)[0].numpy()
    noms = cfg["classes_ordre_officiel"]
    i = int(probs.argmax())
    if probs[noms.index("mel")] >= cfg["seuil_mel"]:     # règle de décision avec le seuil de mel
        i = noms.index("mel")
    return {"classe": noms[i], "probabilites": {n: round(float(p), 4) for n, p in zip(noms, probs)}}


if __name__ == "__main__":
    model, cfg = charger(".")
    print(json.dumps(predire(sys.argv[1], model, cfg), indent=2, ensure_ascii=False))
