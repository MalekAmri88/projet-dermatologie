"""Chargement du modèle de M2 (torchvision) + correspondance d'ordre des classes."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

BASE = Path(__file__).parent


def _build(arch: str, n: int) -> nn.Module:
    if arch.startswith("timm:"):  # ex. "timm:convnext_tiny.fb_in22k_ft_in1k" (modèle final de M2)
        import timm
        return timm.create_model(arch.split(":", 1)[1], pretrained=False, num_classes=n)
    m = getattr(tvm, arch)(weights=None)
    if arch.startswith("efficientnet"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
    elif arch.startswith("convnext"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n)
    elif arch.startswith("resnet"):
        m.fc = nn.Linear(m.fc.in_features, n)
    else:
        raise ValueError(f"Architecture non gérée : {arch} (ajouter son cas dans _build)")
    return m


def resolve_layer(model: nn.Module, path: str) -> nn.Module:
    """'features.-1' -> model.features[-1] ; 'layer4.-1' -> model.layer4[-1]."""
    obj = model
    for part in path.split("."):
        obj = obj[int(part)] if part.lstrip("-").isdigit() else getattr(obj, part)
    return obj


class Classifier:
    def __init__(self, cfg: dict, codes_official: list[str]):
        self.cfg = cfg
        self.size = cfg["input_size"]
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        order = cfg["model_class_order"]
        assert sorted(order) == sorted(codes_official), "classes du modèle != classes.json"
        # reorder[i] = position, dans la sortie du modèle, de la classe officielle i
        self.reorder = [order.index(c) for c in codes_official]
        self.model = _build(cfg["arch"], len(order))
        obj = torch.load(BASE / cfg["weights"], map_location="cpu", weights_only=False)
        if isinstance(obj, nn.Module):
            self.model = obj
        else:
            sd = obj.get("state_dict", obj.get("model_state_dict", obj.get("model", obj)))
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
            self.model.load_state_dict(sd)
        self.model.eval()
        self.target_layer = resolve_layer(self.model, cfg["target_layer"])

    def preprocess(self, img) -> torch.Tensor:
        """Prétraitement de M2 : RGB, resize carré 224x224, (pixel/255 - mean) / std.
        "resize": "cv2_linear" (défaut du modèle final, comme exemple_inference.py) ou "pil"."""
        if self.cfg.get("resize") == "cv2_linear":
            import cv2
            a = cv2.resize(np.asarray(img), (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        else:
            a = np.asarray(img.resize((self.size, self.size)))
        x = torch.from_numpy(a.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        return (x - self.mean) / self.std

    @torch.no_grad()
    def probs(self, x: torch.Tensor) -> list[float]:
        p = torch.softmax(self.model(x), dim=1)[0].numpy()
        return p[self.reorder].tolist()  # ordre officiel de classes.json