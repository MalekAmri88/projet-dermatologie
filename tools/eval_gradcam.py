"""Mesure la qualité de Grad-CAM : part de la zone chaude située dans le masque de la lésion.

Usage : python tools/eval_gradcam.py --images dossier_images --masks dossier_masques [--thr 0.5]
Les masques ISIC 2018 portent le nom <id>_segmentation.png ; images <id>.jpg. Objectif : >= 90 %.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def hot_in_mask(cam: np.ndarray, mask: np.ndarray, thr: float = 0.5) -> float:
    """cam (H,W) dans [0,1] ; mask booléen (H,W). Renvoie la part (0..1) des pixels chauds dans le masque."""
    hot = cam >= thr
    return float((hot & mask).sum() / hot.sum()) if hot.any() else 0.0


def main():
    import main as api
    from gradcam import cam_map
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--masks", required=True)
    ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--out", default="gradcam_scores.json")
    a = ap.parse_args()
    if api.CLF is None:
        sys.exit("Modèle absent : mettre models/model.pth et remplir model_config.json")
    scores = {}
    for p in sorted(Path(a.images).glob("*.jpg")):
        mp = Path(a.masks) / f"{p.stem}_segmentation.png"
        if not mp.exists():
            continue
        img = api.load_image(p.read_bytes())
        x = api.CLF.preprocess(img)
        probs = api.CLF.probs(x)
        k = max(range(len(probs)), key=probs.__getitem__)
        cam = cam_map(api.CLF, x, api.CLF.reorder[k])
        mask = np.asarray(Image.open(mp).convert("L").resize(cam.shape[::-1], Image.NEAREST)) > 127
        scores[p.stem] = hot_in_mask(cam, mask, a.thr)
    v = np.array(list(scores.values()))
    summary = {"n": len(v), "mean": float(v.mean()) if len(v) else None,
               "share_images_ge_90": float((v >= 0.9).mean()) if len(v) else None}
    Path(a.out).write_text(json.dumps({"summary": summary, "scores": scores}, indent=1))
    print(summary)


if __name__ == "__main__":
    main()