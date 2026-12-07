"""Images exemples pour le rapport : photo | carte Grad-CAM | masque de la lésion, côte à côte.

Dossier d'évaluation de M1 : <eval-dir>/images/<id>.jpg et <eval-dir>/masques/<id>.png
Usage : python tools/gradcam_examples.py --eval-dir gradcam_eval --n 3
        (ou --ids ISIC_0024306 ISIC_0024307 pour choisir les images)
Produit un PNG par image dans --out (défaut : exemples_gradcam/) avec le score hot_in_lesion.
"""
import argparse
import base64
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.gradcam_eval import hot_in_lesion, load_pair  # noqa: E402


def main():
    import main as api
    from gradcam import cam_map
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="gradcam_eval"); ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--ids", nargs="*"); ap.add_argument("--out", default="exemples_gradcam")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    if api.CLF is None:
        sys.exit("Modèle absent : mettre models/modele_final.pth et remplir model_config.json")
    d = Path(a.eval_dir)
    ids = a.ids or [p.stem for p in sorted((d / "images").glob("*.jpg")) if (d / "masques" / f"{p.stem}.png").exists()][: a.n]
    Path(a.out).mkdir(exist_ok=True)
    S = 300
    for i in ids:
        img, r = api.analyze((d / "images" / f"{i}.jpg").read_bytes())
        x = api.CLF.preprocess(img)
        k, _ = api.decide(api.CLF.probs(x), api.MEL_THRESHOLD)
        cam = cam_map(api.CLF, x, api.CLF.reorder[k])
        _, mask = load_pair(a.eval_dir, i, size=cam.shape[0])
        score = hot_in_lesion(cam, mask, a.thr)
        heat = Image.open(io.BytesIO(base64.b64decode(r["heatmap"]))).convert("RGB").resize((S, S))
        panels = [img.resize((S, S)), heat, Image.fromarray(mask * 255).convert("RGB").resize((S, S))]
        sheet = Image.new("RGB", (3 * S, S + 40), "white")
        for j, im in enumerate(panels):
            sheet.paste(im, (j * S, 40))
        dr = ImageDraw.Draw(sheet)
        dr.text((6, 4), f"{i} | prédit : {r['class_code']} ({r['risk']}, conf. {r['confidence']:.2f})", fill="black")
        dr.text((6, 20), f"hot_in_lesion = {score * 100:.0f} %    [photo | Grad-CAM | masque]", fill="black")
        out = Path(a.out) / f"{i}_gradcam.png"
        sheet.save(out)
        print(f"{i}: classe {r['class_code']}, hot_in_lesion {score * 100:.1f} % -> {out}")


if __name__ == "__main__":
    main()