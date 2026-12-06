"""Images exemples pour le rapport : photo | carte Grad-CAM | masque de la lésion, côte à côte.

Usage : python tools/gradcam_examples.py --images <dossier> --masks <dossier masques> --n 3
        (ou --ids ISIC_0024306 ISIC_0024307 pour choisir les images)
Le masque porte le nom de l'image + _segmentation.png (modifiable avec --suffix).
Produit un PNG par image dans --out (défaut : exemples_gradcam/) et affiche le score hot_in_lesion.
"""
import argparse
import base64
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    import main as api
    from tools.eval_gradcam import hot_in_mask
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--masks", required=True)
    ap.add_argument("--n", type=int, default=3); ap.add_argument("--ids", nargs="*")
    ap.add_argument("--suffix", default="_segmentation.png"); ap.add_argument("--out", default="exemples_gradcam")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    if api.CLF is None:
        sys.exit("Modèle absent : mettre models/modele_final.pth et remplir model_config.json")
    from gradcam import cam_map
    Path(a.out).mkdir(exist_ok=True)
    if a.ids:
        files = [Path(a.images) / f"{i}.jpg" for i in a.ids]
    else:
        files = [p for p in sorted(Path(a.images).glob("*.jpg")) if (Path(a.masks) / f"{p.stem}{a.suffix}").exists()][: a.n]
    S = 300
    for p in files:
        mp = Path(a.masks) / f"{p.stem}{a.suffix}"
        img, r = api.analyze(p.read_bytes())
        x = api.CLF.preprocess(img)
        probs = api.CLF.probs(x)
        k, _ = api.decide(probs, api.MEL_THRESHOLD)
        cam = cam_map(api.CLF, x, api.CLF.reorder[k])
        mask = np.asarray(Image.open(mp).convert("L").resize(cam.shape[::-1], Image.NEAREST)) > 127
        score = hot_in_mask(cam, mask, a.thr)
        heat = Image.open(io.BytesIO(base64.b64decode(r["heatmap"]))).convert("RGB").resize((S, S))
        panels = [img.resize((S, S)), heat, Image.fromarray((mask * 255).astype("uint8")).convert("RGB").resize((S, S))]
        sheet = Image.new("RGB", (3 * S, S + 40), "white")
        for i, im in enumerate(panels):
            sheet.paste(im, (i * S, 40))
        d = ImageDraw.Draw(sheet)
        d.text((6, 4), f"{p.stem} | prédit : {r['class_code']} ({r['risk']}, conf. {r['confidence']:.2f})", fill="black")
        d.text((6, 20), f"hot_in_lesion = {score * 100:.0f} %    [photo | Grad-CAM | masque]", fill="black")
        out = Path(a.out) / f"{p.stem}_gradcam.png"
        sheet.save(out)
        print(f"{p.stem}: classe {r['class_code']}, hot_in_lesion {score * 100:.1f} % -> {out}")


if __name__ == "__main__":
    main()