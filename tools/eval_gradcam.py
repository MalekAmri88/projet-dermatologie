"""Mesure la qualité de Grad-CAM : part de la zone chaude située dans la lésion (hot_in_lesion).

Utilise le jeu et la fonction de M1 (tools/gradcam_eval.py). Le dossier d'évaluation contient :
    <eval-dir>/images/<id>.jpg   et   <eval-dir>/masques/<id>.png
Usage : python tools/eval_gradcam.py --eval-dir gradcam_eval [--n 100] [--thr 0.5] [--out gradcam_scores.json]
Objectif du cahier des charges : >= 90 %. La carte est celle de la classe finale retenue par l'API.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.gradcam_eval import hot_in_lesion, load_pair  # noqa: E402

hot_in_mask = hot_in_lesion  # ancien nom, conservé pour les tests


def main():
    import main as api
    from gradcam import cam_map
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default="gradcam_eval"); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--out", default="gradcam_scores.json")
    a = ap.parse_args()
    if api.CLF is None:
        sys.exit("Modèle absent : mettre models/modele_final.pth et remplir model_config.json")
    ids = sorted(p.stem for p in (Path(a.eval_dir) / "images").glob("*.jpg"))
    ids = [i for i in ids if (Path(a.eval_dir) / "masques" / f"{i}.png").exists()]
    if a.n:
        ids = ids[: a.n]
    if not ids:
        sys.exit(f"Aucune paire image/masque dans {a.eval_dir}/images et {a.eval_dir}/masques")
    scores = {}
    for i in ids:
        img = api.load_image((Path(a.eval_dir) / "images" / f"{i}.jpg").read_bytes())
        x = api.CLF.preprocess(img)
        k, _ = api.decide(api.CLF.probs(x), api.MEL_THRESHOLD)
        cam = cam_map(api.CLF, x, api.CLF.reorder[k])
        _, mask = load_pair(a.eval_dir, i, size=cam.shape[0])
        scores[i] = hot_in_lesion(cam, mask, a.thr)
    v = np.array(list(scores.values()))
    summary = {"n": len(v), "hot_in_lesion_moyen": float(v.mean()), "mediane": float(np.median(v)),
               "part_images_ge_90": float((v >= 0.9).mean())}
    
    csv = Path(a.eval_dir) / "gradcam_eval.csv"
    if csv.exists():
        import pandas as pd
        meta = pd.read_csv(csv).set_index("image_id").loc[list(scores)]
        df = pd.DataFrame({"dx": meta["dx"], "aire": meta["aire_lesion_pct"], "hot": list(scores.values())})
        g = df.groupby("dx").agg(hot=("hot", "mean"), aire=("aire", "mean"), n=("hot", "size"))
        summary["par_classe"] = {k: {"hot_in_lesion": round(r.hot, 3), "aire_pct": round(r.aire, 1), "n": int(r.n)} for k, r in g.iterrows()}
        print(g.assign(hot=(g.hot * 100).round(1)).to_string())
        
    Path(a.out).write_text(json.dumps({"summary": summary, "scores": scores}, indent=1))
    print(f"hot_in_lesion moyen = {summary['hot_in_lesion_moyen'] * 100:.1f} % sur {summary['n']} images "
          f"(médiane {summary['mediane'] * 100:.1f} %, {summary['part_images_ge_90'] * 100:.0f} % des images >= 90 %)")
    print(f"détail par image : {a.out}")


if __name__ == "__main__":
    main()