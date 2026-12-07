import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from main import app  # noqa: E402

client = TestClient(app)


def img_bytes(fmt="PNG", exif=False):
    im = Image.new("RGB", (64, 64), (120, 80, 60))
    buf = io.BytesIO()
    if exif:
        e = Image.Exif(); e[0x010F] = "Camera"
        im.save(buf, format=fmt, exif=e)
    else:
        im.save(buf, format=fmt)
    return buf.getvalue()


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict_valid():
    r = client.post("/predict", files={"file": ("a.png", img_bytes("PNG"), "image/png")})
    assert r.status_code == 200
    j = r.json()
    for k in ["class_id", "class_code", "label", "risk", "probabilities", "uncertain", "heatmap", "inference_time_ms"]:
        assert k in j
    assert len(j["probabilities"]) == 7
    assert abs(sum(j["probabilities"].values()) - 1) < 0.01


def test_formats_accepted():
    for fmt in ["JPEG", "TIFF"]:
        r = client.post("/predict", files={"file": ("a", img_bytes(fmt), "image/x")})
        assert r.status_code == 200


def test_format_refused():
    r = client.post("/predict", files={"file": ("a.bmp", img_bytes("BMP"), "image/bmp")})
    assert r.status_code == 415
    r = client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_exif_removed():
    from main import load_image
    clean = load_image(img_bytes("JPEG", exif=True))
    assert len(clean.getexif()) == 0


def test_real_model_pipeline(tmp_path, monkeypatch):
    """Modèle aléatoire : vérifie Grad-CAM, ordre des classes et réponse."""
    import json, torch, main
    from model_loader import Classifier, _build
    cfg = json.loads((Path(main.BASE) / "model_config.json").read_text(encoding="utf-8"))
    # ordre du modèle volontairement différent de classes.json
    cfg["model_class_order"] = ["nv", "mel", "akiec", "bcc", "bkl", "df", "vasc"]
    cfg["weights"] = str(tmp_path / "m.pth")
    torch.save(_build(cfg["arch"], 7).state_dict(), cfg["weights"])
    clf = Classifier(cfg, [c["code"] for c in main.CLASSES])
    monkeypatch.setattr(main, "CLF", clf)
    r = client.post("/predict", files={"file": ("a.png", img_bytes("PNG"), "image/png")})
    assert r.status_code == 200
    j = r.json()
    assert len(j["heatmap"]) > 100 and abs(sum(j["probabilities"].values()) - 1) < 0.01
    assert client.get("/health").json()["model"] == "real"


def test_report_pdf():
    r = client.post("/report", files={"file": ("a.png", img_bytes("PNG"), "image/png")})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.content[:5] == b"%PDF-"


def test_report_pdf_real_model(tmp_path, monkeypatch):
    import json, torch, main
    from model_loader import Classifier, _build
    cfg = json.loads((Path(main.BASE) / "model_config.json").read_text(encoding="utf-8"))
    cfg["weights"] = str(tmp_path / "m.pth")
    torch.save(_build(cfg["arch"], 7).state_dict(), cfg["weights"])
    monkeypatch.setattr(main, "CLF", Classifier(cfg, [c["code"] for c in main.CLASSES]))
    r = client.post("/report", files={"file": ("a.png", img_bytes("PNG"), "image/png")})
    assert r.status_code == 200 and r.content[:5] == b"%PDF-"


def test_report_refuses_bad_format():
    r = client.post("/report", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_hot_in_mask():
    import numpy as np
    from tools.eval_gradcam import hot_in_mask
    cam = np.zeros((10, 10)); cam[2:4, 2:4] = 1.0
    mask = np.zeros((10, 10), bool); mask[0:5, 0:5] = True
    assert hot_in_mask(cam, mask) == 1.0
    assert hot_in_mask(cam, ~mask) == 0.0


def test_decide_mel_threshold():
    import main
    p = [0.0] * 7
    p[main.MEL] = 0.30; p[5] = 0.70           # nv domine, mel à 0,30
    assert main.decide(p, None) == (5, False)
    assert main.decide(p, 0.40) == (5, False)  # seuil non atteint
    assert main.decide(p, 0.25) == (main.MEL, True)  # seuil atteint : on répond mélanome


def test_json_has_all_fields():
    r = client.post("/predict", files={"file": ("a.png", img_bytes("PNG"), "image/png")}).json()
    for k in ["class_id", "class_code", "label", "risk", "confidence", "probabilities",
              "uncertain", "mel_threshold_triggered", "quality_warnings", "heatmap", "inference_time_ms"]:
        assert k in r


def test_mel_threshold_with_real_model(tmp_path, monkeypatch):
    """Seuil mel très bas : l'API doit répondre mélanome et Grad-CAM doit suivre cette classe."""
    import json, torch, main
    from model_loader import Classifier, _build
    cfg = json.loads((Path(main.BASE) / "model_config.json").read_text(encoding="utf-8"))
    cfg["weights"] = str(tmp_path / "m.pth")
    torch.save(_build(cfg["arch"], 7).state_dict(), cfg["weights"])
    monkeypatch.setattr(main, "CLF", Classifier(cfg, [c["code"] for c in main.CLASSES]))
    monkeypatch.setattr(main, "MEL_THRESHOLD", 0.0)
    r = client.post("/predict", files={"file": ("a.png", img_bytes("PNG"), "image/png")}).json()
    assert r["class_code"] == "mel" and r["mel_threshold_triggered"] is True and r["risk"] == "malin"


def test_preprocess_matches_m2():
    """Le prétraitement doit reproduire celui de M2 : cv2.resize INTER_LINEAR 224x224, puis normalisation."""
    import json, cv2, numpy as np, torch, main
    from model_loader import Classifier, _build
    cfg = json.loads((Path(main.BASE) / "model_config.json").read_text(encoding="utf-8"))
    assert cfg["arch"].startswith("timm:convnext_tiny") and cfg["mel_threshold"] == 0.1
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        cfg["weights"] = str(Path(d) / "m.pth")
        torch.save(_build(cfg["arch"], 7).state_dict(), cfg["weights"])
        clf = Classifier(cfg, [c["code"] for c in main.CLASSES])
    im = Image.fromarray((np.random.default_rng(0).random((300, 450, 3)) * 255).astype("uint8"))
    ref = cv2.resize(np.asarray(im), (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    ref = (ref - np.array(cfg["mean"], np.float32)) / np.array(cfg["std"], np.float32)
    got = clf.preprocess(im)[0].permute(1, 2, 0).numpy()
    assert got.shape == (224, 224, 3) and np.abs(got - ref).max() < 1e-5
    assert clf.reorder == list(range(7))  # aucune permutation : sortie j = classe officielle j


# ---------- Avertissement qualité d'image (flou, JPEG fort) ----------
def textured(seed=0):
    import cv2, numpy as np
    rng = np.random.default_rng(seed)
    a = cv2.GaussianBlur(rng.random((450, 600, 3)).astype("float32"), (0, 0), 1.2)
    a[100:300, 150:400] *= 0.4
    a = (a - a.min()) / (a.max() - a.min())
    return Image.fromarray((a * 255).astype("uint8"))


def jpeg_bytes(im, q):
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=q); return buf.getvalue()


def test_jpeg_quality_estimation():
    from quality import measure
    for q in (10, 50, 95):
        est = measure(jpeg_bytes(textured(), q))["jpeg_quality"]
        assert abs(est - q) <= 3, (q, est)
    assert measure(img_bytes("PNG"))["jpeg_quality"] is None  # PNG : pas de compression JPEG


def test_blur_lowers_sharpness():
    import cv2, numpy as np
    from quality import sharpness
    net = textured()
    flou = Image.fromarray(cv2.GaussianBlur(np.asarray(net), (0, 0), sigmaX=3))
    assert sharpness(flou) < sharpness(net) / 5


def test_quality_warnings_codes():
    import cv2, numpy as np
    from quality import assess, measure
    net = textured()
    flou = Image.fromarray(cv2.GaussianBlur(np.asarray(net), (0, 0), sigmaX=3))
    buf = io.BytesIO(); flou.save(buf, format="PNG")
    seuil = (measure(jpeg_bytes(net, 95))["sharpness"] + measure(buf.getvalue())["sharpness"]) / 2
    assert [w["code"] for w in assess(buf.getvalue(), blur_threshold=seuil)] == ["blur"]
    assert assess(jpeg_bytes(net, 95), blur_threshold=seuil) == []
    assert [w["code"] for w in assess(jpeg_bytes(net, 10), blur_threshold=seuil)] == ["jpeg_compressed"]


def test_quality_warning_in_api_and_pdf():
    r = client.post("/predict", files={"file": ("a.jpg", jpeg_bytes(textured(), 10), "image/jpeg")}).json()
    assert "jpeg_compressed" in [w["code"] for w in r["quality_warnings"]]
    pdf = client.post("/report", files={"file": ("a.jpg", jpeg_bytes(textured(), 10), "image/jpeg")})
    assert pdf.status_code == 200 and pdf.content[:5] == b"%PDF-"


# ---------- Évaluation Grad-CAM au format de M1 (gradcam_eval) ----------
def make_eval_dir(tmp_path, n=3):
    import numpy as np
    d = tmp_path / "gradcam_eval"; (d / "images").mkdir(parents=True); (d / "masques").mkdir()
    for i in range(n):
        textured(i).save(d / "images" / f"ISIC_{i:07d}.jpg", quality=92)
        m = np.zeros((450, 600), "uint8"); m[100:300, 150:400] = 255
        Image.fromarray(m).save(d / "masques" / f"ISIC_{i:07d}.png")
    return d


def test_m1_hot_in_lesion():
    import numpy as np
    from evaluation.gradcam_eval import hot_in_lesion, load_pair
    cam = np.zeros((224, 224), "float32"); cam[60:120, 60:120] = 1.0
    mask = np.zeros((224, 224), "uint8"); mask[40:140, 40:140] = 1
    assert hot_in_lesion(cam, mask) == 1.0
    assert hot_in_lesion(cam, 1 - mask) == 0.0
    assert hot_in_lesion(np.zeros((224, 224)), mask) == 0.0


def test_eval_scripts_with_m1_layout(tmp_path, monkeypatch, capsys):
    import json, torch, main
    from model_loader import Classifier, _build
    cfg = json.loads((Path(main.BASE) / "model_config.json").read_text(encoding="utf-8"))
    cfg["weights"] = str(tmp_path / "m.pth")
    torch.save(_build(cfg["arch"], 7).state_dict(), cfg["weights"])
    monkeypatch.setattr(main, "CLF", Classifier(cfg, [c["code"] for c in main.CLASSES]))
    d = make_eval_dir(tmp_path)
    import sys
    from tools import eval_gradcam, gradcam_examples
    monkeypatch.setattr(sys, "argv", ["x", "--eval-dir", str(d), "--out", str(tmp_path / "s.json")])
    eval_gradcam.main()
    res = json.loads((tmp_path / "s.json").read_text())
    assert res["summary"]["n"] == 3 and 0 <= res["summary"]["hot_in_lesion_moyen"] <= 1
    monkeypatch.setattr(sys, "argv", ["x", "--eval-dir", str(d), "--n", "2", "--out", str(tmp_path / "ex")])
    gradcam_examples.main()
    assert len(list((tmp_path / "ex").glob("*_gradcam.png"))) == 2