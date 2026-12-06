"""Grad-CAM -> heatmap superposée en PNG base64."""
import base64
import io

import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def cam_map(clf, x, class_model_index: int) -> np.ndarray:
    with GradCAM(model=clf.model, target_layers=[clf.target_layer]) as cam:
        return cam(input_tensor=x, targets=[ClassifierOutputTarget(class_model_index)])[0]


def overlay_b64(img: Image.Image, cam: np.ndarray, size: int) -> str:
    base = np.asarray(img.resize((size, size)), dtype=np.float32) / 255.0
    vis = show_cam_on_image(base, cam, use_rgb=True)
    buf = io.BytesIO()
    Image.fromarray(vis).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()