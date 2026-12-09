"""2D grasp rectangle detection on an object region of an RGB image.

Two RGB-only models are available:
- GraspCNN regresses one rectangle. Weights and model card:
  https://huggingface.co/Zainulabedin1/cornell-grasp-detection (trained on the Cornell grasping
  dataset). The model.py in that repository belongs to a different model; the GraspCNN
  architecture is the author's reference that was misfiled in
  https://huggingface.co/Zainulabedin1/rl-mujoco-reacher-ppo/blob/main/model.py . Only the state
  dict is downloaded, no Hub Python code is executed.
- GR-ConvNet3 predicts per-pixel grasp quality, angle and width; the best grasp on the object
  mask is used. The RGB checkpoints were released with Grasp-Anything (see grconvnet.py) and are
  trained on Grasp-Anything, Jacquard, Cornell, OCID or VMRD.
"""

import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

INPUT_SIZE = (128, 96)  # (w, h), 4:3 like the Cornell Kinect images
GRCONVNET_INPUT = 224

# Value of the grasp_model parameter -> display name. grconvnet_<dataset> loads
# <grconvnet_dir>/model_<dataset>.
GRASP_MODELS = {
    'shape_contours': 'Shape contours (tool0)',
    'grconvnet_grasp_anything': 'GR-ConvNet (Grasp-Anything)',
    'grconvnet_jacquard': 'GR-ConvNet (Jacquard)',
    'grconvnet_cornell': 'GR-ConvNet (Cornell)',
    'graspcnn': 'GraspCNN (Cornell)',
}


@dataclass
class GraspRectangle:
    center: tuple  # (x, y) in image pixels
    angle: float  # direction of the gripper opening in image coordinates [rad]
    opening: float  # rectangle extent along the opening direction [px]
    jaw: float  # rectangle extent along the jaws [px]
    corners: np.ndarray  # 4x2, corners 0-1 and 2-3 run along the opening direction
    crop: tuple  # (x, y, w, h) of the model input region, may exceed the image
    # GraspCNN: center agreement under image flips in (0, 1], not a success probability.
    # GR-ConvNet: predicted grasp quality at the center.
    score: float
    on_mask: bool  # whether the center lies on the object mask


def grasp_crop(mask, margin=0.2, aspect=(4, 3)):
    """Return the (x, y, w, h) model input region for a HxW bool object mask.

    The mask bounding box is enlarged by margin times its size on every side, then widened to
    the aspect ratio of the training images so that resizing does not distort angles.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    w = (x1 - x0) * (1 + 2 * margin)
    h = (y1 - y0) * (1 + 2 * margin)
    unit = max(w / aspect[0], h / aspect[1], 1.0)
    w, h = int(math.ceil(aspect[0] * unit)), int(math.ceil(aspect[1] * unit))
    return (int(x0 + x1 - w) // 2, int(y0 + y1 - h) // 2, w, h)


def on_mask(mask, point):
    ix, iy = (int(math.floor(v + 0.5)) for v in point)
    return bool(0 <= iy < mask.shape[0] and 0 <= ix < mask.shape[1] and mask[iy, ix])


def crop_padded(image, crop):
    """Cut crop (x, y, w, h) out of image, filling the parts outside the image with black."""
    x, y, w, h = crop
    out = np.zeros((h, w) + image.shape[2:], dtype=image.dtype)
    ih, iw = image.shape[:2]
    sx0, sy0 = max(x, 0), max(y, 0)
    sx1, sy1 = min(x + w, iw), min(y + h, ih)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y:sy1 - y, sx0 - x:sx1 - x] = image[sy0:sy1, sx0:sx1]
    return out


def rectangle_corners(center, angle, opening, jaw):
    dx, dy = math.cos(angle), math.sin(angle)
    a, b = opening / 2, jaw / 2
    return np.array([(center[0] + u * dx - v * dy, center[1] + u * dy + v * dx)
                     for u, v in ((-a, -b), (a, -b), (a, b), (-a, b))])


def fit_opening(grasp, mask, clearance=4.0):
    """Widen the opening of grasp, keeping center and angle, until both jaws clear the mask.

    Returns the grasp unchanged if it already clears the mask or if the jaws would leave the
    image before clearing it.
    """
    h, w = mask.shape
    axis = np.array([math.cos(grasp.angle), math.sin(grasp.angle)])
    center = np.array(grasp.center)
    radius = grasp.opening / 2
    limit = math.hypot(w, h)
    while radius <= limit:
        ends = np.floor(center + np.outer((-radius, radius), axis) + 0.5).astype(int)
        if not ((ends >= 0) & (ends < (w, h))).all():
            return grasp
        if not mask[ends[:, 1], ends[:, 0]].any():
            break
        radius += 1.0
    if radius <= grasp.opening / 2:
        return grasp
    opening = 2 * radius + clearance
    return GraspRectangle(
        center=grasp.center, angle=grasp.angle, opening=opening, jaw=grasp.jaw,
        corners=rectangle_corners(grasp.center, grasp.angle, opening, grasp.jaw),
        crop=grasp.crop, score=grasp.score, on_mask=grasp.on_mask)


class GraspCnnDetector:
    REPO = 'Zainulabedin1/cornell-grasp-detection'
    REVISION = '2244a04871ea83ed99566d5167c35e96f9670028'

    def __init__(self, repo=REPO, revision=REVISION, device='cuda'):
        import torch
        from huggingface_hub import hf_hub_download
        from torch import nn

        class GraspCnn(nn.Module):
            """Four RGB conv blocks and a six-component Cornell rectangle head."""

            def __init__(self):
                super().__init__()
                blocks = []
                for i, (n_in, n_out) in enumerate(((3, 24), (24, 48), (48, 96), (96, 96))):
                    blocks += [nn.Conv2d(n_in, n_out, 3, padding=1), nn.BatchNorm2d(n_out),
                               nn.ReLU(),
                               nn.AdaptiveAvgPool2d((3, 4)) if i == 3 else nn.MaxPool2d(2)]
                self.features = nn.Sequential(*blocks)
                self.head = nn.Sequential(nn.Flatten(), nn.Linear(1152, 192), nn.ReLU(),
                                          nn.Dropout(0.2), nn.Linear(192, 6))

            def forward(self, rgb):
                return self.head(self.features(rgb))

        self._torch = torch
        self.device = device if torch.cuda.is_available() or device == 'cpu' else 'cpu'
        weights = hf_hub_download(repo, 'pytorch_model.bin', revision=revision)
        self.model = GraspCnn()
        self.model.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu'))
        self.model.eval().to(self.device)

    def predict(self, image_rgb, mask, margin=0.2):
        """Grasp rectangle for the object given by mask (HxW bool) in image_rgb, or None."""
        torch = self._torch
        from PIL import Image

        crop = grasp_crop(mask, margin)
        if crop is None:
            return None
        x, y, w, h = crop
        view = Image.fromarray(crop_padded(image_rgb, crop)).resize(
            INPUT_SIZE, Image.Resampling.BILINEAR)
        rgb = torch.from_numpy(np.asarray(view, dtype=np.float32) / 255).permute(2, 0, 1)
        # The original view plus horizontally and vertically flipped ones; how well their
        # centers agree after undoing the flips serves as a confidence score.
        batch = torch.stack((rgb, rgb.flip((2,)), rgb.flip((1,)))).to(self.device)
        with torch.inference_mode():
            predictions = self.model(batch).float().cpu().numpy()
        predictions[1, 0] = 1 - predictions[1, 0]
        predictions[2, 1] = 1 - predictions[2, 1]
        if not np.isfinite(predictions).all():
            return None
        score = 1 / (1 + 40 * float(predictions[:, :2].std(axis=0).mean()))

        cx, cy, width, height, sin2, cos2 = predictions[0]
        center = (x + cx * w, y + cy * h)
        angle = math.atan2(sin2, cos2) / 2
        opening = float(np.clip(width, 0, 1.5)) * w
        jaw = float(np.clip(height, 0, 1.5)) * h
        return GraspRectangle(
            center=center, angle=angle, opening=opening, jaw=jaw,
            corners=rectangle_corners(center, angle, opening, jaw), crop=crop, score=score,
            on_mask=on_mask(mask, center))


class GrConvNetDetector:
    """GR-ConvNet3 on a square crop around the object; the best grasp pixel on the mask wins."""

    def __init__(self, weights_path, device='cuda'):
        import torch

        from object_grasping import grconvnet

        if not os.path.isfile(weights_path):
            raise FileNotFoundError(
                f'GR-ConvNet weights {weights_path} not found, run scripts/setup_models.sh')
        self._torch = torch
        self.device = device if torch.cuda.is_available() or device == 'cpu' else 'cpu'
        self.model = grconvnet.load(weights_path).to(self.device)

    def predict(self, image_rgb, mask, margin=0.2):
        """Grasp rectangle for the object given by mask (HxW bool) in image_rgb, or None."""
        torch = self._torch
        crop = grasp_crop(mask, margin, aspect=(1, 1))
        if crop is None:
            return None
        x, y, side, _ = crop
        size = GRCONVNET_INPUT
        view = cv2.resize(crop_padded(image_rgb, crop), (size, size),
                          interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        view -= view.mean()  # the training normalisation of the Grasp-Anything code
        view_mask = cv2.resize(crop_padded(mask.astype(np.uint8), crop), (size, size),
                               interpolation=cv2.INTER_NEAREST) > 0
        with torch.inference_mode():
            outputs = self.model(torch.from_numpy(view.transpose(2, 0, 1)).unsqueeze(0)
                                 .to(self.device))
        quality, cos2, sin2, width = (o[0, 0].float().cpu().numpy() for o in outputs)
        # Smoothing as in the GR-ConvNet post-processing, but of cos/sin instead of the angle
        # so that it does not blur across the ±90° wrap.
        quality = cv2.GaussianBlur(quality, (0, 0), 2.0)
        cos2 = cv2.GaussianBlur(cos2, (0, 0), 2.0)
        sin2 = cv2.GaussianBlur(sin2, (0, 0), 2.0)
        width = cv2.GaussianBlur(width, (0, 0), 1.0)
        if not view_mask.any():
            return None
        row, col = np.unravel_index(np.where(view_mask, quality, -np.inf).argmax(), quality.shape)

        scale = side / size
        center = (x + (col + 0.5) * scale - 0.5, y + (row + 0.5) * scale - 0.5)
        # The training code stores angles with image rows pointing up.
        angle = -math.atan2(sin2[row, col], cos2[row, col]) / 2
        # GR-ConvNet's post-processing scale; on Cornell it matches the labels better than the
        # half input size the training code normalises by.
        opening = max(float(width[row, col]), 0.0) * 150.0 * scale
        jaw = opening / 2
        return GraspRectangle(
            center=center, angle=angle, opening=opening, jaw=jaw,
            corners=rectangle_corners(center, angle, opening, jaw), crop=crop,
            score=float(np.clip(quality[row, col], 0, 1)), on_mask=on_mask(mask, center))
