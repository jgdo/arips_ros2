"""Cross-view object correspondence with CCMP (Yan et al., CVPR 2026).

Given a source image with an object mask, CCMP predicts the mask of the same object in a
target image. The CCMP code is used from a clone of github.com/shannany0606/CCMP and the
encoder weights extracted from its released checkpoint (see scripts/setup_models.sh).
"""

import os
import sys
import types
from dataclasses import dataclass

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class Correspondence:
    mask: np.ndarray  # HxW bool in target image coordinates
    probability: np.ndarray  # HxW float in [0, 1]
    visibility: float  # CCMP's estimate that the object is visible in the target image


def pad_to_square(image, size):
    """Center the image on a black square canvas and resize it to size x size.

    Returns the resized image and the (top, left, side) of the original on the canvas, as in
    CCMP's reshape_img_war.
    """
    h, w = image.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    canvas = np.zeros((side, side) + image.shape[2:], dtype=image.dtype)
    canvas[top:top + h, left:left + w] = image
    interpolation = cv2.INTER_NEAREST if image.dtype == np.uint8 else cv2.INTER_LINEAR
    return cv2.resize(canvas, (size, size), interpolation=interpolation), (top, left, side)


def unpad_from_square(square, placement, shape):
    """Inverse of pad_to_square for a single-channel float map."""
    top, left, side = placement
    canvas = cv2.resize(square, (side, side), interpolation=cv2.INTER_LINEAR)
    return canvas[top:top + shape[0], left:left + shape[1]]


def _import_ccmp(ccmp_path):
    segswap = os.path.join(ccmp_path, 'SegSwap')
    for path in (segswap, os.path.join(segswap, 'model')):
        if path not in sys.path:
            sys.path.insert(0, path)
    # csegmentor imports model.dinov2vit, which is not part of the released code and not
    # needed for the dinov3 configuration.
    if 'model.dinov2vit' not in sys.modules:
        stub = types.ModuleType('model.dinov2vit')
        stub.dinov2_vit_base = stub.dinov2_vit_large = stub.dinov2_vit_giant = None
        sys.modules['model.dinov2vit'] = stub
    from train.csegmentor import ConditionalSegmentationModel
    return ConditionalSegmentationModel


class CcmpMatcher:
    def __init__(self, ccmp_path, weights_path=None, device='cuda', image_size=512,
                 mask_threshold=0.5, use_amp=True, ttt_iters=0, ttt_layers=11, ttt_lr=5e-6):
        import torch

        self._torch = torch
        self.device = device if torch.cuda.is_available() or device == 'cpu' else 'cpu'
        self.image_size = image_size
        self.mask_threshold = mask_threshold
        self.use_amp = use_amp and self.device != 'cpu'
        self.ttt_iters = ttt_iters
        self.ttt_layers = ttt_layers
        self.ttt_lr = ttt_lr

        model_class = _import_ccmp(ccmp_path)
        # Settings of the released checkpoint (CCMP SegSwap/eval_handal.py load_segswap_model).
        self.model = model_class(
            feat_extractor='dinov3_cn_large', extractor_depth=2, backbone_size='large',
            image_size=image_size, upsampler='bilinear', backbone_type='dinov3',
            num_register_tokens=4)
        weights_path = weights_path or os.path.join(ccmp_path, 'ccmp_encoder.pth')
        state = torch.load(weights_path, weights_only=False, map_location='cpu')
        self.model.load_state_dict(state['encoder'], strict=True)
        self.model.eval().to(self.device)
        if self.device != 'cpu':
            self._warm_up()

    def _warm_up(self):
        """Run one dummy forward so the first real match is not slowed by CUDA
        kernel selection and lazy initialisation (about 0.5 s on an RTX 3090)."""
        torch = self._torch
        image = torch.zeros(1, 3, self.image_size, self.image_size, device=self.device)
        mask = torch.zeros(1, 1, self.image_size, self.image_size, device=self.device)
        with torch.inference_mode():
            self._forward(image, mask, image, source_features=self._encode(image))
        torch.cuda.synchronize()

    def _to_tensor(self, image_rgb):
        x = (image_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return self._torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

    def _encode(self, image):
        """ConvNeXt features of an image tensor. The encoder is never trained by
        test-time training, so its features can be computed once and reused."""
        torch = self._torch
        with torch.no_grad(), torch.autocast(
                device_type='cuda', dtype=torch.float16, enabled=self.use_amp):
            return self.model.encoder(image)

    def _forward(self, source, source_mask, target, source_features=None):
        """Predict target logits and visibility, decoding only the last backbone
        layer (the upstream forward also decodes every auxiliary layer, whose
        outputs the caller discards)."""
        torch = self._torch
        model = self.model
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.use_amp):
            if source_features is None:
                source_features = model.encoder(source)
            condition = model.projector(
                model.compute_conditional_feature(source_features, source_mask))
            encoded, cls_tokens, _ = model.backbone(condition, target, model.n_aux_layers)
            logits = model.upsample_func(model.final(encoded[-1]))
            cls_score = model.cls_branch(cls_tokens[-1])
        return logits.float(), cls_score.float()

    def _test_time_training(self, source, target, source_mask, source_features, target_features):
        """Cycle-consistency fine-tuning of the last backbone blocks (CCMP test_time_training).

        Returns the initial block states for restoring.
        """
        torch = self._torch
        blocks = self.model.backbone.blocks[-self.ttt_layers:]
        initial = [{k: v.detach().clone() for k, v in b.state_dict().items()} for b in blocks]
        blocks.train()
        optimizer = torch.optim.AdamW(blocks.parameters(), lr=self.ttt_lr, weight_decay=1e-3)
        scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        for _ in range(self.ttt_iters):
            optimizer.zero_grad()
            forward_logits, _ = self._forward(
                source, source_mask, target, source_features=source_features)
            backward_logits, _ = self._forward(
                target, torch.sigmoid(forward_logits), source, source_features=target_features)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                backward_logits, source_mask)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        self.model.eval()
        return blocks, initial

    def match(self, source_rgb, source_mask, target_rgb):
        """Find the object given by source_mask (HxW bool) of source_rgb in target_rgb."""
        torch = self._torch
        size = self.image_size
        source_sq, _ = pad_to_square(source_rgb, size)
        mask_sq, _ = pad_to_square(source_mask.astype(np.uint8), size)
        target_sq, placement = pad_to_square(target_rgb, size)
        source = self._to_tensor(source_sq)
        target = self._to_tensor(target_sq)
        mask = torch.from_numpy(mask_sq.astype(np.float32))[None, None].to(self.device)

        # The encoder runs once per image; test-time training reuses the features
        # for every cycle-consistency iteration instead of re-encoding both views.
        source_features = self._encode(source)
        restore = None
        if self.ttt_iters > 0:
            restore = self._test_time_training(
                source, target, mask, source_features, self._encode(target))
        try:
            context = torch.no_grad() if restore is not None else torch.inference_mode()
            with context:
                logits, cls_score = self._forward(
                    source, mask, target, source_features=source_features)
        finally:
            if restore is not None:
                blocks, initial = restore
                for block, state in zip(blocks, initial):
                    block.load_state_dict(state)

        probability_sq = torch.sigmoid(logits)[0, 0].cpu().numpy()
        probability = unpad_from_square(probability_sq, placement, target_rgb.shape[:2])
        return Correspondence(
            mask=probability > self.mask_threshold,
            probability=probability,
            visibility=float(torch.sigmoid(cls_score.reshape(-1)[0]).item()),
        )
