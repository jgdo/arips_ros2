"""Text-prompted instance segmentation with SAM3-LiteText (Hugging Face Transformers)."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Segmentation:
    masks: np.ndarray  # NxHxW bool, sorted by descending score
    scores: np.ndarray  # N
    boxes: np.ndarray  # Nx4 (x0, y0, x1, y1) in pixels


class Sam3LiteTextSegmenter:
    def __init__(self, model_id='vil-uob/sam3-litetext-s0', device='cuda',
                 threshold=0.4, mask_threshold=0.5):
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self.device = device if torch.cuda.is_available() or device == 'cpu' else 'cpu'
        self.threshold = threshold
        self.mask_threshold = mask_threshold
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    def segment(self, image_rgb, prompt):
        """Segment all instances of prompt in an HxWx3 uint8 RGB image."""
        torch = self._torch
        from PIL import Image

        inputs = self.processor(images=Image.fromarray(image_rgb), text=prompt,
                                return_tensors='pt').to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_instance_segmentation(
            outputs, threshold=self.threshold, mask_threshold=self.mask_threshold,
            target_sizes=inputs['original_sizes'].tolist())[0]
        scores = result['scores'].float().cpu().numpy()
        order = np.argsort(-scores)
        return Segmentation(
            masks=result['masks'].bool().cpu().numpy()[order].reshape(
                -1, *image_rgb.shape[:2]),
            scores=scores[order],
            boxes=result['boxes'].float().cpu().numpy()[order].reshape(-1, 4),
        )
