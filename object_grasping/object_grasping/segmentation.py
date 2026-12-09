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
        # Run in bfloat16 on CUDA like the reference segmentation_playground:
        # the checkpoint defaults to float32, which makes the 1008x1008 ViT
        # forward ~3.5x slower on tensor-core GPUs (measured 700 ms vs
        # 200 ms per call on an RTX 3090) for no practical accuracy gain.
        self._dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
        if self.device == 'cuda':
            # Let the remaining float32 ops (norms, geometry encoder) use
            # tensor cores too.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(
            model_id, dtype=self._dtype).to(self.device).eval()
        if self.device == 'cuda':
            self._warmup()

    def _warmup(self):
        """Run one dummy inference so CUDA kernels/caches are hot on first use.

        Without this the first service call pays ~2x the steady-state time
        (kernel loading, autotuning, allocator growth).
        """
        try:
            self.segment(np.zeros((64, 64, 3), dtype=np.uint8), 'object')
        except Exception:
            pass  # A real inference failure will surface on the first call.

    def segment(self, image_rgb, prompt):
        """Segment all instances of prompt in an HxWx3 uint8 RGB image."""
        torch = self._torch
        from PIL import Image

        inputs = self.processor(images=Image.fromarray(image_rgb), text=prompt,
                                return_tensors='pt').to(self.device)
        # The processor emits float32 pixels; the model weights are bf16.
        inputs['pixel_values'] = inputs['pixel_values'].to(self._dtype)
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
