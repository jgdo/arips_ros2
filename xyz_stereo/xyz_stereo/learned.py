"""Learned matchers (PyTorch): RAFT optical flow and S2M2 stereo.

RAFT (5 M parameters) ships with torchvision, which downloads its weights on
first use. S2M2-S (26 M parameters, CC BY-NC 4.0) needs a checkout of
https://github.com/junhong-3dv/s2m2 with `weights/pretrain_weights/CH128NTR1.pth`,
see the package README. With the `tensorrt`, `onnx` and `onnxscript` Python
packages S2M2 runs as a TensorRT engine, which is built once per image size
and GPU (a few minutes) and kept in `<s2m2_root>/engines`.
"""

import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np

DEFAULT_S2M2_ROOT = "~/.cache/xyz_stereo/s2m2"


class Models:
    def __init__(self, s2m2_root=DEFAULT_S2M2_ROOT, device=None, tensorrt=True):
        import torch

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.s2m2_root = Path(os.path.expanduser(s2m2_root))
        self.tensorrt = tensorrt and self.device.type == "cuda"
        self._raft = self._s2m2 = None
        self._engines = {}  # (width, height) -> _Engine, prepared by load()

    def load(self, method, size=None):
        """Load what `method` needs now, instead of on the first reconstruction.

        `size`: (width, height) of the rectified images to prepare S2M2 for.
        Returns the S2M2 backend, "tensorrt" or "pytorch" (None for other methods).
        """
        self._load_raft()
        # The first inference initialises CUDA libraries, which takes most of a second.
        blank = np.zeros((480, 640, 3), np.uint8)
        self.flow(blank, blank, iterations=1, check=False)
        if method != "s2m2":
            return None
        self._load_s2m2()
        if self.tensorrt and size and tuple(size) not in self._engines:
            try:
                self._engines[tuple(size)] = _Engine(self, tuple(size))
            except Exception as error:  # not installed, unsupported GPU, failed build...
                warnings.warn(f"S2M2 runs in PyTorch, TensorRT is not usable: {error}")
        if size:
            blank = np.zeros((size[1], size[0], 3), np.uint8)
            self.disparity(blank, blank)
        return "tensorrt" if size and tuple(size) in self._engines else "pytorch"

    def _load_raft(self):
        if self._raft is None:
            from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

            model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2)
            self._raft = model.eval().to(self.device)
        return self._raft

    def _load_s2m2(self):
        if self._s2m2 is None:
            weights = self.s2m2_root / "weights/pretrain_weights/CH128NTR1.pth"
            source = self.s2m2_root / "src"
            if not weights.is_file() or not (source / "s2m2").is_dir():
                raise FileNotFoundError(
                    f"S2M2 not found in {self.s2m2_root}: need src/s2m2 and {weights.name}, "
                    "see the xyz_stereo README"
                )
            if str(source) not in sys.path:
                sys.path.insert(0, str(source))
            from s2m2.core.model.s2m2 import S2M2

            model = S2M2(feature_channels=128, dim_expansion=1, num_transformer=1,
                         use_positivity=True, refine_iter=3)
            model.my_load_state_dict(self.torch.load(weights, weights_only=True)["state_dict"])
            self._s2m2 = model.eval().to(self.device)
        return self._s2m2

    def _tensor(self, bgr):
        """1x3xHxW float RGB in 0..255 on the device."""
        image = self.torch.from_numpy(bgr).to(self.device)
        return image.flip(2).permute(2, 0, 1)[None].float().contiguous()

    def flow(self, first, second, *, iterations=20, check=True):
        """Dense flow first -> second (BGR images) and its forward-backward error.

        Without `check` the backward flow is not computed, which halves the
        time: the error is then 0, or nan where the flow leaves the image.
        """
        torch, functional = self.torch, self.torch.nn.functional
        model = self._load_raft()
        height, width = first.shape[:2]
        with torch.inference_mode():
            a, b = (functional.pad(self._tensor(image) / 127.5 - 1,
                                   (0, -width % 8, 0, -height % 8), mode="replicate")
                    for image in (first, second))
            if check:
                a, b = torch.cat([a, b]), torch.cat([b, a])
            with torch.amp.autocast(self.device.type, dtype=torch.float16,
                                    enabled=self.device.type == "cuda"):
                out = model(a, b, num_flow_updates=iterations)[-1]
            out = out[:, :, :height, :width].float()
            v, u = torch.meshgrid(torch.arange(height, device=self.device, dtype=torch.float32),
                                  torch.arange(width, device=self.device, dtype=torch.float32),
                                  indexing="ij")
            x, y = u + out[0, 0], v + out[0, 1]
            if check:
                # Sample the backward flow where the forward flow lands.
                grid = torch.stack([2 * x / (width - 1) - 1, 2 * y / (height - 1) - 1], dim=-1)
                back = functional.grid_sample(out[1:], grid[None], mode="bilinear",
                                              align_corners=True)
                error = torch.linalg.vector_norm(out[0] + back[0], dim=0)
            else:
                error = torch.zeros_like(x)
            error[(x < 0) | (x > width - 1) | (y < 0) | (y > height - 1)] = torch.nan
        return out[0].permute(1, 2, 0).cpu().numpy(), error.cpu().numpy()

    def disparity(self, left, right, confidence=0.5):
        """Disparity of rectified BGR images (sides divisible by 32) and its validity.

        Runs the TensorRT engine if `load` prepared one for this image size.
        """
        torch = self.torch
        left, right = self._tensor(left), self._tensor(right)
        engine = self._engines.get((left.shape[3], left.shape[2]))
        with torch.inference_mode():
            if engine is not None:
                disparity, occlusion, conf = engine(left, right)
            else:
                with torch.amp.autocast(self.device.type, dtype=torch.float16,
                                        enabled=self.device.type == "cuda"):
                    disparity, occlusion, conf = self._load_s2m2()(left, right)
            valid = (conf > confidence) & (occlusion > 0.5)
            return disparity.squeeze().float().cpu().numpy(), valid.squeeze().cpu().numpy()


class _Engine:
    """S2M2 as a TensorRT engine for one image size, built on first use."""

    def __init__(self, models, size):
        import tensorrt

        torch = self.torch = models.torch
        width, height = size
        gpu = re.sub(r"[^A-Za-z0-9]+", "-", torch.cuda.get_device_name(models.device))
        path = models.s2m2_root / "engines" / (
            f"s2m2_S_{width}x{height}_{gpu}_trt{tensorrt.__version__}.engine")
        logger = tensorrt.Logger(tensorrt.Logger.ERROR)
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            onnx = path.with_suffix(".onnx")
            # Two distinct example tensors: one object for both would become one input.
            images = tuple(torch.rand(1, 3, height, width, device=models.device) * 255
                           for _ in range(2))
            # Exporting under autocast gives a mixed fp16/fp32 graph like the one PyTorch runs.
            with torch.amp.autocast("cuda", dtype=torch.float16):
                torch.onnx.export(
                    models._load_s2m2(), images, str(onnx), dynamo=True, opset_version=18,
                    do_constant_folding=False, external_data=False, verbose=False,
                    input_names=["left", "right"], output_names=["disparity", "occlusion", "conf"])
            builder = tensorrt.Builder(logger)
            network = builder.create_network(0)
            parser = tensorrt.OnnxParser(network, logger)
            if not parser.parse_from_file(str(onnx)):
                raise RuntimeError(f"cannot parse {onnx}: {parser.get_error(0)}")
            plan = builder.build_serialized_network(network, builder.create_builder_config())
            if plan is None:
                raise RuntimeError("engine build failed")
            path.write_bytes(plan)
            onnx.unlink()
        self.engine = tensorrt.Runtime(logger).deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"cannot load {path}, delete it to rebuild")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(models.device)
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.outputs = [torch.empty(tuple(self.engine.get_tensor_shape(name)), device=models.device)
                        for name in self.names[2:]]

    def __call__(self, left, right):
        for name, tensor in zip(self.names, [left, right] + self.outputs):
            self.context.set_tensor_address(name, tensor.data_ptr())
        self.torch.cuda.synchronize()  # the inputs are complete
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT inference failed")
        self.stream.synchronize()
        return self.outputs
