"""Depth-Anything-V2 backend for the bucket-fill pipeline.

Usage:
    from depth_anything_backend import DepthAnythingV2Backend
    be = DepthAnythingV2Backend(model_name='depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf',
                                 device='cuda', fov_deg=90.0, preprocess_profile='clahe')
    point_map, _ = be.infer(frame_name, image_bgr)
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image

from bucket_volume_pipeline import DepthBackend, apply_clahe_bgr
from bucket_analysis_helpers import dehaze_fast_bgr, unsharp_mask_bgr, gamma_correction_bgr


def _preprocess(img_bgr: np.ndarray, profile: str) -> np.ndarray:
    """Same profiles as MoGe backend."""
    out = img_bgr.copy()
    if profile == "baseline":
        return out
    if profile == "clahe":
        return apply_clahe_bgr(out, clip_limit=2.0, tile_size=8)
    if profile == "clahe_dehaze":
        out = apply_clahe_bgr(out, clip_limit=2.0, tile_size=8)
        out = dehaze_fast_bgr(out)
        return out
    if profile == "clahe_dehaze_unsharp":
        out = apply_clahe_bgr(out, clip_limit=2.0, tile_size=8)
        out = dehaze_fast_bgr(out)
        out = unsharp_mask_bgr(out, sigma=1.2, amount=1.0)
        out = gamma_correction_bgr(out, gamma=1.05)
        return out
    return out


class DepthAnythingV2Backend(DepthBackend):
    def __init__(
        self,
        model_name: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
        device: str = "cuda",
        use_fp16: bool = True,
        preprocess_profile: str = "clahe",
        clahe_clip_limit: float = 2.0,   # kept for CLI compat, unused
        clahe_tile_size: int = 8,         # kept for CLI compat, unused
        fov_deg: float = 90.0,
        invert_depth: bool = False,
    ):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        print(f"[DA-V2] loading {model_name} on {device} (fp16={use_fp16})...", flush=True)
        self.model_name = model_name
        self.device = device
        self.fov_deg = float(fov_deg)
        self.invert_depth = bool(invert_depth)
        self.preprocess_profile = preprocess_profile
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        dtype = torch.float16 if (use_fp16 and device == "cuda") else torch.float32
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name, dtype=dtype).to(device).eval()
        self.dtype = dtype

    def infer(self, frame_name: str, image_bgr: np.ndarray):
        img = _preprocess(image_bgr, self.preprocess_profile)
        h, w = img.shape[:2]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img_rgb)
        with torch.no_grad():
            inputs = self.processor(images=pil, return_tensors="pt").to(self.device)
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
            outputs = self.model(**inputs)
            depth = outputs.predicted_depth
        depth = torch.nn.functional.interpolate(
            depth[None], size=(h, w), mode="bicubic", align_corners=False,
        )[0, 0].cpu().numpy().astype(np.float32)

        if self.invert_depth:
            depth = np.where(depth > 1e-6, 1.0 / depth, float("nan"))

        # Convert depth to 3D point map using FOV + pinhole camera model
        fov_rad = np.deg2rad(self.fov_deg)
        fx = fy = (w / 2.0) / np.tan(fov_rad / 2.0)
        cx, cy = w / 2.0, h / 2.0
        U, V = np.meshgrid(np.arange(w), np.arange(h))
        X = (U - cx) / fx * depth
        Y = (V - cy) / fy * depth
        point_map = np.stack([X, Y, depth], axis=-1).astype(np.float32)

        # Return (point_map, None) to match MoGe backend API
        return point_map, None
