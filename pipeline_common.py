"""
Shared utilities for the two bucket-fill evaluation pipelines:
  - pipeline_paint_mold.py       (Method B: paint material onto reference bucket mold)
  - pipeline_transfer_points.py  (Method A: transfer bottom keypoints from reference)

Both methods share: MoGe backend init (CUDA first, CPU fallback), frame loading
from a YOLO-pose / YOLO-seg directory layout, robust 3D keypoint sampling,
bucket-local basis, resource/timing measurement, and per-frame output paths.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

# psutil is optional; used for RAM tracking.
try:
    import psutil  # type: ignore
    _HAS_PSUTIL = True
except Exception:
    _HAS_PSUTIL = False

import torch  # noqa: E402

import bucket_volume_pipeline as bp  # noqa: E402
import bucket_analysis_helpers as bah  # noqa: E402


# ---------------------------------------------------------------------------
# Real bucket dimensions (metric ground truth)
# ---------------------------------------------------------------------------
TARGET_BUCKET_WIDTH_M = 3.040
DEFAULT_BUCKET_V_SPAN_M = 1.350
DEFAULT_BUCKET_DEPTH_M = 1.300

MATERIAL_CLASS = 0
INNER_CLASS = 1
OUTER_CLASS = 2


# ---------------------------------------------------------------------------
# Backend init
# ---------------------------------------------------------------------------
def init_depth_backend(
    backend: str = "moge",
    device: str = "auto",
    resolution_level: int = 9,
    moge_model: str = "Ruicheng/moge-2-vitl-normal",
    marigold_model: str = "prs-eth/marigold-depth-v1-1",
    marigold_steps: int = 4,
    marigold_ensemble: int = 1,
    marigold_resolution: int = 768,
    marigold_invert_depth: bool = False,
    marigold_fov_deg: float = 90.0,
    da2_model: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
    da2_fov_deg: float = 90.0,
    preprocess_profile: str = "clahe_dehaze_unsharp",
) -> Tuple[Any, str, str]:
    # "clahe_bucket_stretch" is applied at the pipeline level (needs bucket_mask),
    # so we disable internal preprocess for it and do it ourselves.
    internal_preprocess = "baseline" if preprocess_profile == "clahe_bucket_stretch" else preprocess_profile
    preprocess_profile = internal_preprocess
    """Try CUDA first (unless device == 'cpu'), fall back to CPU.

    Returns (backend, device_actually_used, backend_name).
    """
    if device == "auto":
        order = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    elif device == "cuda":
        order = ["cuda"] if torch.cuda.is_available() else ["cpu"]
    else:
        order = ["cpu"]

    last_err: Optional[BaseException] = None
    for dev in order:
        try:
            if backend == "moge":
                be = bp.MoGeV2DepthBackend(
                    model_name=moge_model,
                    device=dev,
                    resolution_level=int(resolution_level),
                    use_fp16=(dev == "cuda"),
                    preprocess_profile=preprocess_profile,
                    clahe_clip_limit=2.0,
                    clahe_tile_size=8,
                )
                print(f"[backend] MoGe v2 ready on {dev}  (resolution_level={resolution_level})", flush=True)
                return be, dev, "moge"
            elif backend == "marigold":
                be = bp.MarigoldDepthBackend(
                    model_name=marigold_model,
                    device=dev,
                    use_fp16=(dev == "cuda"),
                    preprocess_profile=preprocess_profile,
                    clahe_clip_limit=2.0,
                    clahe_tile_size=8,
                    num_inference_steps=int(marigold_steps),
                    ensemble_size=int(marigold_ensemble),
                    processing_resolution=int(marigold_resolution),
                    invert_depth=bool(marigold_invert_depth),
                    fov_deg=float(marigold_fov_deg),
                )
                print(f"[backend] Marigold ready on {dev}  (steps={marigold_steps}, "
                      f"ensemble={marigold_ensemble}, res={marigold_resolution}, invert={marigold_invert_depth})",
                      flush=True)
                return be, dev, "marigold"
            elif backend in ("da2", "depth_anything", "da2_indoor", "da2_outdoor"):
                from depth_anything_backend import DepthAnythingV2Backend
                # Allow shortcut aliases
                if backend == "da2_indoor":
                    model = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
                elif backend == "da2_outdoor":
                    model = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
                else:
                    model = da2_model
                be = DepthAnythingV2Backend(
                    model_name=model,
                    device=dev,
                    use_fp16=(dev == "cuda"),
                    preprocess_profile=preprocess_profile,
                    fov_deg=float(da2_fov_deg),
                )
                print(f"[backend] DA-V2 ready on {dev}  (model={model.split('/')[-1]})", flush=True)
                return be, dev, backend
            else:
                raise ValueError(f"Unknown backend: {backend}")
        except Exception as exc:  # noqa: BLE001
            print(f"[backend] init {backend!r} on {dev!r} failed: {exc}", flush=True)
            last_err = exc
    raise RuntimeError(f"Could not init {backend} backend (last error: {last_err})")


# Backward-compatible alias
def init_moge_backend(device: str = "auto", resolution_level: int = 9, **kw) -> Tuple[Any, str]:
    be, dev, _ = init_depth_backend("moge", device=device, resolution_level=resolution_level, **kw)
    return be, dev


# ---------------------------------------------------------------------------
# Keypoint schema loader
# ---------------------------------------------------------------------------
def load_keypoint_schema(pose_root: Path) -> None:
    """Read pose_root/data.yaml and configure bp.TOP_IDS/BOTTOM_IDS etc."""
    if (pose_root / "data.yaml").exists():
        bah.configure_keypoint_schema_from_data_yaml(bp, pose_root)


# ---------------------------------------------------------------------------
# Timer + resource monitor
# ---------------------------------------------------------------------------
@dataclass
class FrameTimings:
    load_s: float = 0.0
    moge_s: float = 0.0
    compute_s: float = 0.0
    viz_s: float = 0.0
    total_s: float = 0.0


@dataclass
class ResourceStats:
    wall_time_s: float = 0.0
    process_cpu_time_s: float = 0.0
    peak_rss_mb: float = 0.0
    peak_vram_mb: float = 0.0
    device: str = "cpu"
    n_frames: int = 0
    moge_total_s: float = 0.0
    compute_total_s: float = 0.0
    viz_total_s: float = 0.0
    moge_median_s: float = 0.0
    compute_median_s: float = 0.0
    viz_median_s: float = 0.0
    frames_per_second: float = 0.0


class ResourceMonitor:
    """Track wall time, CPU time, peak RAM, peak VRAM across a run."""

    def __init__(self, device: str) -> None:
        self.device = device
        self._t0_wall = 0.0
        self._t0_cpu = 0.0
        self._proc = psutil.Process(os.getpid()) if _HAS_PSUTIL else None
        self._peak_rss = 0
        self._moge_times: List[float] = []
        self._compute_times: List[float] = []
        self._viz_times: List[float] = []
        self._n = 0
        if device == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

    def start(self) -> None:
        self._t0_wall = time.perf_counter()
        self._t0_cpu = (self._proc.cpu_times().user + self._proc.cpu_times().system) if self._proc else 0.0
        self._peak_rss = 0
        if self._proc is not None:
            try:
                self._peak_rss = int(self._proc.memory_info().rss)
            except Exception:
                self._peak_rss = 0

    def tick(self) -> None:
        if self._proc is None:
            return
        try:
            rss = int(self._proc.memory_info().rss)
            if rss > self._peak_rss:
                self._peak_rss = rss
        except Exception:
            pass

    def record_frame(self, timings: FrameTimings) -> None:
        self._n += 1
        if timings.moge_s > 0:
            self._moge_times.append(timings.moge_s)
        if timings.compute_s > 0:
            self._compute_times.append(timings.compute_s)
        if timings.viz_s > 0:
            self._viz_times.append(timings.viz_s)
        self.tick()

    def stop(self) -> ResourceStats:
        wall = time.perf_counter() - self._t0_wall
        cpu = 0.0
        if self._proc is not None:
            cpu = (self._proc.cpu_times().user + self._proc.cpu_times().system) - self._t0_cpu

        peak_vram = 0.0
        if self.device == "cuda" and torch.cuda.is_available():
            try:
                peak_vram = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
            except Exception:
                peak_vram = 0.0

        def _median(xs: List[float]) -> float:
            return float(np.median(xs)) if xs else 0.0

        return ResourceStats(
            wall_time_s=float(wall),
            process_cpu_time_s=float(cpu),
            peak_rss_mb=float(self._peak_rss / (1024 * 1024)),
            peak_vram_mb=peak_vram,
            device=self.device,
            n_frames=self._n,
            moge_total_s=float(sum(self._moge_times)),
            compute_total_s=float(sum(self._compute_times)),
            viz_total_s=float(sum(self._viz_times)),
            moge_median_s=_median(self._moge_times),
            compute_median_s=_median(self._compute_times),
            viz_median_s=_median(self._viz_times),
            frames_per_second=float(self._n / wall) if wall > 0 else 0.0,
        )


@contextmanager
def timer():
    t0 = time.perf_counter()
    yield lambda: time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Dataset layout + frame loading
# ---------------------------------------------------------------------------
@dataclass
class DatasetLayout:
    """Dataset root layout, matching the YOLO-pose / YOLO-seg convention used
    in the staging/bucket-pose-new datasets.

    pose_root / labels / train / <split> / *.txt
    pose_root / images / train / <split> / *.jpg
    seg_root  / labels / train / <split> / *.txt    (different <split> allowed)
    """
    pose_root: Path
    seg_root: Path
    pose_split: str
    seg_split: str

    @property
    def pose_labels_dir(self) -> Path:
        return self.pose_root / "labels" / "train" / self.pose_split

    @property
    def pose_images_dir(self) -> Path:
        return self.pose_root / "images" / "train" / self.pose_split

    @property
    def seg_labels_dir(self) -> Path:
        return self.seg_root / "labels" / "train" / self.seg_split

    @property
    def seg_images_dir(self) -> Path:
        return self.seg_root / "images" / "train" / self.seg_split

    def list_frames(self) -> List[str]:
        return sorted(p.stem for p in self.pose_labels_dir.glob("*.txt"))

    def frame_image_path(self, frame: str) -> Path:
        for cand in (self.pose_images_dir / f"{frame}.jpg",
                     self.pose_images_dir / f"{frame}.png",
                     self.seg_images_dir / f"{frame}.jpg",
                     self.seg_images_dir / f"{frame}.png"):
            if cand.exists():
                return cand
        raise FileNotFoundError(f"No image for frame {frame}")


def load_frame(frame: str, layout: DatasetLayout) -> Dict[str, Any]:
    img_path = layout.frame_image_path(frame)
    image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Failed to read {img_path}")
    h, w = image_bgr.shape[:2]

    pose_raw = bp.parse_pose_label_file(layout.pose_labels_dir / f"{frame}.txt")
    seg_raw = bp.parse_seg_label_file(layout.seg_labels_dir / f"{frame}.txt")

    def _mask(cls_id: int) -> np.ndarray:
        poly = bp.choose_largest_polygon(seg_raw.get(cls_id, []))
        if poly is None:
            return np.zeros((h, w), dtype=bool)
        return bp.rasterize_poly_mask(poly, w, h).astype(bool)

    material_mask = _mask(MATERIAL_CLASS)
    inner_mask = _mask(INNER_CLASS)
    outer_mask = _mask(OUTER_CLASS)
    bucket_mask = material_mask | inner_mask | outer_mask

    return dict(
        frame=frame,
        image_path=str(img_path),
        image_bgr=image_bgr,
        height=int(h),
        width=int(w),
        pose_raw=pose_raw,
        material_mask=material_mask,
        inner_mask=inner_mask,
        outer_mask=outer_mask,
        bucket_mask=bucket_mask,
    )


def material_over_inner(layout: DatasetLayout, frame: str) -> float:
    seg = bp.parse_seg_label_file(layout.seg_labels_dir / f"{frame}.txt")
    mat = bp.choose_largest_polygon(seg.get(MATERIAL_CLASS, []))
    inn = bp.choose_largest_polygon(seg.get(INNER_CLASS, []))
    if mat is None or inn is None:
        return float("nan")
    a_inn = bp.polygon_area(inn)
    if a_inn <= 1e-9:
        return float("nan")
    return float(bp.polygon_area(mat) / a_inn)


# ---------------------------------------------------------------------------
# Point-map caching + inference
# ---------------------------------------------------------------------------
def apply_bucket_local_stretch(image_bgr: np.ndarray, bucket_mask: np.ndarray,
                                p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    """CLAHE + stretch L-channel dynamic range within bucket_mask region.

    For dark uniformly-lit bucket images (where material and empty interior
    have similar brightness), MoGe can't infer depth because there's no
    brightness-depth correlation. Stretching L within bucket_mask to full
    range creates local contrast that MoGe uses for differential depth.
    """
    # First global CLAHE for overall contrast
    out = bp.apply_clahe_bgr(image_bgr, clip_limit=2.0, tile_size=8)
    if not bucket_mask.any():
        return out
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    bucket_L = L[bucket_mask]
    p2, p98 = np.percentile(bucket_L, [p_low, p_high])
    if p98 - p2 < 1.0:
        return out  # no useful dynamic range
    L_stretched = np.clip((L - p2) / (p98 - p2) * 255.0, 0, 255)
    L_new = L.copy()
    L_new[bucket_mask] = L_stretched[bucket_mask]
    lab[:, :, 0] = L_new.astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def infer_point_map(
    frame: str,
    image_bgr: np.ndarray,
    backend: Any,
    cache_dir: Optional[Path] = None,
    force: bool = False,
    cache_suffix: str = "",
    bucket_mask: Optional[np.ndarray] = None,
    preprocess_mode: str = "",
) -> Tuple[np.ndarray, float]:
    """Return (point_map, elapsed_s). Uses on-disk cache if available.

    cache_suffix (e.g. 'moge_rl9' or 'marigold_s4_r768') is appended to the
    cache filename so that different backends / settings don't collide.

    If preprocess_mode == 'clahe_bucket_stretch' and bucket_mask is given,
    apply local L-channel stretch within bucket region BEFORE calling backend
    (backend itself should be initialized with 'baseline' internal preprocess).
    """
    h, w = image_bgr.shape[:2]
    stem = f"{frame}_pointmap{('_' + cache_suffix) if cache_suffix else ''}.npy"
    if cache_dir is not None and not force:
        cache_file = cache_dir / stem
        if cache_file.exists():
            pm = np.load(cache_file).astype(np.float32)
            return pm, 0.0
    # Apply bucket-local stretch preprocessing if requested
    img_to_infer = image_bgr
    if preprocess_mode == "clahe_bucket_stretch" and bucket_mask is not None:
        img_to_infer = apply_bucket_local_stretch(image_bgr, bucket_mask)
    t0 = time.perf_counter()
    pm, _ = backend.infer(frame, img_to_infer)
    dt = time.perf_counter() - t0
    if pm.shape[:2] != (h, w):
        pm = cv2.resize(pm, (w, h), interpolation=cv2.INTER_LINEAR)
    pm = pm.astype(np.float32)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / stem, pm)
    return pm, float(dt)


def backend_cache_suffix(args: argparse.Namespace) -> str:
    """Consistent cache-suffix string for the backend selected by CLI args."""
    pp = getattr(args, "preprocess", "clahe_dehaze_unsharp")
    pp_short = {"baseline": "raw", "clahe": "clahe", "clahe_dehaze": "cld",
                "clahe_dehaze_unsharp": "cldu"}.get(pp, pp)
    if args.backend == "moge":
        return f"moge_rl{int(args.resolution_level)}_{pp_short}"
    if args.backend == "marigold":
        return f"marigold_s{int(args.marigold_steps)}_e{int(args.marigold_ensemble)}_r{int(args.marigold_resolution)}_{pp_short}"
    if args.backend in ("da2_indoor", "da2_outdoor", "depth_anything"):
        return f"{args.backend}_{pp_short}"
    return args.backend


# ---------------------------------------------------------------------------
# Keypoint sampling, pose completion, local frame
# ---------------------------------------------------------------------------
def ensure_pose_complete(pose_raw: Dict[int, np.ndarray], w: int, h: int) -> Dict[int, np.ndarray]:
    pose_full = {int(k): np.asarray(v, dtype=np.float32).copy() for k, v in pose_raw.items()}
    want = set(bp.TOP_IDS + bp.BOTTOM_IDS)
    missing = [k for k in want if k not in pose_full]
    if not missing:
        return pose_full
    cam_k = bp.build_camera_matrix(w, h, fov_deg=90.0, focal_scale=0.0)
    inferred = bp.infer_missing_points(pose_raw, width=w, height=h, camera_matrix=cam_k,
                                        pnp_fov_deg=90.0, pnp_focal_scale=0.0)
    for k in missing:
        if k in inferred:
            pose_full[int(k)] = np.asarray(inferred[k], dtype=np.float32)
    return pose_full


def robust_sample_points3d(
    point_map: np.ndarray,
    pose_norm: Dict[int, np.ndarray],
    ids: Iterable[int],
    width: int,
    height: int,
    radius: int = 8,
) -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    H, W = point_map.shape[:2]
    for pid in ids:
        if pid not in pose_norm:
            continue
        px = bp.norm_to_px(pose_norm[pid], width, height).astype(np.float32)
        x, y = int(round(float(px[0]))), int(round(float(px[1])))
        y0, y1 = max(0, y - radius), min(H - 1, y + radius)
        x0, x1 = max(0, x - radius), min(W - 1, x + radius)
        patch = point_map[y0:y1 + 1, x0:x1 + 1]
        valid = np.all(np.isfinite(patch), axis=2)
        if valid.sum() < 3:
            p = bp.bilinear_sample(point_map, float(px[0]), float(px[1]))
            if np.all(np.isfinite(p)):
                out[pid] = p.astype(np.float32)
            continue
        pts = patch[valid]
        z = pts[:, 2]
        z_med = float(np.median(z))
        z_mad = float(np.median(np.abs(z - z_med)))
        keep = np.abs(z - z_med) <= max(2.5 * z_mad, 0.01 * max(abs(z_med), 1e-3))
        pts = pts[keep] if keep.sum() >= 4 else pts
        out[pid] = np.median(pts, axis=0).astype(np.float32)
    return out


def build_local_frame(top_m: Dict[int, np.ndarray]) -> Dict[str, Any]:
    tlf, trf, trc, tlc = bp.TOP_IDS
    for pid in (tlf, trf, trc, tlc):
        if pid not in top_m:
            raise RuntimeError(f"build_local_frame: missing top id {pid}")
    p_tlf = top_m[tlf].astype(np.float32)
    p_trf = top_m[trf].astype(np.float32)
    p_trc = top_m[trc].astype(np.float32)
    p_tlc = top_m[tlc].astype(np.float32)
    quad = np.stack([p_tlf, p_trf, p_trc, p_tlc], axis=0)

    plane = bp.fit_plane(quad)
    if plane is None:
        raise RuntimeError("fit_plane failed on top quad")
    n_top = plane[0].astype(np.float32)
    n_top = n_top / max(float(np.linalg.norm(n_top)), 1e-9)
    # CANONICAL orientation: n_top always points OUT of the bucket toward the
    # camera. In MoGe's camera frame, the bucket interior is in the +Z
    # direction (away from the camera), so the rim outward normal has n_top[2]<0.
    # If SVD gave us the opposite sign, flip it.
    if float(n_top[2]) > 0:
        n_top = -n_top

    u_raw = (p_trf - p_tlf) + (p_trc - p_tlc)
    u_raw = u_raw - np.dot(u_raw, n_top) * n_top
    u_hat = (u_raw / max(float(np.linalg.norm(u_raw)), 1e-9)).astype(np.float32)

    v_raw = ((p_tlf + p_trf) * 0.5) - ((p_tlc + p_trc) * 0.5)
    v_raw = v_raw - np.dot(v_raw, n_top) * n_top - np.dot(v_raw, u_hat) * u_hat
    v_hat = (v_raw / max(float(np.linalg.norm(v_raw)), 1e-9)).astype(np.float32)

    center = quad.mean(axis=0).astype(np.float32)

    width_far = float(np.linalg.norm(p_trf - p_tlf))
    width_close = float(np.linalg.norm(p_trc - p_tlc))
    v_span_left = float(np.linalg.norm(p_tlf - p_tlc))
    v_span_right = float(np.linalg.norm(p_trf - p_trc))

    return dict(
        center=center, u_hat=u_hat, v_hat=v_hat, n_top=n_top,
        top_quad=quad,
        width_far=width_far, width_close=width_close,
        width_mean=0.5 * (width_far + width_close),
        v_span_left=v_span_left, v_span_right=v_span_right,
        v_span_mean=0.5 * (v_span_left + v_span_right),
    )


def world_to_local(points_xyz: np.ndarray, frame: Dict[str, Any], into_bucket_sign: float = 1.0) -> np.ndarray:
    """Transform 3D points into the bucket-local (u, v, h) frame.

    With the canonical n_top orientation from build_local_frame (n_top points
    OUT of the bucket, toward the camera), we have:
      h = -(p - center) . n_top
         > 0  means the point is INSIDE the bucket (below the rim plane), and
         < 0  means the point is ABOVE the rim (a mound protruding out).
    The `into_bucket_sign` parameter is kept for backwards compatibility but is
    not used when n_top is already canonically oriented.
    """
    if points_xyz.size == 0:
        return points_xyz.reshape(-1, 3)
    rel = points_xyz - frame["center"][None, :]
    u = rel @ frame["u_hat"]
    v = rel @ frame["v_hat"]
    sd_top = rel @ frame["n_top"]
    h = -sd_top                      # n_top already points out of bucket
    return np.stack([u, v, h], axis=1).astype(np.float32)


def decide_into_bucket_sign(mat_world: np.ndarray, frame: Dict[str, Any],
                             bot_m: Optional[Dict[int, np.ndarray]] = None) -> float:
    """With canonical n_top (always out of bucket), the sign is always +1.

    Kept for API compatibility. The previous adaptive logic based on material
    median was WRONG for heaped (above-rim) buckets -- it flipped the sign and
    made the heap appear to be "inside" the bucket.
    """
    return 1.0


# ---------------------------------------------------------------------------
# Canonical + homography helpers (for paint-onto-mold method)
# ---------------------------------------------------------------------------
def canonical_top_quad_uv(W: float, V_ref: float) -> np.ndarray:
    return np.array([
        [-0.5 * W, +0.5 * V_ref],  # TLF
        [+0.5 * W, +0.5 * V_ref],  # TRF
        [+0.5 * W, -0.5 * V_ref],  # TRC
        [-0.5 * W, -0.5 * V_ref],  # TLC
    ], dtype=np.float32)


def project_top_quad_to_uv(top_m: Dict[int, np.ndarray], frame: Dict[str, Any],
                            into_bucket_sign: float) -> np.ndarray:
    pts3d = np.stack([top_m[k] for k in bp.TOP_IDS], axis=0).astype(np.float32)
    uvh = world_to_local(pts3d, frame, into_bucket_sign=into_bucket_sign)
    return uvh[:, :2].astype(np.float32)


def stretch_uv_to_canonical(pts_uvh: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    if pts_uvh.size == 0:
        return pts_uvh.astype(np.float32)
    H, _ = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), method=0)
    if H is None:
        return pts_uvh.astype(np.float32)
    uv_in = pts_uvh[:, :2].astype(np.float32).reshape(-1, 1, 2)
    uv_out = cv2.perspectiveTransform(uv_in, H).reshape(-1, 2)
    out = np.empty_like(pts_uvh, dtype=np.float32)
    out[:, :2] = uv_out
    out[:, 2:] = pts_uvh[:, 2:]
    return out


# ---------------------------------------------------------------------------
# Reference scale + D_ref estimation
# ---------------------------------------------------------------------------
def scale_to_metric(top_raw: Dict[int, np.ndarray]) -> float:
    tlf, trf, trc, tlc = bp.TOP_IDS
    w_far = float(np.linalg.norm(top_raw[trf] - top_raw[tlf]))
    w_close = float(np.linalg.norm(top_raw[trc] - top_raw[tlc]))
    mean = 0.5 * (w_far + w_close)
    if mean < 1e-6:
        raise RuntimeError("scale_to_metric: top width degenerate")
    return float(TARGET_BUCKET_WIDTH_M / mean)


def estimate_D_ref(top_m: Dict[int, np.ndarray], bot_m: Dict[int, np.ndarray],
                   n_top: np.ndarray, sign: float, raw_visible_bottom_ids: Iterable[int],
                   fallback_m: float = DEFAULT_BUCKET_DEPTH_M) -> Tuple[float, str]:
    raw_ids = set(int(x) for x in raw_visible_bottom_ids)
    raw_vals: List[float] = []
    all_vals: List[float] = []
    for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
        if tid not in top_m or bid not in bot_m:
            continue
        h_i = float(-sign * np.dot(bot_m[bid] - top_m[tid], n_top))
        if not np.isfinite(h_i):
            continue
        all_vals.append(h_i)
        if bid in raw_ids:
            raw_vals.append(h_i)

    if len(raw_vals) >= 2:
        D = float(np.median(raw_vals))
        src = f"median of {len(raw_vals)} raw-visible T-B edges"
    elif len(all_vals) >= 3:
        v = np.asarray(all_vals, dtype=np.float32)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) + 1e-6
        keep = np.abs(v - med) <= max(2.5 * mad, 0.1)
        D = float(np.median(v[keep])) if int(keep.sum()) >= 1 else med
        src = f"MAD-filtered median of {int(keep.sum())}/{len(v)} edges"
    elif all_vals:
        D = float(np.median(all_vals))
        src = f"plain median of {len(all_vals)}"
    else:
        D = float(fallback_m)
        src = "nominal default"
    D = float(np.clip(D, 0.25 * DEFAULT_BUCKET_DEPTH_M, 2.5 * DEFAULT_BUCKET_DEPTH_M))
    return D, src


# ---------------------------------------------------------------------------
# JSON-friendly conversion
# ---------------------------------------------------------------------------
def jsonable(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    return o


# ---------------------------------------------------------------------------
# Shared CLI arguments
# ---------------------------------------------------------------------------
def add_common_cli(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--pose-root", type=Path, required=True,
                    help="Root of the YOLO-pose dataset (contains images/ and labels/)")
    ap.add_argument("--seg-root", type=Path, required=True,
                    help="Root of the YOLO-seg dataset")
    ap.add_argument("--pose-split", type=str, default="bucket_frames",
                    help="Subdirectory under labels/train/")
    ap.add_argument("--seg-split", type=str, default=None,
                    help="Subdirectory under labels/train/ for seg (default: same as pose-split). "
                         "Pass an empty string with --seg-split= to mean 'no subdir' (seg labels directly under train/).")
    ap.add_argument("--output-dir", type=Path, required=True, help="Where to write per-frame + summary outputs")
    ap.add_argument("--reference-frame", type=str, default=None,
                    help="Reference frame stem (most empty). If None, picks the frame with the lowest material/inner ratio.")
    ap.add_argument("--backend", type=str, default="moge",
                    choices=["moge", "marigold", "da2_indoor", "da2_outdoor", "depth_anything"],
                    help="Depth backend: moge (fast), marigold (diffusion), da2_indoor/da2_outdoor "
                         "(Depth-Anything-V2 Metric Large, Indoor variant works best for bucket interiors)")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--resolution-level", type=int, default=9, help="MoGe v2 resolution (1..15); ignored by Marigold")
    ap.add_argument("--marigold-steps", type=int, default=4, help="Marigold diffusion inference steps (2-10 typical)")
    ap.add_argument("--marigold-ensemble", type=int, default=1, help="Marigold ensemble size (1-5); averages multiple runs")
    ap.add_argument("--marigold-resolution", type=int, default=768, help="Marigold internal processing resolution (0 = native)")
    ap.add_argument("--marigold-invert-depth", action="store_true", help="Invert Marigold output depth")
    ap.add_argument("--marigold-fov-deg", type=float, default=90.0, help="Marigold camera FOV for point map conversion")
    ap.add_argument("--preprocess", type=str, default="clahe_bucket_stretch",
                    choices=["baseline", "clahe", "clahe_dehaze", "clahe_dehaze_unsharp",
                             "clahe_bucket_stretch"],
                    help="Image preprocessing before depth inference. Default 'clahe_bucket_stretch' "
                         "applies CLAHE + stretches L-channel dynamic range within bucket_mask "
                         "region, which gives MoGe the contrast cues it needs for correct depth "
                         "on partial/low-contrast frames (MAE ~5%% vs ~11%% for plain clahe). "
                         "Falls back to 'clahe' if bucket_mask unavailable.")
    ap.add_argument("--h-offset-m", type=float, default=0.0,
                    help="Calibration offset added to every material h before fill is computed. "
                         "Positive = push material deeper into the bucket (compensates for MoGe's "
                         "systematic 'material appears above rim' bias). Typical values: 0.2 to 0.5 m.")
    ap.add_argument("--fixed-camera", action="store_true",
                    help="Assume camera + bucket are stationary across frames. Use reference's top "
                         "plane + mold directly for every target; align target's MoGe output to "
                         "reference's metric frame via Umeyama similarity transform on 4 top kpts. "
                         "Avoids re-fitting a noisy top plane per target.")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all")
    ap.add_argument("--cache-pointmaps", action="store_true",
                    help="Cache MoGe point maps to <output-dir>/_cache_pointmaps/")
    ap.add_argument("--save-3d", action="store_true",
                    help="Save per-frame 3D Plotly HTML of the fill / skeleton (relatively cheap)")
    ap.add_argument("--save-full-3d", action="store_true",
                    help="Also save the heavy full-scene RGB point-cloud 3D HTML (~50s + 8 MB per frame)")
    ap.add_argument("--save-overlay", action="store_true",
                    help="Save per-frame 2D overlay PNG (skeleton + metrics text)")
    ap.add_argument("--save-big-fill", action="store_true",
                    help="Save per-frame image with LARGE fill%% banner at the top (presentation-friendly)")
    ap.add_argument("--full-3d-points", type=int, default=30000,
                    help="Max scene point count for the full-3D reconstruction (reduce for speed)")
    ap.add_argument("--include-reference-in-batch", action="store_true",
                    help="Also paint the reference frame onto itself (sanity check)")


def resolve_layout(args: argparse.Namespace) -> DatasetLayout:
    seg_split = args.seg_split if args.seg_split is not None else args.pose_split
    return DatasetLayout(
        pose_root=args.pose_root.resolve(),
        seg_root=args.seg_root.resolve(),
        pose_split=args.pose_split,
        seg_split=seg_split,
    )


def pick_reference(layout: DatasetLayout, override: Optional[str]) -> str:
    frames = layout.list_frames()
    if not frames:
        raise RuntimeError(f"No frames found in {layout.pose_labels_dir}")
    if override:
        if override not in frames:
            raise RuntimeError(f"--reference-frame {override} not in dataset")
        return override
    ratios = [(f, material_over_inner(layout, f)) for f in frames]
    ratios = [(f, r) for f, r in ratios if np.isfinite(r)]
    if not ratios:
        return frames[0]
    ratios.sort(key=lambda x: x[1])
    return ratios[0][0]


# ---------------------------------------------------------------------------
# Skeleton 3D viz helpers (used by both methods)
# ---------------------------------------------------------------------------
def skeleton_edges_world(top_m: Dict[int, np.ndarray], bot_m: Dict[int, np.ndarray]):
    """Yield (pa, pb, color) pairs for all 12 skeleton edges."""
    for a, b in bp.SKELETON_EDGES:
        top_a = a in top_m; top_b = b in top_m
        bot_a = a in bot_m; bot_b = b in bot_m
        if top_a and top_b:
            yield top_m[a], top_m[b], "#2ecc40"
        elif bot_a and bot_b:
            yield bot_m[a], bot_m[b], "#ff851b"
        elif top_a and bot_b:
            yield top_m[a], bot_m[b], "#888"
        elif bot_a and top_b:
            yield bot_m[a], top_m[b], "#888"
