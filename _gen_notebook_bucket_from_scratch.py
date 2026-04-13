"""Generate a fully self-contained notebook:
pipeline_bucket_reconstruction_from_scratch.ipynb
"""
import json
from pathlib import Path


def md(source: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip().splitlines(keepends=True),
    }


def code(source: str):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.strip().splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


cells = []

cells.append(md("""
# Bucket reconstruction from scratch (single frame)

Pipeline:
1. Load one frame image + pose + segmentation
2. Run depth model
3. Reconstruct bucket geometry from visible keypoints
4. Extract material cloud directly from depth model
5. Show 3D bucket-local reconstruction (u, v, h)
"""))

cells.append(code(r"""
from pathlib import Path
import sys, re, argparse, json

import cv2
import numpy as np
import plotly.graph_objects as go
from IPython.display import display

PROJECT_ROOT = Path(r"G:\bucket_pipeline_baseline")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import bucket_volume_pipeline as bp

# === Data ===
POSE_ROOT = PROJECT_ROOT / "_staging_pose_new"
SEG_ROOT  = PROJECT_ROOT / "_staging_seg_new"

IMAGES_DIR = POSE_ROOT / "images" / "train" / "bucket_frames"
POSE_DIR   = POSE_ROOT / "labels" / "train" / "bucket_frames"
SEG_DIR    = SEG_ROOT  / "labels" / "train"

FRAME = "vid_2550801L_000008637_1751373480488.mp4_snapshot_00.20.323"

OUTPUT_DIR = PROJECT_ROOT / "bucket_reconstruction_from_scratch_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# === Config ===
BACKEND_NAME = "moge"   # moge | marigold
DEVICE = "cuda"         # "cpu" if needed
PREPROCESS_PROFILE = "clahe_dehaze_unsharp"

MATERIAL_CLASS_ID = 0
INNER_CLASS_ID    = 1
OUTER_CLASS_ID    = 2

PNP_FOV_DEG = 90.0
PNP_FOCAL_SCALE = 0.0
TOP_WIDTH_TARGET_M = 3.040

USE_HEIGHT_AFFINE_CALIBRATION = False  # False => максимально "як показує depth model"
HEIGHT_SCALE_MIN = 0.65
HEIGHT_SCALE_MAX = 1.60
MATERIAL_SEED_EROSION_KERNEL = 9
MAX_MATERIAL_POINTS_3D = 40000
MAX_FILL_LINES_3D = 320

print("frame:", FRAME)
print("output:", OUTPUT_DIR)
"""))

cells.append(code(r"""
# =========================
# Helpers (self-contained)
# =========================

def configure_keypoint_schema_from_data_yaml(pose_root: Path):
    yaml_path = pose_root / "data.yaml"
    if not yaml_path.exists():
        print("keypoint schema: data.yaml not found, using defaults")
        return

    alias = {
        "top_righe_far": "top_right_far",
        "top_righe_close": "top_right_close",
        "bot_righe_far": "bot_right_far",
        "bot_righe_close": "bot_right_close",
    }
    name_by_id = {}
    for raw in yaml_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        m = re.match(r"^(\d+)\s*:\s*([A-Za-z0-9_]+)$", line)
        if not m:
            continue
        kid = int(m.group(1))
        kname = alias.get(m.group(2), m.group(2))
        name_by_id[kid] = kname

    req = [
        "top_left_far", "top_right_far", "top_right_close", "top_left_close",
        "bot_left_far", "bot_right_far", "bot_right_close", "bot_left_close",
    ]
    by_name = {v: k for k, v in name_by_id.items()}
    miss = [n for n in req if n not in by_name]
    if miss:
        raise RuntimeError(f"schema mismatch in {yaml_path}: missing {miss}")

    tl_far = by_name["top_left_far"]; tr_far = by_name["top_right_far"]
    tr_close = by_name["top_right_close"]; tl_close = by_name["top_left_close"]
    bl_far = by_name["bot_left_far"]; br_far = by_name["bot_right_far"]
    br_close = by_name["bot_right_close"]; bl_close = by_name["bot_left_close"]

    bp.TOP_IDS = [tl_far, tr_far, tr_close, tl_close]
    bp.BOTTOM_IDS = [bl_far, br_far, br_close, bl_close]
    bp.PAIR_TOP_TO_BOTTOM = {
        tr_far: br_far, tl_far: bl_far, tr_close: br_close, tl_close: bl_close
    }
    bp.KPT_NAMES = name_by_id
    bp.TOP_BOTTOM_PARALLEL_EDGE_PAIRS = [
        ((tr_far, tr_close), (br_far, br_close)),
        ((tl_far, tl_close), (bl_far, bl_close)),
        ((tl_far, tr_far), (bl_far, br_far)),
        ((tl_close, tr_close), (bl_close, br_close)),
    ]
    ordered = [bp.KPT_NAMES[k] for k in bp.TOP_IDS + bp.BOTTOM_IDS]
    print("keypoint schema loaded:", ordered)


def get_image_path(frame: str, images_dir: Path):
    for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
        p = images_dir / f"{frame}{ext}"
        if p.exists():
            return p
    return None


def dehaze_fast_bgr(image_bgr: np.ndarray, omega: float = 0.92, t0: float = 0.12, window: int = 15):
    img = image_bgr.astype(np.float32) / 255.0
    dark = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(window), int(window)))
    dark = cv2.erode(dark, kernel)
    flat_dark = dark.reshape(-1)
    flat_img = img.reshape(-1, 3)
    n_top = max(1, int(0.001 * flat_dark.size))
    idx = np.argpartition(flat_dark, -n_top)[-n_top:]
    A = np.clip(flat_img[idx].mean(axis=0), 1e-3, 1.0)
    transmission = np.clip(1.0 - float(omega) * dark / float(np.max(A)), float(t0), 1.0)
    J = np.empty_like(img)
    for c in range(3):
        J[..., c] = (img[..., c] - A[c]) / transmission + A[c]
    return np.clip(J * 255.0, 0, 255).astype(np.uint8)


def unsharp_mask_bgr(image_bgr: np.ndarray, sigma: float = 1.2, amount: float = 1.0):
    blur = cv2.GaussianBlur(image_bgr, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    sharp = cv2.addWeighted(image_bgr, 1.0 + float(amount), blur, -float(amount), 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def gamma_correction_bgr(image_bgr: np.ndarray, gamma: float = 1.0):
    g = max(float(gamma), 1e-3)
    if abs(g - 1.0) < 1e-6:
        return image_bgr
    lut = np.array([((i / 255.0) ** (1.0 / g)) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image_bgr, lut)


PREPROCESS_PROFILES = {
    "baseline": dict(clahe=False, dehaze=False, unsharp=False, gamma=1.0),
    "clahe": dict(clahe=True, dehaze=False, unsharp=False, gamma=1.0),
    "clahe_dehaze": dict(clahe=True, dehaze=True, unsharp=False, gamma=1.0),
    "clahe_dehaze_unsharp": dict(clahe=True, dehaze=True, unsharp=True, gamma=1.05),
}


def preprocess_image_advanced(image_bgr: np.ndarray, profile_name: str):
    cfg = PREPROCESS_PROFILES[profile_name]
    out = image_bgr.copy()
    if cfg.get("clahe", False):
        out = bp.apply_clahe_bgr(out, clip_limit=2.0, tile_size=8)
    if cfg.get("dehaze", False):
        out = dehaze_fast_bgr(out)
    if cfg.get("unsharp", False):
        out = unsharp_mask_bgr(out, sigma=1.2, amount=1.0)
    out = gamma_correction_bgr(out, gamma=float(cfg.get("gamma", 1.0)))
    return out


def build_backend_from_name(name: str, device: str = "cuda"):
    ns = argparse.Namespace(
        depth_backend=name,
        moge_model="Ruicheng/moge-2-vitl-normal",
        marigold_model="prs-eth/marigold-depth-v1-1",
        device=device,
        resolution_level=9,
        fp16=True,
        clahe=False,
        clahe_clip_limit=2.0,
        clahe_tile_size=8,
        marigold_steps=8,
        marigold_ensemble_size=2,
        marigold_processing_resolution=1024,
        marigold_invert_depth=False,
        marigold_fov_deg=90.0,
    )
    return bp.build_backend(ns)


def load_masks(frame: str, w: int, h: int):
    seg = bp.parse_seg_label_file(SEG_DIR / f"{frame}.txt")
    mat_poly = bp.choose_largest_polygon(seg.get(MATERIAL_CLASS_ID, []))
    inner_poly = bp.choose_largest_polygon(seg.get(INNER_CLASS_ID, []))
    outer_poly = bp.choose_largest_polygon(seg.get(OUTER_CLASS_ID, []))
    material_mask = bp.rasterize_poly_mask(mat_poly, w, h) if mat_poly is not None else np.zeros((h, w), dtype=bool)
    inner_mask = bp.rasterize_poly_mask(inner_poly, w, h) if inner_poly is not None else np.zeros((h, w), dtype=bool)
    outer_mask = bp.rasterize_poly_mask(outer_poly, w, h) if outer_poly is not None else np.zeros((h, w), dtype=bool)
    return material_mask, inner_mask, outer_mask


def intersect_ray_with_plane(ray_vec: np.ndarray, n: np.ndarray, d: float):
    denom = float(np.dot(n, ray_vec))
    if abs(denom) < 1e-9:
        return None
    t = -float(d) / denom
    if not np.isfinite(t) or t <= 1e-8:
        return None
    p = ray_vec.astype(np.float32) * float(t)
    return p.astype(np.float32) if np.all(np.isfinite(p)) else None


def project_points_to_plane(points: dict, n: np.ndarray, d: float):
    n = np.asarray(n, dtype=np.float32)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-8:
        return {k: v.astype(np.float32) for k, v in points.items()}
    n = (n / n_norm).astype(np.float32)
    out = {}
    for k, p in points.items():
        p = p.astype(np.float32)
        out[k] = (p - float(np.dot(n, p) + d) * n).astype(np.float32)
    return out


def rectify_top_quad_metric_on_plane(top3d_dict: dict, top_ids: list[int], n_top: np.ndarray, width_target_m: float):
    if not all(tid in top3d_dict for tid in top_ids):
        return top3d_dict
    tl_far, tr_far, tr_close, tl_close = top_ids
    p_tlf = top3d_dict[tl_far].astype(np.float32)
    p_trf = top3d_dict[tr_far].astype(np.float32)
    p_trc = top3d_dict[tr_close].astype(np.float32)
    p_tlc = top3d_dict[tl_close].astype(np.float32)

    edge_far = p_trf - p_tlf
    edge_close = p_trc - p_tlc
    u_raw = edge_far + edge_close
    if float(np.linalg.norm(u_raw)) < 1e-8:
        return top3d_dict
    u = (u_raw / max(float(np.linalg.norm(u_raw)), 1e-8)).astype(np.float32)
    n = np.asarray(n_top, dtype=np.float32)
    n = (n / max(float(np.linalg.norm(n)), 1e-8)).astype(np.float32)
    v = np.cross(n, u).astype(np.float32)
    if float(np.linalg.norm(v)) < 1e-8:
        return top3d_dict
    v = (v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32)

    far_center = 0.5 * (p_tlf + p_trf)
    close_center = 0.5 * (p_tlc + p_trc)
    if float(np.dot(v, far_center - close_center)) < 0.0:
        v = -v

    d_left = abs(float(np.dot(p_tlf - p_tlc, v)))
    d_right = abs(float(np.dot(p_trf - p_trc, v)))
    depth_metric = float(np.median([d_left, d_right])) if (d_left > 1e-6 and d_right > 1e-6) else float(np.linalg.norm(far_center - close_center))
    if not np.isfinite(depth_metric) or depth_metric <= 1e-6:
        depth_metric = 1.0

    center = 0.25 * (p_tlf + p_trf + p_trc + p_tlc)
    half_w = 0.5 * float(width_target_m)
    half_d = 0.5 * float(depth_metric)
    out = dict(top3d_dict)
    out[tl_far] = (center - half_w * u + half_d * v).astype(np.float32)
    out[tr_far] = (center + half_w * u + half_d * v).astype(np.float32)
    out[tr_close] = (center + half_w * u - half_d * v).astype(np.float32)
    out[tl_close] = (center - half_w * u - half_d * v).astype(np.float32)
    return out


def build_side_faces_and_planes(top3d_dict: dict, bottom3d_dict: dict):
    tl_far, tr_far, tr_close, tl_close = bp.TOP_IDS
    bl_far, br_far, br_close, bl_close = bp.BOTTOM_IDS
    specs = [
        ((tl_far, tr_far), (bl_far, br_far)),
        ((tr_far, tr_close), (br_far, br_close)),
        ((tr_close, tl_close), (br_close, bl_close)),
        ((tl_close, tl_far), (bl_close, bl_far)),
    ]
    all_pts = [top3d_dict[k] for k in bp.TOP_IDS if k in top3d_dict]
    all_pts += [bottom3d_dict[k] for k in bp.BOTTOM_IDS if k in bottom3d_dict]
    if not all_pts:
        return [], []
    centroid = np.mean(np.array(all_pts, dtype=np.float32), axis=0)

    side_faces, side_planes = [], []
    for (ta, tb), (ba, bb) in specs:
        if ta not in top3d_dict or tb not in top3d_dict or ba not in bottom3d_dict or bb not in bottom3d_dict:
            continue
        face = np.array([top3d_dict[ta], top3d_dict[tb], bottom3d_dict[bb], bottom3d_dict[ba]], dtype=np.float32)
        plane = bp.fit_plane(face)
        if plane is None:
            continue
        n, d = plane
        if float(np.dot(n, centroid) + d) > 0.0:
            n, d = -n, -d
        side_faces.append(face)
        side_planes.append((n.astype(np.float32), float(d)))
    return side_faces, side_planes


def sample_bottom_signed_heights_from_pose(point_map, pose2d, point_ids, width, height, n_bottom, d_bottom):
    vals = []
    for kid in point_ids:
        if kid not in pose2d:
            continue
        px = bp.norm_to_px(pose2d[kid], width, height)
        p3 = bp.bilinear_sample(point_map, float(px[0]), float(px[1]))
        if np.all(np.isfinite(p3)):
            vals.append(float(np.dot(n_bottom, p3) + float(d_bottom)))
    return vals


def _robust_median(vals):
    if vals is None or len(vals) == 0:
        return float("nan")
    arr = np.asarray(vals, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.median(arr))


def _safe_percentile(arr, p, fallback=float("nan")):
    x = np.asarray(arr, dtype=np.float32)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float(fallback)
    return float(np.percentile(x, float(p)))


def compute_material_height_affine(top_anchor_heights, bottom_anchor_heights, h_valid_inner, bucket_depth_locked):
    top_med = _robust_median(top_anchor_heights)
    bot_med = _robust_median(bottom_anchor_heights)
    if not np.isfinite(bot_med):
        bot_med = _safe_percentile(h_valid_inner, 2.0, fallback=0.0)
    if not np.isfinite(top_med):
        top_med = _safe_percentile(h_valid_inner, 98.0, fallback=float(bucket_depth_locked))
    if np.isfinite(top_med) and np.isfinite(bot_med) and bot_med >= (top_med - 1e-3):
        bot_med = float(top_med - float(bucket_depth_locked))
    scale = 1.0
    offset = -float(bot_med) if np.isfinite(bot_med) else 0.0
    span = float(top_med - bot_med) if (np.isfinite(top_med) and np.isfinite(bot_med)) else float("nan")
    if USE_HEIGHT_AFFINE_CALIBRATION and np.isfinite(span) and span > 1e-6:
        scale = float(np.clip(float(bucket_depth_locked) / float(span), HEIGHT_SCALE_MIN, HEIGHT_SCALE_MAX))
        offset = -float(scale * bot_med)
    return float(scale), float(offset), float(top_med), float(bot_med)


def build_upper_surface_from_material_cloud(sd_bottom_full, material_seed_mask, valid_inner, bucket_depth_locked):
    observed = material_seed_mask & valid_inner & np.isfinite(sd_bottom_full)
    observed_count = int(np.sum(observed))
    upper = np.full_like(sd_bottom_full, np.nan, dtype=np.float32)
    upper[valid_inner] = 0.0
    if observed_count == 0:
        return upper, {"surface_mode": "material_cloud_empty_zero_outside", "material_points_used": 0}
    h_obs = np.clip(sd_bottom_full.astype(np.float32), 0.0, float(bucket_depth_locked))
    observed_vals = h_obs[observed]
    if observed_vals.size >= 16:
        q05 = float(np.percentile(observed_vals, 5))
        q95 = float(np.percentile(observed_vals, 95))
        iqr = max(q95 - q05, 1e-6)
        lo = q05 - 1.5 * iqr
        hi = q95 + 1.5 * iqr
        observed = observed & (h_obs >= lo) & (h_obs <= hi)
    upper[observed] = h_obs[observed]
    return upper, {"surface_mode": "material_cloud_filtered_zero_outside", "material_points_used": int(np.sum(observed))}


def point_inside_side_planes(p: np.ndarray, side_planes, tol: float = 1e-4):
    if not side_planes:
        return True
    for n, d in side_planes:
        if float(np.dot(n, p) + d) > float(tol):
            return False
    return True


def make_plane_mesh(points3d: np.ndarray, n: np.ndarray, d: float, scale: float = 1.35):
    n = n.astype(np.float32)
    c = points3d.mean(axis=0).astype(np.float32)
    n_norm2 = max(float(np.dot(n, n)), 1e-8)
    c = c - ((float(np.dot(n, c)) + float(d)) / n_norm2) * n
    anchor = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(anchor, n))) > 0.9:
        anchor = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u = np.cross(n, anchor); u = u / max(float(np.linalg.norm(u)), 1e-8)
    v = np.cross(n, u);      v = v / max(float(np.linalg.norm(v)), 1e-8)
    rel = points3d - c[None, :]
    su = max(float(np.percentile(np.abs(rel @ u), 95)), 1e-3) * scale
    sv = max(float(np.percentile(np.abs(rel @ v), 95)), 1e-3) * scale
    return np.array([c - su*u - sv*v, c + su*u - sv*v, c + su*u + sv*v, c - su*u + sv*v], dtype=np.float32)


def build_bucket_local_frame(top3d_dict: dict, bottom3d_dict: dict, n_bottom: np.ndarray, d_bottom: float):
    n_up = np.asarray(n_bottom, dtype=np.float32)
    n_norm = float(np.linalg.norm(n_up))
    if n_norm < 1e-8:
        n_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        n_norm = 1.0
    n_up = (n_up / n_norm).astype(np.float32)

    if all(k in top3d_dict for k in bp.TOP_IDS):
        tlf, trf, trc, tlc = [top3d_dict[k].astype(np.float32) for k in bp.TOP_IDS]
        width_vec = (0.5 * ((trf - tlf) + (trc - tlc))).astype(np.float32)
        far_center = 0.5 * (tlf + trf)
        close_center = 0.5 * (tlc + trc)
        depth_vec = (far_center - close_center).astype(np.float32)
        top_center = (0.5 * (far_center + close_center)).astype(np.float32)
    else:
        top_pts = np.array([v for v in top3d_dict.values()], dtype=np.float32)
        width_vec = (top_pts[1] - top_pts[0]).astype(np.float32) if top_pts.shape[0] >= 2 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        depth_vec = np.cross(n_up, width_vec).astype(np.float32)
        top_center = top_pts.mean(axis=0).astype(np.float32) if top_pts.shape[0] > 0 else np.zeros((3,), dtype=np.float32)

    width_vec = (width_vec - float(np.dot(width_vec, n_up)) * n_up).astype(np.float32)
    depth_vec = (depth_vec - float(np.dot(depth_vec, n_up)) * n_up).astype(np.float32)
    width_norm = float(np.linalg.norm(width_vec))
    depth_norm = float(np.linalg.norm(depth_vec))
    if width_norm < 1e-8:
        anchor = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(anchor, n_up))) > 0.9:
            anchor = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        width_vec = np.cross(n_up, anchor).astype(np.float32)
        width_norm = float(np.linalg.norm(width_vec))
    if depth_norm < 1e-8:
        depth_vec = np.cross(n_up, width_vec).astype(np.float32)
        depth_norm = float(np.linalg.norm(depth_vec))

    u_hat = (width_vec / max(width_norm, 1e-8)).astype(np.float32)
    v_hat = (depth_vec / max(depth_norm, 1e-8)).astype(np.float32)
    if float(np.dot(np.cross(u_hat, v_hat), n_up)) < 0.0:
        v_hat = (-v_hat).astype(np.float32)

    if bottom3d_dict:
        origin = np.mean(np.array([p for p in bottom3d_dict.values()], dtype=np.float32), axis=0).astype(np.float32)
    else:
        origin = top_center.astype(np.float32)
    origin = (origin - float(np.dot(origin, n_up) + d_bottom) * n_up).astype(np.float32)

    def world_to_local(pts3d):
        pts = np.asarray(pts3d, dtype=np.float32)
        if pts.ndim == 1:
            pts = pts[None, :]
        rel = pts - origin[None, :]
        u = rel @ u_hat
        v = rel @ v_hat
        h = pts @ n_up + float(d_bottom)
        return np.stack([u, v, h], axis=1).astype(np.float32)

    return origin, u_hat, v_hat, n_up, world_to_local


def ray_point_at_height(ray: np.ndarray, n_bottom: np.ndarray, d_bottom: float, target_h: float):
    denom = float(np.dot(n_bottom, ray))
    if abs(denom) < 1e-9:
        return None
    t = (float(target_h) - float(d_bottom)) / denom
    if not np.isfinite(t) or t <= 1e-9:
        return None
    p = ray * float(t)
    return p.astype(np.float32) if np.all(np.isfinite(p)) else None
"""))

cells.append(code(r"""
# =========================
# Load image + labels
# =========================
configure_keypoint_schema_from_data_yaml(POSE_ROOT)

img_path = get_image_path(FRAME, IMAGES_DIR)
if img_path is None:
    raise FileNotFoundError(f"Image not found for frame={FRAME} in {IMAGES_DIR}")

img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
if img_bgr is None:
    raise RuntimeError(f"Failed to read image: {img_path}")
h_img, w_img = img_bgr.shape[:2]

pose_raw = bp.parse_pose_label_file(POSE_DIR / f"{FRAME}.txt")
material_mask, inner_mask, outer_mask = load_masks(FRAME, w_img, h_img)

print("image:", img_path.name, f"{w_img}x{h_img}")
print("pose raw points:", len(pose_raw))
print("top raw:", [bp.KPT_NAMES.get(k, str(k)) for k in bp.TOP_IDS if k in pose_raw])
print("bottom raw:", [bp.KPT_NAMES.get(k, str(k)) for k in bp.BOTTOM_IDS if k in pose_raw])
print("seg pixels -> material:", int(material_mask.sum()), "inner:", int(inner_mask.sum()), "outer:", int(outer_mask.sum()))
"""))

cells.append(code(r"""
# =========================
# Run depth model
# =========================
img_pp = preprocess_image_advanced(img_bgr, PREPROCESS_PROFILE)

backend = None
try:
    backend = build_backend_from_name(BACKEND_NAME, DEVICE)
except Exception as e:
    if DEVICE.lower() != "cpu":
        print(f"backend init on {DEVICE} failed -> retry on cpu: {e}")
        backend = build_backend_from_name(BACKEND_NAME, "cpu")
    else:
        raise

point_map, depth_map = backend.infer(FRAME, img_pp)
if point_map.shape[:2] != (h_img, w_img):
    point_map = cv2.resize(point_map, (w_img, h_img), interpolation=cv2.INTER_LINEAR)
point_map = point_map.astype(np.float32)

K = bp.build_camera_matrix(w_img, h_img, fov_deg=PNP_FOV_DEG, focal_scale=PNP_FOCAL_SCALE)
pose_all = bp.infer_missing_points(
    pose_raw, width=w_img, height=h_img, camera_matrix=K,
    pnp_fov_deg=PNP_FOV_DEG, pnp_focal_scale=PNP_FOCAL_SCALE,
)

print("point_map:", point_map.shape, "depth range:", float(np.nanmin(depth_map)), "->", float(np.nanmax(depth_map)))
print("pose all points:", len(pose_all))
"""))

cells.append(code(r"""
# =========================
# Bucket reconstruction
# =========================
top3d = bp.sample_pose_points3d(point_map, pose_all, bp.TOP_IDS, w_img, h_img)
bottom3d = bp.sample_pose_points3d(point_map, pose_all, bp.BOTTOM_IDS, w_img, h_img)
print("sampled top3d:", len(top3d), "sampled bottom3d:", len(bottom3d))

# metric lock by known top width
top_width_edges = []
for ta, tb in [(bp.TOP_IDS[0], bp.TOP_IDS[1]), (bp.TOP_IDS[3], bp.TOP_IDS[2])]:
    if ta in top3d and tb in top3d:
        top_width_edges.append(float(np.linalg.norm(top3d[ta] - top3d[tb])))
scale = 1.0
if top_width_edges:
    top_width_ref = float(np.median(np.array(top_width_edges, dtype=np.float32)))
    if np.isfinite(top_width_ref) and top_width_ref > 1e-6:
        scale = float(TOP_WIDTH_TARGET_M) / top_width_ref
if np.isfinite(scale) and scale > 1e-8:
    point_map = (point_map * float(scale)).astype(np.float32)
    top3d = bp.sample_pose_points3d(point_map, pose_all, bp.TOP_IDS, w_img, h_img)
    bottom3d = bp.sample_pose_points3d(point_map, pose_all, bp.BOTTOM_IDS, w_img, h_img)
print(f"metric scale={scale:.6f}")
# Use *raw visible* bottoms to fit a robust bottom plane (best for empty frame).
bottom3d_raw_vis = bp.sample_pose_points3d(point_map, pose_raw, bp.BOTTOM_IDS, w_img, h_img)
top_arr = np.array([top3d[k] for k in bp.TOP_IDS if k in top3d], dtype=np.float32)

if len(bottom3d_raw_vis) >= 3:
    bot_vis_arr = np.array([bottom3d_raw_vis[k] for k in bp.BOTTOM_IDS if k in bottom3d_raw_vis], dtype=np.float32)
    plane_bottom = bp.fit_plane(bot_vis_arr)
else:
    plane_bottom = None

if plane_bottom is None:
    # fallback: derive bottom from top plane + estimated depth
    plane_top = bp.fit_plane(top_arr)
    if plane_top is None:
        raise RuntimeError("Cannot fit top plane")
    n_tmp, d_tmp = plane_top
    if float(n_tmp[2]) < 0:
        n_tmp, d_tmp = -n_tmp, -d_tmp
    # rough depth from top quadrilateral depth
    depth_edges = []
    for ta, tb in [(bp.TOP_IDS[1], bp.TOP_IDS[2]), (bp.TOP_IDS[0], bp.TOP_IDS[3])]:
        if ta in top3d and tb in top3d:
            depth_edges.append(float(np.linalg.norm(top3d[ta] - top3d[tb])))
    top_depth_est = float(np.median(np.array(depth_edges, dtype=np.float32))) if depth_edges else TOP_WIDTH_TARGET_M * 0.35
    bucket_depth_locked = float(max(top_depth_est * 0.45, 0.2))
    n_bottom = n_tmp.copy()
    d_bottom = float(d_tmp + bucket_depth_locked)
else:
    n_bottom, d_bottom = plane_bottom
    # orient normal so top is above bottom (positive h)
    top_h_tmp = top_arr @ n_bottom + float(d_bottom)
    if float(np.nanmedian(top_h_tmp)) < 0.0:
        n_bottom, d_bottom = -n_bottom, -d_bottom
    # locked depth = median top height above bottom plane
    top_h = top_arr @ n_bottom + float(d_bottom)
    bucket_depth_locked = float(np.nanmedian(top_h[np.isfinite(top_h)]))
    if (not np.isfinite(bucket_depth_locked)) or (bucket_depth_locked <= 1e-6):
        bucket_depth_locked = float(max(TOP_WIDTH_TARGET_M * 0.35, 0.2))

# Top plane used for viz: parallel to bottom at locked depth.
n_top = n_bottom.copy()
d_top = float(d_bottom - bucket_depth_locked)

# Build locked bottom by projecting all known bottom points onto bottom plane.
bottom3d_locked = project_points_to_plane(bottom3d, n_bottom, d_bottom)
bottom3d_locked = project_points_to_plane(bottom3d, n_bottom, d_bottom)
missing_bottom = [bid for bid in bp.BOTTOM_IDS if bid not in bottom3d_locked]
if missing_bottom:
    pose_pg = bp.infer_bottom_from_top_parallelogram(dict(pose_all))
    for bid in missing_bottom:
        if bid not in pose_pg:
            continue
        px = bp.norm_to_px(pose_pg[bid], w_img, h_img)
        ray = bp.bilinear_sample(point_map, float(px[0]), float(px[1]))
        p3 = intersect_ray_with_plane(ray, n_bottom, d_bottom)
        if p3 is not None:
            bottom3d_locked[bid] = p3
    print("missing bottom inferred:", [bp.KPT_NAMES.get(k, str(k)) for k in missing_bottom])
# Re-project after fills to guarantee h(bottom)=0.
bottom3d_locked = project_points_to_plane(bottom3d_locked, n_bottom, d_bottom)

# Make top quad metrically regular on its own plane.
top3d = rectify_top_quad_metric_on_plane(top3d, list(bp.TOP_IDS), n_top, TOP_WIDTH_TARGET_M)
top3d = project_points_to_plane(top3d, n_top, d_top)
top_arr = np.array([top3d[k] for k in bp.TOP_IDS if k in top3d], dtype=np.float32)

side_faces, side_planes = build_side_faces_and_planes(top3d, bottom3d_locked)
bot_arr_dbg = np.array([bottom3d_locked[k] for k in bp.BOTTOM_IDS if k in bottom3d_locked], dtype=np.float32)
if bot_arr_dbg.shape[0] > 0:
    h_bot_dbg = bot_arr_dbg @ n_bottom + float(d_bottom)
    print(f"bottom h range after lock: {float(np.nanmin(h_bot_dbg)):.6f} .. {float(np.nanmax(h_bot_dbg)):.6f}")
print(f"bucket depth={bucket_depth_locked:.4f} m, side planes={len(side_planes)}")
"""))

cells.append(code(r"""
# =========================
# Material reconstruction from depth model
# =========================
sd_bottom_raw = np.tensordot(point_map, n_bottom, axes=([2], [0])) + d_bottom
sd_bottom_raw = sd_bottom_raw.astype(np.float32)

finite = np.all(np.isfinite(point_map), axis=2)
valid_inner = finite.copy()
if side_planes:
    pts = point_map.reshape(-1, 3)
    inside = np.ones((pts.shape[0],), dtype=bool)
    for n_sp, d_sp in side_planes:
        inside &= (pts @ n_sp + float(d_sp)) <= 1e-4
    valid_inner &= inside.reshape(h_img, w_img)
if inner_mask is not None and inner_mask.any():
    valid_inner &= inner_mask

top_anchor_vals = sample_bottom_signed_heights_from_pose(point_map, pose_raw, list(bp.TOP_IDS), w_img, h_img, n_bottom, d_bottom)
bot_anchor_vals = sample_bottom_signed_heights_from_pose(point_map, pose_raw, list(bp.BOTTOM_IDS), w_img, h_img, n_bottom, d_bottom)
h_valid_inner_raw = sd_bottom_raw[valid_inner & np.isfinite(sd_bottom_raw)]
height_scale, height_offset, top_med, bot_med = compute_material_height_affine(
    top_anchor_vals, bot_anchor_vals, h_valid_inner_raw, bucket_depth_locked
)
if not USE_HEIGHT_AFFINE_CALIBRATION:
    height_scale, height_offset = 1.0, 0.0

sd_bottom = (sd_bottom_raw * float(height_scale) + float(height_offset)).astype(np.float32)

material_mask_seed = material_mask.astype(bool)
kernel_sz = int(MATERIAL_SEED_EROSION_KERNEL)
if kernel_sz >= 3:
    if kernel_sz % 2 == 0:
        kernel_sz += 1
    er_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_sz, kernel_sz))
    material_eroded = cv2.erode(material_mask.astype(np.uint8), er_kernel).astype(bool)
    min_keep = max(16, int(0.03 * int(np.sum(material_mask))))
    if int(np.sum(material_eroded)) >= min_keep:
        material_mask_seed = material_eroded

material_seed_mask = material_mask_seed & valid_inner & np.isfinite(sd_bottom)
mat_cloud_mask = material_mask & valid_inner & np.all(np.isfinite(point_map), axis=2)

material_cloud_pts = np.empty((0, 3), dtype=np.float32)
if int(np.sum(mat_cloud_mask)) > 0:
    mat_pts_raw = point_map[mat_cloud_mask].reshape(-1, 3).astype(np.float32)
    h_raw_pts = mat_pts_raw @ n_bottom + float(d_bottom)
    h_corr_pts = np.clip(
        h_raw_pts.astype(np.float32) * float(height_scale) + float(height_offset),
        0.0, float(bucket_depth_locked)
    )
    nn2 = max(float(np.dot(n_bottom, n_bottom)), 1e-8)
    delta_h = (h_corr_pts - h_raw_pts).astype(np.float32)[:, None]
    mat_pts_corr = mat_pts_raw + (delta_h / nn2) * n_bottom.reshape(1, 3).astype(np.float32)

    # adaptive side-plane clipping
    if side_planes:
        keep_base = np.ones((mat_pts_corr.shape[0],), dtype=bool)
        for n_sp, d_sp in side_planes:
            keep_base &= (mat_pts_corr @ n_sp + float(d_sp)) <= 5e-3
        if int(np.sum(keep_base)) > 300:
            mat_pts_corr = mat_pts_corr[keep_base]
    material_cloud_pts = mat_pts_corr.astype(np.float32)

if material_cloud_pts.shape[0] > MAX_MATERIAL_POINTS_3D:
    idx = np.linspace(0, material_cloud_pts.shape[0] - 1, MAX_MATERIAL_POINTS_3D, dtype=np.int32)
    material_cloud_pts = material_cloud_pts[idx]

upper_height_map, surface_info = build_upper_surface_from_material_cloud(
    sd_bottom_full=sd_bottom,
    material_seed_mask=material_seed_mask,
    valid_inner=valid_inner,
    bucket_depth_locked=float(bucket_depth_locked),
)
valid_fill_mask = valid_inner & np.isfinite(upper_height_map) & (upper_height_map > 0.0)
capacity = float(np.sum(valid_inner)) * float(bucket_depth_locked)
filled = float(np.sum(upper_height_map[valid_fill_mask]))
fill_percent_locked = float(np.clip(100.0 * filled / max(capacity, 1e-9), 0.0, 100.0))

print(f"height mapping: scale={height_scale:.6f}, offset={height_offset:.6f}, use_affine={USE_HEIGHT_AFFINE_CALIBRATION}")
print(f"material cloud points: {int(material_cloud_pts.shape[0])}")
print(f"fill %: {fill_percent_locked:.2f}")
"""))

cells.append(code(r"""
# =========================
# 3D visualization
# =========================
top_arr = np.array([top3d[k] for k in bp.TOP_IDS if k in top3d], dtype=np.float32)
bot_arr = np.array([bottom3d_locked[k] for k in bp.BOTTOM_IDS if k in bottom3d_locked], dtype=np.float32)

_, _, _, _, world_to_local = build_bucket_local_frame(top3d, bottom3d_locked, n_bottom, d_bottom)
top_local = world_to_local(top_arr)
bot_local = world_to_local(bot_arr) if bot_arr.shape[0] > 0 else np.zeros((0, 3), dtype=np.float32)
mat_local = world_to_local(material_cloud_pts) if material_cloud_pts.shape[0] > 0 else np.zeros((0, 3), dtype=np.float32)

top_mesh_local = world_to_local(make_plane_mesh(top_arr, n_top, d_top))
base_for_bottom_mesh = bot_arr if bot_arr.shape[0] >= 3 else top_arr
bot_mesh_local = world_to_local(make_plane_mesh(base_for_bottom_mesh, n_bottom, d_bottom))

fig = go.Figure()
cmax_vis = max(float(bucket_depth_locked), 1e-6)
h_mat_vis = np.clip(mat_local[:, 2], 0.0, cmax_vis) if mat_local.shape[0] > 0 else np.zeros((0,), dtype=np.float32)

fig.add_trace(go.Scatter3d(
    x=mat_local[:, 0], y=mat_local[:, 1], z=mat_local[:, 2],
    mode='markers',
    marker=dict(
        size=2.6, color=h_mat_vis, colorscale='YlOrRd',
        cmin=0.0, cmax=cmax_vis, opacity=0.72,
        colorbar=dict(title='h above bottom (m)', len=0.55, x=1.02),
    ),
    name="material cloud (depth-model)",
))

fig.add_trace(go.Mesh3d(
    x=top_mesh_local[:, 0], y=top_mesh_local[:, 1], z=top_mesh_local[:, 2],
    i=[0, 0], j=[1, 2], k=[2, 3],
    color="#ff7675", opacity=0.12, name="bucket top plane", hoverinfo="skip",
))
fig.add_trace(go.Mesh3d(
    x=bot_mesh_local[:, 0], y=bot_mesh_local[:, 1], z=bot_mesh_local[:, 2],
    i=[0, 0], j=[1, 2], k=[2, 3],
    color="#74b9ff", opacity=0.24, name="bottom plane", hoverinfo="skip",
))

for i, face in enumerate(side_faces):
    face_local = world_to_local(face)
    fig.add_trace(go.Mesh3d(
        x=face_local[:, 0], y=face_local[:, 1], z=face_local[:, 2],
        i=[0, 0], j=[1, 2], k=[2, 3],
        color="#55efc4", opacity=0.12, name=f"side_{i}",
        hoverinfo="skip", showlegend=(i == 0),
    ))

fig.add_trace(go.Scatter3d(
    x=top_local[:, 0], y=top_local[:, 1], z=top_local[:, 2],
    mode="markers+text", marker=dict(size=6, color="red"),
    text=[bp.KPT_NAMES[k] for k in bp.TOP_IDS if k in top3d],
    textposition="top center", name="top points",
))
if bot_local.shape[0] > 0:
    fig.add_trace(go.Scatter3d(
        x=bot_local[:, 0], y=bot_local[:, 1], z=bot_local[:, 2],
        mode="markers+text", marker=dict(size=6, color="cyan"),
        text=[bp.KPT_NAMES[k] for k in bp.BOTTOM_IDS if k in bottom3d_locked],
        textposition="top center", name="bottom points",
    ))

ex, ey, ez = [], [], []
for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
    if tid in top3d and bid in bottom3d_locked:
        pt = world_to_local(top3d[tid])[0]
        pb = world_to_local(bottom3d_locked[bid])[0]
        ex.extend([pt[0], pb[0], None]); ey.extend([pt[1], pb[1], None]); ez.extend([pt[2], pb[2], None])
if len(ex):
    fig.add_trace(go.Scatter3d(
        x=ex, y=ey, z=ez, mode="lines",
        line=dict(color="#00cec9", width=4), name="side edges", hoverinfo="skip",
    ))

# optional fill columns
if np.any(valid_fill_mask):
    ys, xs = np.where(valid_fill_mask)
    n_pts = ys.size
    take = min(MAX_FILL_LINES_3D, n_pts)
    idx = np.linspace(0, n_pts - 1, take, dtype=np.int32)
    xs, ys = xs[idx], ys[idx]
    lx, ly, lz = [], [], []
    for x, y in zip(xs, ys):
        ray = point_map[y, x]
        if not np.all(np.isfinite(ray)):
            continue
        base = ray_point_at_height(ray, n_bottom, d_bottom, 0.0)
        h_top = float(upper_height_map[y, x])
        top_p = ray_point_at_height(ray, n_bottom, d_bottom, h_top)
        if base is None or top_p is None:
            continue
        if side_planes and (not point_inside_side_planes(base, side_planes, tol=5e-3) or not point_inside_side_planes(top_p, side_planes, tol=5e-3)):
            continue
        b = world_to_local(base)[0]; t = world_to_local(top_p)[0]
        lx.extend([b[0], t[0], None]); ly.extend([b[1], t[1], None]); lz.extend([b[2], t[2], None])
    if len(lx):
        fig.add_trace(go.Scatter3d(
            x=lx, y=ly, z=lz, mode="lines",
            line=dict(color="#f1c40f", width=2), name="filled volume", hoverinfo="skip",
        ))

fig.update_layout(
    title=(f"Bucket 3D from scratch | frame={FRAME} | fill={fill_percent_locked:.2f}% | "
           f"depth={bucket_depth_locked:.3f}m"),
    scene=dict(
        aspectmode="data",
        xaxis=dict(title="u width (m)"),
        yaxis=dict(title="v depth (m)"),
        zaxis=dict(title="h above bottom (m)", range=[-0.02 * cmax_vis, 1.05 * cmax_vis]),
        camera=dict(up=dict(x=0, y=0, z=1), eye=dict(x=1.8, y=-1.8, z=1.15)),
    ),
    height=930,
)
fig.show()

html_path = OUTPUT_DIR / f"bucket_3d_from_scratch_{FRAME}.html"
fig.write_html(str(html_path), include_plotlyjs="cdn")
print("saved:", html_path)

summary = {
    "frame": FRAME,
    "image_path": str(img_path),
    "bucket_depth_m": float(bucket_depth_locked),
    "fill_percent_locked": float(fill_percent_locked),
    "material_cloud_points": int(material_cloud_pts.shape[0]),
    "n_top_points": int(len(top3d)),
    "n_bottom_points": int(len(bottom3d_locked)),
    "n_side_planes": int(len(side_planes)),
    "use_height_affine_calibration": bool(USE_HEIGHT_AFFINE_CALIBRATION),
    "height_scale": float(height_scale),
    "height_offset": float(height_offset),
}
summary_path = OUTPUT_DIR / f"bucket_summary_from_scratch_{FRAME}.json"
summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved:", summary_path)
print(json.dumps(summary, ensure_ascii=False, indent=2))
"""))


nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "cells": cells,
}

out_path = Path(r"G:\bucket_pipeline_baseline\pipeline_bucket_reconstruction_from_scratch.ipynb")
out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("notebook written:", out_path)
print(f"cells: {len(cells)} ({sum(1 for c in cells if c['cell_type']=='code')} code)")
