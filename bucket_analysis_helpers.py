"""
Bucket analysis helper functions.

Geometry, height calibration, image preprocessing, and 3D visualization
utilities extracted from pipeline_depth_locked_transfer_spatial_detailed.ipynb
for reuse in clean single-frame and multi-frame analysis notebooks.
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Keypoint schema configuration
# ---------------------------------------------------------------------------

def configure_keypoint_schema_from_data_yaml(bp_module, pose_root: Path):
    """Read data.yaml from *pose_root* and reconfigure bp keypoint IDs."""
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

    name_by_id: dict[int, str] = {}
    for raw in yaml_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        m = re.match(r"^(\d+)\s*:\s*([A-Za-z0-9_]+)$", line)
        if not m:
            continue
        kid = int(m.group(1))
        kname = alias.get(m.group(2), m.group(2))
        name_by_id[kid] = kname

    required = [
        "top_right_far", "top_right_close", "top_left_far", "top_left_close",
        "bot_right_far", "bot_right_close", "bot_left_far", "bot_left_close",
    ]
    by_name = {v: k for k, v in name_by_id.items()}
    missing = [n for n in required if n not in by_name]
    if missing:
        raise RuntimeError(f"Pose keypoint schema mismatch in {yaml_path}: missing {missing}")

    tl_far  = by_name["top_left_far"]
    tr_far  = by_name["top_right_far"]
    tr_close = by_name["top_right_close"]
    tl_close = by_name["top_left_close"]
    bl_far  = by_name["bot_left_far"]
    br_far  = by_name["bot_right_far"]
    br_close = by_name["bot_right_close"]
    bl_close = by_name["bot_left_close"]

    bp_module.TOP_IDS = [tl_far, tr_far, tr_close, tl_close]
    bp_module.BOTTOM_IDS = [bl_far, br_far, br_close, bl_close]
    bp_module.PAIR_TOP_TO_BOTTOM = {
        tr_far: br_far, tl_far: bl_far, tr_close: br_close, tl_close: bl_close,
    }
    bp_module.KPT_NAMES = name_by_id
    bp_module.SKELETON_EDGES = [
        (tl_far, tr_far), (tr_far, tr_close), (tr_close, tl_close), (tl_close, tl_far),
        (bl_far, br_far), (br_far, br_close), (br_close, bl_close), (bl_close, bl_far),
        (tl_far, bl_far), (tr_far, br_far), (tr_close, br_close), (tl_close, bl_close),
    ]
    bp_module.TOP_BOTTOM_PARALLEL_EDGE_PAIRS = [
        ((tr_far, tr_close), (br_far, br_close)),
        ((tl_far, tl_close), (bl_far, bl_close)),
        ((tl_far, tr_far), (bl_far, br_far)),
        ((tl_close, tr_close), (bl_close, br_close)),
    ]
    bp_module.BUCKET_MODEL_POINTS_3D = {
        tr_far:  np.array([1., 0., 1.], dtype=np.float32),
        tl_far:  np.array([0., 0., 1.], dtype=np.float32),
        br_far:  np.array([1., 1., 1.], dtype=np.float32),
        bl_far:  np.array([0., 1., 1.], dtype=np.float32),
        br_close: np.array([1., 1., 0.], dtype=np.float32),
        bl_close: np.array([0., 1., 0.], dtype=np.float32),
        tr_close: np.array([1., 0., 0.], dtype=np.float32),
        tl_close: np.array([0., 0., 0.], dtype=np.float32),
    }
    ordered = [bp_module.KPT_NAMES[k] for k in sorted(bp_module.KPT_NAMES.keys())]
    print("keypoint schema loaded (id order):", ordered)


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def dehaze_fast_bgr(image_bgr: np.ndarray, omega: float = 0.92, t0: float = 0.12, window: int = 15) -> np.ndarray:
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


def unsharp_mask_bgr(image_bgr: np.ndarray, sigma: float = 1.2, amount: float = 1.0) -> np.ndarray:
    blur = cv2.GaussianBlur(image_bgr, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    sharp = cv2.addWeighted(image_bgr, 1.0 + float(amount), blur, -float(amount), 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def gamma_correction_bgr(image_bgr: np.ndarray, gamma: float = 1.0) -> np.ndarray:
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


def preprocess_image(bp_module, image_bgr: np.ndarray, profile_name: str) -> np.ndarray:
    cfg = PREPROCESS_PROFILES[profile_name]
    out = image_bgr.copy()
    if cfg.get("clahe"):
        out = bp_module.apply_clahe_bgr(out, clip_limit=2.0, tile_size=8)
    if cfg.get("dehaze"):
        out = dehaze_fast_bgr(out)
    if cfg.get("unsharp"):
        out = unsharp_mask_bgr(out, sigma=1.2, amount=1.0)
    out = gamma_correction_bgr(out, gamma=float(cfg.get("gamma", 1.0)))
    return out


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def intersect_ray_with_plane(ray_vec: np.ndarray, n: np.ndarray, d: float):
    denom = float(np.dot(n, ray_vec))
    if abs(denom) < 1e-9:
        return None
    t = -float(d) / denom
    if not np.isfinite(t) or t <= 1e-8:
        return None
    p = ray_vec.astype(np.float32) * float(t)
    if not np.all(np.isfinite(p)):
        return None
    return p.astype(np.float32)


def project_points_to_plane(points: dict, n: np.ndarray, d: float) -> dict:
    """Project 3D points onto plane n·x + d = 0."""
    n = np.asarray(n, dtype=np.float32)
    nn = float(np.linalg.norm(n))
    if nn < 1e-8:
        return {k: v.astype(np.float32) for k, v in points.items()}
    n = (n / nn).astype(np.float32)
    out = {}
    for k, p in points.items():
        p = np.asarray(p, dtype=np.float32)
        out[k] = (p - float(np.dot(n, p) + d) * n).astype(np.float32)
    return out


def enforce_bottom_symmetric(
    bottom3d: dict,
    top3d: dict,
    bp_module,
    n_bottom: np.ndarray,
    d_bottom: float,
    bottom_to_top_depth_ratio: float = 1.0,
):
    """Rebuild bottom quad: close wall vertical, symmetric sides, far wall from depth ratio."""
    out = {k: v.astype(np.float32) for k, v in (bottom3d or {}).items()}

    bid_by_name = {bp_module.KPT_NAMES.get(bid): bid for bid in bp_module.BOTTOM_IDS}
    tid_by_name = {bp_module.KPT_NAMES.get(tid): tid for tid in bp_module.TOP_IDS}
    blf = bid_by_name.get("bot_left_far")
    brf = bid_by_name.get("bot_right_far")
    brc = bid_by_name.get("bot_right_close")
    blc = bid_by_name.get("bot_left_close")
    tlf = tid_by_name.get("top_left_far")
    trf = tid_by_name.get("top_right_far")
    trc = tid_by_name.get("top_right_close")
    tlc = tid_by_name.get("top_left_close")
    if any(k is None for k in [blf, brf, brc, blc, tlf, trf, trc, tlc]):
        return out, 0
    if any(k not in top3d for k in [tlf, trf, trc, tlc]):
        return out, 0

    n = np.asarray(n_bottom, dtype=np.float32)
    nn = float(np.linalg.norm(n))
    if nn < 1e-8:
        return out, 0
    n = (n / nn).astype(np.float32)

    def _proj(p):
        return (p - float(np.dot(n, p) + d_bottom) * n).astype(np.float32)

    p_tlf = top3d[tlf].astype(np.float32)
    p_trf = top3d[trf].astype(np.float32)
    p_trc = top3d[trc].astype(np.float32)
    p_tlc = top3d[tlc].astype(np.float32)

    top_far_c = 0.5 * (p_tlf + p_trf)
    top_close_c = 0.5 * (p_tlc + p_trc)
    depth_top = (top_far_c - top_close_c).astype(np.float32)
    depth_top = (depth_top - float(np.dot(depth_top, n)) * n).astype(np.float32)
    top_depth_m = float(np.linalg.norm(depth_top))
    if not np.isfinite(top_depth_m) or top_depth_m <= 1e-6:
        return out, 0
    d_hat = (depth_top / top_depth_m).astype(np.float32)

    width_top = 0.5 * ((p_trf - p_tlf) + (p_trc - p_tlc))
    width_top = (width_top - float(np.dot(width_top, n)) * n).astype(np.float32)
    wn = float(np.linalg.norm(width_top))
    if wn < 1e-8:
        width_top = np.cross(n, d_hat).astype(np.float32)
        wn = float(np.linalg.norm(width_top))
    if wn < 1e-8:
        return out, 0
    u_hat = (width_top / wn).astype(np.float32)
    right_ref = (0.5 * (p_trf + p_trc) - 0.5 * (p_tlf + p_tlc)).astype(np.float32)
    if float(np.dot(u_hat, right_ref)) < 0.0:
        u_hat = -u_hat

    blc_new = _proj(p_tlc)
    brc_new = _proj(p_trc)
    close_c = 0.5 * (blc_new + brc_new)
    cw_vec = (brc_new - blc_new).astype(np.float32)
    cwn = float(np.linalg.norm(cw_vec))
    if cwn > 1e-8:
        u_hat = (cw_vec / cwn).astype(np.float32)
        if float(np.dot(u_hat, right_ref)) < 0.0:
            u_hat = -u_hat
        bw = cwn
    else:
        bw = wn

    ratio = float(np.clip(bottom_to_top_depth_ratio, 0.20, 1.20))
    bd = top_depth_m * ratio
    far_c = _proj((close_c + bd * d_hat).astype(np.float32))

    blf_new = _proj((far_c  - 0.5 * bw * u_hat).astype(np.float32))
    brf_new = _proj((far_c  + 0.5 * bw * u_hat).astype(np.float32))
    blc_new = _proj((close_c - 0.5 * bw * u_hat).astype(np.float32))
    brc_new = _proj((close_c + 0.5 * bw * u_hat).astype(np.float32))

    adj = 0
    for bid, p_new in [(blf, blf_new), (brf, brf_new), (brc, brc_new), (blc, blc_new)]:
        if bid not in out or float(np.linalg.norm(out[bid] - p_new)) > 1e-5:
            adj += 1
        out[bid] = p_new
    return out, adj


def build_side_faces_and_planes(top3d: dict, bottom3d: dict, bp_module):
    """Build side quads and inward-facing planes."""
    tl_far, tr_far, tr_close, tl_close = bp_module.TOP_IDS
    bl_far, br_far, br_close, bl_close = bp_module.BOTTOM_IDS
    specs = [
        ((tl_far, tr_far), (bl_far, br_far)),
        ((tr_far, tr_close), (br_far, br_close)),
        ((tr_close, tl_close), (br_close, bl_close)),
        ((tl_close, tl_far), (bl_close, bl_far)),
    ]
    all_pts = [top3d[k] for k in bp_module.TOP_IDS if k in top3d]
    all_pts += [bottom3d[k] for k in bp_module.BOTTOM_IDS if k in bottom3d]
    if not all_pts:
        return [], []
    centroid = np.mean(np.array(all_pts, dtype=np.float32), axis=0)

    faces, planes = [], []
    for (ta, tb), (ba, bb) in specs:
        if ta not in top3d or tb not in top3d or ba not in bottom3d or bb not in bottom3d:
            continue
        face = np.array([top3d[ta], top3d[tb], bottom3d[bb], bottom3d[ba]], dtype=np.float32)
        if not np.all(np.isfinite(face)):
            continue
        plane = bp_module.fit_plane(face)
        if plane is None:
            continue
        n, d = plane
        if float(np.dot(n, centroid) + d) > 0.0:
            n, d = -n, -d
        faces.append(face)
        planes.append((n.astype(np.float32), float(d)))
    return faces, planes


def rectify_top_quad_metric(top3d: dict, top_ids: list, n_top: np.ndarray, width_m: float) -> dict:
    """Enforce metric width on the top quad while preserving depth."""
    if not all(tid in top3d for tid in top_ids):
        return top3d
    tl_far, tr_far, tr_close, tl_close = top_ids
    pts = [top3d[k].astype(np.float32) for k in top_ids]
    p_tlf, p_trf, p_trc, p_tlc = pts

    u_raw = (p_trf - p_tlf) + (p_trc - p_tlc)
    if float(np.linalg.norm(u_raw)) < 1e-8:
        return top3d
    n = np.asarray(n_top, dtype=np.float32)
    n = (n / max(float(np.linalg.norm(n)), 1e-8)).astype(np.float32)
    u = (u_raw / max(float(np.linalg.norm(u_raw)), 1e-8)).astype(np.float32)
    v = np.cross(n, u).astype(np.float32)
    if float(np.linalg.norm(v)) < 1e-8:
        return top3d
    v = (v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32)
    far_c = 0.5 * (p_tlf + p_trf)
    close_c = 0.5 * (p_tlc + p_trc)
    if float(np.dot(v, far_c - close_c)) < 0.0:
        v = -v
    dl = abs(float(np.dot(p_tlf - p_tlc, v)))
    dr = abs(float(np.dot(p_trf - p_trc, v)))
    depth = float(np.median([dl, dr])) if dl > 1e-6 and dr > 1e-6 else float(np.linalg.norm(far_c - close_c))
    if not np.isfinite(depth) or depth <= 1e-6:
        depth = 1.0
    center = 0.25 * (p_tlf + p_trf + p_trc + p_tlc)
    hw, hd = 0.5 * float(width_m), 0.5 * depth
    out = dict(top3d)
    out[tl_far]   = (center - hw * u + hd * v).astype(np.float32)
    out[tr_far]   = (center + hw * u + hd * v).astype(np.float32)
    out[tr_close] = (center + hw * u - hd * v).astype(np.float32)
    out[tl_close] = (center - hw * u - hd * v).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Bucket-local coordinate frame
# ---------------------------------------------------------------------------

def build_bucket_local_frame(top3d: dict, bottom3d: dict, bp_module, n_bottom, d_bottom):
    """Return (origin, u_hat, v_hat, n_up, world_to_local_fn)."""
    n_up = np.asarray(n_bottom, dtype=np.float32)
    nn = float(np.linalg.norm(n_up))
    if nn < 1e-8:
        n_up = np.array([0., 0., 1.], dtype=np.float32); nn = 1.0
    n_up = (n_up / nn).astype(np.float32)

    if all(k in top3d for k in bp_module.TOP_IDS):
        tlf, trf, trc, tlc = [top3d[k].astype(np.float32) for k in bp_module.TOP_IDS]
        width_vec = (0.5 * ((trf - tlf) + (trc - tlc))).astype(np.float32)
        depth_vec = (0.5 * (tlf + trf) - 0.5 * (tlc + trc)).astype(np.float32)
        top_center = (0.25 * (tlf + trf + trc + tlc)).astype(np.float32)
    else:
        pts = np.array(list(top3d.values()), dtype=np.float32)
        width_vec = (pts[1] - pts[0]).astype(np.float32) if pts.shape[0] >= 2 else np.array([1., 0., 0.], dtype=np.float32)
        depth_vec = np.cross(n_up, width_vec).astype(np.float32)
        top_center = pts.mean(axis=0).astype(np.float32) if pts.shape[0] > 0 else np.zeros(3, dtype=np.float32)

    for vec in [width_vec, depth_vec]:
        vec -= float(np.dot(vec, n_up)) * n_up
    wn = float(np.linalg.norm(width_vec))
    dn = float(np.linalg.norm(depth_vec))
    if wn < 1e-8:
        a = np.array([1., 0., 0.], dtype=np.float32)
        if abs(float(np.dot(a, n_up))) > 0.9:
            a = np.array([0., 1., 0.], dtype=np.float32)
        width_vec = np.cross(n_up, a).astype(np.float32)
        wn = float(np.linalg.norm(width_vec))
    if dn < 1e-8:
        depth_vec = np.cross(n_up, width_vec).astype(np.float32)
        dn = float(np.linalg.norm(depth_vec))
    u_hat = (width_vec / max(wn, 1e-8)).astype(np.float32)
    v_hat = (depth_vec / max(dn, 1e-8)).astype(np.float32)
    if float(np.dot(np.cross(u_hat, v_hat), n_up)) < 0:
        v_hat = -v_hat

    if bottom3d:
        origin = np.mean(np.array(list(bottom3d.values()), dtype=np.float32), axis=0).astype(np.float32)
    else:
        origin = top_center.copy()
    origin = (origin - float(np.dot(origin, n_up) + d_bottom) * n_up).astype(np.float32)

    def world_to_local(pts3d):
        pts = np.asarray(pts3d, dtype=np.float32)
        if pts.ndim == 1:
            pts = pts[None, :]
        rel = pts - origin[None, :]
        return np.stack([rel @ u_hat, rel @ v_hat, pts @ n_up + float(d_bottom)], axis=1).astype(np.float32)

    return origin, u_hat, v_hat, n_up, world_to_local


# ---------------------------------------------------------------------------
# Height calibration
# ---------------------------------------------------------------------------

def sample_signed_heights(point_map, pose2d, point_ids, w, h, n_bottom, d_bottom, bp_module):
    vals = []
    for kid in point_ids:
        if kid not in pose2d:
            continue
        px = bp_module.norm_to_px(pose2d[kid], w, h)
        p3 = bp_module.bilinear_sample(point_map, float(px[0]), float(px[1]))
        if np.all(np.isfinite(p3)):
            vals.append(float(np.dot(n_bottom, p3) + float(d_bottom)))
    return vals


def _robust_median(vals):
    if not vals:
        return float("nan")
    a = np.asarray(vals, dtype=np.float32)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float("nan")


def _safe_pctl(arr, p, fb=float("nan")):
    x = np.asarray(arr, dtype=np.float32)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, float(p))) if x.size else float(fb)


def compute_height_affine(top_h, bot_h, h_inner, bucket_depth, cfg=None):
    """Return (scale, offset, top_med, bot_med)."""
    cfg = cfg or {}
    top_med = _robust_median(top_h)
    bot_med = _robust_median(bot_h)
    if not np.isfinite(bot_med):
        bot_med = _safe_pctl(h_inner, cfg.get("bottom_fallback_pctl", 2.0), 0.0)
    if not np.isfinite(top_med):
        top_med = _safe_pctl(h_inner, cfg.get("top_fallback_pctl", 98.0), float(bucket_depth))
    if np.isfinite(top_med) and np.isfinite(bot_med) and bot_med >= (top_med - 1e-3):
        bot_med = top_med - float(bucket_depth)
    scale = 1.0
    offset = -float(bot_med) if np.isfinite(bot_med) else 0.0
    span = float(top_med - bot_med) if (np.isfinite(top_med) and np.isfinite(bot_med)) else float("nan")
    if cfg.get("use_affine", True) and np.isfinite(span) and span > 1e-6:
        scale = float(np.clip(float(bucket_depth) / span, cfg.get("scale_min", 0.65), cfg.get("scale_max", 1.60)))
        offset = -scale * float(bot_med)
    return float(scale), float(offset), float(top_med), float(bot_med)


def build_upper_surface(sd_bottom, material_seed, valid_inner, bucket_depth):
    """Upper fill surface from material cloud; non-material interior = 0."""
    observed = material_seed & valid_inner & np.isfinite(sd_bottom)
    n_obs = int(np.sum(observed))
    upper = np.full_like(sd_bottom, np.nan, dtype=np.float32)
    upper[valid_inner] = 0.0
    if n_obs == 0:
        return upper, {"mode": "empty", "pts": 0}
    h = np.clip(sd_bottom.astype(np.float32), 0.0, float(bucket_depth))
    vals = h[observed]
    if vals.size >= 16:
        q05, q95 = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
        iqr = max(q95 - q05, 1e-6)
        observed = observed & (h >= q05 - 1.5 * iqr) & (h <= q95 + 1.5 * iqr)
        n_obs = int(np.sum(observed))
    upper[observed] = h[observed]
    # fringe blending
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    dilated = cv2.dilate(observed.astype(np.uint8), kernel).astype(bool)
    fringe = dilated & valid_inner & (~observed)
    if int(np.sum(fringe)) > 0 and n_obs >= 8:
        src = (~observed).astype(np.uint8)
        dist, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        mx = int(np.max(labels))
        if mx > 0:
            lut = np.full((mx + 1,), np.nan, dtype=np.float32)
            ys, xs = np.where(observed)
            lut[labels[ys, xs].astype(np.int32)] = h[ys, xs]
            nn_upper = lut[np.clip(labels, 0, mx)].astype(np.float32)
            alpha = np.clip(1.0 - dist / 6.0, 0, 1).astype(np.float32)
            upper[fringe] = (np.where(np.isfinite(nn_upper), nn_upper, 0.0) * alpha)[fringe]
    upper = np.where(valid_inner, upper, np.nan).astype(np.float32)
    upper = np.clip(upper, 0.0, float(bucket_depth))
    return upper, {"mode": "filtered", "pts": n_obs}


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def make_plane_mesh(pts3d: np.ndarray, n: np.ndarray, d: float, scale: float = 1.35):
    n = n.astype(np.float32)
    c = pts3d.mean(axis=0).astype(np.float32)
    c = c - ((float(np.dot(n, c)) + float(d)) / max(float(np.dot(n, n)), 1e-8)) * n
    anchor = np.array([1., 0., 0.], dtype=np.float32)
    if abs(float(np.dot(anchor, n))) > 0.9:
        anchor = np.array([0., 1., 0.], dtype=np.float32)
    u = np.cross(n, anchor); u = u / max(float(np.linalg.norm(u)), 1e-8)
    v = np.cross(n, u);     v = v / max(float(np.linalg.norm(v)), 1e-8)
    rel = pts3d - c[None, :]
    su = max(float(np.percentile(np.abs(rel @ u), 95)), 1e-3) * scale
    sv = max(float(np.percentile(np.abs(rel @ v), 95)), 1e-3) * scale
    return np.array([c - su * u - sv * v, c + su * u - sv * v, c + su * u + sv * v, c - su * u + sv * v], dtype=np.float32)


def point_inside_side_planes(p, planes, tol=1e-4):
    if not planes:
        return True
    for n, d in planes:
        if float(np.dot(n, p) + d) > float(tol):
            return False
    return True


def ray_point_at_height(ray, n_bottom, d_bottom, target_h):
    denom = float(np.dot(n_bottom, ray))
    if abs(denom) < 1e-9:
        return None
    t = (float(target_h) - float(d_bottom)) / denom
    if not np.isfinite(t) or t <= 1e-9:
        return None
    p = ray * float(t)
    return p.astype(np.float32) if np.all(np.isfinite(p)) else None
