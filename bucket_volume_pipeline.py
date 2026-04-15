from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


TOP_IDS = [2, 0, 1, 3]  # top_left_far, top_right_far, top_right_close, top_left_close
BOTTOM_IDS = [6, 4, 5, 7]  # bot_left_far, bot_right_far, bot_right_close, bot_left_close
PAIR_TOP_TO_BOTTOM = {
    0: 4,
    1: 5,
    2: 6,
    3: 7,
}
KPT_NAMES = {
    0: "top_right_far",
    1: "top_right_close",
    2: "top_left_far",
    3: "top_left_close",
    4: "bot_right_far",
    5: "bot_right_close",
    6: "bot_left_far",
    7: "bot_left_close",
}
SKELETON_EDGES = [
    (2, 0),
    (0, 1),
    (1, 3),
    (3, 2),
    (6, 4),
    (4, 5),
    (5, 7),
    (7, 6),
    (2, 6),
    (0, 4),
    (1, 5),
    (3, 7),
]
TOP_BOTTOM_PARALLEL_EDGE_PAIRS = [
    ((0, 1), (4, 5)),  # right depth edge (top vs bottom)
    ((2, 3), (6, 7)),  # left depth edge (top vs bottom)
    ((2, 0), (6, 4)),  # far width edge (top vs bottom)
    ((3, 1), (7, 5)),  # close width edge (top vs bottom)
]
TOP_CANONICAL_QUAD = np.array(
    [
        [0.0, 0.0],  # top_left_far (id=2)
        [1.0, 0.0],  # top_right_far (id=0)
        [1.0, 1.0],  # top_right_close (id=1)
        [0.0, 1.0],  # top_left_close (id=3)
    ],
    dtype=np.float32,
)

# Real bucket dimensions (meters)
BUCKET_WIDTH_M = 3.04
BUCKET_HEIGHT_M = 1.30
BUCKET_DEPTH_M = 1.35
BUCKET_RATIO = BUCKET_HEIGHT_M / BUCKET_WIDTH_M
BUCKET_MODEL_POINTS_3D = {
    0: np.array([BUCKET_WIDTH_M, 0.0, BUCKET_DEPTH_M], dtype=np.float32),  # top_right_far
    1: np.array([BUCKET_WIDTH_M, 0.0, 0.0], dtype=np.float32),  # top_right_close
    2: np.array([0.0, 0.0, BUCKET_DEPTH_M], dtype=np.float32),  # top_left_far
    3: np.array([0.0, 0.0, 0.0], dtype=np.float32),  # top_left_close
    4: np.array([BUCKET_WIDTH_M, BUCKET_HEIGHT_M, BUCKET_DEPTH_M], dtype=np.float32),  # bot_right_far
    5: np.array([BUCKET_WIDTH_M, BUCKET_HEIGHT_M, 0.0], dtype=np.float32),  # bot_right_close
    6: np.array([0.0, BUCKET_HEIGHT_M, BUCKET_DEPTH_M], dtype=np.float32),  # bot_left_far
    7: np.array([0.0, BUCKET_HEIGHT_M, 0.0], dtype=np.float32),  # bot_left_close
}


@dataclass
class FrameResult:
    frame: str
    valid: bool
    skip_reason: str
    visible_kpts: int
    inferred_kpts: int
    raw_bottom_visible: int
    material_inner_coverage: float
    full_bucket_occluded: bool
    bottom_point_strategy: str
    top_points_ready: int
    bottom_points_ready: int
    tilt_index: float
    foreshortening: float
    parallel_pairs_ready: int
    parallel_mean_angle_deg: float
    parallel_corrections: int
    material_area_px: int
    reference_area_px: int
    bucket_depth_proxy: float
    pseudo_volume: float
    pseudo_capacity: float
    fill_percent: float

@dataclass
class BucketGeometry:
    bottom_plane_n: np.ndarray
    bottom_plane_d: float
    bucket_depth_metric: float
    source_frame: str
    source_scale: float
    depth_to_top_ratio: float
    source_top_points3d: Dict[int, np.ndarray]
    source_bottom_points3d: Dict[int, np.ndarray]


def _put_multiline(
    image: np.ndarray,
    lines: List[str],
    org: Tuple[int, int] = (20, 30),
    color: Tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.7,
    thickness: int = 2,
) -> None:
    x, y = org
    for line in lines:
        cv2.putText(
            image,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        y += int(32 * scale + 8)


def _fit_to_canvas(image: np.ndarray, w: int, h: int) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    ih, iw = image.shape[:2]
    if ih == 0 or iw == 0:
        return np.zeros((h, w, 3), dtype=np.uint8)
    scale = min(w / iw, h / ih)
    nw = max(1, int(iw * scale))
    nh = max(1, int(ih * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    y0 = (h - nh) // 2
    x0 = (w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _panel(image: np.ndarray, title: str, w: int, h: int) -> np.ndarray:
    canvas = _fit_to_canvas(image, w, h)
    cv2.rectangle(canvas, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.putText(
        canvas,
        title,
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _poly_norm_to_px(poly_norm: np.ndarray, width: int, height: int) -> np.ndarray:
    pts = np.zeros_like(poly_norm)
    pts[:, 0] = np.clip(np.round(poly_norm[:, 0] * (width - 1)), 0, width - 1)
    pts[:, 1] = np.clip(np.round(poly_norm[:, 1] * (height - 1)), 0, height - 1)
    return pts.astype(np.int32)


def _draw_polygon_overlay(
    image: np.ndarray,
    width: int,
    height: int,
    polygons: Dict[str, Optional[np.ndarray]],
) -> np.ndarray:
    out = image.copy()
    spec = [
        ("material", (30, 220, 30)),
        ("inner", (220, 180, 30)),
        ("outer", (220, 30, 180)),
    ]
    for key, color in spec:
        poly = polygons.get(key)
        if poly is None:
            continue
        pts = _poly_norm_to_px(poly, width, height)
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], color)
        out = cv2.addWeighted(overlay, 0.22, out, 0.78, 0.0)
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=3, lineType=cv2.LINE_AA)
    return out


def _draw_pose_overlay(
    image: np.ndarray,
    points_norm: Dict[int, np.ndarray],
    width: int,
    height: int,
    visible_ids: Set[int],
) -> np.ndarray:
    out = image.copy()

    for a, b in SKELETON_EDGES:
        if a in points_norm and b in points_norm:
            p1 = norm_to_px(points_norm[a], width, height).astype(int)
            p2 = norm_to_px(points_norm[b], width, height).astype(int)
            cv2.line(out, tuple(p1), tuple(p2), (180, 180, 180), 2, cv2.LINE_AA)

    for k, p in points_norm.items():
        px = norm_to_px(p, width, height).astype(int)
        if k in visible_ids:
            color = (20, 220, 20)
            cv2.circle(out, tuple(px), 7, color, -1, cv2.LINE_AA)
        else:
            color = (0, 170, 255)
            cv2.circle(out, tuple(px), 7, color, -1, cv2.LINE_AA)
            cv2.circle(out, tuple(px), 11, color, 2, cv2.LINE_AA)
        cv2.putText(
            out,
            KPT_NAMES.get(k, str(k)),
            (int(px[0] + 8), int(px[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return out


def _colorize_depth(depth: Optional[np.ndarray]) -> np.ndarray:
    if depth is None:
        return np.zeros((480, 640, 3), dtype=np.uint8)
    d = depth.astype(np.float32)
    valid = np.isfinite(d)
    out = np.zeros((d.shape[0], d.shape[1], 3), dtype=np.uint8)
    vals = d[valid]
    if vals.size == 0:
        return out
    lo = float(np.percentile(vals, 2))
    hi = float(np.percentile(vals, 98))
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((d - lo) / (hi - lo), 0, 1)
    norm = np.nan_to_num(norm, nan=0.0, posinf=1.0, neginf=0.0)
    gray = (norm * 255).astype(np.uint8)
    color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    color[~valid] = 0
    return color


def _colorize_signed_dist(signed_dist: Optional[np.ndarray]) -> np.ndarray:
    if signed_dist is None:
        return np.zeros((480, 640, 3), dtype=np.uint8)
    s = signed_dist.astype(np.float32)
    valid = np.isfinite(s)
    out = np.zeros((s.shape[0], s.shape[1], 3), dtype=np.uint8)
    vals = s[valid]
    if vals.size == 0:
        return out
    lim = float(np.percentile(np.abs(vals), 95))
    lim = max(lim, 1e-6)
    r = np.clip(s / lim, 0, 1)
    b = np.clip(-s / lim, 0, 1)
    g = 1.0 - np.clip(np.abs(s / lim), 0, 1)
    r = np.nan_to_num(r, nan=0.0, posinf=1.0, neginf=0.0)
    b = np.nan_to_num(b, nan=0.0, posinf=1.0, neginf=0.0)
    g = np.nan_to_num(g, nan=0.0, posinf=1.0, neginf=0.0)
    out[..., 0] = (b * 255).astype(np.uint8)
    out[..., 1] = (g * 255).astype(np.uint8)
    out[..., 2] = (r * 255).astype(np.uint8)
    out[~valid] = 0
    return out


def _overlay_masks(
    image: np.ndarray,
    material_mask: Optional[np.ndarray],
    reference_mask: Optional[np.ndarray],
) -> np.ndarray:
    out = image.copy()
    if material_mask is not None and material_mask.size > 0:
        overlay = out.copy()
        overlay[material_mask] = (30, 220, 30)
        out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0.0)
    if reference_mask is not None and reference_mask.size > 0:
        cnts, _ = cv2.findContours(reference_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (30, 170, 255), 2, cv2.LINE_AA)
    return out
def _plane_basis_from_normal(n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = n.astype(np.float32)
    n = n / max(float(np.linalg.norm(n)), 1e-8)
    anchor = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(n, anchor))) > 0.9:
        anchor = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u = np.cross(n, anchor)
    u = u / max(float(np.linalg.norm(u)), 1e-8)
    v = np.cross(n, u)
    v = v / max(float(np.linalg.norm(v)), 1e-8)
    return u.astype(np.float32), v.astype(np.float32)


def save_material_3d_visualization(
    output_path: Path,
    point_map_raw: Optional[np.ndarray],
    material_mask: Optional[np.ndarray],
    top_points3d: Optional[np.ndarray],
    plane_n: Optional[np.ndarray],
    plane_d: Optional[float],
    max_points: int = 25000,
) -> bool:
    if point_map_raw is None or material_mask is None or top_points3d is None or plane_n is None or plane_d is None:
        return False
    if top_points3d.shape[0] < 3:
        return False

    pts = point_map_raw[material_mask]
    if pts.size == 0:
        return False
    pts = pts.reshape(-1, 3).astype(np.float32)
    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]
    if pts.shape[0] < 32:
        return False

    if max_points > 0 and pts.shape[0] > int(max_points):
        idx = np.linspace(0, pts.shape[0] - 1, num=int(max_points), dtype=np.int32)
        pts = pts[idx]

    signed = pts @ plane_n + float(plane_d)
    signed = np.nan_to_num(signed, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    centroid = top_points3d.mean(axis=0).astype(np.float32)
    u, v = _plane_basis_from_normal(plane_n)
    rel = pts - centroid[None, :]
    su = float(np.percentile(np.abs(rel @ u), 95))
    sv = float(np.percentile(np.abs(rel @ v), 95))
    su = max(su, 1e-3)
    sv = max(sv, 1e-3)
    s = np.linspace(-su, su, 24, dtype=np.float32)
    t = np.linspace(-sv, sv, 24, dtype=np.float32)
    ss, tt = np.meshgrid(s, t)
    plane_pts = centroid[None, None, :] + ss[..., None] * u[None, None, :] + tt[..., None] * v[None, None, :]

    fig = plt.figure(figsize=(8.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        pts[:, 0],
        pts[:, 1],
        pts[:, 2],
        c=signed,
        cmap="turbo",
        s=2,
        alpha=0.85,
        linewidths=0.0,
    )
    ax.plot_surface(
        plane_pts[..., 0],
        plane_pts[..., 1],
        plane_pts[..., 2],
        alpha=0.35,
        color="#66d9ef",
        edgecolor="none",
    )
    ax.scatter(
        top_points3d[:, 0],
        top_points3d[:, 1],
        top_points3d[:, 2],
        c="red",
        s=40,
        label="top points",
    )
    ax.set_title("Segmented material vs top plane")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend(loc="upper right")
    fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.08, label="signed dist to top plane")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=180)
    plt.close(fig)
    return True


def save_frame_visualizations(
    frame: str,
    image_bgr: np.ndarray,
    polygons: Dict[str, Optional[np.ndarray]],
    pose_raw: Dict[int, np.ndarray],
    pose_all: Dict[int, np.ndarray],
    result: FrameResult,
    output_dir: Path,
    preprocess_profile: str,
    clahe_clip_limit: float,
    clahe_tile_size: int,
    material_mask: Optional[np.ndarray] = None,
    reference_mask: Optional[np.ndarray] = None,
    depth_map: Optional[np.ndarray] = None,
    signed_dist: Optional[np.ndarray] = None,
) -> None:
    frame_dir = output_dir / frame
    frame_dir.mkdir(parents=True, exist_ok=True)
    h, w = image_bgr.shape[:2]
    preprocess_img = preprocess_image_advanced(
        image_bgr,
        profile_name=preprocess_profile,
        clahe_clip_limit=clahe_clip_limit,
        clahe_tile_size=clahe_tile_size,
    )
    seg_img = _draw_polygon_overlay(
        image_bgr,
        w,
        h,
        polygons=polygons,
    )
    pose_raw_img = _draw_pose_overlay(
        image_bgr,
        pose_raw,
        w,
        h,
        visible_ids=set(pose_raw.keys()),
    )
    pose_completed_img = _draw_pose_overlay(
        image_bgr,
        pose_all,
        w,
        h,
        visible_ids=set(pose_raw.keys()),
    )
    gate_img = _overlay_masks(image_bgr, material_mask=material_mask, reference_mask=reference_mask)
    _put_multiline(
        gate_img,
        [
            f"visible={result.visible_kpts}, inferred={result.inferred_kpts}",
            f"bottom_raw={result.raw_bottom_visible}, strategy={result.bottom_point_strategy}",
            f"material_inner_cov={result.material_inner_coverage:.3f}, full_occluded={result.full_bucket_occluded}" if np.isfinite(result.material_inner_coverage) else f"material_inner_cov=nan, full_occluded={result.full_bucket_occluded}",
            f"top_ready={result.top_points_ready}, bottom_ready={result.bottom_points_ready}",
            f"tilt={result.tilt_index:.4f}, foreshort={result.foreshortening:.4f}",
            f"parallel_pairs={result.parallel_pairs_ready}, parallel_mean_deg={result.parallel_mean_angle_deg:.2f}" if np.isfinite(result.parallel_mean_angle_deg) else f"parallel_pairs={result.parallel_pairs_ready}, parallel_mean_deg=nan",
            f"valid={result.valid}",
            f"skip_reason={result.skip_reason or '-'}",
        ],
        org=(20, 34),
        color=(255, 255, 255),
        scale=0.65,
        thickness=2,
    )
    depth_img = _colorize_depth(depth_map)
    plane_img = _colorize_signed_dist(signed_dist)
    final_img = _overlay_masks(image_bgr, material_mask=material_mask, reference_mask=reference_mask)
    _put_multiline(
        final_img,
        [
            f"fill_percent={result.fill_percent:.2f}" if np.isfinite(result.fill_percent) else "fill_percent=nan",
            f"pseudo_volume={result.pseudo_volume:.2f}" if np.isfinite(result.pseudo_volume) else "pseudo_volume=nan",
            f"bucket_depth_proxy={result.bucket_depth_proxy:.4f}" if np.isfinite(result.bucket_depth_proxy) else "bucket_depth_proxy=nan",
            f"strategy={result.bottom_point_strategy}, full_occluded={result.full_bucket_occluded}",
            f"parallel_mean_deg={result.parallel_mean_angle_deg:.2f}" if np.isfinite(result.parallel_mean_angle_deg) else "parallel_mean_deg=nan",
            f"parallel_corrections={result.parallel_corrections}",
        ],
        org=(20, 34),
        color=(255, 255, 255),
        scale=0.65,
        thickness=2,
    )

    cv2.imwrite(str(frame_dir / "01_input.png"), image_bgr)
    cv2.imwrite(str(frame_dir / "02_preprocess.png"), preprocess_img)
    cv2.imwrite(str(frame_dir / "03_seg_overlay.png"), seg_img)
    cv2.imwrite(str(frame_dir / "04_pose_raw.png"), pose_raw_img)
    cv2.imwrite(str(frame_dir / "05_pose_completed.png"), pose_completed_img)
    cv2.imwrite(str(frame_dir / "06_masks_and_gate.png"), gate_img)
    cv2.imwrite(str(frame_dir / "07_depth.png"), depth_img)
    cv2.imwrite(str(frame_dir / "08_plane_distance.png"), plane_img)
    cv2.imwrite(str(frame_dir / "09_final_fill.png"), final_img)

    panel_w = 640
    panel_h = 360
    panels = [
        _panel(image_bgr, "01 input", panel_w, panel_h),
        _panel(preprocess_img, f"02 preprocess ({preprocess_profile})", panel_w, panel_h),
        _panel(seg_img, "03 seg overlay", panel_w, panel_h),
        _panel(pose_raw_img, "04 pose raw", panel_w, panel_h),
        _panel(pose_completed_img, "05 pose completed", panel_w, panel_h),
        _panel(gate_img, "06 masks + gate", panel_w, panel_h),
        _panel(depth_img, "07 depth", panel_w, panel_h),
        _panel(plane_img, "08 plane distance", panel_w, panel_h),
        _panel(final_img, "09 final fill", panel_w, panel_h),
    ]
    row1 = np.hstack(panels[0:3])
    row2 = np.hstack(panels[3:6])
    row3 = np.hstack(panels[6:9])
    grid = np.vstack([row1, row2, row3])
    cv2.imwrite(str(frame_dir / "00_poc_grid.png"), grid)


def parse_seg_label_file(path: Path) -> Dict[int, List[np.ndarray]]:
    cls_to_polys: Dict[int, List[np.ndarray]] = {}
    if not path.exists():
        return cls_to_polys
    for raw in path.read_text(encoding="utf-8").strip().splitlines():
        raw = raw.strip()
        if not raw:
            continue
        tokens = raw.split()
        if len(tokens) < 7:
            continue
        cls_id = int(float(tokens[0]))
        coords = np.array([float(x) for x in tokens[1:]], dtype=np.float32)
        if coords.size % 2 != 0:
            continue
        poly = coords.reshape(-1, 2)
        if len(poly) < 3:
            continue
        cls_to_polys.setdefault(cls_id, []).append(poly)
    return cls_to_polys


def parse_pose_label_file(path: Path) -> Dict[int, np.ndarray]:
    pts: Dict[int, np.ndarray] = {}
    if not path.exists():
        return pts
    for raw in path.read_text(encoding="utf-8").strip().splitlines():
        raw = raw.strip()
        if not raw:
            continue
        tokens = raw.split()
        if len(tokens) < 3:
            continue
        cls_id = int(float(tokens[0]))
        # For your exported format x,y are duplicated (x y 0 0 x y v),
        # so taking tokens[1], tokens[2] is stable.
        x = float(tokens[1])
        y = float(tokens[2])
        pts[cls_id] = np.array([x, y], dtype=np.float32)
    return pts


def perspective_transform_points(points_xy: np.ndarray, H: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    return out.astype(np.float32)


def compute_material_inner_coverage(
    material_mask: Optional[np.ndarray],
    inner_mask: Optional[np.ndarray],
) -> float:
    if material_mask is None or inner_mask is None:
        return float("nan")
    inner_area = int(inner_mask.sum())
    if inner_area <= 0:
        return float("nan")
    overlap = int(np.logical_and(material_mask, inner_mask).sum())
    return float(overlap / max(inner_area, 1))


def compute_material_inner_coverage_from_polygons(
    material_poly: Optional[np.ndarray],
    inner_poly: Optional[np.ndarray],
    raster_size: int = 512,
) -> float:
    if material_poly is None or inner_poly is None:
        return float("nan")
    rs = max(int(raster_size), 64)
    material_mask = rasterize_poly_mask(material_poly, rs, rs)
    inner_mask = rasterize_poly_mask(inner_poly, rs, rs)
    return compute_material_inner_coverage(material_mask, inner_mask)


def bottom_points_to_canonical(points_norm: Dict[int, np.ndarray]) -> Optional[Dict[int, np.ndarray]]:
    if not all(k in points_norm for k in TOP_IDS):
        return None
    top_src = np.array([points_norm[k] for k in TOP_IDS], dtype=np.float32)
    if not np.all(np.isfinite(top_src)):
        return None
    H = cv2.getPerspectiveTransform(top_src, TOP_CANONICAL_QUAD)
    if H is None or not np.all(np.isfinite(H)):
        return None
    bottom_canon: Dict[int, np.ndarray] = {}
    for bid in BOTTOM_IDS:
        if bid not in points_norm:
            continue
        p = perspective_transform_points(np.array([points_norm[bid]], dtype=np.float32), H)[0]
        if np.all(np.isfinite(p)):
            bottom_canon[bid] = p.astype(np.float32)
    return bottom_canon if bottom_canon else None
def infer_bottom_from_top_parallelogram(
    points_in: Dict[int, np.ndarray],
    depth_offset_vec: Optional[np.ndarray] = None,
) -> Dict[int, np.ndarray]:
    points = {k: v.copy() for k, v in points_in.items()}

    known_offsets: List[np.ndarray] = []
    for t, b in PAIR_TOP_TO_BOTTOM.items():
        if t in points and b in points:
            known_offsets.append(points[b] - points[t])

    if known_offsets:
        offset = np.median(np.array(known_offsets, dtype=np.float32), axis=0)
    elif depth_offset_vec is not None:
        offset = np.asarray(depth_offset_vec, dtype=np.float32)
    else:
        return points

    for t, b in PAIR_TOP_TO_BOTTOM.items():
        if b not in points and t in points:
            points[b] = (points[t] + offset).astype(np.float32)
    return points


def project_bottom_from_template(
    bottom_template_canon: Optional[Dict[int, np.ndarray]],
    points_norm: Dict[int, np.ndarray],
) -> Optional[Dict[int, np.ndarray]]:
    if bottom_template_canon is None:
        return None
    if not all(k in points_norm for k in TOP_IDS):
        return None
    top_dst = np.array([points_norm[k] for k in TOP_IDS], dtype=np.float32)
    if not np.all(np.isfinite(top_dst)):
        return None
    H = cv2.getPerspectiveTransform(TOP_CANONICAL_QUAD, top_dst)
    if H is None or not np.all(np.isfinite(H)):
        return None
    projected_raw: Dict[int, np.ndarray] = {}
    for bid, p_canon in bottom_template_canon.items():
        p = perspective_transform_points(np.array([p_canon], dtype=np.float32), H)[0]
        if np.all(np.isfinite(p)):
            projected_raw[bid] = p.astype(np.float32)
    if not projected_raw:
        return None

    combined = {**points_norm, **projected_raw}
    corrected = infer_bottom_from_top_parallelogram(combined)
    result: Dict[int, np.ndarray] = {}
    for bid in BOTTOM_IDS:
        if bid in corrected:
            result[bid] = corrected[bid].astype(np.float32)
    return result if result else None


def build_bottom_template_from_pose_labels(
    pose_labels_dir: Path,
    seg_labels_dir: Optional[Path],
    args: argparse.Namespace,
) -> Tuple[Optional[Dict[int, np.ndarray]], int]:
    if not pose_labels_dir.exists():
        return None, 0

    pose_files = sorted(pose_labels_dir.glob("*.txt"))
    max_sources = max(int(args.template_max_source_frames), 0)
    min_frames = max(int(args.template_min_frames), 1)
    min_visible_top_raw = max(int(args.template_min_visible_top_raw), 2)
    min_visible_bottom_raw = max(int(args.template_min_visible_bottom_raw), 1)
    empty_max_cov = float(args.template_empty_max_coverage)
    raster_size = max(int(args.template_raster_size), 64)

    templates: List[Dict[int, np.ndarray]] = []
    source_count = 0

    for pose_file in pose_files:
        pose_raw = parse_pose_label_file(pose_file)
        raw_top_visible = sum(1 for k in TOP_IDS if k in pose_raw)
        if raw_top_visible < min_visible_top_raw:
            continue
        raw_bottom_visible = sum(1 for k in BOTTOM_IDS if k in pose_raw)
        if raw_bottom_visible < min_visible_bottom_raw:
            continue

        include = True
        if seg_labels_dir is not None:
            seg_path = seg_labels_dir / pose_file.name
            if seg_path.exists():
                seg = parse_seg_label_file(seg_path)
                material_poly = choose_largest_polygon(seg.get(args.material_class, []))
                inner_poly = choose_largest_polygon(seg.get(args.inner_class, []))
                cov = compute_material_inner_coverage_from_polygons(
                    material_poly=material_poly,
                    inner_poly=inner_poly,
                    raster_size=raster_size,
                )
                if np.isfinite(cov) and cov > empty_max_cov:
                    include = False

        if not include:
            continue

        source_points = infer_missing_points(pose_raw)
        if not all(k in source_points for k in TOP_IDS):
            continue
        template = bottom_points_to_canonical(source_points)
        if template is None:
            continue
        if not all(bid in template for bid in BOTTOM_IDS):
            continue

        templates.append(template)
        source_count += 1
        if max_sources > 0 and source_count >= max_sources:
            break

    if source_count < min_frames or not templates:
        return None, source_count

    agg: Dict[int, np.ndarray] = {}
    for bid in BOTTOM_IDS:
        vals = np.array([t[bid] for t in templates if bid in t], dtype=np.float32)
        if vals.shape[0] < min_frames:
            return None, source_count
        med = np.median(vals, axis=0)
        dists = np.linalg.norm(vals - med[None, :], axis=1)
        mad = float(np.median(dists))
        thresh = 3.0 * mad + 1e-6
        inlier_mask = dists <= thresh
        inliers = vals[inlier_mask]
        if inliers.shape[0] == 0:
            inliers = vals
        agg[bid] = np.median(inliers, axis=0).astype(np.float32)
    return agg, source_count


def polygon_area(poly: np.ndarray) -> float:
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def choose_largest_polygon(polys: List[np.ndarray]) -> Optional[np.ndarray]:
    if not polys:
        return None
    return max(polys, key=polygon_area)


def rasterize_poly_mask(poly_norm: np.ndarray, width: int, height: int) -> np.ndarray:
    pts = np.zeros_like(poly_norm)
    pts[:, 0] = np.clip(np.round(poly_norm[:, 0] * (width - 1)), 0, width - 1)
    pts[:, 1] = np.clip(np.round(poly_norm[:, 1] * (height - 1)), 0, height - 1)
    pts_i = pts.astype(np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [pts_i], color=1)
    return mask.astype(bool)


def point_in_mask(pt_norm: np.ndarray, mask: np.ndarray) -> bool:
    h, w = mask.shape
    px = norm_to_px(pt_norm, w, h)
    x = int(np.clip(round(float(px[0])), 0, w - 1))
    y = int(np.clip(round(float(px[1])), 0, h - 1))
    return bool(mask[y, x])


def snap_point_to_mask(
    pt_norm: np.ndarray,
    mask: np.ndarray,
    mask_x: Optional[np.ndarray] = None,
    mask_y: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool]:
    h, w = mask.shape
    if point_in_mask(pt_norm, mask):
        return pt_norm.astype(np.float32), False

    if mask_x is None or mask_y is None:
        mask_y, mask_x = np.where(mask)
    if mask_x.size == 0:
        return pt_norm.astype(np.float32), False

    px = norm_to_px(pt_norm, w, h)
    x = float(px[0])
    y = float(px[1])
    d2 = (mask_x.astype(np.float32) - x) ** 2 + (mask_y.astype(np.float32) - y) ** 2
    idx = int(np.argmin(d2))
    xn = float(mask_x[idx]) / max(float(w - 1), 1.0)
    yn = float(mask_y[idx]) / max(float(h - 1), 1.0)
    return np.array([xn, yn], dtype=np.float32), True


def enforce_points_in_mask(
    points_in: Dict[int, np.ndarray],
    mask: np.ndarray,
    point_ids: List[int],
) -> Tuple[Dict[int, np.ndarray], int, int]:
    points = {k: v.copy() for k, v in points_in.items()}
    if mask is None or mask.size == 0:
        return points, 0, 0

    mask_y, mask_x = np.where(mask)
    if mask_x.size == 0:
        return points, 0, 0

    corrected = 0
    outside_after = 0
    for pid in point_ids:
        if pid not in points:
            continue
        p2, changed = snap_point_to_mask(points[pid], mask, mask_x=mask_x, mask_y=mask_y)
        if changed:
            corrected += 1
        points[pid] = p2
        if not point_in_mask(points[pid], mask):
            outside_after += 1
    return points, corrected, outside_after
def snap_bottom_points_to_inner_mask(
    points_in: Dict[int, np.ndarray],
    inner_mask: np.ndarray,
) -> Dict[int, np.ndarray]:
    points = {k: v.copy() for k, v in points_in.items()}
    if inner_mask is None or inner_mask.size == 0:
        return points

    h, w = inner_mask.shape
    bottom_ids_present = [bid for bid in BOTTOM_IDS if bid in points]
    if not bottom_ids_present:
        return points

    def _is_inside(pt: np.ndarray) -> bool:
        xi = int(np.clip(round(float(pt[0]) * (w - 1)), 0, w - 1))
        yi = int(np.clip(round(float(pt[1]) * (h - 1)), 0, h - 1))
        return bool(inner_mask[yi, xi])

    inside_count = sum(1 for bid in bottom_ids_present if _is_inside(points[bid]))
    if inside_count == len(bottom_ids_present):
        return points

    mask_y, mask_x = np.where(inner_mask)
    if mask_x.size == 0:
        return points

    bot_px = np.array(
        [
            [points[bid][0] * (w - 1), points[bid][1] * (h - 1)]
            for bid in bottom_ids_present
        ],
        dtype=np.float32,
    )
    bot_center = bot_px.mean(axis=0)
    mask_center = np.array([float(mask_x.mean()), float(mask_y.mean())], dtype=np.float32)
    raw_shift = mask_center - bot_center

    def _count_inside_after_shift(shift: np.ndarray) -> int:
        shifted = bot_px + shift[None, :]
        cnt = 0
        for p in shifted:
            xi = int(np.clip(round(float(p[0])), 0, w - 1))
            yi = int(np.clip(round(float(p[1])), 0, h - 1))
            if inner_mask[yi, xi]:
                cnt += 1
        return cnt

    best_shift = np.zeros(2, dtype=np.float32)
    best_count = inside_count
    for alpha in np.linspace(0.1, 1.0, 10):
        shift = raw_shift * float(alpha)
        cnt = _count_inside_after_shift(shift)
        if cnt > best_count:
            best_count = cnt
            best_shift = shift.astype(np.float32)

    shift_norm = np.array(
        [best_shift[0] / max(float(w - 1), 1.0), best_shift[1] / max(float(h - 1), 1.0)],
        dtype=np.float32,
    )
    for bid in bottom_ids_present:
        points[bid] = np.clip(points[bid] + shift_norm, 0.0, 1.0).astype(np.float32)

    still_outside = [bid for bid in bottom_ids_present if not _is_inside(points[bid])]
    if still_outside:
        centroid_norm = np.mean(
            np.array([points[bid] for bid in bottom_ids_present], dtype=np.float32),
            axis=0,
        )
        mask_pts_norm = np.stack(
            [
                mask_x.astype(np.float32) / max(float(w - 1), 1.0),
                mask_y.astype(np.float32) / max(float(h - 1), 1.0),
            ],
            axis=1,
        )
        d2 = np.sum((mask_pts_norm - centroid_norm[None, :]) ** 2, axis=1)
        anchor_norm = mask_pts_norm[int(np.argmin(d2))].astype(np.float32)
        rel = {
            bid: (points[bid] - centroid_norm).astype(np.float32)
            for bid in bottom_ids_present
        }
        for scale in np.linspace(1.0, 0.0, 101):
            cand_pts = {
                bid: (anchor_norm + rel[bid] * float(scale)).astype(np.float32)
                for bid in bottom_ids_present
            }
            if all(_is_inside(cand_pts[bid]) for bid in bottom_ids_present):
                for bid in bottom_ids_present:
                    points[bid] = np.clip(cand_pts[bid], 0.0, 1.0).astype(np.float32)
                break

    return points

def transfer_bottom_from_empty_homography(
    pose_empty: Dict[int, np.ndarray],
    pose_full: Dict[int, np.ndarray],
) -> Optional[Dict[int, np.ndarray]]:
    """Transfer bottom points from empty to full frame via top-point homography.

    Uses the matching top keypoints to estimate a perspective transform
    (homography), then warps the empty-frame bottom keypoints into the
    full-frame coordinate system.  This is the most reliable approach
    when the camera and bucket are both stationary.
    """
    common_top = [k for k in TOP_IDS if k in pose_empty and k in pose_full]
    if len(common_top) < 3:
        return None

    src = np.array([pose_empty[k] for k in common_top], dtype=np.float32)
    dst = np.array([pose_full[k] for k in common_top], dtype=np.float32)

    H: Optional[np.ndarray] = None
    if len(common_top) >= 4:
        # With 4+ points use RANSAC homography
        H_cand, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0 / 512)
        if H_cand is not None and np.all(np.isfinite(H_cand)):
            H = H_cand
        # Fallback to exact perspective transform from first 4 points
        if H is None:
            H = cv2.getPerspectiveTransform(src[:4], dst[:4])
    elif len(common_top) == 3:
        # Affine transform from 3 points
        M = cv2.getAffineTransform(src[:3], dst[:3])
        if M is not None and np.all(np.isfinite(M)):
            H = np.vstack([M, [0.0, 0.0, 1.0]]).astype(np.float32)

    if H is None or not np.all(np.isfinite(H)):
        return None

    empty_bottom_ids = [k for k in BOTTOM_IDS if k in pose_empty]
    if not empty_bottom_ids:
        return None

    result: Dict[int, np.ndarray] = {}
    for bid in empty_bottom_ids:
        p = perspective_transform_points(
            np.array([pose_empty[bid]], dtype=np.float32), H
        )[0]
        if np.all(np.isfinite(p)):
            result[bid] = np.clip(p, 0.0, 1.0).astype(np.float32)
    return result if result else None


def count_points_outside_mask(points: Dict[int, np.ndarray], mask: np.ndarray, point_ids: List[int]) -> int:
    if mask is None or mask.size == 0:
        return 0
    outside = 0
    for pid in point_ids:
        if pid not in points:
            continue
        if not point_in_mask(points[pid], mask):
            outside += 1
    return outside


def build_bucket_mask_from_points(
    points_norm: Dict[int, np.ndarray],
    width: int,
    height: int,
    point_ids: Optional[List[int]] = None,
    min_points: int = 4,
) -> Optional[np.ndarray]:
    ids = point_ids if point_ids is not None else (TOP_IDS + BOTTOM_IDS)
    pts_px: List[np.ndarray] = []
    for pid in ids:
        if pid not in points_norm:
            continue
        p = norm_to_px(points_norm[pid], width, height)
        if np.all(np.isfinite(p)):
            pts_px.append(p.astype(np.float32))
    if len(pts_px) < max(int(min_points), 3):
        return None

    pts = np.array(pts_px, dtype=np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(pts)
    if hull is None or len(hull) < 3:
        return None

    mask_u8 = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask_u8, [np.round(hull).astype(np.int32)], color=1)
    return mask_u8.astype(bool)


def _unit_vector(vec: np.ndarray) -> Optional[np.ndarray]:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return None
    return (vec / norm).astype(np.float32)


def angle_between_vectors_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    u1 = _unit_vector(v1)
    u2 = _unit_vector(v2)
    if u1 is None or u2 is None:
        return float("nan")
    cosv = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    angle = float(np.degrees(np.arccos(cosv)))
    if angle > 90.0:
        angle = 180.0 - angle
    return angle


def compute_parallel_metrics(
    points: Dict[int, np.ndarray],
    pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = TOP_BOTTOM_PARALLEL_EDGE_PAIRS,
) -> Tuple[int, float]:
    errs: List[float] = []
    ready = 0
    for (ta, tb), (ba, bb) in pairs:
        if ta not in points or tb not in points or ba not in points or bb not in points:
            continue
        ready += 1
        angle = angle_between_vectors_deg(points[tb] - points[ta], points[bb] - points[ba])
        if np.isfinite(angle):
            errs.append(float(angle))
    mean_angle = float(np.mean(errs)) if errs else float("nan")
    return ready, mean_angle


def enforce_parallel_pairs(
    points_in: Dict[int, np.ndarray],
    pairs: List[Tuple[Tuple[int, int], Tuple[int, int]]] = TOP_BOTTOM_PARALLEL_EDGE_PAIRS,
    iterations: int = 3,
) -> Tuple[Dict[int, np.ndarray], int]:
    points = {k: v.copy() for k, v in points_in.items()}
    adjusted = 0
    for _ in range(max(1, int(iterations))):
        changed = False
        for (ta, tb), (ba, bb) in pairs:
            if ta not in points or tb not in points or ba not in points or bb not in points:
                continue
            top_vec = points[tb] - points[ta]
            bot_vec = points[bb] - points[ba]
            top_dir = _unit_vector(top_vec)
            bot_len = float(np.linalg.norm(bot_vec))
            if top_dir is None or bot_len < 1e-8:
                continue
            bot_dir = _unit_vector(bot_vec)
            if bot_dir is not None:
                cos_angle = float(np.dot(top_dir, bot_dir))
                if abs(cos_angle) > 0.9998:
                    continue
                if float(np.dot(bot_vec, top_dir)) < 0.0:
                    top_dir = -top_dir

            center = 0.5 * (points[ba] + points[bb])
            half_vec = 0.5 * bot_len * top_dir
            new_ba = (center - half_vec).astype(np.float32)
            new_bb = (center + half_vec).astype(np.float32)

            if float(np.linalg.norm(new_ba - points[ba])) > 1e-8 or float(np.linalg.norm(new_bb - points[bb])) > 1e-8:
                points[ba] = new_ba
                points[bb] = new_bb
                adjusted += 1
                changed = True

        if not changed:
            break
    return points, adjusted


def infer_quad_from_three(points: Dict[int, np.ndarray], order: List[int]) -> bool:
    # For a parallelogram-like quad in cyclic order [a,b,c,d], a + c = b + d
    a, b, c, d = order
    changed = False
    present = {k: (k in points) for k in order}
    if not present[a] and present[b] and present[c] and present[d]:
        points[a] = points[b] + points[d] - points[c]
        changed = True
    if not present[b] and present[a] and present[c] and present[d]:
        points[b] = points[a] + points[c] - points[d]
        changed = True
    if not present[c] and present[a] and present[b] and present[d]:
        points[c] = points[b] + points[d] - points[a]
        changed = True
    if not present[d] and present[a] and present[b] and present[c]:
        points[d] = points[a] + points[c] - points[b]
        changed = True
    return changed


def infer_missing_points_heuristic(points_in: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    points = {k: v.copy() for k, v in points_in.items()}

    changed = True
    while changed:
        changed = False
        changed |= infer_quad_from_three(points, TOP_IDS)
        changed |= infer_quad_from_three(points, BOTTOM_IDS)

        vectors_right: List[np.ndarray] = []
        vectors_left: List[np.ndarray] = []
        vectors_any: List[np.ndarray] = []

        for t, b in PAIR_TOP_TO_BOTTOM.items():
            if t in points and b in points:
                vec = points[t] - points[b]
                vectors_any.append(vec)
                if t in (0, 1):
                    vectors_right.append(vec)
                else:
                    vectors_left.append(vec)

        mean_any = np.mean(vectors_any, axis=0) if vectors_any else None
        mean_right = np.mean(vectors_right, axis=0) if vectors_right else mean_any
        mean_left = np.mean(vectors_left, axis=0) if vectors_left else mean_any

        for t, b in PAIR_TOP_TO_BOTTOM.items():
            if t not in points and b in points:
                side_vec = mean_right if t in (0, 1) else mean_left
                if side_vec is not None:
                    points[t] = points[b] + side_vec
                    changed = True
            if b not in points and t in points:
                side_vec = mean_right if t in (0, 1) else mean_left
                if side_vec is not None:
                    points[b] = points[t] - side_vec
                    changed = True

    return points


def build_camera_matrix(
    width: int,
    height: int,
    fov_deg: float = 90.0,
    focal_scale: float = 0.0,
) -> np.ndarray:
    w = max(int(width), 2)
    h = max(int(height), 2)
    if float(focal_scale) > 0.0:
        f = float(focal_scale) * float(max(w, h))
        fx = f
        fy = f
    else:
        fov = float(np.clip(fov_deg, 5.0, 175.0))
        fov_half = math.radians(fov * 0.5)
        f = (0.5 * float(max(w, h))) / max(math.tan(fov_half), 1e-6)
        fx = f
        fy = f
    cx = float((w - 1) * 0.5)
    cy = float((h - 1) * 0.5)
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _validate_pnp_depth_order(rvec: np.ndarray, tvec: np.ndarray) -> bool:
    """
    Validate that a PnP solution places bottom model points
    further from the camera than top model points (larger Z in camera frame).

    For a bucket viewed from the operator / drone, the top rim is always
    closer to the camera than the bottom.  If the solution violates this,
    PnP picked the wrong coplanar ambiguity.
    """
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)

    top_model = np.array(
        [BUCKET_MODEL_POINTS_3D[k] for k in TOP_IDS], dtype=np.float64
    )
    bot_model = np.array(
        [BUCKET_MODEL_POINTS_3D[k] for k in BOTTOM_IDS], dtype=np.float64
    )

    top_cam_z = float(np.mean((R @ top_model.T).T[:, 2] + t[2]))
    bot_cam_z = float(np.mean((R @ bot_model.T).T[:, 2] + t[2]))

    # Both must be in front of camera AND bottom must be further away
    return top_cam_z > 0 and bot_cam_z > top_cam_z


def _score_pnp_solution(
    rvec: np.ndarray,
    tvec: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    points_norm: Dict[int, np.ndarray],
    w: int,
    h: int,
) -> float:
    """
    Score a PnP solution (lower = better).

    Checks:
    1. Depth order (bottom further from camera than top) — hard reject.
    2. Bottom contraction — bottom quad should be smaller than / similar to
       top quad (perspective: further objects appear smaller).
    3. Bottom centroid proximity — bottom centroid should be near top centroid,
       not far outside the top quad.

    Returns ``float('inf')`` for invalid solutions.
    """
    if not _validate_pnp_depth_order(rvec, tvec):
        return float("inf")

    # Project all model points into the image
    all_ids = sorted(BUCKET_MODEL_POINTS_3D.keys())
    all_obj = np.array(
        [BUCKET_MODEL_POINTS_3D[i] for i in all_ids], dtype=np.float32
    )
    proj, _ = cv2.projectPoints(all_obj, rvec, tvec, camera_matrix, dist_coeffs)
    proj = proj.reshape(-1, 2)

    # Top centroid and mean radius (from input)
    top_arr = np.array([points_norm[k] for k in TOP_IDS if k in points_norm])
    top_cent = top_arr.mean(axis=0)
    mean_top_r = float(np.mean(np.linalg.norm(top_arr - top_cent, axis=1)))

    # Bottom from projection (normalised)
    bot_pts = []
    for idx, kid in enumerate(all_ids):
        if kid in set(BOTTOM_IDS):
            p = proj[idx]
            bot_pts.append(np.array([p[0] / max(w - 1, 1), p[1] / max(h - 1, 1)]))
    if not bot_pts:
        return float("inf")

    bot_arr = np.array(bot_pts)
    mean_bot_r = float(np.mean(np.linalg.norm(bot_arr - top_cent, axis=1)))

    # Contraction ratio: < 1 means bottom is smaller (correct perspective)
    contraction = mean_bot_r / max(mean_top_r, 1e-6)

    # Centroid distance
    bot_cent = bot_arr.mean(axis=0)
    cent_dist = float(np.linalg.norm(bot_cent - top_cent))

    # Score: penalise expansion (contraction > 1) and large centroid drift
    score = max(contraction - 1.0, 0.0) * 5.0 + cent_dist
    return score


def _find_valid_pnp_solution(
    obj_pts: np.ndarray,
    img_pts_px: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    points_norm: Dict[int, np.ndarray],
    w: int,
    h: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Try multiple PnP solvers (including IPPE for coplanar points)
    and return the solution with the best geometric score.
    Returns (rvec, tvec) or (None, None).
    """
    flags_to_try: List[int] = []
    if hasattr(cv2, "SOLVEPNP_IPPE"):
        flags_to_try.append(cv2.SOLVEPNP_IPPE)
    if hasattr(cv2, "SOLVEPNP_SQPNP"):
        flags_to_try.append(cv2.SOLVEPNP_SQPNP)
    flags_to_try.extend([cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_ITERATIVE])

    use_generic = hasattr(cv2, "solvePnPGeneric")

    best_rv: Optional[np.ndarray] = None
    best_tv: Optional[np.ndarray] = None
    best_score = float("inf")

    for flag in flags_to_try:
        try:
            if use_generic:
                n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                    objectPoints=obj_pts,
                    imagePoints=img_pts_px,
                    cameraMatrix=camera_matrix,
                    distCoeffs=dist_coeffs,
                    flags=flag,
                )
                for i in range(n_sol):
                    s = _score_pnp_solution(
                        rvecs[i], tvecs[i], camera_matrix, dist_coeffs,
                        points_norm, w, h,
                    )
                    if s < best_score:
                        best_score = s
                        best_rv, best_tv = rvecs[i], tvecs[i]
            else:
                ok, rv, tv = cv2.solvePnP(
                    objectPoints=obj_pts,
                    imagePoints=img_pts_px,
                    cameraMatrix=camera_matrix,
                    distCoeffs=dist_coeffs,
                    flags=flag,
                )
                if ok:
                    s = _score_pnp_solution(
                        rv, tv, camera_matrix, dist_coeffs,
                        points_norm, w, h,
                    )
                    if s < best_score:
                        best_score = s
                        best_rv, best_tv = rv, tv
        except Exception:
            continue

    if best_score == float("inf"):
        return None, None
    return best_rv, best_tv


def _solve_pnp_pose(
    obj_pts: np.ndarray,
    img_pts_px: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    img_diag: float,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
    if obj_pts.shape[0] < 4 or img_pts_px.shape[0] < 4:
        return False, None, None

    pnp_flag = cv2.SOLVEPNP_SQPNP if hasattr(cv2, "SOLVEPNP_SQPNP") else cv2.SOLVEPNP_EPNP
    reproj_err = max(2.0, 0.004 * float(max(img_diag, 1.0)))
    success = False
    rvec = None
    tvec = None

    try:
        success, rvec, tvec, _ = cv2.solvePnPRansac(
            objectPoints=obj_pts,
            imagePoints=img_pts_px,
            cameraMatrix=camera_matrix,
            distCoeffs=dist_coeffs,
            flags=pnp_flag,
            iterationsCount=200,
            reprojectionError=reproj_err,
            confidence=0.999,
        )
    except Exception:
        success = False

    if not success:
        for flag in [pnp_flag, cv2.SOLVEPNP_ITERATIVE]:
            try:
                success, rvec, tvec = cv2.solvePnP(
                    objectPoints=obj_pts,
                    imagePoints=img_pts_px,
                    cameraMatrix=camera_matrix,
                    distCoeffs=dist_coeffs,
                    flags=flag,
                )
            except Exception:
                success = False
            if success:
                break

    return bool(success), rvec, tvec


def infer_missing_points_pnp(
    points_in: Dict[int, np.ndarray],
    width: Optional[int] = None,
    height: Optional[int] = None,
    camera_matrix: Optional[np.ndarray] = None,
    pnp_fov_deg: float = 90.0,
    pnp_focal_scale: float = 0.0,
) -> Optional[Dict[int, np.ndarray]]:
    if len(points_in) < 4:
        return None

    ids = sorted([k for k in points_in.keys() if k in BUCKET_MODEL_POINTS_3D])
    if len(ids) < 4:
        return None

    use_pixel_space = (
        width is not None
        and height is not None
        and int(width) > 1
        and int(height) > 1
    )
    if use_pixel_space:
        w = int(width)
        h = int(height)
        k = (
            camera_matrix.astype(np.float32)
            if camera_matrix is not None
            else build_camera_matrix(w, h, fov_deg=pnp_fov_deg, focal_scale=pnp_focal_scale)
        )
        img = np.array([norm_to_px(points_in[i], w, h) for i in ids], dtype=np.float32)
        img_diag = float(math.hypot(w, h))
    else:
        k = np.array(
            [
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        img = np.array([points_in[i] for i in ids], dtype=np.float32)
        img_diag = 1.0

    obj = np.array([BUCKET_MODEL_POINTS_3D[i] for i in ids], dtype=np.float32)
    dist = np.zeros((4, 1), dtype=np.float32)

    pw = w if use_pixel_space else 1
    ph = h if use_pixel_space else 1

    # --- Find the best PnP solution across multiple solvers ---
    rvec, tvec = _find_valid_pnp_solution(
        obj, img, k, dist, points_in, pw, ph,
    )
    if rvec is None or tvec is None:
        # All solvers failed geometric validation — fall back
        return None

    all_ids = sorted(BUCKET_MODEL_POINTS_3D.keys())
    all_obj = np.array([BUCKET_MODEL_POINTS_3D[i] for i in all_ids], dtype=np.float32)
    proj, _ = cv2.projectPoints(all_obj, rvec, tvec, k, dist)
    proj = proj.reshape(-1, 2)

    out = {k_: v.copy() for k_, v in points_in.items()}
    for idx, kpt_id in enumerate(all_ids):
        if kpt_id in out:
            continue
        p = proj[idx]
        if not np.all(np.isfinite(p)):
            continue
        if use_pixel_space:
            xn = float(np.clip(p[0] / max(float(w - 1), 1.0), 0.0, 1.0))
            yn = float(np.clip(p[1] / max(float(h - 1), 1.0), 0.0, 1.0))
        else:
            xn = float(np.clip(p[0], 0.0, 1.0))
            yn = float(np.clip(p[1], 0.0, 1.0))
        out[kpt_id] = np.array([xn, yn], dtype=np.float32)
    return out


def infer_bottom_from_pnp(
    pose_all: Dict[int, np.ndarray],
    width: int,
    height: int,
    camera_matrix: Optional[np.ndarray] = None,
    pnp_fov_deg: float = 90.0,
    pnp_focal_scale: float = 0.0,
) -> Optional[Dict[int, np.ndarray]]:
    top_ids_present = [k for k in TOP_IDS if k in pose_all]
    if len(top_ids_present) < 4:
        return None

    w = max(int(width), 2)
    h = max(int(height), 2)
    k = (
        camera_matrix.astype(np.float32)
        if camera_matrix is not None
        else build_camera_matrix(w, h, fov_deg=pnp_fov_deg, focal_scale=pnp_focal_scale)
    )
    obj_pts = np.array([BUCKET_MODEL_POINTS_3D[kid] for kid in top_ids_present], dtype=np.float32)
    img_pts_px = np.array([norm_to_px(pose_all[kid], w, h) for kid in top_ids_present], dtype=np.float32)
    dist = np.zeros((4, 1), dtype=np.float32)

    # --- Find best PnP solution (depth order + contraction check) ---
    rvec, tvec = _find_valid_pnp_solution(
        obj_pts, img_pts_px, k, dist, pose_all, w, h,
    )
    if rvec is None or tvec is None:
        return None

    all_obj = np.array([BUCKET_MODEL_POINTS_3D[kid] for kid in BOTTOM_IDS], dtype=np.float32)
    proj, _ = cv2.projectPoints(all_obj, rvec, tvec, k, dist)
    proj = proj.reshape(-1, 2)
    result: Dict[int, np.ndarray] = {}
    for i, bid in enumerate(BOTTOM_IDS):
        px = proj[i]
        if not np.all(np.isfinite(px)):
            continue
        xn = float(np.clip(px[0] / max(float(w - 1), 1.0), 0.0, 1.0))
        yn = float(np.clip(px[1] / max(float(h - 1), 1.0), 0.0, 1.0))
        result[bid] = np.array([xn, yn], dtype=np.float32)
    return result if result else None


def _infer_bottom_from_top_geometry(
    points: Dict[int, np.ndarray],
) -> Dict[int, np.ndarray]:
    """
    Last-resort fallback: estimate bottom keypoint positions from the top
    quad using perspective contraction.

    When PnP is invalid (flipped) and the heuristic has no top-bottom
    pairs to work from, this places bottom points by contracting the top
    quad toward its centroid.  The contraction factor is derived from the
    foreshortening already visible in the top quad.
    """
    if not all(k in points for k in TOP_IDS):
        return points

    result = {k: v.copy() for k, v in points.items()}

    # TOP_IDS = [2(TLF), 0(TRF), 1(TRC), 3(TLC)]
    p_tlf = points[2]
    p_trf = points[0]
    p_trc = points[1]
    p_tlc = points[3]

    centroid = np.array([p_tlf, p_trf, p_trc, p_tlc]).mean(axis=0)

    far_width = float(np.linalg.norm(p_trf - p_tlf))
    close_width = float(np.linalg.norm(p_trc - p_tlc))

    # Foreshortening visible in the top quad
    if max(far_width, close_width) > 1e-6:
        foreshorten = min(far_width, close_width) / max(far_width, close_width)
    else:
        foreshorten = 0.85

    # Bottom is further from camera → appears even more contracted
    # Contraction = foreshorten² is a reasonable perspective estimate
    contraction = foreshorten * foreshorten
    contraction = float(np.clip(contraction, 0.3, 0.95))

    for tid, bid in PAIR_TOP_TO_BOTTOM.items():
        if bid not in result:
            top_pt = result[tid]
            bottom_pt = centroid + contraction * (top_pt - centroid)
            result[bid] = np.clip(bottom_pt, 0.0, 1.0).astype(np.float32)

    return result


def infer_missing_points(
    points_in: Dict[int, np.ndarray],
    width: Optional[int] = None,
    height: Optional[int] = None,
    camera_matrix: Optional[np.ndarray] = None,
    pnp_fov_deg: float = 90.0,
    pnp_focal_scale: float = 0.0,
) -> Dict[int, np.ndarray]:
    points_pnp = infer_missing_points_pnp(
        points_in,
        width=width,
        height=height,
        camera_matrix=camera_matrix,
        pnp_fov_deg=pnp_fov_deg,
        pnp_focal_scale=pnp_focal_scale,
    )
    if points_pnp is not None and len(points_pnp) >= 8:
        return points_pnp

    # Heuristic needs at least one top-bottom pair
    base = points_pnp if points_pnp is not None else points_in
    heuristic = infer_missing_points_heuristic(base)
    if len(heuristic) >= 8:
        return heuristic

    # Geometric fallback: estimate bottom from top quad perspective
    return _infer_bottom_from_top_geometry(heuristic)


def dist2d(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1 - p2))


def compute_tilt_metrics(points: Dict[int, np.ndarray]) -> Tuple[float, float]:
    if not all(k in points for k in TOP_IDS):
        return float("nan"), float("nan")
    w_far = dist2d(points[2], points[0])
    w_close = dist2d(points[3], points[1])
    h_left = dist2d(points[2], points[3])
    h_right = dist2d(points[0], points[1])
    width = max((w_far + w_close) * 0.5, 1e-6)
    height = (h_left + h_right) * 0.5
    tilt_index = height / width
    foreshortening = w_close / max(w_far, 1e-6)
    return float(tilt_index), float(foreshortening)


def norm_to_px(pt_norm: np.ndarray, width: int, height: int) -> np.ndarray:
    x = np.clip(pt_norm[0] * (width - 1), 0, width - 1)
    y = np.clip(pt_norm[1] * (height - 1), 0, height - 1)
    return np.array([x, y], dtype=np.float32)


def bilinear_sample(arr: np.ndarray, x: float, y: float) -> np.ndarray:
    h, w = arr.shape[:2]
    x = float(np.clip(x, 0, w - 1))
    y = float(np.clip(y, 0, h - 1))
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    dx = x - x0
    dy = y - y0
    v00 = arr[y0, x0]
    v10 = arr[y0, x1]
    v01 = arr[y1, x0]
    v11 = arr[y1, x1]
    return (
        v00 * (1 - dx) * (1 - dy)
        + v10 * dx * (1 - dy)
        + v01 * (1 - dx) * dy
        + v11 * dx * dy
    )


def fit_plane(points3d: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    if points3d.shape[0] < 3:
        return None
    centroid = points3d.mean(axis=0)
    centered = points3d - centroid
    _, s, vh = np.linalg.svd(centered, full_matrices=False)
    if s[-1] < 1e-9:
        return None
    n = vh[-1]
    n = n / max(np.linalg.norm(n), 1e-12)
    d = -float(np.dot(n, centroid))
    return n.astype(np.float32), float(d)


def orient_plane(n: np.ndarray, d: float, bottom_points: np.ndarray) -> Tuple[np.ndarray, float]:
    if bottom_points.size == 0:
        return n, d
    signed = bottom_points @ n + d
    if np.nanmean(signed) < 0:
        return -n, -d
    return n, d


def apply_clahe_bgr(image_bgr: np.ndarray, clip_limit: float, tile_size: int) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l2 = clahe.apply(l)
    merged = cv2.merge([l2, a, b])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def dehaze_fast_bgr(
    image_bgr: np.ndarray,
    omega: float = 0.92,
    t0: float = 0.12,
    window: int = 15,
) -> np.ndarray:
    img = image_bgr.astype(np.float32) / 255.0
    dark = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(window), int(window)))
    dark = cv2.erode(dark, kernel)

    flat_dark = dark.reshape(-1)
    flat_img = img.reshape(-1, 3)
    n_top = max(1, int(0.001 * flat_dark.size))
    idx = np.argpartition(flat_dark, -n_top)[-n_top:]
    atmosphere = np.clip(flat_img[idx].mean(axis=0), 1e-3, 1.0)

    transmission = 1.0 - float(omega) * dark / float(np.max(atmosphere))
    transmission = np.clip(transmission, float(t0), 1.0)

    rec = np.empty_like(img)
    for c in range(3):
        rec[..., c] = (img[..., c] - atmosphere[c]) / transmission + atmosphere[c]
    rec = np.clip(rec, 0.0, 1.0)
    return (rec * 255.0).astype(np.uint8)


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


def preprocess_image_advanced(
    image_bgr: np.ndarray,
    profile_name: str,
    clahe_clip_limit: float = 2.0,
    clahe_tile_size: int = 8,
) -> np.ndarray:
    cfg = PREPROCESS_PROFILES.get(profile_name, PREPROCESS_PROFILES["baseline"])
    out = image_bgr.copy()
    if cfg.get("clahe", False):
        out = apply_clahe_bgr(out, clip_limit=float(clahe_clip_limit), tile_size=int(clahe_tile_size))
    if cfg.get("dehaze", False):
        out = dehaze_fast_bgr(out)
    if cfg.get("unsharp", False):
        out = unsharp_mask_bgr(out, sigma=1.2, amount=1.0)
    out = gamma_correction_bgr(out, gamma=float(cfg.get("gamma", 1.0)))
    return out


def depth_to_point_map_approx(depth: np.ndarray, fov_deg: float = 90.0) -> np.ndarray:
    h, w = depth.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    fov = float(np.clip(fov_deg, 5.0, 175.0))
    fov_half = math.radians(fov * 0.5)
    fx = (0.5 * float(w)) / max(math.tan(fov_half), 1e-6)
    fy = fx
    cx = float((w - 1) * 0.5)
    cy = float((h - 1) * 0.5)
    z = depth.astype(np.float32)
    x = (xx - cx) / fx * z
    y = (yy - cy) / fy * z
    pts = np.stack([x, y, z], axis=-1).astype(np.float32)
    return pts


class DepthBackend:
    def infer(self, frame_name: str, image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class MoGeV2DepthBackend(DepthBackend):
    def __init__(
        self,
        model_name: str,
        device: str,
        resolution_level: int,
        use_fp16: bool,
        preprocess_profile: str,
        clahe_clip_limit: float,
        clahe_tile_size: int,
    ):
        try:
            import torch
            from moge.model.v2 import MoGeModel
        except Exception as exc:
            raise RuntimeError(
                "Не вдалося імпортувати MoGe/torch. Встановіть залежності з requirements.txt."
            ) from exc

        self.torch = torch
        self.use_fp16 = use_fp16
        self.resolution_level = int(resolution_level)
        self.preprocess_profile = str(preprocess_profile)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_size = int(clahe_tile_size)

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна, але обрано --device cuda")
        if self.device.type != "cuda":
            self.use_fp16 = False
        self.model = MoGeModel.from_pretrained(model_name).to(self.device).eval()
        if self.use_fp16:
            self.model.half()

    def infer(self, frame_name: str, image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        img = preprocess_image_advanced(
            image_bgr,
            profile_name=self.preprocess_profile,
            clahe_clip_limit=self.clahe_clip_limit,
            clahe_tile_size=self.clahe_tile_size,
        )

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = self.torch.tensor(
            rgb / 255.0,
            dtype=self.torch.float32,
            device=self.device,
        ).permute(2, 0, 1)

        out = self.model.infer(
            x,
            resolution_level=self.resolution_level,
            use_fp16=self.use_fp16,
            apply_mask=False,
        )

        points = out["points"]
        depth = out["depth"]
        if points.ndim == 4:
            points = points[0]
        if depth.ndim == 3:
            depth = depth[0]
        points_np = points.detach().float().cpu().numpy()
        depth_np = depth.detach().float().cpu().numpy()
        return points_np, depth_np


class MarigoldDepthBackend(DepthBackend):
    def __init__(
        self,
        model_name: str,
        device: str,
        use_fp16: bool,
        preprocess_profile: str,
        clahe_clip_limit: float,
        clahe_tile_size: int,
        num_inference_steps: int,
        ensemble_size: int,
        processing_resolution: int,
        invert_depth: bool,
        fov_deg: float,
    ):
        try:
            import torch
            from diffusers import MarigoldDepthPipeline
        except Exception as exc:
            raise RuntimeError(
                "Не вдалося імпортувати Marigold/diffusers. Перевірте встановлені залежності."
            ) from exc

        self.torch = torch
        self.preprocess_profile = str(preprocess_profile)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_size = int(clahe_tile_size)
        self.num_inference_steps = int(num_inference_steps)
        self.ensemble_size = int(ensemble_size)
        self.processing_resolution = int(processing_resolution) if int(processing_resolution) > 0 else None
        self.invert_depth = bool(invert_depth)
        self.fov_deg = float(fov_deg)

        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна, але обрано --device cuda")
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")

        dtype = torch.float16 if self.use_fp16 else torch.float32
        self.pipe = MarigoldDepthPipeline.from_pretrained(model_name, torch_dtype=dtype)
        self.pipe = self.pipe.to(self.device)

    def infer(self, frame_name: str, image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        img = preprocess_image_advanced(
            image_bgr,
            profile_name=self.preprocess_profile,
            clahe_clip_limit=self.clahe_clip_limit,
            clahe_tile_size=self.clahe_tile_size,
        )

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        with self.torch.inference_mode():
            out = self.pipe(
                rgb,
                num_inference_steps=self.num_inference_steps,
                ensemble_size=self.ensemble_size,
                processing_resolution=self.processing_resolution,
                match_input_resolution=True,
                output_type="np",
                batch_size=1,
            )

        depth = out.prediction
        if isinstance(depth, list):
            depth = depth[0]
        depth = np.asarray(depth, dtype=np.float32)
        depth = np.squeeze(depth)
        while depth.ndim > 2:
            if depth.shape[0] == 1:
                depth = depth[0]
                continue
            if depth.shape[-1] == 1:
                depth = depth[..., 0]
                continue
            depth = depth.mean(axis=-1)
        if depth.ndim != 2:
            raise ValueError(f"Marigold depth output has unsupported shape: {depth.shape}")

        bad = ~np.isfinite(depth)
        if np.any(bad):
            valid_vals = depth[~bad]
            fill = float(np.median(valid_vals)) if valid_vals.size else 0.0
            depth[bad] = fill
        if self.invert_depth:
            depth = -depth

        valid = np.isfinite(depth)
        if np.any(valid):
            p05 = float(np.percentile(depth[valid], 5))
            depth = depth - p05 + 1e-3
            depth = np.where(np.isfinite(depth), depth, 1e-3)
            depth = np.maximum(depth, 1e-3).astype(np.float32)
        else:
            depth = np.ones_like(depth, dtype=np.float32) * 1e-3

        points = depth_to_point_map_approx(depth, fov_deg=self.fov_deg)
        return points, depth

def get_frame_image_path(frame: str, seg_images_dir: Path, pose_images_dir: Path) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
        seg_img = seg_images_dir / f"{frame}{ext}"
        if seg_img.exists():
            return seg_img
        pose_img = pose_images_dir / f"{frame}{ext}"
        if pose_img.exists():
            return pose_img
    return seg_images_dir / f"{frame}.png"


def sample_pose_points3d(
    point_map_raw: np.ndarray,
    pose_points: Dict[int, np.ndarray],
    point_ids: List[int],
    width: int,
    height: int,
) -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    for pid in point_ids:
        if pid not in pose_points:
            continue
        px = norm_to_px(pose_points[pid], width, height)
        p3 = bilinear_sample(point_map_raw, float(px[0]), float(px[1]))
        if np.all(np.isfinite(p3)):
            out[pid] = p3.astype(np.float32)
    return out

def rescale_depth_affine_from_pnp(
    point_map_raw: np.ndarray,
    pose_points: Dict[int, np.ndarray],
    width: int,
    height: int,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """
    Affine depth calibration: z_metric = a * z_raw + b using PnP-derived metric Z.
    Returns (rescaled_point_map, a, b).
    """
    all_ids = sorted(BUCKET_MODEL_POINTS_3D.keys())
    all_obj = np.array([BUCKET_MODEL_POINTS_3D[i] for i in all_ids], dtype=np.float32)

    R, _ = cv2.Rodrigues(rvec)
    pts_cam = (R @ all_obj.T + tvec).T
    real_z = {kid: float(pts_cam[i, 2]) for i, kid in enumerate(all_ids)}

    d_raw_vals: List[float] = []
    d_real_vals: List[float] = []
    h, w = point_map_raw.shape[:2]
    for pid, pt_norm in pose_points.items():
        if pid not in real_z:
            continue
        z_real = float(real_z[pid])
        if not np.isfinite(z_real) or z_real <= 0.0:
            continue

        px = norm_to_px(pt_norm, w, h)
        z_raw = float(bilinear_sample(point_map_raw[..., 2], float(px[0]), float(px[1])))
        if np.isfinite(z_raw) and z_raw > 1e-6:
            d_raw_vals.append(z_raw)
            d_real_vals.append(z_real)

    if len(d_raw_vals) < 2:
        scale = (float(d_real_vals[0]) / max(float(d_raw_vals[0]), 1e-9)) if d_raw_vals else 1.0
        return (point_map_raw.astype(np.float32) * float(scale)).astype(np.float32), float(scale), 0.0

    A = np.stack(
        [np.array(d_raw_vals, dtype=np.float32), np.ones(len(d_raw_vals), dtype=np.float32)],
        axis=1,
    )
    b_vec = np.array(d_real_vals, dtype=np.float32)
    result, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
    a = float(result[0])
    b = float(result[1])

    if (not np.isfinite(a)) or a <= 0.0:
        a = float(np.median(np.array(d_real_vals, dtype=np.float32))) / max(
            float(np.median(np.array(d_raw_vals, dtype=np.float32))), 1e-9
        )
        b = 0.0

    z_old = point_map_raw[..., 2].astype(np.float32)
    z_new = np.clip(a * z_old + b, 1e-3, None).astype(np.float32)
    scale_map = z_new / np.maximum(z_old, 1e-6)

    rescaled = point_map_raw.astype(np.float32).copy()
    rescaled[..., 0] *= scale_map
    rescaled[..., 1] *= scale_map
    rescaled[..., 2] = z_new
    return rescaled, float(a), float(b)


def normalize_depth_by_top_points(
    point_map_raw: np.ndarray,
    pose_points: Dict[int, np.ndarray],
    width: int,
    height: int,
    reference_scale: float,
) -> Tuple[np.ndarray, float, float]:
    if not np.isfinite(reference_scale) or float(reference_scale) <= 1e-6:
        return point_map_raw, float("nan"), 1.0

    top_depths: List[float] = []
    for tid in TOP_IDS:
        if tid not in pose_points:
            continue
        px = norm_to_px(pose_points[tid], width, height)
        d = bilinear_sample(point_map_raw[..., 2], float(px[0]), float(px[1]))
        if np.isfinite(d) and float(d) > 1e-6:
            top_depths.append(float(d))

    if not top_depths:
        return point_map_raw, float("nan"), 1.0

    current_scale = float(np.median(np.array(top_depths, dtype=np.float32)))
    if not np.isfinite(current_scale) or current_scale <= 1e-6:
        return point_map_raw, current_scale, 1.0

    scale_factor = float(reference_scale) / current_scale
    scaled = (point_map_raw.astype(np.float32) * scale_factor).astype(np.float32)
    return scaled, current_scale, scale_factor
def infer_rigid_bucket_from_top(
    pose_points: Dict[int, np.ndarray],
    camera_matrix: np.ndarray,
    w: int,
    h: int,
) -> Tuple[Optional[np.ndarray], Optional[float], Optional[float], Dict[int, np.ndarray]]:
    """
    Infer rigid bucket planes from 4 top keypoints only (no raw-depth plane fitting).
    Returns (normal_cam, d_top, d_bottom, inferred_bottom_px).
    """
    top_ids = [0, 2, 1, 3]
    if not all(k in pose_points for k in top_ids):
        return None, None, None, {}

    W = float(BUCKET_WIDTH_M)
    D = float(BUCKET_DEPTH_M)
    H_b = float(BUCKET_HEIGHT_M)

    obj_pts = np.array(
        [
            [W, D, 0.0],  # 0 tr_far
            [0.0, D, 0.0],  # 2 tl_far
            [W, 0.0, 0.0],  # 1 tr_close
            [0.0, 0.0, 0.0],  # 3 tl_close
        ],
        dtype=np.float32,
    )
    img_pts = np.array(
        [
            norm_to_px(pose_points[0], w, h),
            norm_to_px(pose_points[2], w, h),
            norm_to_px(pose_points[1], w, h),
            norm_to_px(pose_points[3], w, h),
        ],
        dtype=np.float32,
    )

    dist = np.zeros((4, 1), dtype=np.float32)
    success = False
    rvec = None
    tvec = None
    pnp_flags = []
    if hasattr(cv2, "SOLVEPNP_IPPE"):
        pnp_flags.append(cv2.SOLVEPNP_IPPE)
    pnp_flags.extend([cv2.SOLVEPNP_ITERATIVE])
    for flag in pnp_flags:
        try:
            success, rvec, tvec = cv2.solvePnP(
                obj_pts,
                img_pts,
                camera_matrix.astype(np.float32),
                dist,
                flags=flag,
            )
        except Exception:
            success = False
        if success:
            break
    if not success or rvec is None or tvec is None:
        return None, None, None, {}

    R, _ = cv2.Rodrigues(rvec)
    normal_obj = np.array([[0.0], [0.0], [-1.0]], dtype=np.float32)
    n_cam = (R @ normal_obj).flatten().astype(np.float32)
    n_norm = float(np.linalg.norm(n_cam))
    if n_norm <= 1e-8 or not np.isfinite(n_norm):
        return None, None, None, {}
    n_cam = (n_cam / n_norm).astype(np.float32)

    tvec_f = tvec.flatten().astype(np.float32)
    d_top = -float(np.dot(n_cam, tvec_f))

    bottom_center_obj = np.array([[W * 0.5], [D * 0.5], [H_b]], dtype=np.float32)
    bottom_center_cam = (R @ bottom_center_obj + tvec).flatten().astype(np.float32)
    d_bottom = -float(np.dot(n_cam, bottom_center_cam))

    bot_obj_pts = np.array(
        [
            [W, D, H_b],  # 4 br_far
            [0.0, D, H_b],  # 6 bl_far
            [W, 0.0, H_b],  # 5 br_close
            [0.0, 0.0, H_b],  # 7 bl_close
        ],
        dtype=np.float32,
    )
    bot_img_pts, _ = cv2.projectPoints(
        bot_obj_pts,
        rvec,
        tvec,
        camera_matrix.astype(np.float32),
        dist,
    )
    bot_img_pts = bot_img_pts.reshape(-1, 2).astype(np.float32)
    inferred_bottom = {
        4: bot_img_pts[0],
        6: bot_img_pts[1],
        5: bot_img_pts[2],
        7: bot_img_pts[3],
    }
    return n_cam.astype(np.float32), float(d_top), float(d_bottom), inferred_bottom


def estimate_similarity_transform_3d(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    if src_pts.shape != dst_pts.shape or src_pts.shape[0] < 3:
        return None

    src = src_pts.astype(np.float32)
    dst = dst_pts.astype(np.float32)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    cov = (dst_c.T @ src_c) / float(src.shape[0])
    try:
        u, s, vt = np.linalg.svd(cov, full_matrices=False)
    except np.linalg.LinAlgError:
        return None

    d = np.eye(3, dtype=np.float32)
    if np.linalg.det(u @ vt) < 0:
        d[2, 2] = -1.0
    r = (u @ d @ vt).astype(np.float32)

    var_src = float(np.mean(np.sum(src_c * src_c, axis=1)))
    if var_src <= 1e-9:
        return None
    scale = float(np.sum(s * np.diag(d))) / max(var_src, 1e-9)
    t = (dst_mean - scale * (r @ src_mean)).astype(np.float32)
    return scale, r, t


def apply_similarity_transform_3d(
    points: np.ndarray,
    scale: float,
    r: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    return (scale * (points @ r.T) + t[None, :]).astype(np.float32)

def estimate_bottom_plane_from_top_ratio(
    bucket_geometry: BucketGeometry,
    top_points3d: np.ndarray,
) -> Optional[Tuple[np.ndarray, float, float]]:
    if top_points3d.shape[0] < 3:
        return None
    top_plane = fit_plane(top_points3d.astype(np.float32))
    if top_plane is None:
        return None
    n_top, d_top = top_plane

    if float(np.dot(n_top, bucket_geometry.bottom_plane_n)) < 0.0:
        n_top = -n_top
        d_top = -d_top

    top_depths = top_points3d[:, 2]
    top_depths = top_depths[np.isfinite(top_depths)]
    if top_depths.size == 0:
        return None
    current_top_scale = float(np.median(top_depths))
    if not np.isfinite(current_top_scale) or current_top_scale <= 1e-6:
        return None

    ratio = float(bucket_geometry.depth_to_top_ratio)
    if not np.isfinite(ratio) or ratio <= 1e-6:
        if np.isfinite(bucket_geometry.source_scale) and bucket_geometry.source_scale > 1e-6:
            ratio = float(bucket_geometry.bucket_depth_metric) / float(bucket_geometry.source_scale)

    depth_metric = float(ratio * current_top_scale) if np.isfinite(ratio) else float("nan")
    if not np.isfinite(depth_metric) or depth_metric <= 1e-6:
        depth_metric = float(bucket_geometry.bucket_depth_metric)
    if not np.isfinite(depth_metric) or depth_metric <= 1e-6:
        return None

    if np.isfinite(bucket_geometry.bucket_depth_metric) and bucket_geometry.bucket_depth_metric > 1e-6:
        lo = float(bucket_geometry.bucket_depth_metric) * 0.35
        hi = float(bucket_geometry.bucket_depth_metric) * 2.5
        depth_metric = float(np.clip(depth_metric, lo, hi))

    d_bottom = float(d_top + depth_metric)
    return n_top.astype(np.float32), d_bottom, depth_metric
def estimate_bottom_plane_no_pnp(
    top_pts3d: np.ndarray,
    ratio: float = BUCKET_RATIO,
) -> Optional[Tuple[np.ndarray, float, float]]:
    """
    Estimate bucket bottom plane from top rectangle and known height/width ratio.
    """
    if top_pts3d.shape[0] < 4:
        return None

    width_far = float(np.linalg.norm(top_pts3d[1] - top_pts3d[0]))
    width_close = float(np.linalg.norm(top_pts3d[2] - top_pts3d[3]))
    width_3d = 0.5 * (width_far + width_close)
    if width_3d < 1e-4:
        return None

    top_plane = fit_plane(top_pts3d.astype(np.float32))
    if top_plane is None:
        p0 = top_pts3d[0].astype(np.float32)
        found = False
        n = None
        d_top = 0.0
        for i in range(1, top_pts3d.shape[0] - 1):
            for j in range(i + 1, top_pts3d.shape[0]):
                v1 = (top_pts3d[i] - p0).astype(np.float32)
                v2 = (top_pts3d[j] - p0).astype(np.float32)
                n_try = np.cross(v1, v2).astype(np.float32)
                n_norm = float(np.linalg.norm(n_try))
                if n_norm > 1e-8:
                    n = (n_try / n_norm).astype(np.float32)
                    d_top = -float(np.dot(n, p0))
                    found = True
                    break
            if found:
                break
        if not found or n is None:
            return None
    else:
        n, d_top = top_plane

    depth_metric = float(width_3d * float(ratio))
    cam_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if float(np.dot(n, cam_dir)) < 0.0:
        n = -n
        d_top = -d_top

    d_bottom = float(d_top + depth_metric)
    return n.astype(np.float32), d_bottom, depth_metric


def estimate_bottom_plane_from_geometry(
    bucket_geometry: BucketGeometry,
    point_map_raw: np.ndarray,
    pose_points: Dict[int, np.ndarray],
    width: int,
    height: int,
) -> Optional[Tuple[np.ndarray, float, float, Dict[int, np.ndarray], float]]:
    src_top = bucket_geometry.source_top_points3d
    src_bottom = bucket_geometry.source_bottom_points3d
    current_top = sample_pose_points3d(point_map_raw, pose_points, TOP_IDS, width, height)
    common_top_ids = [k for k in TOP_IDS if k in src_top and k in current_top]
    if len(common_top_ids) < 3:
        return None

    src_top_arr = np.array([src_top[k] for k in common_top_ids], dtype=np.float32)
    dst_top_arr = np.array([current_top[k] for k in common_top_ids], dtype=np.float32)
    sim = estimate_similarity_transform_3d(src_top_arr, dst_top_arr)
    if sim is None:
        return None
    scale, rot, trans = sim

    src_bottom_ids = [k for k in BOTTOM_IDS if k in src_bottom]
    if len(src_bottom_ids) < 3:
        return None
    src_bottom_arr = np.array([src_bottom[k] for k in src_bottom_ids], dtype=np.float32)
    dst_bottom_arr = apply_similarity_transform_3d(src_bottom_arr, scale, rot, trans)
    bottom_plane = fit_plane(dst_bottom_arr)
    if bottom_plane is None:
        return None
    n, d = bottom_plane

    top_signed = dst_top_arr @ n + d
    bot_signed = dst_bottom_arr @ n + d
    if np.nanmedian(top_signed) < np.nanmedian(bot_signed):
        n = -n
        d = -d
        top_signed = -top_signed
        bot_signed = -bot_signed

    depth_metric = float(bucket_geometry.bucket_depth_metric) * abs(float(scale))
    if not np.isfinite(depth_metric) or depth_metric <= 1e-6:
        depth_metric = float(np.nanmedian(top_signed) - np.nanmedian(bot_signed))
    if not np.isfinite(depth_metric) or depth_metric <= 1e-6:
        return None

    dst_bottom_dict = {bid: dst_bottom_arr[i].astype(np.float32) for i, bid in enumerate(src_bottom_ids)}
    return n.astype(np.float32), float(d), float(depth_metric), dst_bottom_dict, float(scale)


def build_bucket_geometry(
    frames: List[str],
    seg_labels_dir: Path,
    pose_labels_dir: Path,
    seg_images_dir: Path,
    pose_images_dir: Path,
    backend: DepthBackend,
    args: argparse.Namespace,
) -> Optional[BucketGeometry]:
    empty_max_cov = float(
        getattr(
            args,
            "geometry_empty_max_coverage",
            getattr(args, "template_empty_max_coverage", 0.2),
        )
    )
    min_top = max(int(getattr(args, "geometry_min_visible_top", 3)), 2)
    min_bottom = max(int(getattr(args, "geometry_min_visible_bottom", 3)), 2)
    max_candidates = max(int(getattr(args, "geometry_max_candidates", 30)), 1)
    pnp_fov_deg = float(getattr(args, "pnp_fov_deg", 90.0))
    pnp_focal_scale = float(getattr(args, "pnp_focal_scale", 0.0))

    candidates: List[Tuple[str, float, int, int]] = []
    for frame in frames:
        pose_raw = parse_pose_label_file(pose_labels_dir / f"{frame}.txt")
        raw_top_visible = sum(1 for k in TOP_IDS if k in pose_raw)
        raw_bottom_visible = sum(1 for k in BOTTOM_IDS if k in pose_raw)
        if raw_top_visible < min_top or raw_bottom_visible < min_bottom:
            continue

        cov = float("nan")
        seg_path = seg_labels_dir / f"{frame}.txt"
        if seg_path.exists():
            seg = parse_seg_label_file(seg_path)
            material_poly = choose_largest_polygon(seg.get(getattr(args, "material_class", 0), []))
            inner_poly = choose_largest_polygon(seg.get(getattr(args, "inner_class", 1), []))
            cov = compute_material_inner_coverage_from_polygons(material_poly, inner_poly, raster_size=512)
        if np.isfinite(cov) and cov > empty_max_cov:
            continue
        candidates.append((frame, float(cov), int(raw_bottom_visible), int(raw_top_visible)))

    if not candidates:
        return None

    def _cand_key(item: Tuple[str, float, int, int]) -> Tuple[int, float, int, int, str]:
        frame, cov, raw_bottom, raw_top = item
        return (
            0 if np.isfinite(cov) else 1,
            cov if np.isfinite(cov) else 1e9,
            -raw_bottom,
            -raw_top,
            frame,
        )

    candidates = sorted(candidates, key=_cand_key)[:max_candidates]

    for frame, _, _, _ in candidates:
        image_path = get_frame_image_path(frame, seg_images_dir, pose_images_dir)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR) if image_path.exists() else None
        if image is None:
            continue
        h, w = image.shape[:2]
        cam_k = build_camera_matrix(
            w,
            h,
            fov_deg=pnp_fov_deg,
            focal_scale=pnp_focal_scale,
        )
        pose_raw = parse_pose_label_file(pose_labels_dir / f"{frame}.txt")
        pose_all = infer_missing_points(
            pose_raw,
            width=w,
            height=h,
            camera_matrix=cam_k,
            pnp_fov_deg=pnp_fov_deg,
            pnp_focal_scale=pnp_focal_scale,
        )
        if sum(1 for k in TOP_IDS if k in pose_all) < 3:
            continue

        try:
            point_map, _ = backend.infer(frame, image)
        except Exception:
            continue
        if point_map.shape[0] != h or point_map.shape[1] != w:
            point_map = cv2.resize(point_map, (w, h), interpolation=cv2.INTER_LINEAR)
        point_map = point_map.astype(np.float32)

        top_points3d = sample_pose_points3d(point_map, pose_all, TOP_IDS, w, h)
        pose_bottom_source = {k: v.copy() for k, v in pose_all.items()}
        for bid in BOTTOM_IDS:
            if bid in pose_raw:
                pose_bottom_source[bid] = pose_raw[bid].copy()
        bottom_points3d = sample_pose_points3d(point_map, pose_bottom_source, BOTTOM_IDS, w, h)
        if len(top_points3d) < 3 or len(bottom_points3d) < 3:
            continue

        top_arr = np.array([top_points3d[k] for k in top_points3d.keys()], dtype=np.float32)
        bottom_arr = np.array([bottom_points3d[k] for k in bottom_points3d.keys()], dtype=np.float32)
        bottom_plane = fit_plane(bottom_arr)
        if bottom_plane is None:
            continue
        n, d = bottom_plane
        top_signed = top_arr @ n + d
        bot_signed = bottom_arr @ n + d
        if np.nanmedian(top_signed) < np.nanmedian(bot_signed):
            n = -n
            d = -d
            top_signed = -top_signed
            bot_signed = -bot_signed

        depth_metric = float(np.nanmedian(top_signed) - np.nanmedian(bot_signed))
        if not np.isfinite(depth_metric) or depth_metric <= 1e-6:
            continue

        top_depths = np.array([p[2] for p in top_points3d.values()], dtype=np.float32)
        top_depths = top_depths[np.isfinite(top_depths)]
        if top_depths.size == 0:
            continue
        source_scale = float(np.median(top_depths))
        if not np.isfinite(source_scale) or source_scale <= 1e-6:
            continue

        return BucketGeometry(
            bottom_plane_n=n.astype(np.float32),
            bottom_plane_d=float(d),
            bucket_depth_metric=float(depth_metric),
            source_frame=frame,
            source_scale=source_scale,
            depth_to_top_ratio=float(depth_metric / max(source_scale, 1e-6)),
            source_top_points3d={k: top_points3d[k].astype(np.float32) for k in top_points3d.keys()},
            source_bottom_points3d={k: bottom_points3d[k].astype(np.float32) for k in bottom_points3d.keys()},
        )
    return None



def process_frame(
    frame: str,
    seg_label_path: Path,
    pose_label_path: Path,
    image_path: Path,
    backend: DepthBackend,
    args: argparse.Namespace,
    bottom_template_canon: Optional[Dict[int, np.ndarray]] = None,
    bucket_geometry: Optional[BucketGeometry] = None,
) -> FrameResult:
    seg = parse_seg_label_file(seg_label_path)
    pose_raw = parse_pose_label_file(pose_label_path)

    visible_kpts = len(pose_raw)
    inferred_kpts = 0
    raw_bottom_visible = sum(1 for k in BOTTOM_IDS if k in pose_raw)
    material_inner_coverage = float("nan")
    full_bucket_occluded = False
    bottom_point_strategy = "inferred"
    reasons: List[str] = []
    parallel_pairs_ready = 0
    parallel_mean_angle_deg = float("nan")
    parallel_corrections = 0

    material_poly = choose_largest_polygon(seg.get(getattr(args, "material_class", 0), []))
    inner_poly = choose_largest_polygon(seg.get(getattr(args, "inner_class", 1), []))
    outer_poly = choose_largest_polygon(seg.get(getattr(args, "outer_class", 2), []))
    if inner_poly is None:
        reasons.append("no_inner_polygon")

    image = None
    if image_path.exists():
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        reasons.append("image_missing_or_read_failed")
        image = np.zeros((1080, 1440, 3), dtype=np.uint8)

    h, w = image.shape[:2]
    material_mask: Optional[np.ndarray] = np.zeros((h, w), dtype=bool)
    inner_mask: Optional[np.ndarray] = None
    outer_mask: Optional[np.ndarray] = None
    reference_mask: Optional[np.ndarray] = None
    segmented_mask: Optional[np.ndarray] = None

    if material_poly is not None:
        material_mask = rasterize_poly_mask(material_poly, w, h)
    if inner_poly is not None:
        inner_mask = rasterize_poly_mask(inner_poly, w, h)
    if outer_poly is not None:
        outer_mask = rasterize_poly_mask(outer_poly, w, h)

    reference_mask = inner_mask
    material_area = int(material_mask.sum()) if material_mask is not None else 0
    reference_area = int(reference_mask.sum()) if reference_mask is not None else 0
    material_inner_coverage = compute_material_inner_coverage(material_mask, reference_mask)
    full_coverage_threshold = float(getattr(args, "full_occlusion_coverage_threshold", 0.5))
    coverage_hit = bool(
        np.isfinite(material_inner_coverage)
        and material_inner_coverage >= full_coverage_threshold
    )
    full_bucket_occluded = bool(
        material_area > 0
        and (
            coverage_hit
            or (not np.isfinite(material_inner_coverage) and material_area > 0)
        )
    )

    if reference_area <= 0:
        reasons.append("empty_inner_mask")

    segmented_mask = np.zeros((h, w), dtype=bool)
    for m in [material_mask, inner_mask, outer_mask]:
        if m is not None:
            segmented_mask |= m
    if int(segmented_mask.sum()) == 0:
        reasons.append("empty_segmented_mask")

    pnp_fov_deg = float(getattr(args, "pnp_fov_deg", 90.0))
    pnp_focal_scale = float(getattr(args, "pnp_focal_scale", 0.0))
    cam_k = build_camera_matrix(w, h, fov_deg=pnp_fov_deg, focal_scale=pnp_focal_scale)
    pose_all = infer_missing_points(
        pose_raw,
        width=w,
        height=h,
        camera_matrix=cam_k,
        pnp_fov_deg=pnp_fov_deg,
        pnp_focal_scale=pnp_focal_scale,
    )
    bottom_point_strategy = "inferred"

    if full_bucket_occluded and getattr(args, "full_bucket_no_bottom_infer", True):
        for bid in BOTTOM_IDS:
            if bid in pose_all and bid not in pose_raw:
                del pose_all[bid]
        bottom_point_strategy = "raw_only"

    if full_bucket_occluded and getattr(args, "use_pnp_bottom_on_full", True):
        pnp_bottom = infer_bottom_from_pnp(
            pose_all=pose_all,
            width=w,
            height=h,
            camera_matrix=cam_k,
            pnp_fov_deg=pnp_fov_deg,
            pnp_focal_scale=pnp_focal_scale,
        )
        if pnp_bottom is not None:
            for bid, pt in pnp_bottom.items():
                if bid not in pose_raw:
                    pose_all[bid] = pt.astype(np.float32)
            bottom_point_strategy = "pnp_transfer"
    if full_bucket_occluded and bottom_point_strategy != "pnp_transfer":
        if getattr(args, "use_bottom_template_on_full", True) and bottom_template_canon is not None:
            projected_bottom = project_bottom_from_template(bottom_template_canon, pose_all)
            if projected_bottom is not None:
                for bid, pt in projected_bottom.items():
                    if bid not in pose_raw:
                        pose_all[bid] = pt.astype(np.float32)
                bottom_point_strategy = "template_parallelogram"
            elif getattr(args, "require_template_on_full", False):
                reasons.append("full_bucket_template_missing")
            else:
                pose_all = infer_bottom_from_top_parallelogram(pose_all)
                bottom_point_strategy = "parallelogram_only"
        else:
            pose_all = infer_bottom_from_top_parallelogram(pose_all)
            if bottom_point_strategy != "raw_only":
                bottom_point_strategy = "parallelogram_only"

    if reference_mask is not None and reference_area > 0:
        pose_all = snap_bottom_points_to_inner_mask(pose_all, reference_mask)
    elif any(k in pose_all for k in BOTTOM_IDS):
        reasons.append("bottom_points_no_inner_mask")

    if getattr(args, "enforce_parallel_edges", True):
        pose_all, parallel_corrections = enforce_parallel_pairs(
            pose_all,
            pairs=TOP_BOTTOM_PARALLEL_EDGE_PAIRS,
            iterations=int(getattr(args, "parallel_enforce_iterations", 2)),
        )
        if reference_mask is not None and reference_area > 0:
            pose_all = snap_bottom_points_to_inner_mask(pose_all, reference_mask)

    if reference_mask is not None and reference_area > 0:
        bottom_outside_after = count_points_outside_mask(pose_all, reference_mask, BOTTOM_IDS)
        if bottom_outside_after > 0:
            reasons.append("bottom_points_outside_inner")

    inferred_kpts = max(0, len(pose_all) - len(pose_raw))

    top_ready = sum(1 for k in TOP_IDS if k in pose_all)
    bottom_ready = sum(1 for k in BOTTOM_IDS if k in pose_all)
    has_all_top_for_rigid = all(k in pose_all for k in [0, 1, 2, 3])
    tilt_index, foreshortening = compute_tilt_metrics(pose_all)
    parallel_pairs_ready, parallel_mean_angle_deg = compute_parallel_metrics(
        pose_all,
        pairs=TOP_BOTTOM_PARALLEL_EDGE_PAIRS,
    )
    material_mask_for_volume: Optional[np.ndarray] = material_mask.copy() if material_mask is not None else None
    bucket_mask_from_kpts = build_bucket_mask_from_points(
        points_norm=pose_all,
        width=w,
        height=h,
        point_ids=TOP_IDS + BOTTOM_IDS,
        min_points=4,
    )
    if material_mask_for_volume is not None and bucket_mask_from_kpts is not None:
        material_mask_for_volume = np.logical_and(material_mask_for_volume, bucket_mask_from_kpts)

    if visible_kpts < int(getattr(args, "min_visible_points", 4)):
        reasons.append("few_visible_keypoints")
    if top_ready < 3:
        reasons.append("not_enough_top_points")
    if bottom_ready < 2 and not has_all_top_for_rigid:
        reasons.append("not_enough_bottom_points")
    if not np.isnan(tilt_index):
        if tilt_index < float(getattr(args, "tilt_min", 0.15)) or tilt_index > float(getattr(args, "tilt_max", 1.5)):
            reasons.append("tilt_out_of_range")
    if not np.isnan(foreshortening):
        if foreshortening < float(getattr(args, "foreshortening_min", 0.4)) or foreshortening > float(getattr(args, "foreshortening_max", 2.0)):
            reasons.append("foreshortening_out_of_range")
    if (
        parallel_pairs_ready > 0
        and np.isfinite(parallel_mean_angle_deg)
        and parallel_mean_angle_deg > float(getattr(args, "parallel_max_angle_deg", 180.0))
    ):
        reasons.append("parallel_constraint_out_of_range")

    point_map: Optional[np.ndarray] = None
    depth_map: Optional[np.ndarray] = None
    signed_dist: Optional[np.ndarray] = None
    point_map_raw_for_viz: Optional[np.ndarray] = None
    top_pts3d_for_viz: Optional[np.ndarray] = None
    plane_n_for_viz: Optional[np.ndarray] = None
    plane_d_for_viz: Optional[float] = None
    bucket_depth_proxy = float("nan")
    pseudo_volume = float("nan")
    pseudo_capacity = float("nan")
    fill_percent = float("nan")

    if not reasons:
        try:
            point_map, depth_map = backend.infer(frame, image)
        except Exception as exc:
            reasons.append(f"depth_backend_error:{type(exc).__name__}")

    if not reasons and point_map is not None and depth_map is not None:
        if point_map.shape[0] != h or point_map.shape[1] != w:
            point_map = cv2.resize(point_map, (w, h), interpolation=cv2.INTER_LINEAR)
        if depth_map.shape[0] != h or depth_map.shape[1] != w:
            depth_map = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)

        point_map_raw = point_map.astype(np.float32)
        depth_map_raw = depth_map.astype(np.float32)
        rigid_bottom_plane: Optional[Tuple[np.ndarray, float, float]] = None
        rigid_top_d: Optional[float] = None
        rigid_used = False
        if has_all_top_for_rigid:
            n_rigid, d_top_rigid, d_bottom_rigid, inferred_bottom_px = infer_rigid_bucket_from_top(
                pose_points=pose_all,
                camera_matrix=cam_k,
                w=w,
                h=h,
            )
            if n_rigid is not None and d_top_rigid is not None and d_bottom_rigid is not None:
                rigid_used = True
                rigid_top_d = float(d_top_rigid)
                rigid_depth = float(abs(float(d_bottom_rigid) - float(d_top_rigid)))
                if not np.isfinite(rigid_depth) or rigid_depth <= 1e-6:
                    rigid_depth = float(BUCKET_HEIGHT_M)
                rigid_bottom_plane = (n_rigid.astype(np.float32), float(d_bottom_rigid), float(rigid_depth))
                for bid, px in inferred_bottom_px.items():
                    xn = float(np.clip(float(px[0]) / max(float(w - 1), 1.0), 0.0, 1.0))
                    yn = float(np.clip(float(px[1]) / max(float(h - 1), 1.0), 0.0, 1.0))
                    pose_all[bid] = np.array([xn, yn], dtype=np.float32)
                if "rigid_top_pnp" not in bottom_point_strategy:
                    bottom_point_strategy = f"{bottom_point_strategy}+rigid_top_pnp"

        if bool(getattr(args, "normalize_depth_by_top", True)):
            depth_scaled = False
            if rigid_used and rigid_top_d is not None and all(k in pose_all for k in [0, 1, 2, 3]):
                top_center_norm = np.mean(
                    np.array([pose_all[0], pose_all[1], pose_all[2], pose_all[3]], dtype=np.float32),
                    axis=0,
                ).astype(np.float32)
                center_px = norm_to_px(top_center_norm, w, h)
                z_moge = float(bilinear_sample(point_map_raw[..., 2], float(center_px[0]), float(center_px[1])))

                fx = float(cam_k[0, 0])
                fy = float(cam_k[1, 1])
                cx = float(cam_k[0, 2])
                cy = float(cam_k[1, 2])
                ray = np.array(
                    [
                        (float(center_px[0]) - cx) / max(fx, 1e-9),
                        (float(center_px[1]) - cy) / max(fy, 1e-9),
                        1.0,
                    ],
                    dtype=np.float32,
                )
                denom = float(np.dot(rigid_bottom_plane[0], ray)) if rigid_bottom_plane is not None else float("nan")
                if np.isfinite(z_moge) and z_moge > 1e-6 and np.isfinite(denom) and abs(denom) > 1e-6:
                    z_analytical = -float(rigid_top_d) / float(denom)
                    if np.isfinite(z_analytical) and z_analytical > 1e-6:
                        scale_factor = float(z_analytical) / max(float(z_moge), 1e-6)
                        if np.isfinite(scale_factor) and scale_factor > 1e-6:
                            point_map_raw = (point_map_raw.astype(np.float32) * float(scale_factor)).astype(np.float32)
                            depth_map_raw = np.clip(depth_map_raw.astype(np.float32) * float(scale_factor), 1e-3, None).astype(np.float32)
                            depth_scaled = True

            if not depth_scaled:
                pnp_success = False
                pnp_rvec: Optional[np.ndarray] = None
                pnp_tvec: Optional[np.ndarray] = None
                pnp_ids = sorted([k for k in pose_all.keys() if k in BUCKET_MODEL_POINTS_3D])
                if len(pnp_ids) >= 4:
                    obj_pts = np.array([BUCKET_MODEL_POINTS_3D[kid] for kid in pnp_ids], dtype=np.float32)
                    img_pts_px = np.array([norm_to_px(pose_all[kid], w, h) for kid in pnp_ids], dtype=np.float32)
                    dist = np.zeros((4, 1), dtype=np.float32)
                    pnp_success, pnp_rvec, pnp_tvec = _solve_pnp_pose(
                        obj_pts=obj_pts,
                        img_pts_px=img_pts_px,
                        camera_matrix=cam_k,
                        dist_coeffs=dist,
                        img_diag=float(math.hypot(w, h)),
                    )

                if pnp_success and pnp_rvec is not None and pnp_tvec is not None:
                    point_map_raw, depth_affine_a, depth_affine_b = rescale_depth_affine_from_pnp(
                        point_map_raw=point_map_raw,
                        pose_points=pose_all,
                        width=w,
                        height=h,
                        rvec=pnp_rvec,
                        tvec=pnp_tvec,
                    )
                    depth_map_raw = np.clip(
                        float(depth_affine_a) * depth_map_raw + float(depth_affine_b),
                        1e-3,
                        None,
                    ).astype(np.float32)
                elif bucket_geometry is not None:
                    point_map_raw, _, depth_scale_factor = normalize_depth_by_top_points(
                        point_map_raw=point_map_raw,
                        pose_points=pose_all,
                        width=w,
                        height=h,
                        reference_scale=float(bucket_geometry.source_scale),
                    )
                    if np.isfinite(depth_scale_factor) and depth_scale_factor > 0:
                        depth_map_raw = (depth_map_raw * float(depth_scale_factor)).astype(np.float32)

        point_map_raw_for_viz = point_map_raw.copy()
        point_map = point_map_raw.copy()
        depth_map = depth_map_raw.copy()
        point_map[~segmented_mask] = np.nan
        depth_map[~segmented_mask] = np.nan

        top_pts3d_dict = sample_pose_points3d(point_map_raw, pose_all, TOP_IDS, w, h)
        top_pts3d = np.array([top_pts3d_dict[k] for k in top_pts3d_dict.keys()], dtype=np.float32)
        top_pts3d_for_viz = top_pts3d if top_pts3d.shape[0] >= 3 else None
        if top_pts3d.shape[0] < 3 and rigid_bottom_plane is None:
            reasons.append("top_plane_fit_failed")
        else:
            bottom_plane = rigid_bottom_plane if rigid_bottom_plane is not None else None
            bottom_plane_source = "rigid_top_pnp" if rigid_bottom_plane is not None else ""

            if bottom_plane is None and bucket_geometry is not None and top_pts3d.shape[0] >= 3 and bool(getattr(args, "lock_bottom_from_top_ratio", True)):
                ratio_bottom = estimate_bottom_plane_from_top_ratio(
                    bucket_geometry=bucket_geometry,
                    top_points3d=top_pts3d,
                )
                if ratio_bottom is not None:
                    n_ratio, d_ratio, depth_ratio = ratio_bottom
                    bottom_plane = (n_ratio, d_ratio, depth_ratio)
                    bottom_plane_source = "ratio_locked"

            if bottom_plane is None and bucket_geometry is not None:
                geo_bottom = estimate_bottom_plane_from_geometry(
                    bucket_geometry=bucket_geometry,
                    point_map_raw=point_map_raw,
                    pose_points=pose_all,
                    width=w,
                    height=h,
                )
                if geo_bottom is not None:
                    n_geo, d_geo, depth_geo, _, _ = geo_bottom
                    bottom_plane = (n_geo, d_geo, depth_geo)
                    bottom_plane_source = "geometry_similarity"
            if bottom_plane is None and top_pts3d.shape[0] >= 4:
                no_pnp_bottom = estimate_bottom_plane_no_pnp(
                    top_pts3d=top_pts3d,
                    ratio=BUCKET_RATIO,
                )
                if no_pnp_bottom is not None:
                    n_npnp, d_npnp, depth_npnp = no_pnp_bottom
                    bottom_plane = (n_npnp, d_npnp, depth_npnp)
                    bottom_plane_source = "top_quad_ratio"

            if bottom_plane is None and top_pts3d.shape[0] >= 3:
                bottom_pts3d_dict = sample_pose_points3d(point_map_raw, pose_all, BOTTOM_IDS, w, h)
                if len(bottom_pts3d_dict) >= 3:
                    bottom_pts3d = np.array([bottom_pts3d_dict[k] for k in bottom_pts3d_dict.keys()], dtype=np.float32)
                    fit_bottom = fit_plane(bottom_pts3d)
                    if fit_bottom is not None:
                        n_bottom, d_bottom = fit_bottom
                        top_signed = top_pts3d @ n_bottom + d_bottom
                        bot_signed = bottom_pts3d @ n_bottom + d_bottom
                        if np.nanmedian(top_signed) < np.nanmedian(bot_signed):
                            n_bottom = -n_bottom
                            d_bottom = -d_bottom
                            top_signed = -top_signed
                            bot_signed = -bot_signed
                        depth_metric = float(np.nanmedian(top_signed) - np.nanmedian(bot_signed))
                        if np.isfinite(depth_metric) and depth_metric > 1e-6:
                            bottom_plane = (n_bottom.astype(np.float32), float(d_bottom), float(depth_metric))
                            bottom_plane_source = "raw_bottom_pts"

            if bottom_plane is None:
                reasons.append("bottom_plane_fit_failed")
            else:
                if bottom_plane_source and bottom_plane_source not in bottom_point_strategy:
                    bottom_point_strategy = f"{bottom_point_strategy}+{bottom_plane_source}"
                n, d, depth_metric = bottom_plane
                plane_n_for_viz = n.copy()
                plane_d_for_viz = float(d)
                bucket_depth_proxy = float(depth_metric)

                signed_dist = np.tensordot(point_map_raw, n, axes=([2], [0])) + d
                signed_dist = signed_dist.astype(np.float32)
                signed_dist[~np.isfinite(signed_dist)] = np.nan
                signed_dist[~segmented_mask] = np.nan

                if not np.isfinite(bucket_depth_proxy) or bucket_depth_proxy <= 1e-6:
                    reasons.append("invalid_bucket_depth_proxy")
                elif material_mask_for_volume is not None and reference_mask is not None and signed_dist is not None:
                    material_height = signed_dist[material_mask_for_volume]
                    material_height = material_height[np.isfinite(material_height)]
                    material_height = np.clip(material_height, 0.0, bucket_depth_proxy)
                    pseudo_volume = float(np.sum(material_height))

                    ref_vals = signed_dist[reference_mask]
                    ref_valid = np.isfinite(ref_vals)
                    ref_area_valid = int(np.sum(ref_valid))
                    if ref_area_valid <= 0:
                        reasons.append("invalid_reference_area")
                    else:
                        pseudo_capacity = float(bucket_depth_proxy * ref_area_valid)
                        fill_percent = float(100.0 * pseudo_volume / max(pseudo_capacity, 1e-9))
                else:
                    reasons.append("missing_mask_for_volume")

    valid = len(reasons) == 0 and np.isfinite(fill_percent)
    result = FrameResult(
        frame=frame,
        valid=bool(valid),
        skip_reason="" if valid else ";".join(reasons),
        visible_kpts=visible_kpts,
        inferred_kpts=inferred_kpts,
        raw_bottom_visible=raw_bottom_visible,
        material_inner_coverage=material_inner_coverage,
        full_bucket_occluded=full_bucket_occluded,
        bottom_point_strategy=bottom_point_strategy,
        top_points_ready=top_ready,
        bottom_points_ready=bottom_ready,
        tilt_index=tilt_index,
        foreshortening=foreshortening,
        parallel_pairs_ready=parallel_pairs_ready,
        parallel_mean_angle_deg=parallel_mean_angle_deg,
        parallel_corrections=parallel_corrections,
        material_area_px=material_area,
        reference_area_px=reference_area,
        bucket_depth_proxy=bucket_depth_proxy,
        pseudo_volume=pseudo_volume,
        pseudo_capacity=pseudo_capacity,
        fill_percent=fill_percent,
    )

    if args.save_viz:
        save_frame_visualizations(
            frame=frame,
            image_bgr=image,
            polygons={
                "material": material_poly,
                "inner": inner_poly,
                "outer": outer_poly,
            },
            pose_raw=pose_raw,
            pose_all=pose_all,
            result=result,
            output_dir=args.viz_dir,
            preprocess_profile=getattr(args, "preprocess_profile", "baseline"),
            clahe_clip_limit=args.clahe_clip_limit,
            clahe_tile_size=args.clahe_tile_size,
            material_mask=material_mask_for_volume,
            reference_mask=reference_mask,
            depth_map=depth_map,
            signed_dist=signed_dist,
        )
        if args.save_material_3d:
            save_material_3d_visualization(
                output_path=args.viz_dir / frame / "10_material_3d.png",
                point_map_raw=point_map_raw_for_viz,
                material_mask=material_mask_for_volume,
                top_points3d=top_pts3d_for_viz,
                plane_n=plane_n_for_viz,
                plane_d=plane_d_for_viz,
                max_points=args.material_3d_max_points,
            )

    return result

def build_backend(args: argparse.Namespace) -> DepthBackend:
    if args.depth_backend == "moge":
        return MoGeV2DepthBackend(
            model_name=args.moge_model,
            device=args.device,
            resolution_level=getattr(args, "resolution_level", 9),
            use_fp16=getattr(args, "fp16", True),
            preprocess_profile=getattr(args, "preprocess_profile", "baseline"),
            clahe_clip_limit=getattr(args, "clahe_clip_limit", 2.0),
            clahe_tile_size=getattr(args, "clahe_tile_size", 8),
        )
    if args.depth_backend == "marigold":
        return MarigoldDepthBackend(
            model_name=args.marigold_model,
            device=args.device,
            use_fp16=getattr(args, "fp16", True),
            preprocess_profile=getattr(args, "preprocess_profile", "baseline"),
            clahe_clip_limit=getattr(args, "clahe_clip_limit", 2.0),
            clahe_tile_size=getattr(args, "clahe_tile_size", 8),
            num_inference_steps=getattr(args, "marigold_steps", 4),
            ensemble_size=getattr(args, "marigold_ensemble_size", 1),
            processing_resolution=getattr(args, "marigold_processing_resolution", 768),
            invert_depth=getattr(args, "marigold_invert_depth", False),
            fov_deg=getattr(args, "marigold_fov_deg", 90.0),
        )
    raise ValueError(f"Unknown backend: {args.depth_backend}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bucket fill pipeline from labeled seg+pose outputs with depth backends (MoGe/Marigold) and frame gating."
    )
    p.add_argument("--seg-root", type=Path, default=Path(r"C:\Users\valik\Downloads\bucket-seg"))
    p.add_argument("--pose-root", type=Path, default=Path(r"C:\Users\valik\Downloads\bucket-pose"))
    p.add_argument("--output-dir", type=Path, default=Path(r"G:\bucket_pipeline_baseline\output"))
    p.add_argument("--viz-dir", type=Path, default=None, help="Default: <output-dir>/viz")
    p.add_argument("--max-frames", type=int, default=0, help="0 = all")

    p.add_argument("--depth-backend", choices=["moge", "marigold"], default="moge")
    p.add_argument("--moge-model", type=str, default="Ruicheng/moge-2-vitl-normal")
    p.add_argument("--marigold-model", type=str, default="prs-eth/marigold-depth-v1-1")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--resolution-level", type=int, default=9)
    p.add_argument("--fp16", dest="fp16", action="store_true", help="Enable fp16 inference")
    p.add_argument("--no-fp16", dest="fp16", action="store_false", help="Disable fp16 inference")
    p.add_argument("--marigold-steps", type=int, default=4)
    p.add_argument("--marigold-ensemble-size", type=int, default=1)
    p.add_argument("--marigold-processing-resolution", type=int, default=768, help="0 disables resizing in Marigold")
    p.add_argument("--marigold-invert-depth", dest="marigold_invert_depth", action="store_true")
    p.add_argument("--no-marigold-invert-depth", dest="marigold_invert_depth", action="store_false")
    p.add_argument("--marigold-fov-deg", type=float, default=90.0)
    p.add_argument("--pnp-fov-deg", type=float, default=90.0)
    p.add_argument("--pnp-focal-scale", type=float, default=0.0, help="If >0, overrides FOV-derived focal length with scale*max(H,W)")
    p.add_argument(
        "--preprocess-profile",
        choices=["baseline", "clahe", "clahe_dehaze", "clahe_dehaze_unsharp"],
        default="clahe_dehaze_unsharp",
        help="Image preprocessing profile applied before depth inference.",
    )

    p.add_argument("--clahe", dest="clahe", action="store_true")
    p.add_argument("--no-clahe", dest="clahe", action="store_false")
    p.add_argument("--save-viz", dest="save_viz", action="store_true")
    p.add_argument("--no-save-viz", dest="save_viz", action="store_false")
    p.add_argument("--save-material-3d", dest="save_material_3d", action="store_true")
    p.add_argument("--no-save-material-3d", dest="save_material_3d", action="store_false")
    p.add_argument("--material-3d-max-points", type=int, default=25000)
    p.set_defaults(
        clahe=True,
        save_viz=True,
        save_material_3d=True,
        fp16=True,
        marigold_invert_depth=False,
    )
    p.add_argument("--clahe-clip-limit", type=float, default=2.0)
    p.add_argument("--clahe-tile-size", type=int, default=8)

    p.add_argument("--material-class", type=int, default=0)
    p.add_argument("--inner-class", type=int, default=1)
    p.add_argument("--outer-class", type=int, default=2)
    p.add_argument("--bottom-template-mode", choices=["off", "auto"], default="auto")
    p.add_argument("--template-empty-max-coverage", type=float, default=0.15)
    p.add_argument("--template-min-frames", type=int, default=1)
    p.add_argument("--template-min-visible-top-raw", type=int, default=3)
    p.add_argument("--template-min-visible-bottom-raw", type=int, default=2)
    p.add_argument("--template-max-source-frames", type=int, default=200)
    p.add_argument("--template-raster-size", type=int, default=512)
    p.add_argument("--use-bottom-template-on-full", dest="use_bottom_template_on_full", action="store_true")
    p.add_argument("--no-bottom-template-on-full", dest="use_bottom_template_on_full", action="store_false")
    p.add_argument("--require-template-on-full", dest="require_template_on_full", action="store_true")
    p.add_argument("--no-require-template-on-full", dest="require_template_on_full", action="store_false")
    p.add_argument("--full-occlusion-coverage-threshold", type=float, default=0.5)
    p.add_argument("--full-occlusion-max-visible-bottom", type=int, default=1)
    p.add_argument("--full-bucket-no-bottom-infer", dest="full_bucket_no_bottom_infer", action="store_true")
    p.add_argument("--allow-full-bucket-bottom-infer", dest="full_bucket_no_bottom_infer", action="store_false")
    p.add_argument("--use-pnp-bottom-on-full", dest="use_pnp_bottom_on_full", action="store_true")
    p.add_argument("--no-pnp-bottom-on-full", dest="use_pnp_bottom_on_full", action="store_false")
    p.add_argument("--normalize-depth-by-top", dest="normalize_depth_by_top", action="store_true")
    p.add_argument("--no-normalize-depth-by-top", dest="normalize_depth_by_top", action="store_false")
    p.add_argument("--lock-bottom-from-top-ratio", dest="lock_bottom_from_top_ratio", action="store_true")
    p.add_argument("--no-lock-bottom-from-top-ratio", dest="lock_bottom_from_top_ratio", action="store_false")
    p.add_argument("--build-bucket-geometry", dest="build_bucket_geometry", action="store_true")
    p.add_argument("--no-build-bucket-geometry", dest="build_bucket_geometry", action="store_false")
    p.add_argument("--geometry-empty-max-coverage", type=float, default=0.2)
    p.add_argument("--geometry-min-visible-top", type=int, default=3)
    p.add_argument("--geometry-min-visible-bottom", type=int, default=3)
    p.add_argument("--geometry-max-candidates", type=int, default=30)

    p.add_argument("--min-visible-points", type=int, default=4)
    p.add_argument("--enforce-parallel-edges", dest="enforce_parallel_edges", action="store_true")
    p.add_argument("--no-enforce-parallel-edges", dest="enforce_parallel_edges", action="store_false")
    p.add_argument("--parallel-enforce-iterations", type=int, default=2)
    p.add_argument("--parallel-max-angle-deg", type=float, default=180.0)
    p.add_argument("--tilt-min", type=float, default=0.15)
    p.add_argument("--tilt-max", type=float, default=1.5)
    p.add_argument("--foreshortening-min", type=float, default=0.4)
    p.add_argument("--foreshortening-max", type=float, default=2.0)
    p.set_defaults(
        enforce_parallel_edges=True,
        use_bottom_template_on_full=True,
        require_template_on_full=False,
        full_bucket_no_bottom_infer=True,
        use_pnp_bottom_on_full=True,
        normalize_depth_by_top=True,
        lock_bottom_from_top_ratio=True,
        build_bucket_geometry=True,
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.viz_dir is None:
        args.viz_dir = args.output_dir / "viz"
    if args.save_viz:
        args.viz_dir.mkdir(parents=True, exist_ok=True)
    if not bool(getattr(args, "clahe", True)) and str(getattr(args, "preprocess_profile", "")).startswith("clahe"):
        args.preprocess_profile = "baseline"
    print(f"preprocess profile: {args.preprocess_profile}")

    seg_labels_dir = args.seg_root / "labels" / "train"
    pose_labels_dir = args.pose_root / "labels" / "train" / "bucket_frames"
    seg_images_dir = args.seg_root / "images" / "train"
    pose_images_dir = args.pose_root / "images" / "train" / "bucket_frames"

    seg_frames = {p.stem for p in seg_labels_dir.glob("*.txt")}
    pose_frames = {p.stem for p in pose_labels_dir.glob("*.txt")}
    frames = sorted(seg_frames & pose_frames)
    if args.max_frames > 0:
        frames = frames[: args.max_frames]

    if not frames:
        raise RuntimeError("Не знайдено спільних кадрів між seg і pose labels.")
    bottom_template_canon: Optional[Dict[int, np.ndarray]] = None
    template_source_frames = 0
    if args.bottom_template_mode == "auto":
        bottom_template_canon, template_source_frames = build_bottom_template_from_pose_labels(
            pose_labels_dir=pose_labels_dir,
            seg_labels_dir=seg_labels_dir,
            args=args,
        )
        if bottom_template_canon is None:
            print(
                "Bottom template: not available "
                f"(source_frames={template_source_frames}, min_required={args.template_min_frames})"
            )
        else:
            print(
                "Bottom template: ready "
                f"(source_frames={template_source_frames}, points={sorted(bottom_template_canon.keys())})"
            )
    else:
        print("Bottom template: disabled (--bottom-template-mode off)")

    backend = build_backend(args)
    bucket_geometry: Optional[BucketGeometry] = None
    if getattr(args, "build_bucket_geometry", True):
        bucket_geometry = build_bucket_geometry(
            frames=frames,
            seg_labels_dir=seg_labels_dir,
            pose_labels_dir=pose_labels_dir,
            seg_images_dir=seg_images_dir,
            pose_images_dir=pose_images_dir,
            backend=backend,
            args=args,
        )
        if bucket_geometry is None:
            print("Bucket geometry: not available")
        else:
            print(
                "Bucket geometry: ready "
                f"(source_frame={bucket_geometry.source_frame}, "
                f"depth_metric={bucket_geometry.bucket_depth_metric:.5f}, "
                f"source_scale={bucket_geometry.source_scale:.5f}, "
                f"depth_to_top_ratio={bucket_geometry.depth_to_top_ratio:.5f})"
            )
    else:
        print("Bucket geometry: disabled (--no-build-bucket-geometry)")
    results: List[FrameResult] = []

    for frame in frames:
        seg_lbl = seg_labels_dir / f"{frame}.txt"
        pose_lbl = pose_labels_dir / f"{frame}.txt"
        image_path = get_frame_image_path(frame, seg_images_dir, pose_images_dir)

        r = process_frame(
            frame=frame,
            seg_label_path=seg_lbl,
            pose_label_path=pose_lbl,
            image_path=image_path,
            backend=backend,
            args=args,
            bottom_template_canon=bottom_template_canon,
            bucket_geometry=bucket_geometry,
        )
        results.append(r)
        status = "OK" if r.valid else f"SKIP({r.skip_reason})"
        fill_txt = "nan" if not np.isfinite(r.fill_percent) else f"{r.fill_percent:.2f}%"
        print(f"{frame}: {status}, fill={fill_txt}, visible={r.visible_kpts}, inferred={r.inferred_kpts}")

    csv_path = args.output_dir / "frame_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    valid_fills = np.array([r.fill_percent for r in results if r.valid and np.isfinite(r.fill_percent)], dtype=np.float32)
    summary = {
        "total_frames": len(results),
        "valid_frames": int(sum(1 for r in results if r.valid)),
        "skipped_frames": int(sum(1 for r in results if not r.valid)),
        "depth_backend": args.depth_backend,
        "device": args.device,
        "mean_fill_percent": float(np.mean(valid_fills)) if valid_fills.size else None,
        "median_fill_percent": float(np.median(valid_fills)) if valid_fills.size else None,
        "min_fill_percent": float(np.min(valid_fills)) if valid_fills.size else None,
        "max_fill_percent": float(np.max(valid_fills)) if valid_fills.size else None,
        "bottom_template_mode": args.bottom_template_mode,
        "bottom_template_ready": bool(bottom_template_canon is not None),
        "bottom_template_source_frames": int(template_source_frames),
        "bucket_geometry_ready": bool(bucket_geometry is not None),
        "bucket_geometry_source_frame": bucket_geometry.source_frame if bucket_geometry is not None else None,
        "bucket_geometry_depth_metric": float(bucket_geometry.bucket_depth_metric) if bucket_geometry is not None else None,
        "bucket_geometry_source_scale": float(bucket_geometry.source_scale) if bucket_geometry is not None else None,
        "bucket_geometry_depth_to_top_ratio": float(bucket_geometry.depth_to_top_ratio) if bucket_geometry is not None else None,
        "preprocess_profile": str(args.preprocess_profile),
        "csv_path": str(csv_path),
        "viz_dir": str(args.viz_dir) if args.save_viz else None,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
