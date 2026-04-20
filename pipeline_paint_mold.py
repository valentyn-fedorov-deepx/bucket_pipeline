"""
Method B CLI:  PAINT material onto the reference bucket mold.

Usage
-----
python pipeline_paint_mold.py \
    --pose-root C:/path/bucket-pose-new \
    --seg-root  C:/path/bucket-segmentation-new \
    --pose-split bucket_new \
    --seg-split  bucket_new \
    --output-dir paint_outputs \
    --device auto \
    --resolution-level 9 \
    --save-3d --save-overlay --cache-pointmaps

Per frame it writes:
  <frame>_metrics.json         (fill%, fill_m3, capacity_m3, timings, metadata)
  <frame>_overlay.png          (if --save-overlay)
  <frame>_fill_volume_3d.html  (if --save-3d)
  <frame>_full_3d_reconstruction.html (if --save-3d)
The run also produces:
  summary.csv                  (one row per frame, sorted by fill_percent_cal)
  resource_report.json         (wall time, CPU time, peak RAM, peak VRAM, FPS)
  reference_skeleton.json      (the canonical canvas used for the whole run)
"""
from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import bucket_volume_pipeline as bp

import pipeline_common as pc


# ---------------------------------------------------------------------------
# Mold extraction
# ---------------------------------------------------------------------------
def extract_bucket_mold(
    point_map_metric: np.ndarray,
    inner_mask: np.ndarray,
    frame_local: Dict[str, Any],
    into_bucket_sign: float,
    top_pts_m: Dict[int, np.ndarray],
    W: float,
    V_ref: float,
    D_ref_fallback: float,
    grid_nu: int = 96,
    grid_nv: int = 48,
    percentile: float = 75.0,
    mad_k: float = 3.0,
) -> Dict[str, Any]:
    mask = inner_mask & np.all(np.isfinite(point_map_metric), axis=2)
    pts_world = point_map_metric[mask]
    if pts_world.shape[0] == 0:
        raise RuntimeError("reference inner_mask has no finite depth samples")

    pts_local = pc.world_to_local(pts_world, frame_local, into_bucket_sign=into_bucket_sign)
    src_quad = pc.project_top_quad_to_uv(top_pts_m, frame_local, into_bucket_sign)
    dst_quad = pc.canonical_top_quad_uv(W, V_ref)
    pts_local = pc.stretch_uv_to_canonical(pts_local, src_quad, dst_quad)

    inside = (
        (pts_local[:, 0] >= -0.5 * W)
        & (pts_local[:, 0] <= 0.5 * W)
        & (pts_local[:, 1] >= -0.5 * V_ref)
        & (pts_local[:, 1] <= 0.5 * V_ref)
    )
    pts_local = pts_local[inside]

    u_bins = np.linspace(-0.5 * W, 0.5 * W, grid_nu + 1, dtype=np.float32)
    v_bins = np.linspace(-0.5 * V_ref, 0.5 * V_ref, grid_nv + 1, dtype=np.float32)
    u_idx = np.clip(np.digitize(pts_local[:, 0], u_bins) - 1, 0, grid_nu - 1)
    v_idx = np.clip(np.digitize(pts_local[:, 1], v_bins) - 1, 0, grid_nv - 1)

    flat = v_idx.astype(np.int64) * grid_nu + u_idx.astype(np.int64)
    order = np.argsort(flat, kind="stable")
    sorted_cells = flat[order]
    sorted_h = pts_local[order, 2]
    unique_cells, cell_start = np.unique(sorted_cells, return_index=True)
    cell_end = np.append(cell_start[1:], len(sorted_cells))

    mold = np.full((grid_nv * grid_nu,), np.nan, dtype=np.float32)
    count = np.zeros((grid_nv * grid_nu,), dtype=np.int64)
    for c, s, e in zip(unique_cells, cell_start, cell_end):
        hs = sorted_h[s:e]
        count[c] = int(hs.size)
        if hs.size >= 5:
            med = float(np.median(hs))
            mad = float(np.median(np.abs(hs - med))) + 1e-6
            keep = np.abs(hs - med) <= mad_k * mad
            hs_kept = hs[keep] if int(keep.sum()) >= 3 else hs
            mold[c] = float(np.percentile(hs_kept, percentile))
        elif hs.size >= 2:
            mold[c] = float(np.median(hs))
        else:
            mold[c] = float(hs[0])
    mold = mold.reshape(grid_nv, grid_nu)
    count = count.reshape(grid_nv, grid_nu)
    valid = np.isfinite(mold)

    filled = mold.copy()
    if valid.any() and not valid.all():
        invalid = (~valid).astype(np.uint8)
        dist, labels = cv2.distanceTransformWithLabels(invalid, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        mx = int(labels.max())
        if mx > 0:
            lut = np.full((mx + 1,), np.nan, dtype=np.float32)
            ys, xs = np.where(valid)
            lut[labels[ys, xs].astype(np.int32)] = mold[ys, xs]
            nn = lut[np.clip(labels, 0, mx)]
            filled = np.where(valid, mold, nn).astype(np.float32)
    filled = np.where(np.isfinite(filled), filled, np.float32(D_ref_fallback))
    filled = np.clip(filled, 0.0, float(1.2 * D_ref_fallback))
    filled = cv2.medianBlur(filled.astype(np.float32), ksize=3)
    filled = cv2.GaussianBlur(filled, ksize=(5, 5), sigmaX=1.0, sigmaY=1.0)

    return dict(
        height=filled.astype(np.float32),
        count=count.astype(np.int32),
        valid_mask=valid,
        u_bins=u_bins,
        v_bins=v_bins,
        grid_nu=int(grid_nu),
        grid_nv=int(grid_nv),
        src_quad_uv=src_quad,
        dst_quad_uv=dst_quad,
    )


# ---------------------------------------------------------------------------
# Reference skeleton (built once)
# ---------------------------------------------------------------------------
def build_reference_skeleton(
    layout: pc.DatasetLayout,
    reference_frame: str,
    backend: Any,
    cache_dir: Optional[Path],
    output_dir: Path,
    cache_suffix: str = "",
) -> Dict[str, Any]:
    ref = pc.load_frame(reference_frame, layout)
    w, h = ref["width"], ref["height"]
    pose_full = pc.ensure_pose_complete(ref["pose_raw"], w, h)
    pm, _ = pc.infer_point_map(reference_frame, ref["image_bgr"], backend, cache_dir=cache_dir,
                                cache_suffix=cache_suffix,
                                bucket_mask=ref.get("bucket_mask"),
                                preprocess_mode=getattr(build_reference_skeleton, "_preprocess_mode", ""))

    top_raw = pc.robust_sample_points3d(pm, pose_full, bp.TOP_IDS, w, h)
    bot_raw = pc.robust_sample_points3d(pm, pose_full, bp.BOTTOM_IDS, w, h)
    if set(bp.TOP_IDS) - set(top_raw.keys()):
        raise RuntimeError(f"reference top 3D missing: {set(bp.TOP_IDS) - set(top_raw.keys())}")

    ref_scale = pc.scale_to_metric(top_raw)
    pm_m = pm * ref_scale
    top_m = {k: v * ref_scale for k, v in top_raw.items()}
    bot_m_raw = {k: v * ref_scale for k, v in bot_raw.items()}

    frame_local = pc.build_local_frame(top_m)
    mat_world = pm_m[ref["material_mask"] & np.all(np.isfinite(pm_m), axis=2)]
    sign = pc.decide_into_bucket_sign(mat_world, frame_local, bot_m_raw)
    frame_local["into_bucket_sign"] = sign

    raw_visible_bottom = sorted(set(int(k) for k in ref["pose_raw"].keys()) & set(bp.BOTTOM_IDS))
    D_ref, D_src = pc.estimate_D_ref(top_m, bot_m_raw, frame_local["n_top"], sign, raw_visible_bottom)

    mold = extract_bucket_mold(
        pm_m, ref["inner_mask"], frame_local,
        into_bucket_sign=sign,
        top_pts_m=top_m,
        W=pc.TARGET_BUCKET_WIDTH_M,
        V_ref=frame_local["v_span_mean"],
        D_ref_fallback=D_ref,
    )
    du = float(mold["u_bins"][1] - mold["u_bins"][0])
    dv = float(mold["v_bins"][1] - mold["v_bins"][0])
    mold_capacity = float(mold["height"].sum() * du * dv)

    skeleton = dict(
        frame=reference_frame,
        scale_to_metric=float(ref_scale),
        bucket_width_m=float(pc.TARGET_BUCKET_WIDTH_M),
        bucket_v_span_m=float(frame_local["v_span_mean"]),
        bucket_depth_m=float(D_ref),
        depth_source=D_src,
        raw_visible_bottom_ids=raw_visible_bottom,
        top_points_m={int(k): v.astype(np.float32).tolist() for k, v in top_m.items()},
        local_frame={
            "center": frame_local["center"].tolist(),
            "u_hat": frame_local["u_hat"].tolist(),
            "v_hat": frame_local["v_hat"].tolist(),
            "n_top": frame_local["n_top"].tolist(),
            "into_bucket_sign": float(sign),
        },
        bucket_mold=mold,
        bucket_mold_capacity_m3=mold_capacity,
    )
    # Persist a JSON-friendly copy
    (output_dir / "reference_skeleton.json").write_text(
        json.dumps(pc.jsonable(skeleton), indent=2), encoding="utf-8"
    )
    print(f"[reference] D_ref={D_ref:.3f} m ({D_src})  capacity_mold={mold_capacity:.2f} m^3  "
          f"coverage={100 * float(mold['valid_mask'].mean()):.1f}%", flush=True)
    return skeleton


# ---------------------------------------------------------------------------
# Paint a single target frame against the reference skeleton
# ---------------------------------------------------------------------------
def paint_onto_skeleton(
    target: Dict[str, Any],
    skeleton: Dict[str, Any],
    backend: Any,
    cache_dir: Optional[Path],
    cache_suffix: str = "",
    h_offset_m: float = 0.0,
    fixed_camera: bool = False,
) -> Dict[str, Any]:
    w, h = target["width"], target["height"]
    pose_full = pc.ensure_pose_complete(target["pose_raw"], w, h)

    pm, moge_dt = pc.infer_point_map(target["frame"], target["image_bgr"], backend, cache_dir=cache_dir,
                                      cache_suffix=cache_suffix,
                                      bucket_mask=target.get("bucket_mask"),
                                      preprocess_mode=getattr(paint_onto_skeleton, "_preprocess_mode", ""))

    top_raw = pc.robust_sample_points3d(pm, pose_full, bp.TOP_IDS, w, h)
    if set(bp.TOP_IDS) - set(top_raw.keys()):
        raise RuntimeError(f"target top 3D missing: {set(bp.TOP_IDS) - set(top_raw.keys())}")

    t_scale = pc.scale_to_metric(top_raw)
    pm_m = pm * t_scale
    top_m = {k: v * t_scale for k, v in top_raw.items()}

    if fixed_camera:
        # FIXED CAMERA POSE: skip target's own plane fit; use reference's plane
        # and align target -> reference via Umeyama similarity on 4 top kpts.
        ref_top_m = {int(k): np.asarray(v, dtype=np.float32) for k, v in skeleton["top_points_m"].items()}
        src = np.stack([top_m[k] for k in bp.TOP_IDS]).astype(np.float32)
        dst = np.stack([ref_top_m[k] for k in bp.TOP_IDS]).astype(np.float32)
        result = bp.estimate_similarity_transform_3d(src, dst)
        if result is None:
            raise RuntimeError("Umeyama similarity fit failed on top kpts")
        s_um, R_um, t_um = result
        # Apply to target's material
        mat_valid = target["material_mask"] & np.all(np.isfinite(pm_m), axis=2)
        mat_world_raw = pm_m[mat_valid]
        mat_world = (s_um * (mat_world_raw @ R_um.T) + t_um).astype(np.float32)
        # And to target's top kpts (for diagnostics)
        top_m = {k: (s_um * (v @ R_um.T) + t_um).astype(np.float32) for k, v in top_m.items()}
        # Use reference's local frame directly
        t_frame = {
            "center": np.asarray(skeleton["local_frame"]["center"], dtype=np.float32),
            "u_hat": np.asarray(skeleton["local_frame"]["u_hat"], dtype=np.float32),
            "v_hat": np.asarray(skeleton["local_frame"]["v_hat"], dtype=np.float32),
            "n_top": np.asarray(skeleton["local_frame"]["n_top"], dtype=np.float32),
            "into_bucket_sign": float(skeleton["local_frame"]["into_bucket_sign"]),
            "width_mean": skeleton["bucket_width_m"],
            "v_span_mean": skeleton["bucket_v_span_m"],
        }
        sign = t_frame["into_bucket_sign"]
    else:
        t_frame = pc.build_local_frame(top_m)

        mat_valid = target["material_mask"] & np.all(np.isfinite(pm_m), axis=2)
        mat_world = pm_m[mat_valid]
        if len(mat_world) == 0:
            raise RuntimeError("no finite depth under material mask")
        sign = pc.decide_into_bucket_sign(mat_world, t_frame)
        t_frame["into_bucket_sign"] = sign

    mat_local = pc.world_to_local(mat_world, t_frame, into_bucket_sign=sign)

    # Calibration: shift h_material by a per-dataset offset (compensates for
    # MoGe's systematic "material appears above rim" bias). Positive = push
    # material deeper into the bucket.
    if h_offset_m != 0.0:
        mat_local[:, 2] = mat_local[:, 2] + float(h_offset_m)

    src_quad = pc.project_top_quad_to_uv(top_m, t_frame, sign)
    dst_quad = np.asarray(skeleton["bucket_mold"]["dst_quad_uv"], dtype=np.float32)
    mat_local = pc.stretch_uv_to_canonical(mat_local, src_quad, dst_quad)

    W = float(skeleton["bucket_width_m"])
    V_ref = float(skeleton["bucket_v_span_m"])
    u_bins = np.asarray(skeleton["bucket_mold"]["u_bins"], dtype=np.float32)
    v_bins = np.asarray(skeleton["bucket_mold"]["v_bins"], dtype=np.float32)
    grid_nu = int(skeleton["bucket_mold"]["grid_nu"])
    grid_nv = int(skeleton["bucket_mold"]["grid_nv"])
    h_bottom = np.asarray(skeleton["bucket_mold"]["height"], dtype=np.float32)

    inside = (
        (mat_local[:, 0] >= -0.5 * W) & (mat_local[:, 0] <= 0.5 * W) &
        (mat_local[:, 1] >= -0.5 * V_ref) & (mat_local[:, 1] <= 0.5 * V_ref)
    )
    mat_inside = mat_local[inside]
    mat_world_inside = mat_world[inside]
    if mat_inside.shape[0] == 0:
        raise RuntimeError("no material pixels landed inside the reference rectangle")

    u_idx = np.clip(np.digitize(mat_inside[:, 0], u_bins) - 1, 0, grid_nu - 1)
    v_idx = np.clip(np.digitize(mat_inside[:, 1], v_bins) - 1, 0, grid_nv - 1)

    # Per-cell median h_mat with MAD filter
    flat = v_idx.astype(np.int64) * grid_nu + u_idx.astype(np.int64)
    order = np.argsort(flat, kind="stable")
    sorted_flat = flat[order]
    sorted_h = mat_inside[order, 2]
    unique_cells, cell_start = np.unique(sorted_flat, return_index=True)
    cell_end = np.append(cell_start[1:], len(sorted_flat))
    h_flat = np.full((grid_nv * grid_nu,), np.nan, dtype=np.float32)
    for c, s, e in zip(unique_cells, cell_start, cell_end):
        hs = sorted_h[s:e]
        if hs.size >= 5:
            med = float(np.median(hs))
            mad = float(np.median(np.abs(hs - med))) + 1e-6
            keep = np.abs(hs - med) <= 3.0 * mad
            hs_kept = hs[keep] if int(keep.sum()) >= 3 else hs
            h_flat[c] = float(np.median(hs_kept))
        else:
            h_flat[c] = float(np.median(hs))
    h_mat = h_flat.reshape(grid_nv, grid_nu)

    cnt = np.zeros((grid_nv, grid_nu), dtype=np.int64)
    np.add.at(cnt, (v_idx, u_idx), 1)
    nz = cnt > 0

    du = float(u_bins[1] - u_bins[0])
    dv = float(v_bins[1] - v_bins[0])
    capacity_m3 = float(h_bottom.sum() * du * dv)

    # STRUCK fill -- h_material clipped to [0, h_bottom]. Material above the
    # rim (h<0) is "struck off" at the rim; material below the bowl (h>h_bottom)
    # is also clipped. fill_percent <= 100% by construction.
    h_struck = np.clip(h_mat, 0.0, h_bottom)
    fill_grid = np.zeros_like(h_mat)
    fill_grid[nz] = (h_bottom[nz] - h_struck[nz]).astype(np.float32)
    fill_grid = np.clip(fill_grid, 0.0, None)
    fill_m3 = float(fill_grid.sum() * du * dv)
    fill_pct = float(np.clip(100.0 * fill_m3 / max(capacity_m3, 1e-9), 0, 100))

    # HEAPED fill -- allow material ABOVE the rim (h<0) to contribute extra
    # volume above the struck capacity (mound). Only clip below at the bowl
    # bottom (h<=h_bottom so you can't go deeper than the bucket).
    h_heaped = np.minimum(h_mat, h_bottom)  # allow negative h_mat
    fill_grid_heaped = np.zeros_like(h_mat)
    fill_grid_heaped[nz] = np.clip(h_bottom[nz] - h_heaped[nz], 0.0, None).astype(np.float32)
    fill_m3_heaped = float(fill_grid_heaped.sum() * du * dv)
    fill_pct_heaped = float(100.0 * fill_m3_heaped / max(capacity_m3, 1e-9))  # can go >100

    # How much material above the rim did MoGe find?
    n_above_rim = int(np.sum((h_mat[nz] < 0.0))) if nz.any() else 0
    h_above_rim_max_mm = float(-h_mat[nz].min() * 1000.0) if (nz.any() and float(h_mat[nz].min()) < 0) else 0.0

    # CALIBRATED fill (assume highest visible material = rim)
    h_p5 = float(np.percentile(mat_inside[:, 2], 5)) if mat_inside.shape[0] else 0.0
    h_p5 = max(h_p5, 0.0)
    h_mat_cal = np.full_like(h_mat, np.nan, dtype=np.float32)
    h_mat_cal[nz] = np.clip(h_mat[nz] - h_p5, 0.0, h_bottom[nz])
    fill_grid_cal = np.zeros_like(h_mat)
    fill_grid_cal[nz] = (h_bottom[nz] - h_mat_cal[nz]).astype(np.float32)
    fill_m3_cal = float(fill_grid_cal.sum() * du * dv)
    fill_pct_cal = float(np.clip(100.0 * fill_m3_cal / max(capacity_m3, 1e-9), 0, 100))

    return dict(
        frame=target["frame"],
        moge_s=moge_dt,
        target_scale=t_scale,
        target_width_far_m=float(np.linalg.norm(top_m[bp.TOP_IDS[1]] - top_m[bp.TOP_IDS[0]])),
        target_width_close_m=float(np.linalg.norm(top_m[bp.TOP_IDS[2]] - top_m[bp.TOP_IDS[3]])),
        target_v_span_m=float(t_frame["v_span_mean"]),
        material_pixels_inside=int(mat_inside.shape[0]),
        material_pixels_total=int(mat_local.shape[0]),
        inside_fraction=float(mat_inside.shape[0] / max(mat_local.shape[0], 1)),
        h_mat_p5=float(np.percentile(mat_inside[:, 2], 5)),
        h_mat_p50=float(np.percentile(mat_inside[:, 2], 50)),
        h_mat_p95=float(np.percentile(mat_inside[:, 2], 95)),
        cells_with_material=int(nz.sum()),
        cells_total=int(cnt.size),
        fill_percent_struck=fill_pct,
        fill_m3_struck=fill_m3,
        fill_percent_calibrated=fill_pct_cal,
        fill_m3_calibrated=fill_m3_cal,
        fill_percent_heaped=fill_pct_heaped,
        fill_m3_heaped=fill_m3_heaped,
        rim_shift_mm=float(h_p5 * 1000.0),
        cells_above_rim=int(n_above_rim),
        heap_max_mm=float(h_above_rim_max_mm),
        capacity_m3=capacity_m3,
        # Arrays for viz
        h_mat_grid=h_mat,
        h_mat_cal_grid=h_mat_cal,
        fill_grid=fill_grid,
        fill_grid_cal=fill_grid_cal,
        h_bottom_grid=h_bottom.copy(),
        count_grid=cnt.astype(np.int32),
        local_frame=t_frame,
        top_m=top_m,
        pose_full=pose_full,
        pm_m=pm_m,
        mat_inside_uvh=mat_inside,
        mat_world_inside=mat_world_inside,
    )


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
def _overlay_png(target: Dict[str, Any], res: Dict[str, Any], skeleton: Dict[str, Any],
                 out_path: Path) -> None:
    img = target["image_bgr"].copy()
    w, h = target["width"], target["height"]
    shade = img.copy()
    shade[target["material_mask"]] = (40, 230, 40)
    img = cv2.addWeighted(shade, 0.28, img, 0.72, 0)
    for a, b in bp.SKELETON_EDGES:
        if a in res["pose_full"] and b in res["pose_full"]:
            pa = bp.norm_to_px(res["pose_full"][a], w, h).astype(int)
            pb = bp.norm_to_px(res["pose_full"][b], w, h).astype(int)
            color = (60, 230, 60) if (a in bp.TOP_IDS and b in bp.TOP_IDS) else (160, 160, 160)
            cv2.line(img, tuple(pa), tuple(pb), color, 2, cv2.LINE_AA)
    for pid, pt in res["pose_full"].items():
        px = bp.norm_to_px(pt, w, h).astype(int)
        cv2.circle(img, tuple(px), 5, (60, 230, 60) if pid in bp.TOP_IDS else (255, 200, 20), -1, cv2.LINE_AA)
    heap_str = ""
    if res.get("cells_above_rim", 0) > 0:
        heap_str = f"  heap={res['cells_above_rim']} cells (max {res.get('heap_max_mm', 0):.0f} mm)"
    lines = [
        f"FILL struck: {res['fill_percent_struck']:.1f}%   heaped: {res['fill_percent_heaped']:.1f}%   calibrated: {res['fill_percent_calibrated']:.1f}%",
        f"struck = {res['fill_m3_struck']:.2f} m^3   heaped = {res['fill_m3_heaped']:.2f} m^3   capacity = {res['capacity_m3']:.2f} m^3",
        f"W={skeleton['bucket_width_m']:.2f}m  V_ref={skeleton['bucket_v_span_m']:.2f}m  D_ref={skeleton['bucket_depth_m']:.3f}m   rim shift={res['rim_shift_mm']:.0f}mm{heap_str}",
        f"painted cells: {res['cells_with_material']}/{res['cells_total']}  inside={100*res['inside_fraction']:.1f}%",
        f"MoGe: {res['moge_s']:.2f}s",
    ]
    y = 34
    for ln in lines:
        cv2.putText(img, ln, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, ln, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
    cv2.imwrite(str(out_path), img)


def _big_fill_overlay(target: Dict[str, Any], res: Dict[str, Any], skeleton: Dict[str, Any],
                       out_path: Path) -> None:
    """Render image with a LARGE FILL% banner at the top (visually striking)."""
    img = target["image_bgr"].copy()
    h_img, w_img = img.shape[:2]
    # Shade material region (subtle green tint)
    shade = img.copy()
    shade[target["material_mask"]] = (40, 230, 40)
    img = cv2.addWeighted(shade, 0.28, img, 0.72, 0)
    # Top quad wireframe (green)
    for a, b in [(bp.TOP_IDS[i], bp.TOP_IDS[(i+1) % 4]) for i in range(4)]:
        if a in res["pose_full"] and b in res["pose_full"]:
            pa = bp.norm_to_px(res["pose_full"][a], w_img, h_img).astype(int)
            pb = bp.norm_to_px(res["pose_full"][b], w_img, h_img).astype(int)
            cv2.line(img, tuple(pa), tuple(pb), (60, 230, 60), 3, cv2.LINE_AA)
    for pid in bp.TOP_IDS:
        if pid in res["pose_full"]:
            px = bp.norm_to_px(res["pose_full"][pid], w_img, h_img).astype(int)
            cv2.circle(img, tuple(px), 8, (60, 255, 60), -1, cv2.LINE_AA)
            cv2.circle(img, tuple(px), 8, (0, 0, 0), 2, cv2.LINE_AA)

    # BANNER at the top with large fill%
    banner_h = 110
    banner = np.zeros((banner_h, w_img, 3), dtype=np.uint8)
    banner[:, :] = (30, 30, 40)  # dark background
    fill_val = res["fill_percent_struck"]
    # Color-code by fill level: green if >80, yellow 40-80, red <40
    if fill_val >= 80:
        fill_color = (60, 230, 60)
    elif fill_val >= 40:
        fill_color = (60, 220, 250)
    else:
        fill_color = (90, 90, 250)
    # MAIN FILL%  huge font
    txt = f"FILL: {fill_val:.1f}%"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 2.5, 5)
    tx = (w_img - tw) // 2
    ty = banner_h - 25
    cv2.putText(banner, txt, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, 2.5, fill_color, 5, cv2.LINE_AA)
    # Subtitle with secondary info
    sub = (f"fill={res['fill_m3_struck']:.2f}m^3 / capacity={res['capacity_m3']:.2f}m^3"
           f"   heaped={res['fill_percent_heaped']:.0f}%")
    (sw, sh) = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0]
    sx = (w_img - sw) // 2
    cv2.putText(banner, sub, (sx, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 220), 1, cv2.LINE_AA)

    # Stack banner + image
    out = np.vstack([banner, img])
    cv2.imwrite(str(out_path), out)


def _fill_volume_3d(res: Dict[str, Any], skeleton: Dict[str, Any], out_path: Path) -> None:
    mold = skeleton["bucket_mold"]
    u_mid = 0.5 * (np.asarray(mold["u_bins"])[:-1] + np.asarray(mold["u_bins"])[1:])
    v_mid = 0.5 * (np.asarray(mold["v_bins"])[:-1] + np.asarray(mold["v_bins"])[1:])
    U, V = np.meshgrid(u_mid, v_mid)
    W = skeleton["bucket_width_m"]; V_ref = skeleton["bucket_v_span_m"]

    h_b = res["h_bottom_grid"]
    h_m = res["h_mat_grid"]            # NOT clipped -- may be negative (mound above rim)
    finite = np.isfinite(h_m)
    fill_thick = np.where(finite, h_b - h_m, 0.0)  # can exceed h_b when h_m < 0 (mound)
    valid = finite & (fill_thick > 1e-4)
    ii, jj = np.where(valid)
    n = len(ii)

    fig = go.Figure()
    Z_mold = -h_b.astype(np.float32)
    fig.add_trace(go.Surface(
        x=U, y=V, z=Z_mold, colorscale=[[0, "#999"], [1, "#ccc"]],
        opacity=0.28, showscale=False, name="mold",
    ))
    if n > 0:
        u_bins = np.asarray(mold["u_bins"], dtype=np.float32)
        v_bins = np.asarray(mold["v_bins"], dtype=np.float32)
        x0 = u_bins[jj]; x1 = u_bins[jj + 1]
        y0 = v_bins[ii]; y1 = v_bins[ii + 1]
        zb = -h_b[ii, jj].astype(np.float32)            # bowl floor (always <= 0)
        zt = -h_m[ii, jj].astype(np.float32)            # material surface -- can be >0 (heap above rim)
        fill_per_cell = (zt - zb).astype(np.float32)
        is_heap = (zt > 0).astype(np.float32)           # mark cells with mound above rim

        Vv = np.empty((n, 8, 3), dtype=np.float32)
        Vv[:, 0] = np.stack([x0, y0, zb], axis=1)
        Vv[:, 1] = np.stack([x1, y0, zb], axis=1)
        Vv[:, 2] = np.stack([x1, y1, zb], axis=1)
        Vv[:, 3] = np.stack([x0, y1, zb], axis=1)
        Vv[:, 4] = np.stack([x0, y0, zt], axis=1)
        Vv[:, 5] = np.stack([x1, y0, zt], axis=1)
        Vv[:, 6] = np.stack([x1, y1, zt], axis=1)
        Vv[:, 7] = np.stack([x0, y1, zt], axis=1)
        Vv = Vv.reshape(-1, 3)
        BOX = np.array([
            [0,1,2],[0,2,3], [4,6,5],[4,7,6],
            [0,1,5],[0,5,4], [1,2,6],[1,6,5],
            [2,3,7],[2,7,6], [3,0,4],[3,4,7],
        ], dtype=np.int32)
        base = (np.arange(n) * 8)[:, None, None]
        F = (BOX[None, :, :] + base).reshape(-1, 3)
        intensity = np.repeat(fill_per_cell, 8)
        fig.add_trace(go.Mesh3d(
            x=Vv[:, 0], y=Vv[:, 1], z=Vv[:, 2],
            i=F[:, 0], j=F[:, 1], k=F[:, 2],
            intensity=intensity, intensitymode="vertex",
            colorscale="YlOrRd", showscale=True,
            cmin=0.0, cmax=float(np.percentile(fill_per_cell, 99)),
            colorbar=dict(title="thickness (m)"),
            opacity=0.92, flatshading=True, name="fill volume",
        ))
    # Top plane frame (green)
    top_xy = np.array([[-W/2, -V_ref/2], [W/2, -V_ref/2], [W/2, V_ref/2], [-W/2, V_ref/2], [-W/2, -V_ref/2]])
    fig.add_trace(go.Scatter3d(
        x=top_xy[:, 0], y=top_xy[:, 1], z=np.zeros(5),
        mode="lines", line=dict(color="#2ecc40", width=8), name="top plane (z=0)",
    ))
    heap_note = ""
    if res.get("cells_above_rim", 0) > 0:
        heap_note = (f"  &middot; heap above rim: {res['cells_above_rim']} cells, "
                     f"max height {res.get('heap_max_mm', 0):.0f} mm")
    fig.update_layout(
        title=(
            f"<b>Fill volume (paint-on-mold)</b> &mdash; {res['frame'][:48]}<br>"
            f"<sub>struck = <b>{res['fill_percent_struck']:.1f}%</b> "
            f"({res['fill_m3_struck']:.2f} m&sup3;) &middot; "
            f"heaped = <b>{res['fill_percent_heaped']:.1f}%</b> "
            f"({res['fill_m3_heaped']:.2f} m&sup3;) &middot; "
            f"calibrated = <b>{res['fill_percent_calibrated']:.1f}%</b>  "
            f"capacity = {res['capacity_m3']:.2f} m&sup3;{heap_note}</sub>"
        ),
        scene=dict(xaxis_title="u (m)", yaxis_title="v (m)", zaxis_title="z (m)  (0=top, negative=into bucket)",
                   aspectmode="data"),
        height=720, margin=dict(l=0, r=0, t=80, b=0),
    )
    fig.write_html(str(out_path))


def _full_recon_3d(target: Dict[str, Any], res: Dict[str, Any], skeleton: Dict[str, Any],
                    out_path: Path, max_points: int = 80000, mat_cap: int = 40000) -> None:
    img_rgb = cv2.cvtColor(target["image_bgr"], cv2.COLOR_BGR2RGB)
    pm_m = res["pm_m"]
    finite = np.all(np.isfinite(pm_m), axis=2)
    mask_mat = target["material_mask"] & finite
    mask_inner = target["inner_mask"] & finite & ~target["material_mask"]
    mask_outer = target["outer_mask"] & finite & ~target["material_mask"] & ~target["inner_mask"]
    rng = np.random.default_rng(13)

    def _sample(mask, cap):
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return ys, xs
        if len(ys) > cap:
            idx = rng.choice(len(ys), size=cap, replace=False)
            return ys[idx], xs[idx]
        return ys, xs

    fig = go.Figure()
    for mask, name, cap, size, op in [
        (mask_outer, "outer", max_points // 4, 1.2, 0.75),
        (mask_inner, "inner", max_points // 2, 1.4, 0.85),
        (mask_mat, "material", mat_cap, 1.6, 0.95),
    ]:
        ys, xs = _sample(mask, cap)
        if len(ys) == 0:
            continue
        pts = pm_m[ys, xs]
        rgb = img_rgb[ys, xs]
        colors = ["rgb({},{},{})".format(int(r), int(g), int(b)) for r, g, b in rgb]
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers", name=name,
            marker=dict(size=size, color=colors, opacity=op),
        ))

    # Skeleton in world coords (target's own top + symmetric bottom at D_ref)
    top_m = res["top_m"]
    local = res["local_frame"]
    sign = float(local["into_bucket_sign"])
    n_in = (-sign * local["n_top"]).astype(np.float32)
    n_in = n_in / max(float(np.linalg.norm(n_in)), 1e-9)
    D = float(skeleton["bucket_depth_m"])
    bot_m_world = {bp.PAIR_TOP_TO_BOTTOM[tid]: (top_m[tid] + D * n_in).astype(np.float32)
                    for tid in bp.TOP_IDS if tid in top_m}
    for pa, pb, col in pc.skeleton_edges_world(top_m, bot_m_world):
        fig.add_trace(go.Scatter3d(
            x=[pa[0], pb[0]], y=[pa[1], pb[1]], z=[pa[2], pb[2]],
            mode="lines", line=dict(color=col, width=7), showlegend=False, hoverinfo="skip",
        ))
    fig.update_layout(
        title=(
            f"<b>Full 3D reconstruction (world coords)</b> &mdash; {target['frame'][:48]}<br>"
            f"<sub>RGB point cloud + skeleton (top green / symmetric bottom orange at D_ref={D:.2f} m)</sub>"
        ),
        scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)", aspectmode="data"),
        height=720, margin=dict(l=0, r=0, t=80, b=0),
    )
    fig.write_html(str(out_path))


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Paint material onto reference bucket mold (Method B)")
    pc.add_common_cli(ap)
    args = ap.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (output_dir / "_cache_pointmaps") if args.cache_pointmaps else None

    layout = pc.resolve_layout(args)
    pc.load_keypoint_schema(args.pose_root)
    reference = pc.pick_reference(layout, args.reference_frame)
    print(f"[paint-mold] reference = {reference}", flush=True)

    backend, device, backend_name = pc.init_depth_backend(
        backend=args.backend,
        device=args.device,
        resolution_level=args.resolution_level,
        marigold_steps=args.marigold_steps,
        marigold_ensemble=args.marigold_ensemble,
        marigold_resolution=args.marigold_resolution,
        marigold_invert_depth=args.marigold_invert_depth,
        marigold_fov_deg=args.marigold_fov_deg,
        preprocess_profile=args.preprocess,
    )
    cache_suffix = pc.backend_cache_suffix(args)
    # Inject preprocess mode so infer_point_map can apply bucket_local_stretch
    build_reference_skeleton._preprocess_mode = args.preprocess
    paint_onto_skeleton._preprocess_mode = args.preprocess

    monitor = pc.ResourceMonitor(device=device)
    monitor.start()

    skeleton = build_reference_skeleton(layout, reference, backend, cache_dir, output_dir,
                                         cache_suffix=cache_suffix)

    all_frames = layout.list_frames()
    targets = [f for f in all_frames if f != reference or args.include_reference_in_batch]
    if args.max_frames and args.max_frames > 0:
        targets = targets[: args.max_frames]
    print(f"[paint-mold] processing {len(targets)} frames", flush=True)

    rows: List[Dict[str, Any]] = []
    per_frame_timings: List[pc.FrameTimings] = []
    for i, fr in enumerate(targets):
        print(f"[{i+1:>4}/{len(targets)}] {fr[:60]}", flush=True)
        ft = pc.FrameTimings()
        try:
            with pc.timer() as t:
                tgt = pc.load_frame(fr, layout)
            ft.load_s = t()
            with pc.timer() as t:
                res = paint_onto_skeleton(tgt, skeleton, backend, cache_dir,
                                           cache_suffix=cache_suffix,
                                           h_offset_m=args.h_offset_m,
                                           fixed_camera=bool(args.fixed_camera))
            ft.compute_s = t() - res["moge_s"]  # compute-only (excluding MoGe)
            ft.moge_s = res["moge_s"]

            with pc.timer() as t:
                if args.save_overlay:
                    _overlay_png(tgt, res, skeleton, output_dir / f"{fr}_overlay.png")
                if args.save_big_fill:
                    _big_fill_overlay(tgt, res, skeleton, output_dir / f"{fr}_fill_banner.png")
                if args.save_3d:
                    _fill_volume_3d(res, skeleton, output_dir / f"{fr}_fill_volume_3d.html")
                if args.save_full_3d:
                    _full_recon_3d(tgt, res, skeleton,
                                    output_dir / f"{fr}_full_3d_reconstruction.html",
                                    max_points=int(args.full_3d_points),
                                    mat_cap=int(args.full_3d_points // 2))
            ft.viz_s = t()
            ft.total_s = ft.load_s + ft.moge_s + ft.compute_s + ft.viz_s
            monitor.record_frame(ft)
            per_frame_timings.append(ft)

            row = {k: v for k, v in res.items() if not isinstance(v, np.ndarray) and not isinstance(v, dict)}
            row["load_s"] = round(ft.load_s, 4)
            row["moge_s"] = round(ft.moge_s, 4)
            row["compute_s"] = round(ft.compute_s, 4)
            row["viz_s"] = round(ft.viz_s, 4)
            row["total_s"] = round(ft.total_s, 4)
            row["is_reference"] = (fr == reference)
            (output_dir / f"{fr}_metrics.json").write_text(
                json.dumps(pc.jsonable(row), indent=2), encoding="utf-8"
            )
            rows.append(row)
            heap_note = ""
            if res.get("cells_above_rim", 0) > 0:
                heap_note = f" [heap: {res['cells_above_rim']}c / {res.get('heap_max_mm', 0):.0f}mm]"
            print(f"    struck={res['fill_percent_struck']:5.1f}%  heaped={res['fill_percent_heaped']:5.1f}%  "
                  f"cal={res['fill_percent_calibrated']:5.1f}%{heap_note}  "
                  f"moge={ft.moge_s:.2f}s compute={ft.compute_s:.2f}s viz={ft.viz_s:.2f}s total={ft.total_s:.2f}s",
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR: {exc}", flush=True)
            traceback.print_exc()
            rows.append(dict(frame=fr, error=str(exc)))

    stats = monitor.stop()

    if rows:
        df = pd.DataFrame(rows)
        sort_key = "fill_percent_heaped" if "fill_percent_heaped" in df.columns else (
            "fill_percent_calibrated" if "fill_percent_calibrated" in df.columns else None
        )
        if sort_key:
            df = df.sort_values(sort_key, ascending=False, na_position="last")
        df.to_csv(output_dir / "summary.csv", index=False)

    report = dict(
        method="paint_onto_mold",
        reference_frame=reference,
        backend=backend_name,
        device=device,
        resolution_level=int(args.resolution_level),
        marigold_steps=int(args.marigold_steps),
        marigold_ensemble=int(args.marigold_ensemble),
        marigold_resolution=int(args.marigold_resolution),
        torch_version=__import__("torch").__version__,
        cuda_available=bool(__import__("torch").cuda.is_available()),
        n_frames_requested=len(targets),
        n_frames_ok=int(sum(1 for r in rows if "error" not in r)),
        n_frames_failed=int(sum(1 for r in rows if "error" in r)),
        resource_stats=asdict(stats),
    )
    (output_dir / "resource_report.json").write_text(
        json.dumps(pc.jsonable(report), indent=2), encoding="utf-8"
    )

    print("")
    print(f"[paint-mold] DONE  {stats.n_frames} frames in {stats.wall_time_s:.1f}s  "
          f"({stats.frames_per_second:.2f} fps)  peak_rss={stats.peak_rss_mb:.0f} MB  "
          f"peak_vram={stats.peak_vram_mb:.0f} MB  device={device}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
