"""
Full pipeline test: run Steps 1-4 on candidate frames.
Uses the reference frame's calibration for geometry transfer.
"""
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

import bucket_volume_pipeline as bp
import bucket_analysis_helpers as bah

# -- CONFIG --
POSE_DIR   = Path(r"C:\Users\valik\OneDrive\Desktop\1-pose\labels\train\frames")
IMAGE_DIR  = Path(r"C:\Users\valik\OneDrive\Desktop\1-pose\images\train\frames")
SEG_DIR    = Path(r"C:\Users\valik\OneDrive\Desktop\1-seg\labels\train\frames")
OUTPUT_DIR = Path("step_by_step_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET_BUCKET_WIDTH_M = 3.040
MATERIAL_CLASS = 0
INNER_CLASS = 1
OUTER_CLASS = 2


# -- Init backend once (expensive) --
def init_moge():
    for device in ["cuda", "cpu"]:
        try:
            backend = bp.MoGeV2DepthBackend(
                model_name="Ruicheng/moge-2-vitl-normal",
                device=device,
                resolution_level=9,
                use_fp16=(device == "cuda"),
                preprocess_profile="clahe_dehaze_unsharp",
                clahe_clip_limit=2.0,
                clahe_tile_size=8,
            )
            print(f"Backend: MoGe v2 on {device}\n")
            return backend
        except Exception as e:
            print(f"  {device} failed: {e}")
    raise RuntimeError("Cannot init MoGe backend")


def colorize_depth(dmap, mask=None, plow=5, phigh=95):
    valid = dmap[np.isfinite(dmap)]
    if len(valid) == 0:
        return np.zeros((*dmap.shape, 3), dtype=np.uint8)
    vmin = np.percentile(valid, plow)
    vmax = np.percentile(valid, phigh)
    norm = np.clip((dmap - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    if mask is not None:
        colored[mask == 0] = 0
    return colored


def process_single_frame(frame_name, backend):
    """Run full Steps 1-4 on a single frame. Returns metrics dict."""
    pose_label = POSE_DIR / f"{frame_name}.txt"
    seg_label = SEG_DIR / f"{frame_name}.txt"
    image_path = IMAGE_DIR / f"{frame_name}.jpg"

    print(f"\n{'='*60}")
    print(f"  Processing: {frame_name}")
    print(f"{'='*60}")

    # -- STEP 1: Load image, pose, segmentation --
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"  ERROR: cannot read {image_path}")
        return None
    h, w = image_bgr.shape[:2]

    pose_raw = bp.parse_pose_label_file(pose_label)
    seg_raw = bp.parse_seg_label_file(seg_label)

    def make_mask(cls_id):
        if cls_id not in seg_raw or not seg_raw[cls_id]:
            return np.zeros((h, w), dtype=np.uint8)
        poly = bp.choose_largest_polygon(seg_raw[cls_id])
        return bp.rasterize_poly_mask(poly, w, h)

    material_mask = make_mask(MATERIAL_CLASS)
    inner_mask = make_mask(INNER_CLASS)
    outer_mask = make_mask(OUTER_CLASS)
    bucket_mask = np.clip(
        material_mask.astype(int) + inner_mask + outer_mask, 0, 1
    ).astype(np.uint8)

    mat_area = int(material_mask.sum())
    inn_area = int(inner_mask.sum())
    out_area = int(outer_mask.sum())
    print(f"  Step 1: {w}x{h}, pose={sorted(pose_raw.keys())}, "
          f"masks: mat={mat_area} inn={inn_area} out={out_area}")

    # -- STEP 2: MoGe v2 depth --
    point_map_raw, _ = backend.infer(frame_name, image_bgr)
    if point_map_raw.shape[:2] != (h, w):
        point_map_raw = cv2.resize(point_map_raw, (w, h), interpolation=cv2.INTER_LINEAR)
    point_map_raw = point_map_raw.astype(np.float32)
    depth_z = point_map_raw[:, :, 2].copy()
    print(f"  Step 2: depth range [{depth_z.min():.3f}, {depth_z.max():.3f}]")

    # -- STEP 3: Infer missing keypoints --
    pose_for_analysis = bp.infer_missing_points(
        pose_raw, w, h, pnp_fov_deg=90.0, pnp_focal_scale=0.0
    )
    n_raw = len(pose_raw)
    n_total = len(pose_for_analysis)
    print(f"  Step 3: keypoints {n_raw} raw -> {n_total} total")

    # -- STEP 4: 3D reconstruction --
    bucket_hull_mask = bp.build_bucket_mask_from_points(pose_for_analysis, w, h)
    segmented_bucket = np.clip(
        material_mask.astype(int) + inner_mask + outer_mask, 0, 1
    ).astype(np.uint8)
    sampling_mask = segmented_bucket & bucket_hull_mask
    material_for_vol = material_mask & sampling_mask
    reference_for_cap = inner_mask & sampling_mask

    # Robust 3D sampling
    def robust_sample_3d(kpt_id, point_map, pose, radius=8):
        pt = pose[kpt_id]
        cx, cy = int(pt[0] * (w - 1)), int(pt[1] * (h - 1))
        y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
        x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
        patch = point_map[y0:y1, x0:x1].reshape(-1, 3)
        valid = np.isfinite(patch).all(axis=1)
        if valid.sum() < 3:
            return point_map[cy, cx]
        return np.median(patch[valid], axis=0)

    top_pts3d = {
        kid: robust_sample_3d(kid, point_map_raw, pose_for_analysis)
        for kid in bp.TOP_IDS
    }
    bot_pts3d = {
        kid: robust_sample_3d(kid, point_map_raw, pose_for_analysis)
        for kid in bp.BOTTOM_IDS
        if kid in pose_for_analysis
    }

    # Scale to metric
    top_far = np.array([top_pts3d[bp.TOP_IDS[0]], top_pts3d[bp.TOP_IDS[1]]])
    top_close = np.array([top_pts3d[bp.TOP_IDS[2]], top_pts3d[bp.TOP_IDS[3]]])
    width_far = float(np.linalg.norm(top_far[1] - top_far[0]))
    width_close = float(np.linalg.norm(top_close[1] - top_close[0]))
    width_mean = (width_far + width_close) / 2
    scale_to_metric = TARGET_BUCKET_WIDTH_M / width_mean if width_mean > 1e-6 else 1.0

    point_map_metric = point_map_raw * scale_to_metric
    depth_z_metric = point_map_metric[:, :, 2]
    top_pts3d_m = {k: v * scale_to_metric for k, v in top_pts3d.items()}
    bot_pts3d_m = {k: v * scale_to_metric for k, v in bot_pts3d.items()}

    # Fit top plane
    top_arr = np.array([top_pts3d_m[k] for k in bp.TOP_IDS])
    normal, d = bp.fit_plane(top_arr)
    signed_dist = (point_map_metric @ normal + d).astype(np.float32)

    # Bucket depth
    pair_depths = []
    for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
        if tid in top_pts3d_m and bid in bot_pts3d_m:
            pair_depths.append(float(np.linalg.norm(top_pts3d_m[tid] - bot_pts3d_m[bid])))
    if pair_depths:
        bucket_depth_proxy_m = float(np.median(pair_depths))
    else:
        bucket_depth_proxy_m = TARGET_BUCKET_WIDTH_M * 0.4276
    bucket_depth_proxy_m = float(np.clip(bucket_depth_proxy_m, 0.325, 3.25))

    # Fill %
    mat_signed = signed_dist[material_for_vol > 0]
    mat_heights = np.clip(-mat_signed, 0, bucket_depth_proxy_m)
    pseudo_volume = float(mat_heights.sum())
    ref_count = int((reference_for_cap > 0).sum())
    mat_count = int((material_for_vol > 0).sum())

    if ref_count > 0:
        pseudo_capacity = bucket_depth_proxy_m * ref_count
        fill_pct = 100.0 * pseudo_volume / pseudo_capacity
    else:
        hull_count = int((sampling_mask > 0).sum())
        pseudo_capacity = bucket_depth_proxy_m * hull_count
        fill_pct = 100.0 * pseudo_volume / pseudo_capacity if hull_count > 0 else 0.0
    fill_pct = float(np.clip(fill_pct, 0, 100))

    print(f"  Step 4: scale={scale_to_metric:.2f}x  depth={bucket_depth_proxy_m:.2f}m  "
          f"mat={mat_count}px  ref={ref_count}px")
    print(f"  >>> FILL: {fill_pct:.1f}% <<<")

    # -- Save per-frame outputs --
    metrics = {
        "frame": frame_name,
        "fill_percent": round(fill_pct, 2),
        "bucket_depth_proxy_m": round(bucket_depth_proxy_m, 4),
        "scale_to_metric": round(scale_to_metric, 4),
        "width_far_m": round(width_far * scale_to_metric, 4),
        "width_close_m": round(width_close * scale_to_metric, 4),
        "material_pixels": mat_count,
        "reference_pixels": ref_count,
        "pose_raw_count": n_raw,
        "pose_total_count": n_total,
    }
    pd.DataFrame([metrics]).to_csv(OUTPUT_DIR / f"{frame_name}_step4_metrics.csv", index=False)
    np.save(OUTPUT_DIR / f"{frame_name}_step4_signed_dist.npy", signed_dist)

    # Prism vertices
    vert_rows = []
    for kid in bp.TOP_IDS:
        p = top_pts3d_m[kid]
        vert_rows.append({"id": kid, "name": bp.KPT_NAMES[kid], "group": "top",
                          "X": p[0], "Y": p[1], "Z": p[2]})
    for kid in bp.BOTTOM_IDS:
        if kid in bot_pts3d_m:
            p = bot_pts3d_m[kid]
            vert_rows.append({"id": kid, "name": bp.KPT_NAMES[kid], "group": "bottom",
                              "X": p[0], "Y": p[1], "Z": p[2]})
    pd.DataFrame(vert_rows).to_csv(OUTPUT_DIR / f"{frame_name}_step4_prism_vertices.csv", index=False)

    # -- Overlay visualization --
    overlay = colorize_depth(depth_z_metric, bucket_mask)
    mat_pixels = material_for_vol > 0
    overlay[mat_pixels] = (0.6 * overlay[mat_pixels] + 0.4 * np.array([0, 200, 0])).astype(np.uint8)
    if ref_count > 0:
        ref_pixels = reference_for_cap > 0
        overlay[ref_pixels] = (0.7 * overlay[ref_pixels] + 0.3 * np.array([200, 200, 0])).astype(np.uint8)

    for kid, pt in pose_for_analysis.items():
        px, py = int(pt[0] * (w - 1)), int(pt[1] * (h - 1))
        if kid in pose_raw:
            color = (0, 255, 255) if kid in set(bp.TOP_IDS) else (255, 100, 0)
        else:
            color = (0, 165, 255)
        cv2.circle(overlay, (px, py), 8, color, -1)
        cv2.circle(overlay, (px, py), 8, (0, 0, 0), 2)

    for a, b in bp.SKELETON_EDGES:
        if a in pose_for_analysis and b in pose_for_analysis:
            pa = (int(pose_for_analysis[a][0] * (w - 1)), int(pose_for_analysis[a][1] * (h - 1)))
            pb = (int(pose_for_analysis[b][0] * (w - 1)), int(pose_for_analysis[b][1] * (h - 1)))
            cv2.line(overlay, pa, pb, (0, 200, 0), 2)

    cv2.putText(overlay, f"FILL: {fill_pct:.1f}%", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    cv2.putText(overlay, f"depth: {bucket_depth_proxy_m:.2f}m  scale: {scale_to_metric:.1f}x",
                (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    combined = np.hstack([image_bgr, overlay])
    cv2.imwrite(str(OUTPUT_DIR / f"{frame_name}_step4_overlay.png"), combined)

    return metrics


# ======================================================================
#  MAIN: run on all frames
# ======================================================================
if __name__ == "__main__":
    frames = sorted([p.stem for p in POSE_DIR.glob("*.txt")])
    print(f"Found {len(frames)} frames: {frames}\n")

    backend = init_moge()

    all_metrics = []
    for frame_name in frames:
        m = process_single_frame(frame_name, backend)
        if m:
            all_metrics.append(m)

    # -- Summary table --
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY: {len(all_metrics)} frames processed")
    print(f"{'='*70}")
    df = pd.DataFrame(all_metrics)
    df = df.sort_values("fill_percent", ascending=False)
    print(df[["frame", "fill_percent", "bucket_depth_proxy_m", "scale_to_metric",
              "material_pixels", "reference_pixels"]].to_string(index=False))

    # Save combined CSV
    summary_path = OUTPUT_DIR / "all_frames_summary.csv"
    df.to_csv(summary_path, index=False)
    print(f"\nSaved: {summary_path}")

    # -- Combined mosaic of all overlays --
    print("\nBuilding mosaic...")
    overlay_imgs = []
    for m in all_metrics:
        p = OUTPUT_DIR / f"{m['frame']}_step4_overlay.png"
        img = cv2.imread(str(p))
        if img is not None:
            # Resize to uniform height for mosaic
            target_h = 400
            scale = target_h / img.shape[0]
            img_small = cv2.resize(img, (int(img.shape[1] * scale), target_h))
            overlay_imgs.append(img_small)

    if overlay_imgs:
        # Stack in 2 rows
        n = len(overlay_imgs)
        row_size = (n + 1) // 2
        # Pad to equal row sizes
        max_w = max(im.shape[1] for im in overlay_imgs)
        def pad_to(img, target_w):
            if img.shape[1] < target_w:
                pad = np.zeros((img.shape[0], target_w - img.shape[1], 3), dtype=np.uint8)
                return np.hstack([img, pad])
            return img

        row1 = np.hstack([pad_to(im, max_w) for im in overlay_imgs[:row_size]])
        row2_imgs = overlay_imgs[row_size:]
        if row2_imgs:
            while len(row2_imgs) < row_size:
                row2_imgs.append(np.zeros_like(overlay_imgs[0]))
            row2 = np.hstack([pad_to(im, max_w) for im in row2_imgs])
            # Match widths
            if row1.shape[1] != row2.shape[1]:
                min_w = min(row1.shape[1], row2.shape[1])
                row1 = row1[:, :min_w]
                row2 = row2[:, :min_w]
            mosaic = np.vstack([row1, row2])
        else:
            mosaic = row1

        mosaic_path = OUTPUT_DIR / "all_frames_mosaic.png"
        cv2.imwrite(str(mosaic_path), mosaic)
        print(f"Saved mosaic: {mosaic_path}")
