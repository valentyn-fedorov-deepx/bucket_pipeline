"""
Run transferred pipeline on all 4 datasets (1-pose, 2-pose, 4-pose, 6-pose).
Creates per-frame overlays + summary visualization with fill % per dataset.
"""
import sys, os, argparse, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

PROJECT_ROOT = Path(r"G:\bucket_pipeline_baseline")
sys.path.insert(0, str(PROJECT_ROOT))
import bucket_volume_pipeline as bp

# ── Constants ──
MATERIAL_CLASS = 0
INNER_CLASS    = 1
OUTER_CLASS    = 2
TARGET_BUCKET_WIDTH_M  = 3.040
DEFAULT_BUCKET_HEIGHT_M = float(getattr(bp, "BUCKET_HEIGHT_M", 1.30))
ROBUST_KPT_WINDOW_PX   = 8

# ── Configure keypoint schema ──
POSE_ROOT = PROJECT_ROOT / "_staging_pose_new"
try:
    import bucket_analysis_helpers as bah
    bah.configure_keypoint_schema_from_data_yaml(bp, POSE_ROOT)
except Exception:
    pass

# ── Dataset definitions ──
# Each dataset: name, pose_dir, image_dir, seg_dir
DESKTOP = Path(r"C:\Users\valik\OneDrive\Desktop")

DATASETS = [
    {
        "name": "1-pose",
        "pose_dir":  DESKTOP / "1-pose" / "labels" / "train" / "frames",
        "image_dir": DESKTOP / "1-pose" / "images" / "train" / "frames",
        "seg_dir":   DESKTOP / "1-seg"  / "labels" / "train" / "frames",
    },
    {
        "name": "2-pose",
        "pose_dir":  DESKTOP / "2-pose" / "labels" / "train" / "frames",
        "image_dir": DESKTOP / "2-pose" / "images" / "train" / "frames",
        "seg_dir":   DESKTOP / "2-seg"  / "labels" / "train" / "frames",
    },
    {
        "name": "4-pose",
        "pose_dir":  DESKTOP / "4-pose" / "labels" / "train" / "frames",
        "image_dir": DESKTOP / "4-pose" / "images" / "train" / "frames",
        "seg_dir":   DESKTOP / "4-seg"  / "labels" / "train" / "frames",
    },
    {
        "name": "6-pose",
        "pose_dir":  DESKTOP / "6-pose" / "labels" / "train" / "frames",
        "image_dir": DESKTOP / "6-pose" / "images" / "train" / "frames",
        "seg_dir":   DESKTOP / "6-seg"  / "labels" / "train" / "frames",
    },
]

OUTPUT_DIR = PROJECT_ROOT / "dataset_comparison_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# 1. Load calibration data from reference frame
# ═══════════════════════════════════════════════════════════════
CALIB_CSV = PROJECT_ROOT / "step_by_step_outputs" / \
    "vid_2550801L_000008637_1751373480488.mp4_snapshot_00.20.323_step4_prism_vertices.csv"

print("=" * 70)
print("LOADING CALIBRATION DATA")
print("=" * 70)

calib_df = pd.read_csv(CALIB_CSV)
name_to_id = {v: int(k) for k, v in getattr(bp, "KPT_NAMES", {}).items()}

calib_top = {}
calib_bottom = {}
for _, row in calib_df.iterrows():
    pid = int(row["kpt_id"]) if "kpt_id" in calib_df.columns and pd.notna(row.get("kpt_id")) else name_to_id.get(str(row.get("vertex", "")))
    if pid is None:
        continue
    p = np.array([row["x_m"], row["y_m"], row["z_m"]], dtype=np.float32)
    group = str(row.get("group", "")).lower().strip()
    if group == "top":
        calib_top[pid] = p
    elif group == "bottom":
        calib_bottom[pid] = p

top_ids = list(bp.TOP_IDS)
bottom_ids = list(bp.BOTTOM_IDS)
tlf_id, trf_id, trc_id, tlc_id = top_ids

assert all(pid in calib_top for pid in top_ids), "Calibration top points incomplete"
assert all(pid in calib_bottom for pid in bottom_ids), "Calibration bottom points incomplete"

print(f"  Top points:    {list(calib_top.keys())}")
print(f"  Bottom points: {list(calib_bottom.keys())}")


# ═══════════════════════════════════════════════════════════════
# 2. Build transfer functions (same as notebook cell 16)
# ═══════════════════════════════════════════════════════════════
def unit_vec(v):
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-9 else None

def project_to_plane(p, n, d):
    dist = float(np.dot(p, n) + d)
    return (p - dist * n).astype(np.float32)

def build_top_basis(top_pts, bottom_pts=None, prefer_n=None):
    tl_far  = top_pts[tlf_id].astype(np.float32)
    tr_far  = top_pts[trf_id].astype(np.float32)
    tr_cls  = top_pts[trc_id].astype(np.float32)
    tl_cls  = top_pts[tlc_id].astype(np.float32)

    top_arr = np.array([tl_far, tr_far, tr_cls, tl_cls], dtype=np.float32)
    plane = bp.fit_plane(top_arr)
    if plane is None:
        raise RuntimeError("fit_plane failed")
    n_top = unit_vec(plane[0].astype(np.float32))
    if n_top is None:
        raise RuntimeError("degenerate normal")

    center = ((tl_far + tr_far + tr_cls + tl_cls) / 4.0).astype(np.float32)

    u = ((tr_far - tl_far) + (tr_cls - tl_cls)).astype(np.float32)
    u = u - np.dot(u, n_top) * n_top
    u = unit_vec(u)

    v = (((tl_cls + tr_cls) * 0.5) - ((tl_far + tr_far) * 0.5)).astype(np.float32)
    v = v - np.dot(v, n_top) * n_top - np.dot(v, u) * u
    v = unit_vec(v)
    if v is None:
        v = unit_vec(np.cross(n_top, u).astype(np.float32))

    n_axis = unit_vec(np.cross(u, v).astype(np.float32))

    if bottom_pts is not None:
        deltas = []
        for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
            if tid in top_pts and bid in bottom_pts:
                deltas.append((bottom_pts[bid] - top_pts[tid]).astype(np.float32))
        if deltas:
            delta_mean = np.mean(np.stack(deltas), axis=0)
            if float(np.dot(delta_mean, n_axis)) < 0:
                n_axis = (-n_axis).astype(np.float32)
    elif prefer_n is not None and float(np.dot(n_axis, prefer_n.astype(np.float32))) < 0:
        n_axis = (-n_axis).astype(np.float32)

    return center, u, v, n_axis

def sample_points3d(point_map, pose_points, point_ids, width, height,
                    window_radius=6, sample_mask=None):
    out = {}
    h_map, w_map = point_map.shape[:2]
    mask = sample_mask.astype(bool) if sample_mask is not None else None
    if mask is not None and mask.shape != (h_map, w_map):
        mask = None
    for pid in point_ids:
        if pid not in pose_points:
            continue
        px = bp.norm_to_px(pose_points[pid], width, height).astype(np.float32)
        x, y = float(px[0]), float(px[1])
        xi, yi = int(round(x)), int(round(y))
        x0 = max(0, xi - window_radius); x1 = min(width - 1, xi + window_radius)
        y0 = max(0, yi - window_radius); y1 = min(height - 1, yi + window_radius)
        patch = point_map[y0:y1+1, x0:x1+1]
        valid = np.all(np.isfinite(patch), axis=2)
        if mask is not None:
            valid = np.logical_and(valid, mask[y0:y1+1, x0:x1+1])
        if not np.any(valid):
            p3 = bp.bilinear_sample(point_map, x, y)
            if np.all(np.isfinite(p3)):
                out[pid] = p3.astype(np.float32)
            continue
        ys, xs = np.where(valid)
        pts = patch[ys, xs].astype(np.float32)
        img_x = (x0 + xs).astype(np.float32)
        img_y = (y0 + ys).astype(np.float32)
        dist2 = (img_x - x)**2 + (img_y - y)**2
        z = pts[:, 2]
        z_med = float(np.median(z))
        z_mad = float(np.median(np.abs(z - z_med)))
        z_tol = max(2.5 * z_mad, 0.01 * max(abs(z_med), 1e-3))
        keep = np.abs(z - z_med) <= z_tol
        if int(keep.sum()) >= max(4, int(0.25 * len(z))):
            pts = pts[keep]; dist2 = dist2[keep]; z = pts[:, 2]
        z_med_ref = float(np.median(z))
        norm_z = max(abs(z_med_ref), 1e-3)
        score = np.abs(z - z_med_ref) / norm_z + 0.05 * (dist2 / max(float(window_radius**2), 1.0))
        best = int(np.argmin(score))
        if np.all(np.isfinite(pts[best])):
            out[pid] = pts[best].astype(np.float32)
    return out


# Build calibration basis + bottom local coords
calib_center, calib_u, calib_v, calib_n = build_top_basis(calib_top, calib_bottom, prefer_n=None)

bottom_local_coords = {}
for _, bid in bp.PAIR_TOP_TO_BOTTOM.items():
    p = calib_bottom[bid]
    delta = (p - calib_center).astype(np.float32)
    bottom_local_coords[bid] = np.array([
        float(np.dot(delta, calib_u)),
        float(np.dot(delta, calib_v)),
        float(np.dot(delta, calib_n)),
    ], dtype=np.float32)

print(f"  Calibration basis built OK")
print(f"  Bottom local coords: {list(bottom_local_coords.keys())}")

# ── Load calibration frame 2D keypoints for homography transfer ──
CALIB_POSE_PATH = PROJECT_ROOT / "_staging_pose_new" / "labels" / "train" / "bucket_frames" / \
    "vid_2550801L_000008637_1751373480488.mp4_snapshot_00.20.323.txt"
calib_pose_2d = bp.parse_pose_label_file(CALIB_POSE_PATH)

# Calibration top 2D (ordered same as top_ids)
calib_top_2d = np.array([calib_pose_2d[k] for k in top_ids], dtype=np.float32)

# Calibration bottom 2D — infer missing bot[4] via parallel constraint
calib_bot_2d = {}
for bid in bottom_ids:
    if bid in calib_pose_2d:
        calib_bot_2d[bid] = calib_pose_2d[bid].astype(np.float32)

# bot_right_far[4] = bot_left_far[6] + (bot_right_close[5] - bot_left_close[7])
blf_id = bp.PAIR_TOP_TO_BOTTOM[top_ids[0]]  # 6
brf_id = bp.PAIR_TOP_TO_BOTTOM[top_ids[1]]  # 4
brc_id = bp.PAIR_TOP_TO_BOTTOM[top_ids[2]]  # 5
blc_id = bp.PAIR_TOP_TO_BOTTOM[top_ids[3]]  # 7
if brf_id not in calib_bot_2d and all(b in calib_bot_2d for b in [blf_id, brc_id, blc_id]):
    calib_bot_2d[brf_id] = calib_bot_2d[blf_id] + (calib_bot_2d[brc_id] - calib_bot_2d[blc_id])
    print(f"  Inferred calib bot[{brf_id}] 2D = ({calib_bot_2d[brf_id][0]:.4f}, {calib_bot_2d[brf_id][1]:.4f})")

print(f"  Calibration 2D: {len(calib_top_2d)} top, {len(calib_bot_2d)} bottom")


# ═══════════════════════════════════════════════════════════════
# 3. Initialize MoGe depth backend
# ═══════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print("INITIALIZING DEPTH BACKEND (MoGe v2)")
print("=" * 70)

for device in ["cuda", "cpu"]:
    try:
        backend = bp.build_backend(argparse.Namespace(
            depth_backend="moge",
            moge_model="Ruicheng/moge-2-vitl-normal",
            marigold_model="prs-eth/marigold-depth-v1-1",
            device=device,
            resolution_level=9,
            fp16=True,
            preprocess_profile="clahe_dehaze_unsharp",
            clahe_clip_limit=2.0,
            clahe_tile_size=8,
            marigold_steps=4,
            marigold_ensemble_size=1,
            marigold_processing_resolution=768,
            marigold_invert_depth=False,
            marigold_fov_deg=90.0,
        ))
        print(f"  Backend initialized on {device}")
        break
    except Exception as e:
        print(f"  Failed on {device}: {e}")
        continue
else:
    raise RuntimeError("Cannot initialize MoGe backend")


# ═══════════════════════════════════════════════════════════════
# 4. Per-frame pipeline function
# ═══════════════════════════════════════════════════════════════
def run_frame(frame_name, pose_dir, image_dir, seg_dir, output_dir, dataset_name):
    """Run transferred pipeline on one frame. Returns metrics dict or None."""
    pose_path = pose_dir / f"{frame_name}.txt"
    seg_path  = seg_dir  / f"{frame_name}.txt"

    # Find image
    img_path = None
    for ext in ('.jpg', '.png', '.jpeg'):
        p = image_dir / f"{frame_name}{ext}"
        if p.exists():
            img_path = p; break
    if img_path is None:
        print(f"    [{frame_name}] SKIP: image not found"); return None
    if not seg_path.exists():
        print(f"    [{frame_name}] SKIP: seg label not found at {seg_path}"); return None

    try:
        # Step 1: Load
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"    [{frame_name}] SKIP: cannot read image"); return None
        h, w = img.shape[:2]

        pose_raw = bp.parse_pose_label_file(pose_path)
        seg_raw  = bp.parse_seg_label_file(seg_path)

        def mk_mask(cls):
            if cls not in seg_raw or not seg_raw[cls]:
                return np.zeros((h, w), dtype=np.uint8)
            poly = bp.choose_largest_polygon(seg_raw[cls])
            return bp.rasterize_poly_mask(poly, w, h) if poly is not None else np.zeros((h, w), dtype=np.uint8)

        mat_mask = mk_mask(MATERIAL_CLASS)
        inn_mask = mk_mask(INNER_CLASS)
        out_mask = mk_mask(OUTER_CLASS)
        bkt_mask = np.clip(mat_mask.astype(int) + inn_mask + out_mask, 0, 1).astype(np.uint8)

        # Step 2: Depth
        pm_raw, _ = backend.infer(frame_name, img)
        if pm_raw.shape[:2] != (h, w):
            pm_raw = cv2.resize(pm_raw, (w, h), interpolation=cv2.INTER_LINEAR)
        pm_raw = pm_raw.astype(np.float32)

        # Step 3: Transfer
        pose = {k: v.copy() for k, v in pose_raw.items()}
        # Ensure all 4 top keypoints
        for k in top_ids:
            if k not in pose:
                inf = bp.infer_missing_points(pose_raw, w, h, pnp_fov_deg=90.0, pnp_focal_scale=0.0)
                for kk in top_ids:
                    if kk not in pose and kk in inf:
                        pose[kk] = inf[kk].astype(np.float32)
                break

        if not all(k in pose for k in top_ids):
            print(f"    [{frame_name}] SKIP: missing top keypoints"); return None

        top3d_raw = sample_points3d(pm_raw, pose, top_ids, w, h,
                                     window_radius=ROBUST_KPT_WINDOW_PX, sample_mask=None)
        if not all(k in top3d_raw for k in top_ids):
            print(f"    [{frame_name}] SKIP: missing top 3D points"); return None

        # Metric scale
        wf = float(np.linalg.norm(top3d_raw[trf_id] - top3d_raw[tlf_id]))
        wc = float(np.linalg.norm(top3d_raw[trc_id] - top3d_raw[tlc_id]))
        wm = (wf + wc) / 2
        scale = TARGET_BUCKET_WIDTH_M / wm if wm > 1e-6 else 1.0

        pm_m = pm_raw * scale
        top_m = {k: v * scale for k, v in top3d_raw.items()}

        # Transfer bottom from calibration
        f_cen, f_u, f_v, f_n = build_top_basis(top_m, None, prefer_n=calib_n)
        bot_m = {}
        for bid in bottom_ids:
            if bid in bottom_local_coords:
                cu, cv, cw = bottom_local_coords[bid]
                bot_m[bid] = (f_cen + cu*f_u + cv*f_v + cw*f_n).astype(np.float32)

        # Parallel fix
        if all(bid in bot_m for bid in bottom_ids):
            blf = bp.PAIR_TOP_TO_BOTTOM[top_ids[0]]
            brf = bp.PAIR_TOP_TO_BOTTOM[top_ids[1]]
            brc = bp.PAIR_TOP_TO_BOTTOM[top_ids[2]]
            blc = bp.PAIR_TOP_TO_BOTTOM[top_ids[3]]
            vc = (bot_m[brc] - bot_m[blc]).astype(np.float32)
            bot_m[brf] = (bot_m[blf] + vc).astype(np.float32)

        # Project bottom onto bottom plane
        ba = np.array([bot_m[bid] for bid in bottom_ids if bid in bot_m], dtype=np.float32)
        bplane = bp.fit_plane(ba) if ba.shape[0] >= 3 else None
        if bplane is not None:
            nb, db = bplane
            nb = nb.astype(np.float32)
            if float(np.dot(nb, f_n)) < 0:
                nb = -nb; db = -db
            for bid in list(bot_m.keys()):
                bot_m[bid] = project_to_plane(bot_m[bid], nb, db)

        # Backproject bottom via homography: calib_top_2d -> new_top_2d
        new_top_2d = np.array([pose[k] for k in top_ids], dtype=np.float32)
        H, _ = cv2.findHomography(calib_top_2d.reshape(-1,1,2),
                                   new_top_2d.reshape(-1,1,2))
        if H is not None:
            for kid in bottom_ids:
                if kid in calib_bot_2d:
                    pt = calib_bot_2d[kid].reshape(1,1,2).astype(np.float64)
                    pt_new = cv2.perspectiveTransform(pt, H)[0, 0]
                    pose[kid] = np.clip(pt_new, 0, 1).astype(np.float32)

        # Step 4: Reconstruction
        hull = bp.build_bucket_mask_from_points(pose, w, h)
        seg_bkt = np.clip(mat_mask.astype(int) + inn_mask + out_mask, 0, 1).astype(np.uint8)
        samp = seg_bkt & hull
        mat_vol = mat_mask & samp
        ref_cap = inn_mask & samp

        top_arr = np.array([top_m[k] for k in top_ids])
        norm, d = bp.fit_plane(top_arr)
        sdist = (pm_m @ norm + d).astype(np.float32)

        # Fix normal orientation
        msd = sdist[mat_vol > 0]
        msd = msd[np.isfinite(msd)]
        if len(msd) > 0 and float(np.median(msd)) > 0:
            norm = -norm; d = -d; sdist = -sdist

        # Bucket depth along normal (use abs — normal direction is arbitrary)
        pdepths = []
        for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
            if tid in top_m and bid in bot_m:
                pdepths.append(abs(float(np.dot(bot_m[bid] - top_m[tid], norm))))
        depth_m = float(np.median(pdepths)) if pdepths else TARGET_BUCKET_WIDTH_M * 0.4276
        depth_m = float(np.clip(depth_m, 0.25*DEFAULT_BUCKET_HEIGHT_M, 2.50*DEFAULT_BUCKET_HEIGHT_M))

        ref_cnt = int((ref_cap > 0).sum())
        mat_cnt = int((mat_vol > 0).sum())

        # ── Two fill methods ──
        # Method A: signed-distance-based (MoGe depth)
        ms = sdist[mat_vol > 0]
        mh = np.clip(-ms, 0, depth_m)
        pvol = float(mh.sum())
        if ref_cnt > 0:
            fill_sd = 100.0 * pvol / (depth_m * ref_cnt)
        else:
            hc = int((samp > 0).sum())
            fill_sd = 100.0 * pvol / (depth_m * hc) if hc > 0 else 0.0

        # Method B: area-ratio-based (robust, not affected by MoGe depth accuracy)
        # Material seen from above = filled area, inner = empty area visible
        # fill_area = material / (material + inner) within the sampling region
        bucket_interior = mat_cnt + ref_cnt
        if bucket_interior > 0:
            fill_area = 100.0 * mat_cnt / bucket_interior
        else:
            fill_area = 0.0

        # Use area-ratio as primary (MoGe depth is too flat for accurate signed-distance)
        fill = float(np.clip(fill_area, 0, 100))

        # Visualization overlay
        def colorize_depth(dm, mask_vis=None):
            v = dm[np.isfinite(dm)]
            if len(v) == 0:
                return np.zeros((*dm.shape, 3), np.uint8)
            lo, hi = np.percentile(v, 5), np.percentile(v, 95)
            n = np.clip((dm - lo) / max(hi - lo, 1e-6), 0, 1)
            c = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            if mask_vis is not None:
                c[mask_vis == 0] = 0
            return c

        ov = colorize_depth(pm_m[:,:,2], bkt_mask)
        ov[mat_vol > 0] = (0.6*ov[mat_vol > 0] + 0.4*np.array([0, 200, 0])).astype(np.uint8)
        if ref_cnt > 0:
            ov[ref_cap > 0] = (0.7*ov[ref_cap > 0] + 0.3*np.array([200, 200, 0])).astype(np.uint8)

        # Draw skeleton
        for a, b in bp.SKELETON_EDGES:
            if a in pose and b in pose:
                pa = (int(pose[a][0]*(w-1)), int(pose[a][1]*(h-1)))
                pb = (int(pose[b][0]*(w-1)), int(pose[b][1]*(h-1)))
                is_top = a in set(top_ids) and b in set(top_ids)
                is_bot = a in set(bottom_ids) and b in set(bottom_ids)
                ec = (0,255,0) if is_top else ((255,200,0) if is_bot else (0,200,200))
                cv2.line(ov, pa, pb, ec, 2)
        for kid, pt in pose.items():
            px_x, px_y = int(pt[0]*(w-1)), int(pt[1]*(h-1))
            c = (0,255,255) if kid in pose_raw and kid in set(top_ids) else \
                (255,100,0) if kid in pose_raw else (255,165,0)
            cv2.circle(ov, (px_x, px_y), 8, c, -1)
            cv2.circle(ov, (px_x, px_y), 8, (0,0,0), 2)

        cv2.putText(ov, f'FILL: {fill:.1f}%', (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3)
        cv2.putText(ov, f'depth:{depth_m:.2f}m scale:{scale:.1f}x',
                    (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.putText(ov, f'{dataset_name}', (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        out_img = np.hstack([img, ov])
        cv2.imwrite(str(output_dir / f'{dataset_name}_{frame_name}_overlay.png'), out_img)

        metrics = {
            'dataset': dataset_name,
            'frame': frame_name,
            'fill_pct_area': round(fill_area, 2),
            'fill_pct_depth': round(float(np.clip(fill_sd, 0, 100)), 2),
            'fill_percent': round(fill, 2),
            'bucket_depth_m': round(depth_m, 4),
            'scale': round(scale, 4),
            'width_far_m': round(wf * scale, 4),
            'width_close_m': round(wc * scale, 4),
            'material_px': mat_cnt,
            'reference_px': ref_cnt,
            'pose_raw': len(pose_raw),
            'pose_total': len(pose),
        }
        return metrics

    except Exception as e:
        print(f"    [{frame_name}] ERROR: {e}")
        traceback.print_exc()
        return None


# ═══════════════════════════════════════════════════════════════
# 5. Run all datasets
# ═══════════════════════════════════════════════════════════════
all_results = []

for ds in DATASETS:
    ds_name = ds["name"]
    print(f"\n{'='*70}")
    print(f"DATASET: {ds_name}")
    print(f"{'='*70}")

    pose_dir  = ds["pose_dir"]
    image_dir = ds["image_dir"]
    seg_dir   = ds["seg_dir"]

    frames = sorted([p.stem for p in pose_dir.glob("*.txt")])
    print(f"  Frames: {len(frames)} -> {frames}")

    for fname in frames:
        m = run_frame(fname, pose_dir, image_dir, seg_dir, OUTPUT_DIR, ds_name)
        if m is not None:
            all_results.append(m)
            print(f"    [{fname}] FILL: {m['fill_percent']:.1f}%  depth={m['bucket_depth_m']:.2f}m")

print(f"\n{'='*70}")
print(f"ALL DONE: {len(all_results)} frames processed")
print(f"{'='*70}")


# ═══════════════════════════════════════════════════════════════
# 6. Summary table
# ═══════════════════════════════════════════════════════════════
if all_results:
    df = pd.DataFrame(all_results)
    df.to_csv(OUTPUT_DIR / "all_datasets_summary.csv", index=False)
    print("\n\nPer-frame results:")
    print(df[['dataset', 'frame', 'fill_pct_area', 'fill_pct_depth', 'bucket_depth_m']].to_string(index=False))

    # Per-dataset stats
    print("\n\nPer-dataset summary:")
    ds_stats = df.groupby('dataset')['fill_percent'].agg(['count', 'mean', 'std', 'min', 'max'])
    print(ds_stats.to_string())

    # ═══════════════════════════════════════════════════════════════
    # 7. Visualization: bar chart + mosaic
    # ═══════════════════════════════════════════════════════════════
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # --- 7a. Per-dataset box/bar chart ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Bar chart: mean fill per dataset
    ds_names_order = ["1-pose", "2-pose", "4-pose", "6-pose"]
    colors = ['#e74c3c', '#e67e22', '#2ecc71', '#3498db']

    ax = axes[0]
    means = []
    stds = []
    counts = []
    for dn in ds_names_order:
        sub = df[df['dataset'] == dn]['fill_percent']
        means.append(sub.mean() if len(sub) > 0 else 0)
        stds.append(sub.std() if len(sub) > 1 else 0)
        counts.append(len(sub))

    bars = ax.bar(ds_names_order, means, color=colors, edgecolor='black', linewidth=1.2, alpha=0.85)
    ax.errorbar(ds_names_order, means, yerr=stds, fmt='none', ecolor='black',
                capsize=5, capthick=2, linewidth=2)
    for bar, m, s, c in zip(bars, means, stds, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(s, 1) + 1,
                f'{m:.1f}%\n(n={c})', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_ylabel('Fill %', fontsize=13)
    ax.set_xlabel('Dataset', fontsize=13)
    ax.set_title('Average Fill % per Dataset', fontsize=15, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5, label='100%')
    ax.grid(axis='y', alpha=0.3)

    # Scatter: all individual points
    ax2 = axes[1]
    for i, dn in enumerate(ds_names_order):
        sub = df[df['dataset'] == dn]
        jitter = np.random.default_rng(42).uniform(-0.15, 0.15, size=len(sub))
        ax2.scatter([i + j for j in jitter], sub['fill_percent'].values,
                    color=colors[i], s=80, edgecolors='black', linewidth=1, alpha=0.8, zorder=5)
    ax2.set_xticks(range(len(ds_names_order)))
    ax2.set_xticklabels(ds_names_order)
    ax2.set_ylabel('Fill %', fontsize=13)
    ax2.set_xlabel('Dataset', fontsize=13)
    ax2.set_title('Fill % per Frame (all datasets)', fontsize=15, fontweight='bold')
    ax2.set_ylim(0, 110)
    ax2.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    chart_path = OUTPUT_DIR / "fill_percent_by_dataset.png"
    plt.savefig(str(chart_path), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nChart saved: {chart_path}")

    # --- 7b. Mosaic of all overlays ---
    overlay_files = sorted(OUTPUT_DIR.glob("*_overlay.png"))
    if overlay_files:
        # Group by dataset
        ds_overlays = {}
        for of in overlay_files:
            for dn in ds_names_order:
                if of.name.startswith(dn + "_"):
                    ds_overlays.setdefault(dn, []).append(of)
                    break

        # Build mosaic: one row per dataset
        TARGET_H = 200
        rows = []
        for dn in ds_names_order:
            if dn not in ds_overlays:
                continue
            row_imgs = []
            for of in ds_overlays[dn]:
                im = cv2.imread(str(of))
                if im is None:
                    continue
                # Resize to target height
                ratio = TARGET_H / im.shape[0]
                im_resized = cv2.resize(im, (int(im.shape[1] * ratio), TARGET_H))
                row_imgs.append(im_resized)
            if row_imgs:
                # Add dataset label
                label_img = np.zeros((TARGET_H, 120, 3), dtype=np.uint8)
                cv2.putText(label_img, dn, (5, TARGET_H // 2 + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                row_imgs.insert(0, label_img)
                row = np.hstack(row_imgs)
                rows.append(row)

        if rows:
            # Make all rows same width
            max_w = max(r.shape[1] for r in rows)
            padded = []
            for r in rows:
                if r.shape[1] < max_w:
                    pad = np.zeros((r.shape[0], max_w - r.shape[1], 3), dtype=np.uint8)
                    r = np.hstack([r, pad])
                padded.append(r)
            mosaic = np.vstack(padded)
            mosaic_path = OUTPUT_DIR / "all_datasets_mosaic.png"
            cv2.imwrite(str(mosaic_path), mosaic)
            print(f"Mosaic saved: {mosaic_path}")

    print(f"\nAll outputs in: {OUTPUT_DIR}")
else:
    print("No results! Check errors above.")
