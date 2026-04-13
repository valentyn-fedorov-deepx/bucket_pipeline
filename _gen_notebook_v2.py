"""Generate pipeline_bucket_material_v2.ipynb programmatically."""
import json
from pathlib import Path

def md(source: str):
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(keepends=True)}

def code(source: str):
    return {"cell_type": "code", "metadata": {}, "source": source.strip().splitlines(keepends=True), "outputs": [], "execution_count": None}


cells = []

# ── Cell 1: Title ──────────────────────────────────────────────────────────
cells.append(md("""
# Bucket Material Analysis — Single Frame Pipeline v2

**Input**: one frame (empty or loaded bucket) with pose keypoints + segmentation masks.

**Output**: 3D bucket geometry in bucket-local coordinates, material position/depth relative to bucket, fill %.
"""))

# ── Cell 2: Config & Imports ───────────────────────────────────────────────
cells.append(code(r"""
from pathlib import Path
import sys, argparse, json

import cv2
import numpy as np
import plotly.graph_objects as go
from IPython.display import display

PROJECT_ROOT = Path(r"G:\bucket_pipeline_baseline")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import bucket_volume_pipeline as bp
import bucket_analysis_helpers as bah

# ── Data paths ──
POSE_ROOT   = PROJECT_ROOT / "_staging_pose_new"
SEG_ROOT    = PROJECT_ROOT / "_staging_seg_new"
IMAGES_DIR  = POSE_ROOT / "images" / "train" / "bucket_frames"
POSE_DIR    = POSE_ROOT / "labels" / "train" / "bucket_frames"
SEG_DIR     = SEG_ROOT  / "labels" / "train"

FRAME = "vid_2550801L_000008637_1751373480488.mp4_snapshot_00.20.323"

OUTPUT_DIR = PROJECT_ROOT / "bucket_material_v2_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Pipeline params ──
BACKEND_NAME       = "moge"
PREPROCESS_PROFILE = "clahe_dehaze_unsharp"
PNP_FOV_DEG        = 90.0
PNP_FOCAL_SCALE    = 0.0
TOP_WIDTH_TARGET_M = 3.040          # real bucket top-edge width in meters
MAX_MATERIAL_PTS   = 32000

# ── Configure keypoint schema from data.yaml ──
bah.configure_keypoint_schema_from_data_yaml(bp, POSE_ROOT)

print("frame:", FRAME)
print("output:", OUTPUT_DIR)
"""))

# ── Cell 3: Load image, depth, pose, seg ───────────────────────────────────
cells.append(code(r"""
# ── Load image ──
img_path = None
for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
    p = IMAGES_DIR / f"{FRAME}{ext}"
    if p.exists():
        img_path = p; break
if img_path is None:
    raise FileNotFoundError(f"No image for {FRAME} in {IMAGES_DIR}")

img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
h_img, w_img = img_bgr.shape[:2]
print(f"image: {img_path.name}  {w_img}x{h_img}")

# ── Preprocess + depth inference ──
img_pp = bah.preprocess_image(bp, img_bgr, PREPROCESS_PROFILE)

backend = bah.build_backend_from_name(BACKEND_NAME) if hasattr(bah, "build_backend_from_name") else bp.build_backend(
    argparse.Namespace(
        depth_backend=BACKEND_NAME,
        moge_model="Ruicheng/moge-2-vitl-normal",
        marigold_model="prs-eth/marigold-depth-v1-1",
        device="cuda", resolution_level=9, fp16=True,
        clahe=False, clahe_clip_limit=2.0, clahe_tile_size=8,
        marigold_steps=8, marigold_ensemble_size=2,
        marigold_processing_resolution=1024, marigold_invert_depth=False,
        marigold_fov_deg=90.0,
    )
)
point_map, depth_map = backend.infer(FRAME, img_pp)
if point_map.shape[:2] != (h_img, w_img):
    point_map = cv2.resize(point_map, (w_img, h_img), interpolation=cv2.INTER_LINEAR)
point_map = point_map.astype(np.float32)
print(f"point map: {point_map.shape}, depth range: {np.nanmin(depth_map):.2f} – {np.nanmax(depth_map):.2f}")

# ── Parse pose keypoints ──
pose_raw = bp.parse_pose_label_file(POSE_DIR / f"{FRAME}.txt")
K = bp.build_camera_matrix(w_img, h_img, fov_deg=PNP_FOV_DEG, focal_scale=PNP_FOCAL_SCALE)
pose_all = bp.infer_missing_points(pose_raw, width=w_img, height=h_img, camera_matrix=K,
                                    pnp_fov_deg=PNP_FOV_DEG, pnp_focal_scale=PNP_FOCAL_SCALE)

top_vis = [bp.KPT_NAMES.get(k, str(k)) for k in bp.TOP_IDS if k in pose_raw]
bot_vis = [bp.KPT_NAMES.get(k, str(k)) for k in bp.BOTTOM_IDS if k in pose_raw]
print(f"pose raw: top={top_vis}, bottom={bot_vis}")
print(f"pose all: {len(pose_all)} points (after inference)")

# ── Parse segmentation ──
seg = bp.parse_seg_label_file(SEG_DIR / f"{FRAME}.txt")
mat_poly   = bp.choose_largest_polygon(seg.get(0, []))
inner_poly = bp.choose_largest_polygon(seg.get(1, []))
outer_poly = bp.choose_largest_polygon(seg.get(2, []))
material_mask = bp.rasterize_poly_mask(mat_poly, w_img, h_img) if mat_poly is not None else np.zeros((h_img, w_img), dtype=bool)
inner_mask    = bp.rasterize_poly_mask(inner_poly, w_img, h_img) if inner_poly is not None else np.zeros((h_img, w_img), dtype=bool)
outer_mask    = bp.rasterize_poly_mask(outer_poly, w_img, h_img) if outer_poly is not None else np.zeros((h_img, w_img), dtype=bool)

print(f"seg masks: material={int(material_mask.sum())}px, inner={int(inner_mask.sum())}px, outer={int(outer_mask.sum())}px")
"""))

# ── Cell 4: 3D Geometry ────────────────────────────────────────────────────
cells.append(code(r"""
# ── Sample 3D top & bottom from depth ──
top3d  = bp.sample_pose_points3d(point_map, pose_all, bp.TOP_IDS, w_img, h_img)
bot3d  = bp.sample_pose_points3d(point_map, pose_all, bp.BOTTOM_IDS, w_img, h_img)
print(f"3D points sampled: top={len(top3d)}, bottom={len(bot3d)}")

# ── Metric width scaling ──
width_edges = []
for ta, tb in [(bp.TOP_IDS[0], bp.TOP_IDS[1]), (bp.TOP_IDS[3], bp.TOP_IDS[2])]:
    if ta in top3d and tb in top3d:
        width_edges.append(float(np.linalg.norm(top3d[ta] - top3d[tb])))
scale = 1.0
if width_edges:
    ref_w = float(np.median(width_edges))
    if np.isfinite(ref_w) and ref_w > 1e-6:
        scale = TOP_WIDTH_TARGET_M / ref_w
if np.isfinite(scale) and scale > 1e-8:
    point_map = (point_map * float(scale)).astype(np.float32)
    top3d = bp.sample_pose_points3d(point_map, pose_all, bp.TOP_IDS, w_img, h_img)
    bot3d = bp.sample_pose_points3d(point_map, pose_all, bp.BOTTOM_IDS, w_img, h_img)
print(f"metric width scale: {scale:.6f}")

# ── Fit top plane ──
top3d_arr = np.array([top3d[k] for k in bp.TOP_IDS if k in top3d], dtype=np.float32)
top_plane = bp.fit_plane(top3d_arr)
if top_plane is None:
    raise RuntimeError("Top plane fit failed")
n_top, d_top = top_plane
# orient normal: bottom points should be on negative side
if bot3d:
    bot_arr = np.array(list(bot3d.values()), dtype=np.float32)
    if float(np.median(bot_arr @ n_top + d_top)) > 0:
        n_top, d_top = -n_top, -d_top
elif n_top[2] < 0:
    n_top, d_top = -n_top, -d_top

# ── Rectify top quad to exact metric width ──
top3d = bah.rectify_top_quad_metric(top3d, list(bp.TOP_IDS), n_top, TOP_WIDTH_TARGET_M)
top3d_arr = np.array([top3d[k] for k in bp.TOP_IDS if k in top3d], dtype=np.float32)

# ── Locked depth: distance from top plane to bottom points ──
if bot3d:
    bot_signed = np.array([float(np.dot(n_top, p) + d_top) for p in bot3d.values()], dtype=np.float32)
    bucket_depth = float(np.abs(np.median(bot_signed)))
else:
    # fallback: use depth_ratio heuristic
    bucket_depth = TOP_WIDTH_TARGET_M * 0.3  # rough default
print(f"bucket_depth (locked): {bucket_depth:.4f} m")

n_bottom = n_top.copy()
d_bottom = float(d_top + bucket_depth)

# ── Project bottom points to locked plane + fill missing via parallelogram ──
bot3d_proj = bah.project_points_to_plane(bot3d, n_bottom, d_bottom)

# If missing bottom points, infer from top
missing_bot = [bid for bid in bp.BOTTOM_IDS if bid not in bot3d_proj]
if missing_bot:
    pose_with_bot = {k: v.copy() for k, v in pose_all.items()}
    for bid in missing_bot:
        if bid in pose_all:
            del pose_with_bot[bid]
    inferred = bp.infer_bottom_from_top_parallelogram(pose_with_bot)
    for bid in missing_bot:
        if bid in inferred:
            px = bp.norm_to_px(inferred[bid], w_img, h_img)
            ray = bp.bilinear_sample(point_map, float(px[0]), float(px[1]))
            p3 = bah.intersect_ray_with_plane(ray, n_bottom, d_bottom)
            if p3 is not None:
                bot3d_proj[bid] = p3
    print(f"inferred missing bottom: {[bp.KPT_NAMES.get(b, str(b)) for b in missing_bot]}")

# ── Enforce symmetric bottom ──
bot3d_proj, sym_adj = bah.enforce_bottom_symmetric(
    bot3d_proj, top3d, bp, n_bottom, d_bottom, bottom_to_top_depth_ratio=1.0,
)

# ── Build side faces ──
side_faces, side_planes = bah.build_side_faces_and_planes(top3d, bot3d_proj, bp)
print(f"bottom points: {len(bot3d_proj)}, side planes: {len(side_planes)}, symmetry adjustments: {sym_adj}")
print(f"top plane: n={n_top}, d_top={d_top:.4f}")
print(f"bottom plane: d_bottom={d_bottom:.4f}, separation={bucket_depth:.4f} m")
"""))

# ── Cell 5: Material height calibration & fill ──────────────────────────────
cells.append(code(r"""
# ── Signed distance from bottom plane for every pixel ──
sd_bottom_raw = (np.tensordot(point_map, n_bottom, axes=([2],[0])) + d_bottom).astype(np.float32)

# ── Interior mask (inside side planes + inner seg) ──
finite_mask = np.all(np.isfinite(point_map), axis=2)
valid_inner = finite_mask.copy()
if side_planes:
    pts_flat = point_map.reshape(-1, 3)
    inside = np.ones(pts_flat.shape[0], dtype=bool)
    for n_sp, d_sp in side_planes:
        inside &= (pts_flat @ n_sp + float(d_sp)) <= 1e-4
    valid_inner &= inside.reshape(h_img, w_img)
if inner_mask.any():
    valid_inner &= inner_mask

# ── Height calibration (affine anchor mapping) ──
top_h = bah.sample_signed_heights(point_map, pose_raw, list(bp.TOP_IDS), w_img, h_img, n_bottom, d_bottom, bp)
bot_h = bah.sample_signed_heights(point_map, pose_raw, list(bp.BOTTOM_IDS), w_img, h_img, n_bottom, d_bottom, bp)
h_inner_raw = sd_bottom_raw[valid_inner & np.isfinite(sd_bottom_raw)]

h_scale, h_offset, top_med, bot_med = bah.compute_height_affine(
    top_h, bot_h, h_inner_raw, bucket_depth,
    cfg={"use_affine": True, "scale_min": 0.65, "scale_max": 1.60,
         "bottom_fallback_pctl": 2.0, "top_fallback_pctl": 98.0},
)
sd_bottom = (sd_bottom_raw * h_scale + h_offset).astype(np.float32)
print(f"height affine: scale={h_scale:.4f}, offset={h_offset:.4f}, top_med={top_med:.4f}, bot_med={bot_med:.4f}")

# ── Material seed (eroded) ──
mat_seed = material_mask.astype(bool) & valid_inner & np.isfinite(sd_bottom)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
mat_eroded = cv2.erode(material_mask.astype(np.uint8), kernel).astype(bool)
if int(mat_eroded.sum()) >= max(16, int(0.03 * material_mask.sum())):
    mat_seed = mat_eroded & valid_inner & np.isfinite(sd_bottom)

# ── Build corrected material cloud ──
mat_cloud_mask = material_mask & valid_inner & np.all(np.isfinite(point_map), axis=2)
mat_pts_world = np.empty((0, 3), dtype=np.float32)
if int(mat_cloud_mask.sum()) > 0:
    raw_pts = point_map[mat_cloud_mask].reshape(-1, 3).astype(np.float32)
    h_raw = raw_pts @ n_bottom + float(d_bottom)
    h_corr = np.clip(h_raw * h_scale + h_offset, 0, bucket_depth).astype(np.float32)
    nn2 = max(float(np.dot(n_bottom, n_bottom)), 1e-8)
    delta = ((h_corr - h_raw)[:, None] / nn2) * n_bottom.reshape(1, 3)
    mat_pts_world = (raw_pts + delta).astype(np.float32)
    # side-plane clip (adaptive)
    if side_planes:
        keep = np.ones(mat_pts_world.shape[0], dtype=bool)
        for n_sp, d_sp in side_planes:
            keep &= (mat_pts_world @ n_sp + float(d_sp)) <= 5e-3
        mat_pts_world = mat_pts_world[keep]
if mat_pts_world.shape[0] > MAX_MATERIAL_PTS:
    idx = np.linspace(0, mat_pts_world.shape[0] - 1, MAX_MATERIAL_PTS, dtype=np.int32)
    mat_pts_world = mat_pts_world[idx]

# ── Fill estimation ──
upper, surf_info = bah.build_upper_surface(sd_bottom, mat_seed, valid_inner, bucket_depth)
fill_cols = valid_inner & np.isfinite(upper) & (upper > 0)
capacity = float(np.sum(valid_inner)) * bucket_depth
filled = float(np.sum(upper[fill_cols]))
fill_pct = float(np.clip(100.0 * filled / max(capacity, 1e-9), 0, 100))

print(f"material cloud: {mat_pts_world.shape[0]} points")
print(f"fill: {fill_pct:.2f}%  (filled={filled:.1f}, capacity={capacity:.1f})")
print(f"surface mode: {surf_info.get('mode')}, material pts: {surf_info.get('pts')}")
"""))

# ── Cell 6: 3D Visualization ───────────────────────────────────────────────
cells.append(code(r"""
# ── Bucket-local frame ──
_, _, _, _, w2l = bah.build_bucket_local_frame(top3d, bot3d_proj, bp, n_bottom, d_bottom)

top_local  = w2l(top3d_arr)
bot3d_arr  = np.array([bot3d_proj[k] for k in bp.BOTTOM_IDS if k in bot3d_proj], dtype=np.float32)
bot_local  = w2l(bot3d_arr) if bot3d_arr.shape[0] > 0 else np.zeros((0,3), dtype=np.float32)
mat_local  = w2l(mat_pts_world) if mat_pts_world.shape[0] > 0 else np.zeros((0,3), dtype=np.float32)

top_mesh_local = w2l(bah.make_plane_mesh(top3d_arr, n_top, d_top))
bot_mesh_local = w2l(bah.make_plane_mesh(bot3d_arr if bot3d_arr.shape[0] >= 3 else top3d_arr, n_bottom, d_bottom))

fig = go.Figure()
cmax = max(bucket_depth, 1e-6)

# material cloud
if mat_local.shape[0] > 0:
    h_vis = np.clip(mat_local[:, 2], 0, cmax)
    fig.add_trace(go.Scatter3d(
        x=mat_local[:,0], y=mat_local[:,1], z=mat_local[:,2],
        mode="markers", name="material",
        marker=dict(size=2.5, color=h_vis, colorscale="YlOrRd", cmin=0, cmax=cmax,
                    opacity=0.72, colorbar=dict(title="h (m)", len=0.55, x=1.02)),
    ))

# planes
fig.add_trace(go.Mesh3d(x=top_mesh_local[:,0], y=top_mesh_local[:,1], z=top_mesh_local[:,2],
    i=[0,0], j=[1,2], k=[2,3], color="#ff7675", opacity=0.12, name="top plane", hoverinfo="skip"))
fig.add_trace(go.Mesh3d(x=bot_mesh_local[:,0], y=bot_mesh_local[:,1], z=bot_mesh_local[:,2],
    i=[0,0], j=[1,2], k=[2,3], color="#74b9ff", opacity=0.24, name="bottom plane", hoverinfo="skip"))

# side faces
for i, face in enumerate(side_faces):
    fl = w2l(face)
    fig.add_trace(go.Mesh3d(x=fl[:,0], y=fl[:,1], z=fl[:,2],
        i=[0,0], j=[1,2], k=[2,3], color="#55efc4", opacity=0.12,
        name=f"side_{i}", hoverinfo="skip", showlegend=(i==0)))

# keypoints
fig.add_trace(go.Scatter3d(x=top_local[:,0], y=top_local[:,1], z=top_local[:,2],
    mode="markers+text", marker=dict(size=6, color="red"),
    text=[bp.KPT_NAMES[k] for k in bp.TOP_IDS if k in top3d],
    textposition="top center", name="top pts"))
if bot_local.shape[0] > 0:
    fig.add_trace(go.Scatter3d(x=bot_local[:,0], y=bot_local[:,1], z=bot_local[:,2],
        mode="markers+text", marker=dict(size=6, color="cyan"),
        text=[bp.KPT_NAMES[k] for k in bp.BOTTOM_IDS if k in bot3d_proj],
        textposition="top center", name="bottom pts"))

# edges
ex, ey, ez = [], [], []
for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
    if tid in top3d and bid in bot3d_proj:
        pt, pb = w2l(top3d[tid])[0], w2l(bot3d_proj[bid])[0]
        ex += [pt[0], pb[0], None]; ey += [pt[1], pb[1], None]; ez += [pt[2], pb[2], None]
if ex:
    fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines",
        line=dict(color="#00cec9", width=4), name="edges", hoverinfo="skip"))

fig.update_layout(
    title=f"Bucket 3D (local) | frame={FRAME} | fill={fill_pct:.1f}% | depth={bucket_depth:.3f}m",
    scene=dict(aspectmode="data",
               xaxis=dict(title="u width (m)"),
               yaxis=dict(title="v depth (m)"),
               zaxis=dict(title="h above bottom (m)", range=[-0.02*cmax, 1.05*cmax]),
               camera=dict(up=dict(x=0,y=0,z=1), eye=dict(x=1.8,y=-1.8,z=1.15))),
    height=900,
)
fig.show()

html_path = OUTPUT_DIR / f"bucket_3d_{FRAME}.html"
fig.write_html(str(html_path), include_plotlyjs="cdn")
print("saved:", html_path)
"""))

# ── Cell 7: Summary ────────────────────────────────────────────────────────
cells.append(code(r"""
summary = {
    "frame": FRAME,
    "image": str(img_path),
    "bucket_depth_m": float(bucket_depth),
    "top_width_m": float(TOP_WIDTH_TARGET_M),
    "fill_percent": float(fill_pct),
    "material_cloud_pts": int(mat_pts_world.shape[0]),
    "n_top_kpts": len(top3d),
    "n_bottom_kpts": len(bot3d_proj),
    "n_side_planes": len(side_planes),
    "height_affine": {"scale": h_scale, "offset": h_offset},
}
print(json.dumps(summary, indent=2, ensure_ascii=False))

summary_path = OUTPUT_DIR / f"bucket_summary_{FRAME}.json"
summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved:", summary_path)
"""))

# ── Assemble notebook ──────────────────────────────────────────────────────
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "cells": cells,
}

out_path = Path(r"G:\bucket_pipeline_baseline\pipeline_bucket_material_v2.ipynb")
out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("notebook written:", out_path)
print(f"cells: {len(cells)} ({sum(1 for c in cells if c['cell_type']=='code')} code, "
      f"{sum(1 for c in cells if c['cell_type']=='markdown')} markdown)")
