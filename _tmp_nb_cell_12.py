TARGET_BUCKET_WIDTH_M = 3.040
DEFAULT_BUCKET_HEIGHT_M = float(getattr(bp, "BUCKET_HEIGHT_M", 1.30))
ROBUST_KPT_WINDOW_PX = 8

if "point_map_raw" not in globals():
    pm_path = OUTPUT_DIR / f"{FRAME}_point_map.npy"
    if not pm_path.exists():
        raise FileNotFoundError(f"Missing step2 artifact: {pm_path}")
    point_map_raw = np.load(str(pm_path)).astype(np.float32)

if "pose_for_analysis" not in globals():
    ALL_KPT_IDS = sorted(bp.KPT_NAMES.keys()) if hasattr(bp, "KPT_NAMES") else sorted(set(bp.TOP_IDS + bp.BOTTOM_IDS))
    pose_for_analysis = {int(k): np.array(v, dtype=np.float32).copy() for k, v in pose_raw.items()}
    missing_ids = [k for k in ALL_KPT_IDS if k not in pose_for_analysis]
    if missing_ids:
        cam_k = bp.build_camera_matrix(w, h, fov_deg=90.0, focal_scale=0.0)
        inferred_all = bp.infer_missing_points(
            pose_raw,
            width=w,
            height=h,
            camera_matrix=cam_k,
            pnp_fov_deg=90.0,
            pnp_focal_scale=0.0,
        )
        for k in missing_ids:
            if k in inferred_all:
                pose_for_analysis[k] = inferred_all[k].astype(np.float32)

required_top_ids = list(bp.TOP_IDS)
required_bottom_ids = list(bp.BOTTOM_IDS)
tlf_id, trf_id, trc_id, tlc_id = required_top_ids

bucket_hull_mask = bp.build_bucket_mask_from_points(
    points_norm=pose_for_analysis,
    width=w,
    height=h,
    point_ids=bp.TOP_IDS + bp.BOTTOM_IDS,
    min_points=4,
)
segmented_bucket_mask = None
if "bucket_mask" in globals() and bucket_mask is not None and bucket_mask.any():
    segmented_bucket_mask = bucket_mask.astype(bool).copy()
if inner_mask is not None and inner_mask.any():
    if segmented_bucket_mask is None:
        segmented_bucket_mask = inner_mask.astype(bool).copy()
    else:
        segmented_bucket_mask = np.logical_or(segmented_bucket_mask, inner_mask.astype(bool))
if material_mask is not None and material_mask.any():
    if segmented_bucket_mask is None:
        segmented_bucket_mask = material_mask.astype(bool).copy()
    else:
        segmented_bucket_mask = np.logical_or(segmented_bucket_mask, material_mask.astype(bool))
if segmented_bucket_mask is None:
    segmented_bucket_mask = np.ones((h, w), dtype=bool)

sampling_mask = segmented_bucket_mask.copy()
if bucket_hull_mask is not None:
    sampling_mask = np.logical_and(sampling_mask, bucket_hull_mask)

material_mask_for_volume = np.logical_and(material_mask.copy(), sampling_mask)

if inner_mask is not None and inner_mask.any():
    reference_mask_for_capacity = np.logical_and(inner_mask.copy(), sampling_mask)
else:
    reference_mask_for_capacity = sampling_mask.copy()
if not np.any(reference_mask_for_capacity):
    reference_mask_for_capacity = sampling_mask.copy()

def _robust_sample_pose_points3d(
    point_map: np.ndarray,
    pose_points: dict,
    point_ids: list,
    width: int,
    height: int,
    window_radius: int = 6,
    sample_mask: np.ndarray = None,
):
    out = {}
    h_map, w_map = point_map.shape[:2]
    mask = sample_mask.astype(bool) if sample_mask is not None else None
    if mask is not None and mask.shape != (h_map, w_map):
        mask = None
    for pid in point_ids:
        if pid not in pose_points:
            continue
        px = bp.norm_to_px(pose_points[pid], width, height).astype(np.float32)
        x = float(px[0])
        y = float(px[1])
        xi = int(round(x))
        yi = int(round(y))

        x0 = max(0, xi - window_radius)
        x1 = min(width - 1, xi + window_radius)
        y0 = max(0, yi - window_radius)
        y1 = min(height - 1, yi + window_radius)

        patch = point_map[y0 : y1 + 1, x0 : x1 + 1]
        valid = np.all(np.isfinite(patch), axis=2)
        if mask is not None:
            valid = np.logical_and(valid, mask[y0 : y1 + 1, x0 : x1 + 1])

        if not np.any(valid):
            p3 = bp.bilinear_sample(point_map, x, y)
            if np.all(np.isfinite(p3)):
                out[pid] = p3.astype(np.float32)
            continue

        ys, xs = np.where(valid)
        pts = patch[ys, xs].astype(np.float32)
        img_x = (x0 + xs).astype(np.float32)
        img_y = (y0 + ys).astype(np.float32)
        dist2 = (img_x - x) ** 2 + (img_y - y) ** 2

        z = pts[:, 2]
        z_med = float(np.median(z))
        z_mad = float(np.median(np.abs(z - z_med)))
        z_tol = max(2.5 * z_mad, 0.01 * max(abs(z_med), 1e-3))
        keep = np.abs(z - z_med) <= z_tol
        if int(keep.sum()) >= max(4, int(0.25 * len(z))):
            pts = pts[keep]
            dist2 = dist2[keep]
            z = pts[:, 2]

        z_med_ref = float(np.median(z))
        norm_z = np.maximum(abs(z_med_ref), 1e-3)
        score = np.abs(z - z_med_ref) / norm_z + 0.05 * (dist2 / max(float(window_radius * window_radius), 1.0))
        best = int(np.argmin(score))
        p_best = pts[best]
        if np.all(np.isfinite(p_best)):
            out[pid] = p_best.astype(np.float32)
    return out

point_map_metric = point_map_raw.astype(np.float32).copy()
top_pts_scale = _robust_sample_pose_points3d(
    point_map_metric,
    pose_for_analysis,
    bp.TOP_IDS,
    w,
    h,
    window_radius=ROBUST_KPT_WINDOW_PX,
    sample_mask=sampling_mask,
)
if not all(k in top_pts_scale for k in required_top_ids):
    miss = [k for k in required_top_ids if k not in top_pts_scale]
    raise RuntimeError(f"Not enough top points for step4, missing ids: {miss}")

width_far_raw = float(np.linalg.norm(top_pts_scale[trf_id] - top_pts_scale[tlf_id]))
width_close_raw = float(np.linalg.norm(top_pts_scale[trc_id] - top_pts_scale[tlc_id]))
width_mean_raw = 0.5 * (width_far_raw + width_close_raw)
if not np.isfinite(width_mean_raw) or width_mean_raw <= 1e-6:
    raise RuntimeError("Invalid measured top width")

scale_to_metric = float(TARGET_BUCKET_WIDTH_M / width_mean_raw)
point_map_metric *= scale_to_metric
depth_z_metric = point_map_metric[..., 2].astype(np.float32)

top_pts3d = _robust_sample_pose_points3d(
    point_map_metric,
    pose_for_analysis,
    bp.TOP_IDS,
    w,
    h,
    window_radius=ROBUST_KPT_WINDOW_PX,
    sample_mask=sampling_mask,
)
bottom_pts3d = _robust_sample_pose_points3d(
    point_map_metric,
    pose_for_analysis,
    bp.BOTTOM_IDS,
    w,
    h,
    window_radius=ROBUST_KPT_WINDOW_PX,
    sample_mask=sampling_mask,
)

if not all(k in top_pts3d for k in required_top_ids):
    miss = [k for k in required_top_ids if k not in top_pts3d]
    raise RuntimeError(f"Missing top 3D points: {miss}")
if not all(k in bottom_pts3d for k in required_bottom_ids):
    miss = [k for k in required_bottom_ids if k not in bottom_pts3d]
    raise RuntimeError(f"Missing bottom 3D points: {miss}")

top_arr = np.array([top_pts3d[k] for k in required_top_ids], dtype=np.float32)
bottom_arr = np.array([bottom_pts3d[k] for k in required_bottom_ids], dtype=np.float32)

top_plane = bp.fit_plane(top_arr)
bottom_plane_raw = bp.fit_plane(bottom_arr)
if top_plane is None or bottom_plane_raw is None:
    raise RuntimeError("Plane fit failed for top or bottom points")

n_top, d_top = top_plane
n_bottom_raw, d_bottom_raw = bottom_plane_raw
n_top = n_top.astype(np.float32)
n_bottom_raw = n_bottom_raw.astype(np.float32)

top_signed_map = np.tensordot(point_map_metric, n_top, axes=([2], [0])) + d_top
material_for_orient_mask = material_mask.copy()
if sampling_mask is not None:
    material_for_orient_mask = np.logical_and(material_for_orient_mask, sampling_mask)
material_top_vals = top_signed_map[np.logical_and(material_for_orient_mask, np.isfinite(top_signed_map))]
material_top_median = float(np.median(material_top_vals)) if material_top_vals.size else float("nan")
if np.isfinite(material_top_median) and material_top_median > 0.0:
    n_top = (-n_top).astype(np.float32)
    d_top = float(-d_top)
    top_signed_map = -top_signed_map
    material_top_vals = -material_top_vals
    material_top_median = float(np.median(material_top_vals)) if material_top_vals.size else float("nan")

pair_depths = []
pair_side_lengths = []
for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
    if tid in top_pts3d and bid in bottom_pts3d:
        delta_tb = bottom_pts3d[bid] - top_pts3d[tid]
        depth_i = -float(np.dot(delta_tb, n_top))
        if np.isfinite(depth_i):
            pair_depths.append(depth_i)
        side_len_i = float(np.linalg.norm(delta_tb))
        if np.isfinite(side_len_i):
            pair_side_lengths.append(side_len_i)
pair_depths = np.array(pair_depths, dtype=np.float32)
pair_depths_pos = pair_depths[pair_depths > 1e-4]
pair_side_lengths = np.array(pair_side_lengths, dtype=np.float32)

if pair_depths_pos.size >= 2:
    bucket_depth_proxy_m = float(np.median(pair_depths_pos))
else:
    sb_bottom = bottom_arr @ n_top + d_top
    depth_candidates = -sb_bottom[sb_bottom < 0.0]
    if depth_candidates.size:
        bucket_depth_proxy_m = float(np.median(depth_candidates))
    else:
        bucket_depth_proxy_m = float(np.median(np.abs(sb_bottom)))

valid_top_signed = np.isfinite(top_signed_map)
ref_depth_vals = -top_signed_map[np.logical_and(reference_mask_for_capacity, valid_top_signed)]
mat_depth_vals = -top_signed_map[np.logical_and(material_mask_for_volume, valid_top_signed)]
depth_from_ref_q_m = float(np.percentile(ref_depth_vals, 99.0)) if ref_depth_vals.size else float("nan")
depth_from_mat_q_m = float(np.percentile(mat_depth_vals, 98.0)) if mat_depth_vals.size else float("nan")

depth_candidates = [bucket_depth_proxy_m]
if np.isfinite(depth_from_ref_q_m):
    depth_candidates.append(depth_from_ref_q_m)
if np.isfinite(depth_from_mat_q_m):
    depth_candidates.append(depth_from_mat_q_m)
bucket_depth_proxy_m = float(np.max(np.array(depth_candidates, dtype=np.float32)))

if (not np.isfinite(bucket_depth_proxy_m)) or bucket_depth_proxy_m <= 1e-6:
    bucket_depth_proxy_m = float(DEFAULT_BUCKET_HEIGHT_M)
bucket_depth_proxy_m = float(np.clip(bucket_depth_proxy_m, 0.25 * DEFAULT_BUCKET_HEIGHT_M, 2.50 * DEFAULT_BUCKET_HEIGHT_M))

pair_depth_median_m = float(np.median(pair_depths_pos)) if pair_depths_pos.size else float("nan")
pair_depth_std_m = float(np.std(pair_depths_pos)) if pair_depths_pos.size else float("nan")
pair_side_median_m = float(np.median(pair_side_lengths)) if pair_side_lengths.size else float("nan")
pair_side_std_m = float(np.std(pair_side_lengths)) if pair_side_lengths.size else float("nan")

d_bottom = float(d_top + bucket_depth_proxy_m)

n1 = n_top / max(float(np.linalg.norm(n_top)), 1e-9)
n2 = n_bottom_raw / max(float(np.linalg.norm(n_bottom_raw)), 1e-9)
if float(np.dot(n1, n2)) < 0:
    n2 = -n2
parallel_angle_deg = float(np.degrees(np.arccos(np.clip(np.dot(n1, n2), -1.0, 1.0))))

bottom_residual = bottom_arr @ n_top + d_bottom
bottom_plane_rmse_m = float(np.sqrt(np.mean(bottom_residual ** 2)))


def _project_to_plane(p: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    dist = float(np.dot(p, n) + d)
    return (p - dist * n).astype(np.float32)

def _edge_correct_to_length(pa: np.ndarray, pb: np.ndarray, target_len: float):
    center = 0.5 * (pa + pb)
    direction = pb - pa
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-9:
        return pa.astype(np.float32), pb.astype(np.float32)
    unit_dir = direction / norm
    half = 0.5 * float(target_len)
    return (center - half * unit_dir).astype(np.float32), (center + half * unit_dir).astype(np.float32)

prism_top = {k: _project_to_plane(top_pts3d[k].astype(np.float32), n_top, d_top) for k in required_top_ids}
prism_top[tlf_id], prism_top[trf_id] = _edge_correct_to_length(prism_top[tlf_id], prism_top[trf_id], TARGET_BUCKET_WIDTH_M)
prism_top[tlc_id], prism_top[trc_id] = _edge_correct_to_length(prism_top[tlc_id], prism_top[trc_id], TARGET_BUCKET_WIDTH_M)
for k in list(prism_top.keys()):
    prism_top[k] = _project_to_plane(prism_top[k], n_top, d_top)

def _px_dist(pid_a: int, pid_b: int) -> float:
    if pid_a not in pose_for_analysis or pid_b not in pose_for_analysis:
        return float("nan")
    p1 = bp.norm_to_px(pose_for_analysis[pid_a], w, h).astype(np.float32)
    p2 = bp.norm_to_px(pose_for_analysis[pid_b], w, h).astype(np.float32)
    return float(np.linalg.norm(p1 - p2))

blf_id = bp.PAIR_TOP_TO_BOTTOM[tlf_id]
brf_id = bp.PAIR_TOP_TO_BOTTOM[trf_id]
brc_id = bp.PAIR_TOP_TO_BOTTOM[trc_id]
blc_id = bp.PAIR_TOP_TO_BOTTOM[tlc_id]

valid_xyz_mask = np.isfinite(point_map_metric).all(axis=2)
rng_wall = np.random.default_rng(42)

def _fit_wall_plane_from_polygon(poly_ids, anchor_ids, min_points=300, max_points=15000):
    pts_px = []
    for pid in poly_ids:
        if pid not in pose_for_analysis:
            return None, 0
        pxy = bp.norm_to_px(pose_for_analysis[pid], w, h).astype(np.float32)
        x_i = int(np.clip(np.round(pxy[0]), 0, w - 1))
        y_i = int(np.clip(np.round(pxy[1]), 0, h - 1))
        pts_px.append([x_i, y_i])

    poly = np.array(pts_px, dtype=np.int32)
    if poly.shape[0] < 3 or np.unique(poly, axis=0).shape[0] < 3:
        return None, 0

    poly_mask_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_mask_u8, [poly], 1)
    wall_mask = poly_mask_u8.astype(bool)
    wall_mask = np.logical_and(wall_mask, sampling_mask)
    wall_mask = np.logical_and(wall_mask, valid_xyz_mask)

    wall_pts = point_map_metric[wall_mask]
    wall_count = int(wall_pts.shape[0])
    if wall_count <= 0:
        return None, 0

    if wall_count > max_points:
        sel = rng_wall.choice(wall_count, size=max_points, replace=False)
        wall_pts = wall_pts[sel]

    anchors = []
    for pid in anchor_ids:
        if pid in top_pts3d:
            anchors.append(top_pts3d[pid].astype(np.float32))
        elif pid in bottom_pts3d:
            anchors.append(bottom_pts3d[pid].astype(np.float32))
    if anchors:
        wall_pts = np.concatenate([wall_pts.astype(np.float32), np.array(anchors, dtype=np.float32)], axis=0)

    if wall_pts.shape[0] < min_points:
        return None, wall_count

    plane = bp.fit_plane(wall_pts.astype(np.float32))
    return plane, wall_count

wall_specs = {
    "left": {"poly": [tlf_id, tlc_id, blc_id, blf_id], "anchors": [tlf_id, tlc_id, blc_id, blf_id]},
    "right": {"poly": [trf_id, trc_id, brc_id, brf_id], "anchors": [trf_id, trc_id, brc_id, brf_id]},
    "far": {"poly": [tlf_id, trf_id, brf_id, blf_id], "anchors": [tlf_id, trf_id, brf_id, blf_id]},
    "close": {"poly": [tlc_id, trc_id, brc_id, blc_id], "anchors": [tlc_id, trc_id, brc_id, blc_id]},
}
wall_planes = {}
wall_point_counts = {}
for wall_name, spec in wall_specs.items():
    wall_plane_i, wall_count_i = _fit_wall_plane_from_polygon(spec["poly"], spec["anchors"])
    wall_planes[wall_name] = wall_plane_i
    wall_point_counts[wall_name] = int(wall_count_i)

top_far_px = _px_dist(tlf_id, trf_id)
top_close_px = _px_dist(tlc_id, trc_id)
bot_far_px = _px_dist(blf_id, brf_id)
bot_close_px = _px_dist(blc_id, brc_id)

ratio_vals = []
ratio_w = []
if np.isfinite(top_far_px) and top_far_px > 1e-6 and np.isfinite(bot_far_px):
    ratio_vals.append(bot_far_px / top_far_px)
    far_weight = 1.0
    if (blf_id not in pose_raw) or (brf_id not in pose_raw):
        far_weight *= 0.5
    ratio_w.append(far_weight)
if np.isfinite(top_close_px) and top_close_px > 1e-6 and np.isfinite(bot_close_px):
    ratio_vals.append(bot_close_px / top_close_px)
    close_weight = 1.0
    if (blc_id not in pose_raw) or (brc_id not in pose_raw):
        close_weight *= 0.5
    ratio_w.append(close_weight)

if ratio_vals:
    ratio_vals = np.array(ratio_vals, dtype=np.float32)
    ratio_w = np.array(ratio_w, dtype=np.float32)
    ratio_sum = float(np.sum(ratio_w))
    bottom_width_ratio = float(np.sum(ratio_vals * ratio_w) / max(ratio_sum, 1e-6))
else:
    bottom_width_ratio = 0.85
bottom_width_ratio = float(np.clip(bottom_width_ratio, 0.55, 1.0))

top_left_depth_px = _px_dist(tlf_id, tlc_id)
top_right_depth_px = _px_dist(trf_id, trc_id)
bot_left_depth_px = _px_dist(blf_id, blc_id)
bot_right_depth_px = _px_dist(brf_id, brc_id)

depth_ratio_vals = []
depth_ratio_w = []
if np.isfinite(top_left_depth_px) and top_left_depth_px > 1e-6 and np.isfinite(bot_left_depth_px):
    depth_ratio_vals.append(bot_left_depth_px / top_left_depth_px)
    left_weight = 1.0
    if (blf_id not in pose_raw) or (blc_id not in pose_raw):
        left_weight *= 0.5
    depth_ratio_w.append(left_weight)
if np.isfinite(top_right_depth_px) and top_right_depth_px > 1e-6 and np.isfinite(bot_right_depth_px):
    depth_ratio_vals.append(bot_right_depth_px / top_right_depth_px)
    right_weight = 1.0
    if (brf_id not in pose_raw) or (brc_id not in pose_raw):
        right_weight *= 0.5
    depth_ratio_w.append(right_weight)

if depth_ratio_vals:
    depth_ratio_vals = np.array(depth_ratio_vals, dtype=np.float32)
    depth_ratio_w = np.array(depth_ratio_w, dtype=np.float32)
    depth_ratio_sum = float(np.sum(depth_ratio_w))
    bottom_depth_ratio = float(np.sum(depth_ratio_vals * depth_ratio_w) / max(depth_ratio_sum, 1e-6))
else:
    bottom_depth_ratio = bottom_width_ratio
bottom_depth_ratio = float(np.clip(bottom_depth_ratio, 0.55, 1.0))

target_bottom_width_pose_m = float(TARGET_BUCKET_WIDTH_M * bottom_width_ratio)
target_bottom_width_m = target_bottom_width_pose_m

prism_bottom = {}
for top_id, bottom_id in bp.PAIR_TOP_TO_BOTTOM.items():
    if bottom_id in bottom_pts3d:
        prism_bottom[bottom_id] = _project_to_plane(bottom_pts3d[bottom_id].astype(np.float32), n_top, d_bottom)
    elif top_id in prism_top:
        prism_bottom[bottom_id] = (prism_top[top_id] - bucket_depth_proxy_m * n_top).astype(np.float32)
close_width_groundtruth_m = float("nan")
if blc_id in prism_bottom and brc_id in prism_bottom:
    close_width_groundtruth_m = float(np.linalg.norm(prism_bottom[brc_id] - prism_bottom[blc_id]))

bottom_close_rescaled = 0
if blc_id in prism_bottom and brc_id in prism_bottom:
    prism_bottom[blc_id], prism_bottom[brc_id] = _edge_correct_to_length(
        prism_bottom[blc_id], prism_bottom[brc_id], target_bottom_width_m
    )
    bottom_close_rescaled = 1

parallel_alpha_if_raw = 0.35
brf_parallel_mode = 0
if blf_id in prism_bottom and blc_id in prism_bottom and brc_id in prism_bottom:
    brf_parallel = (prism_bottom[blf_id] + (prism_bottom[brc_id] - prism_bottom[blc_id])).astype(np.float32)
    if brf_id not in prism_bottom:
        prism_bottom[brf_id] = brf_parallel
        brf_parallel_mode = 1
    elif brf_id not in pose_raw:
        prism_bottom[brf_id] = brf_parallel
        brf_parallel_mode = 1
    else:
        prism_bottom[brf_id] = ((1.0 - parallel_alpha_if_raw) * prism_bottom[brf_id] + parallel_alpha_if_raw * brf_parallel).astype(np.float32)
        brf_parallel_mode = 2

if brf_parallel_mode == 0 and blf_id in prism_bottom and brf_id in prism_bottom:
    prism_bottom[blf_id], prism_bottom[brf_id] = _edge_correct_to_length(
        prism_bottom[blf_id], prism_bottom[brf_id], target_bottom_width_m
    )

target_bottom_depth_m = float("nan")
if (
    tlf_id in prism_top and trf_id in prism_top and tlc_id in prism_top and trc_id in prism_top
    and blf_id in prism_bottom and brf_id in prism_bottom and blc_id in prism_bottom and brc_id in prism_bottom
):
    top_far_center = 0.5 * (prism_top[tlf_id] + prism_top[trf_id])
    top_close_center = 0.5 * (prism_top[tlc_id] + prism_top[trc_id])
    depth_axis = top_close_center - top_far_center
    depth_axis = depth_axis - np.dot(depth_axis, n_top) * n_top
    depth_norm = float(np.linalg.norm(depth_axis))
    if depth_norm > 1e-6:
        depth_axis = (depth_axis / depth_norm).astype(np.float32)
        top_depth_extent_m = float(np.linalg.norm(top_close_center - top_far_center))
        target_bottom_depth_m = float(np.clip(bottom_depth_ratio * top_depth_extent_m, 0.05, max(top_depth_extent_m, 0.05)))
        bot_far_center = 0.5 * (prism_bottom[blf_id] + prism_bottom[brf_id])
        bot_close_center = 0.5 * (prism_bottom[blc_id] + prism_bottom[brc_id])
        bot_mid = 0.5 * (bot_far_center + bot_close_center)
        new_far_center = bot_mid - 0.5 * target_bottom_depth_m * depth_axis
        new_close_center = bot_mid + 0.5 * target_bottom_depth_m * depth_axis
        delta_far = new_far_center - bot_far_center
        delta_close = new_close_center - bot_close_center
        prism_bottom[blf_id] = (prism_bottom[blf_id] + delta_far).astype(np.float32)
        prism_bottom[brf_id] = (prism_bottom[brf_id] + delta_far).astype(np.float32)
        prism_bottom[blc_id] = (prism_bottom[blc_id] + delta_close).astype(np.float32)
        prism_bottom[brc_id] = (prism_bottom[brc_id] + delta_close).astype(np.float32)

def _intersect_three_planes(plane_a, plane_b, plane_c):
    n_a, d_a = plane_a
    n_b, d_b = plane_b
    n_c, d_c = plane_c
    A = np.stack([n_a, n_b, n_c], axis=0).astype(np.float64)
    b = -np.array([d_a, d_b, d_c], dtype=np.float64)
    if np.linalg.matrix_rank(A) < 3:
        return None
    try:
        x = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(x)):
        return None
    return x.astype(np.float32)

wall_corner_pairs = {
    blf_id: ("left", "far"),
    brf_id: ("right", "far"),
    brc_id: ("right", "close"),
    blc_id: ("left", "close"),
}
wall_blend_alpha = 0.80
wall_intersections_found = 0
wall_intersections_applied = 0
for bid, (w1, w2) in wall_corner_pairs.items():
    if bid not in prism_bottom:
        continue
    plane_1 = wall_planes.get(w1)
    plane_2 = wall_planes.get(w2)
    if plane_1 is None or plane_2 is None:
        continue
    p_wall = _intersect_three_planes(plane_1, plane_2, (n_top, d_bottom))
    if p_wall is None:
        continue
    wall_intersections_found += 1
    p_base = prism_bottom[bid]
    delta_wall = float(np.linalg.norm(p_wall - p_base))
    if delta_wall <= max(2.5, 1.5 * bucket_depth_proxy_m):
        prism_bottom[bid] = ((1.0 - wall_blend_alpha) * p_base + wall_blend_alpha * p_wall).astype(np.float32)
        wall_intersections_applied += 1

for k in list(prism_bottom.keys()):
    prism_bottom[k] = _project_to_plane(prism_bottom[k], n_top, d_bottom)

bottom_parallel_vector_error_before_m = float("nan")
bottom_parallel_vector_error_after_m = float("nan")
bottom_parallel_cosine_after = float("nan")
bottom_parallel_enforced = 0
bottom_parallel_force_for_raw = 1
if blf_id in prism_bottom and blc_id in prism_bottom and brc_id in prism_bottom:
    v_close_before = (prism_bottom[brc_id] - prism_bottom[blc_id]).astype(np.float32)
    v_far_before = (prism_bottom[brf_id] - prism_bottom[blf_id]).astype(np.float32)
    bottom_parallel_vector_error_before_m = float(np.linalg.norm(v_far_before - v_close_before))

    close_norm = float(np.linalg.norm(v_close_before))
    if close_norm > 1e-9:
        v_close_target = (v_close_before / close_norm * target_bottom_width_m).astype(np.float32)
        close_mid = 0.5 * (prism_bottom[blc_id] + prism_bottom[brc_id])
        blc_new = (close_mid - 0.5 * v_close_target).astype(np.float32)
        brc_new = (close_mid + 0.5 * v_close_target).astype(np.float32)
        prism_bottom[blc_id] = _project_to_plane(blc_new, n_top, d_bottom)
        prism_bottom[brc_id] = _project_to_plane(brc_new, n_top, d_bottom)

        v_close_after = (prism_bottom[brc_id] - prism_bottom[blc_id]).astype(np.float32)
        brf_parallel_final = (prism_bottom[blf_id] + v_close_after).astype(np.float32)
        if (brf_id in pose_raw) and (not bool(bottom_parallel_force_for_raw)):
            prism_bottom[brf_id] = ((1.0 - parallel_alpha_if_raw) * prism_bottom[brf_id] + parallel_alpha_if_raw * brf_parallel_final).astype(np.float32)
            prism_bottom[brf_id] = _project_to_plane(prism_bottom[brf_id], n_top, d_bottom)
            bottom_parallel_enforced = 2
        else:
            prism_bottom[brf_id] = _project_to_plane(brf_parallel_final, n_top, d_bottom)
            bottom_parallel_enforced = 1
    else:
        v_close_after = v_close_before

    v_far_after = (prism_bottom[brf_id] - prism_bottom[blf_id]).astype(np.float32)
    bottom_parallel_vector_error_after_m = float(np.linalg.norm(v_far_after - v_close_after))
    denom_parallel = float(np.linalg.norm(v_far_after) * np.linalg.norm(v_close_after))
    if denom_parallel > 1e-9:
        bottom_parallel_cosine_after = float(np.dot(v_far_after, v_close_after) / denom_parallel)

# Depth-based skeleton for visualization/export (replaces old synthetic prism skeleton)
skeleton_top = {}
for pid in required_top_ids:
    if pid in top_pts3d:
        skeleton_top[pid] = _project_to_plane(top_pts3d[pid].astype(np.float32), n_top, d_top)

skeleton_bottom = {}
n_bottom_skel = n_bottom_raw.astype(np.float32)
d_bottom_skel = float(d_bottom_raw)
if float(np.dot(n_bottom_skel, n_top)) < 0.0:
    n_bottom_skel = (-n_bottom_skel).astype(np.float32)
    d_bottom_skel = float(-d_bottom_skel)
for pid in required_bottom_ids:
    if pid in bottom_pts3d:
        skeleton_bottom[pid] = _project_to_plane(bottom_pts3d[pid].astype(np.float32), n_bottom_skel, d_bottom_skel)

# Fallback to previously computed geometry only for missing vertices
for pid in required_top_ids:
    if pid not in skeleton_top and pid in prism_top:
        skeleton_top[pid] = prism_top[pid].astype(np.float32)
for pid in required_bottom_ids:
    if pid not in skeleton_bottom and pid in prism_bottom:
        skeleton_bottom[pid] = prism_bottom[pid].astype(np.float32)

prism_top = skeleton_top
prism_bottom = skeleton_bottom
skeleton_source = "depth_control_points"

if blf_id in prism_bottom and brf_id in prism_bottom and blc_id in prism_bottom and brc_id in prism_bottom:
    v_close_skel = (prism_bottom[brc_id] - prism_bottom[blc_id]).astype(np.float32)
    if brf_id not in prism_bottom:
        prism_bottom[brf_id] = _project_to_plane((prism_bottom[blf_id] + v_close_skel).astype(np.float32), n_bottom_skel, d_bottom_skel)
    v_far_before = (prism_bottom[brf_id] - prism_bottom[blf_id]).astype(np.float32)
    bottom_parallel_vector_error_before_m = float(np.linalg.norm(v_far_before - v_close_skel))

    brf_parallel_depth = (prism_bottom[blf_id] + v_close_skel).astype(np.float32)
    prism_bottom[brf_id] = _project_to_plane(brf_parallel_depth, n_bottom_skel, d_bottom_skel)
    v_far_after = (prism_bottom[brf_id] - prism_bottom[blf_id]).astype(np.float32)
    bottom_parallel_vector_error_after_m = float(np.linalg.norm(v_far_after - v_close_skel))
    denom_skel = float(np.linalg.norm(v_far_after) * np.linalg.norm(v_close_skel))
    if denom_skel > 1e-9:
        bottom_parallel_cosine_after = float(np.dot(v_far_after, v_close_skel) / denom_skel)
    bottom_parallel_enforced = 1
    brf_parallel_mode = 3

signed_dist = top_signed_map + bucket_depth_proxy_m
signed_dist = signed_dist.astype(np.float32)
signed_dist[~np.isfinite(signed_dist)] = np.nan

valid_signed = np.isfinite(signed_dist)
mat_vals = signed_dist[np.logical_and(material_mask_for_volume, valid_signed)]
mat_heights = np.clip(mat_vals, 0.0, bucket_depth_proxy_m) if mat_vals.size else np.array([], dtype=np.float32)
pseudo_volume = float(np.sum(mat_heights)) if mat_heights.size else 0.0

valid_point_map_mask = np.all(np.isfinite(point_map_metric), axis=2)
bucket_recon_mask = np.logical_and(sampling_mask, valid_point_map_mask)
bucket_shell_mask_for_recon = np.logical_and(bucket_recon_mask, np.logical_not(material_mask_for_volume))
if int(bucket_shell_mask_for_recon.sum()) < 500:
    bucket_shell_mask_for_recon = bucket_recon_mask.copy()

ys_bucket, xs_bucket = np.where(bucket_shell_mask_for_recon)
bucket_pts3d = point_map_metric[ys_bucket, xs_bucket].astype(np.float32)
bucket_pts3d = bucket_pts3d[np.all(np.isfinite(bucket_pts3d), axis=1)]
if bucket_pts3d.shape[0] > 120000:
    rng_bucket_plot = np.random.default_rng(7)
    idx_bucket = rng_bucket_plot.choice(bucket_pts3d.shape[0], size=120000, replace=False)
    bucket_pts3d_plot = bucket_pts3d[idx_bucket]
else:
    bucket_pts3d_plot = bucket_pts3d

control_pts3d_depth = {}
for pid in required_top_ids:
    if pid in prism_top:
        control_pts3d_depth[pid] = prism_top[pid].astype(np.float32)
for pid in required_bottom_ids:
    if pid in prism_bottom:
        control_pts3d_depth[pid] = prism_bottom[pid].astype(np.float32)

ref_valid_mask = np.logical_and(reference_mask_for_capacity, valid_signed)
ref_area_valid = int(ref_valid_mask.sum())
pseudo_capacity = float(bucket_depth_proxy_m * ref_area_valid) if ref_area_valid > 0 else float("nan")
fill_percent_raw = float(100.0 * pseudo_volume / max(pseudo_capacity, 1e-9)) if np.isfinite(pseudo_capacity) and pseudo_capacity > 0 else float("nan")
fill_percent_clip_0_100 = float(np.clip(fill_percent_raw, 0.0, 100.0)) if np.isfinite(fill_percent_raw) else float("nan")

material_outside_ratio = float(np.mean((mat_vals < 0.0) | (mat_vals > bucket_depth_proxy_m))) if mat_vals.size else float("nan")

prism_width_far = float(np.linalg.norm(prism_top[trf_id] - prism_top[tlf_id])) if trf_id in prism_top and tlf_id in prism_top else float("nan")
prism_width_close = float(np.linalg.norm(prism_top[trc_id] - prism_top[tlc_id])) if trc_id in prism_top and tlc_id in prism_top else float("nan")
prism_bottom_width_far = float(np.linalg.norm(prism_bottom[bp.PAIR_TOP_TO_BOTTOM[trf_id]] - prism_bottom[bp.PAIR_TOP_TO_BOTTOM[tlf_id]])) if (bp.PAIR_TOP_TO_BOTTOM[trf_id] in prism_bottom and bp.PAIR_TOP_TO_BOTTOM[tlf_id] in prism_bottom) else float("nan")
prism_bottom_width_close = float(np.linalg.norm(prism_bottom[bp.PAIR_TOP_TO_BOTTOM[trc_id]] - prism_bottom[bp.PAIR_TOP_TO_BOTTOM[tlc_id]])) if (bp.PAIR_TOP_TO_BOTTOM[trc_id] in prism_bottom and bp.PAIR_TOP_TO_BOTTOM[tlc_id] in prism_bottom) else float("nan")
prism_height_mean = float(np.mean([np.linalg.norm(prism_bottom[bid] - prism_top[tid]) for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items() if tid in prism_top and bid in prism_bottom])) if prism_bottom else float("nan")

def _wall_to_top_angle_deg(plane):
    if plane is None:
        return float("nan")
    n_wall = plane[0].astype(np.float32)
    n_wall_norm = float(np.linalg.norm(n_wall))
    n_top_norm = float(np.linalg.norm(n_top))
    if n_wall_norm <= 1e-9 or n_top_norm <= 1e-9:
        return float("nan")
    cos_val = float(np.dot(n_wall / n_wall_norm, n_top / n_top_norm))
    cos_val = float(np.clip(abs(cos_val), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))

wall_left_angle_deg = _wall_to_top_angle_deg(wall_planes.get("left"))
wall_right_angle_deg = _wall_to_top_angle_deg(wall_planes.get("right"))
wall_far_angle_deg = _wall_to_top_angle_deg(wall_planes.get("far"))
wall_close_angle_deg = _wall_to_top_angle_deg(wall_planes.get("close"))
wall_planes_available = int(sum(1 for wp in wall_planes.values() if wp is not None))

step4_metrics_df = pd.DataFrame([
    {"metric": "target_bucket_width_m", "value": TARGET_BUCKET_WIDTH_M},
    {"metric": "skeleton_source", "value": skeleton_source},
    {"metric": "robust_kpt_window_px", "value": int(ROBUST_KPT_WINDOW_PX)},
    {"metric": "measured_top_width_raw_m", "value": width_mean_raw},
    {"metric": "scale_to_metric", "value": scale_to_metric},
    {"metric": "parallel_angle_top_vs_bottom_raw_deg", "value": parallel_angle_deg},
    {"metric": "bottom_plane_parallel_fit_rmse_m", "value": bottom_plane_rmse_m},
    {"metric": "material_top_signed_median", "value": material_top_median},
    {"metric": "pair_depth_median_m", "value": pair_depth_median_m},
    {"metric": "pair_depth_std_m", "value": pair_depth_std_m},
    {"metric": "pair_side_length_median_m", "value": pair_side_median_m},
    {"metric": "pair_side_length_std_m", "value": pair_side_std_m},
    {"metric": "depth_from_reference_q99_m", "value": depth_from_ref_q_m},
    {"metric": "depth_from_material_q98_m", "value": depth_from_mat_q_m},
    {"metric": "bottom_width_ratio_from_pose", "value": bottom_width_ratio},
    {"metric": "bottom_depth_ratio_from_pose", "value": bottom_depth_ratio},
    {"metric": "target_bottom_width_pose_m", "value": target_bottom_width_pose_m},
    {"metric": "target_bottom_width_m", "value": target_bottom_width_m},
    {"metric": "bottom_close_width_groundtruth_m", "value": close_width_groundtruth_m},
    {"metric": "bottom_close_rescaled", "value": bottom_close_rescaled},
    {"metric": "brf_parallel_mode", "value": brf_parallel_mode},
    {"metric": "parallel_alpha_if_raw", "value": parallel_alpha_if_raw},
    {"metric": "target_bottom_depth_m", "value": target_bottom_depth_m},
    {"metric": "wall_planes_available_count", "value": wall_planes_available},
    {"metric": "wall_left_points_px", "value": wall_point_counts.get("left", 0)},
    {"metric": "wall_right_points_px", "value": wall_point_counts.get("right", 0)},
    {"metric": "wall_far_points_px", "value": wall_point_counts.get("far", 0)},
    {"metric": "wall_close_points_px", "value": wall_point_counts.get("close", 0)},
    {"metric": "wall_left_angle_to_top_normal_deg", "value": wall_left_angle_deg},
    {"metric": "wall_right_angle_to_top_normal_deg", "value": wall_right_angle_deg},
    {"metric": "wall_far_angle_to_top_normal_deg", "value": wall_far_angle_deg},
    {"metric": "wall_close_angle_to_top_normal_deg", "value": wall_close_angle_deg},
    {"metric": "wall_intersections_found", "value": wall_intersections_found},
    {"metric": "wall_intersections_applied", "value": wall_intersections_applied},
    {"metric": "wall_intersection_blend_alpha", "value": wall_blend_alpha},
    {"metric": "bottom_parallel_enforced", "value": bottom_parallel_enforced},
    {"metric": "bottom_parallel_vector_error_before_m", "value": bottom_parallel_vector_error_before_m},
    {"metric": "bottom_parallel_vector_error_after_m", "value": bottom_parallel_vector_error_after_m},
    {"metric": "bottom_parallel_cosine_after", "value": bottom_parallel_cosine_after},
    {"metric": "bottom_parallel_force_for_raw", "value": bottom_parallel_force_for_raw},
    {"metric": "prism_width_far_m", "value": prism_width_far},
    {"metric": "prism_width_close_m", "value": prism_width_close},
    {"metric": "prism_bottom_width_far_m", "value": prism_bottom_width_far},
    {"metric": "prism_bottom_width_close_m", "value": prism_bottom_width_close},
    {"metric": "bucket_depth_proxy_m", "value": bucket_depth_proxy_m},
    {"metric": "prism_height_mean_m", "value": prism_height_mean},
    {"metric": "segmented_bucket_pixels", "value": int(segmented_bucket_mask.sum())},
    {"metric": "sampling_mask_pixels", "value": int(sampling_mask.sum())},
    {"metric": "bucket_recon_pixels", "value": int(bucket_recon_mask.sum())},
    {"metric": "bucket_shell_recon_pixels", "value": int(bucket_shell_mask_for_recon.sum())},
    {"metric": "bucket_pts3d_count", "value": int(bucket_pts3d.shape[0])},
    {"metric": "bucket_pts3d_plot_count", "value": int(bucket_pts3d_plot.shape[0])},
    {"metric": "control_points_depth_count", "value": int(len(control_pts3d_depth))},
    {"metric": "material_pixels_in_roi", "value": int(material_mask_for_volume.sum())},
    {"metric": "reference_area_valid_px", "value": ref_area_valid},
    {"metric": "material_outside_height_ratio", "value": material_outside_ratio},
    {"metric": "pseudo_volume_px_m", "value": pseudo_volume},
    {"metric": "pseudo_capacity_px_m", "value": pseudo_capacity},
    {"metric": "fill_percent_raw", "value": fill_percent_raw},
    {"metric": "fill_percent_clip_0_100", "value": fill_percent_clip_0_100},
])

prism_rows = []
for k, p in prism_top.items():
    prism_rows.append({"vertex": bp.KPT_NAMES.get(k, str(k)), "group": "top", "kpt_id": int(k), "x_m": float(p[0]), "y_m": float(p[1]), "z_m": float(p[2]), "source": skeleton_source})
for k, p in prism_bottom.items():
    prism_rows.append({"vertex": bp.KPT_NAMES.get(k, str(k)), "group": "bottom", "kpt_id": int(k), "x_m": float(p[0]), "y_m": float(p[1]), "z_m": float(p[2]), "source": skeleton_source})
step4_prism_df = pd.DataFrame(prism_rows)

display(step4_metrics_df.round(6))
display(step4_prism_df.round(6))

step4_metrics_df.to_csv(OUTPUT_DIR / f"{FRAME}_step4_metrics.csv", index=False)
step4_prism_df.to_csv(OUTPUT_DIR / f"{FRAME}_step4_prism_vertices.csv", index=False)
np.save(str(OUTPUT_DIR / f"{FRAME}_step4_signed_dist.npy"), signed_dist)
