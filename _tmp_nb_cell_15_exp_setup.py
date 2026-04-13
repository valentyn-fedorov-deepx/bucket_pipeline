# --- Additional experiment: transfer bottom geometry from empty bucket to full bucket frame ---
EXP_FRAME_FULL = "frame_0116"
CALIB_FRAME_EMPTY = FRAME
EXP_PREFIX = f"{EXP_FRAME_FULL}_transfer_from_{CALIB_FRAME_EMPTY}"

EXP_POSE_ROOT = Path(r"C:\Users\valik\Downloads\video-pose")
EXP_SEG_ROOT = Path(r"C:\Users\valik\Downloads\video-seg")
EXP_POSE_IMAGES_DIR = EXP_POSE_ROOT / "images" / "train" / "video-frames"
EXP_POSE_LABELS_DIR = EXP_POSE_ROOT / "labels" / "train" / "video-frames"
EXP_SEG_IMAGES_DIR = EXP_SEG_ROOT / "images" / "train" / "video-frames"
EXP_SEG_LABELS_DIR = EXP_SEG_ROOT / "labels" / "train" / "video-frames"

EXP_TARGET_BUCKET_WIDTH_M = float(globals().get("TARGET_BUCKET_WIDTH_M", 3.040))
EXP_DEFAULT_BUCKET_HEIGHT_M = float(globals().get("DEFAULT_BUCKET_HEIGHT_M", getattr(bp, "BUCKET_HEIGHT_M", 1.30)))
EXP_ROBUST_KPT_WINDOW_PX = int(globals().get("ROBUST_KPT_WINDOW_PX", 8))

exp_top_ids = list(bp.TOP_IDS)
exp_bottom_ids = list(bp.BOTTOM_IDS)
exp_tlf_id, exp_trf_id, exp_trc_id, exp_tlc_id = exp_top_ids
exp_blf_id = bp.PAIR_TOP_TO_BOTTOM[exp_tlf_id]
exp_brf_id = bp.PAIR_TOP_TO_BOTTOM[exp_trf_id]
exp_brc_id = bp.PAIR_TOP_TO_BOTTOM[exp_trc_id]
exp_blc_id = bp.PAIR_TOP_TO_BOTTOM[exp_tlc_id]

def exp_unit(v: np.ndarray):
    n = float(np.linalg.norm(v))
    if n <= 1e-9:
        return None
    return (v / n).astype(np.float32)

def exp_project_to_plane(p: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    dist = float(np.dot(p, n) + d)
    return (p - dist * n).astype(np.float32)

def exp_build_top_basis(top_pts: dict, bottom_pts: dict = None, prefer_n: np.ndarray = None):
    required = [exp_tlf_id, exp_trf_id, exp_trc_id, exp_tlc_id]
    if not all(pid in top_pts for pid in required):
        miss = [pid for pid in required if pid not in top_pts]
        raise RuntimeError(f"Top basis cannot be built, missing ids: {miss}")

    tl_far = top_pts[exp_tlf_id].astype(np.float32)
    tr_far = top_pts[exp_trf_id].astype(np.float32)
    tr_close = top_pts[exp_trc_id].astype(np.float32)
    tl_close = top_pts[exp_tlc_id].astype(np.float32)

    top_arr = np.array([tl_far, tr_far, tr_close, tl_close], dtype=np.float32)
    top_plane = bp.fit_plane(top_arr)
    if top_plane is None:
        raise RuntimeError("Failed to fit top plane in exp_build_top_basis")
    n_top = top_plane[0].astype(np.float32)
    n_top = exp_unit(n_top)
    if n_top is None:
        raise RuntimeError("Degenerate normal in exp_build_top_basis")

    center = ((tl_far + tr_far + tr_close + tl_close) / 4.0).astype(np.float32)

    u_axis = ((tr_far - tl_far) + (tr_close - tl_close)).astype(np.float32)
    u_axis = u_axis - np.dot(u_axis, n_top) * n_top
    u_axis = exp_unit(u_axis)
    if u_axis is None:
        raise RuntimeError("Degenerate width axis in exp_build_top_basis")

    v_axis = (((tl_close + tr_close) * 0.5) - ((tl_far + tr_far) * 0.5)).astype(np.float32)
    v_axis = v_axis - np.dot(v_axis, n_top) * n_top - np.dot(v_axis, u_axis) * u_axis
    v_axis = exp_unit(v_axis)
    if v_axis is None:
        v_axis = exp_unit(np.cross(n_top, u_axis).astype(np.float32))
    if v_axis is None:
        raise RuntimeError("Degenerate depth axis in exp_build_top_basis")

    n_axis = np.cross(u_axis, v_axis).astype(np.float32)
    n_axis = exp_unit(n_axis)
    if n_axis is None:
        raise RuntimeError("Degenerate normal axis in exp_build_top_basis")

    if bottom_pts is not None:
        deltas = []
        for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
            if tid in top_pts and bid in bottom_pts:
                deltas.append((bottom_pts[bid] - top_pts[tid]).astype(np.float32))
        if deltas:
            delta_mean = np.mean(np.stack(deltas, axis=0), axis=0)
            if float(np.dot(delta_mean, n_axis)) < 0.0:
                n_axis = (-n_axis).astype(np.float32)
    elif prefer_n is not None and float(np.dot(n_axis, prefer_n.astype(np.float32))) < 0.0:
        n_axis = (-n_axis).astype(np.float32)

    return center, u_axis, v_axis, n_axis

if "_robust_sample_pose_points3d" in globals():
    exp_sample_points3d = _robust_sample_pose_points3d
else:
    def exp_sample_points3d(point_map, pose_points, point_ids, width, height, window_radius=6, sample_mask=None):
        out = {}
        h_map, w_map = point_map.shape[:2]
        mask = sample_mask.astype(bool) if sample_mask is not None else None
        if mask is not None and mask.shape != (h_map, w_map):
            mask = None
        for pid in point_ids:
            if pid not in pose_points:
                continue
            px = bp.norm_to_px(pose_points[pid], width, height).astype(np.float32)
            x = float(px[0]); y = float(px[1])
            xi = int(round(x)); yi = int(round(y))
            x0 = max(0, xi - window_radius); x1 = min(width - 1, xi + window_radius)
            y0 = max(0, yi - window_radius); y1 = min(height - 1, yi + window_radius)
            patch = point_map[y0:y1 + 1, x0:x1 + 1]
            valid = np.all(np.isfinite(patch), axis=2)
            if mask is not None:
                valid = np.logical_and(valid, mask[y0:y1 + 1, x0:x1 + 1])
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
            norm_z = max(abs(z_med_ref), 1e-3)
            score = np.abs(z - z_med_ref) / norm_z + 0.05 * (dist2 / max(float(window_radius * window_radius), 1.0))
            best = int(np.argmin(score))
            if np.all(np.isfinite(pts[best])):
                out[pid] = pts[best].astype(np.float32)
        return out

exp_calib_vertices_path = OUTPUT_DIR / f"{CALIB_FRAME_EMPTY}_step4_prism_vertices.csv"
if not exp_calib_vertices_path.exists():
    raise FileNotFoundError(f"Calibration vertices not found: {exp_calib_vertices_path}")

exp_calib_df = pd.read_csv(exp_calib_vertices_path)
exp_name_to_id = {v: int(k) for k, v in getattr(bp, "KPT_NAMES", {}).items()}
exp_calib_top = {}
exp_calib_bottom = {}
for _, row in exp_calib_df.iterrows():
    if "kpt_id" in exp_calib_df.columns and pd.notna(row["kpt_id"]):
        pid = int(row["kpt_id"])
    else:
        pid = exp_name_to_id.get(str(row.get("vertex", "")))
    if pid is None:
        continue
    p = np.array([row["x_m"], row["y_m"], row["z_m"]], dtype=np.float32)
    group = str(row.get("group", "")).lower().strip()
    if group == "top":
        exp_calib_top[pid] = p
    elif group == "bottom":
        exp_calib_bottom[pid] = p

if not all(pid in exp_calib_top for pid in exp_top_ids):
    raise RuntimeError("Calibration top points are incomplete")
if not all(pid in exp_calib_bottom for pid in exp_bottom_ids):
    raise RuntimeError("Calibration bottom points are incomplete")

exp_calib_center, exp_calib_u, exp_calib_v, exp_calib_n = exp_build_top_basis(exp_calib_top, exp_calib_bottom, prefer_n=None)
exp_bottom_local_coords = {}
for _, bid in bp.PAIR_TOP_TO_BOTTOM.items():
    p = exp_calib_bottom[bid]
    delta = (p - exp_calib_center).astype(np.float32)
    exp_bottom_local_coords[bid] = np.array([
        float(np.dot(delta, exp_calib_u)),
        float(np.dot(delta, exp_calib_v)),
        float(np.dot(delta, exp_calib_n)),
    ], dtype=np.float32)

exp_image_path = bp.get_frame_image_path(EXP_FRAME_FULL, EXP_SEG_IMAGES_DIR, EXP_POSE_IMAGES_DIR)
exp_image_bgr = cv2.imread(str(exp_image_path), cv2.IMREAD_COLOR)
if exp_image_bgr is None:
    raise RuntimeError(f"Failed to read image: {exp_image_path}")
exp_h, exp_w = exp_image_bgr.shape[:2]
exp_pose_label_path = EXP_POSE_LABELS_DIR / f"{EXP_FRAME_FULL}.txt"
exp_seg_label_path = EXP_SEG_LABELS_DIR / f"{EXP_FRAME_FULL}.txt"
if not exp_pose_label_path.exists():
    raise FileNotFoundError(f"Pose label not found: {exp_pose_label_path}")
if not exp_seg_label_path.exists():
    raise FileNotFoundError(f"Seg label not found: {exp_seg_label_path}")
exp_pose_raw = bp.parse_pose_label_file(exp_pose_label_path)
exp_seg_raw = bp.parse_seg_label_file(exp_seg_label_path)

exp_material_poly = bp.choose_largest_polygon(exp_seg_raw.get(MATERIAL_CLASS, []))
exp_inner_poly = bp.choose_largest_polygon(exp_seg_raw.get(INNER_CLASS, []))
exp_outer_poly = bp.choose_largest_polygon(exp_seg_raw.get(OUTER_CLASS, []))

exp_material_mask = bp.rasterize_poly_mask(exp_material_poly, exp_w, exp_h) if exp_material_poly is not None else np.zeros((exp_h, exp_w), dtype=bool)
exp_inner_mask = bp.rasterize_poly_mask(exp_inner_poly, exp_w, exp_h) if exp_inner_poly is not None else np.zeros((exp_h, exp_w), dtype=bool)
exp_outer_mask = bp.rasterize_poly_mask(exp_outer_poly, exp_w, exp_h) if exp_outer_poly is not None else np.zeros((exp_h, exp_w), dtype=bool)
exp_bucket_mask = exp_material_mask | exp_inner_mask | exp_outer_mask

if "backend" not in globals():
    if "init_moge_backend_with_fallback" in globals():
        backend, backend_device = init_moge_backend_with_fallback()
    else:
        def exp_init_moge_backend_with_fallback():
            for device in ["cuda", "cpu"]:
                try:
                    be = bp.build_backend(argparse.Namespace(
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
                    return be, device
                except Exception:
                    continue
            raise RuntimeError("Failed to init MoGe backend on cuda and cpu")
        backend, backend_device = exp_init_moge_backend_with_fallback()

exp_point_map_raw, exp_depth_map_raw = backend.infer(EXP_FRAME_FULL, exp_image_bgr)
if exp_point_map_raw.shape[:2] != (exp_h, exp_w):
    exp_point_map_raw = cv2.resize(exp_point_map_raw, (exp_w, exp_h), interpolation=cv2.INTER_LINEAR)
if exp_depth_map_raw.shape[:2] != (exp_h, exp_w):
    exp_depth_map_raw = cv2.resize(exp_depth_map_raw, (exp_w, exp_h), interpolation=cv2.INTER_LINEAR)
exp_point_map_raw = exp_point_map_raw.astype(np.float32)
exp_depth_map_raw = exp_depth_map_raw.astype(np.float32)
exp_depth_z = exp_point_map_raw[..., 2].astype(np.float32)

exp_all_kpt_ids = sorted(bp.KPT_NAMES.keys()) if hasattr(bp, "KPT_NAMES") else sorted(set(bp.TOP_IDS + bp.BOTTOM_IDS))
exp_pose_for_analysis = {int(k): np.array(v, dtype=np.float32).copy() for k, v in exp_pose_raw.items()}
exp_missing_ids = [k for k in exp_all_kpt_ids if k not in exp_pose_for_analysis]
if exp_missing_ids:
    exp_cam_k = bp.build_camera_matrix(exp_w, exp_h, fov_deg=90.0, focal_scale=0.0)
    exp_inferred_all = bp.infer_missing_points(
        exp_pose_raw,
        width=exp_w,
        height=exp_h,
        camera_matrix=exp_cam_k,
        pnp_fov_deg=90.0,
        pnp_focal_scale=0.0,
    )
    for k in exp_missing_ids:
        if k in exp_inferred_all:
            exp_pose_for_analysis[k] = exp_inferred_all[k].astype(np.float32)

exp_bucket_hull_mask = bp.build_bucket_mask_from_points(
    points_norm=exp_pose_for_analysis,
    width=exp_w,
    height=exp_h,
    point_ids=bp.TOP_IDS + bp.BOTTOM_IDS,
    min_points=4,
)

exp_segmented_bucket_mask = None
if exp_bucket_mask is not None and exp_bucket_mask.any():
    exp_segmented_bucket_mask = exp_bucket_mask.astype(bool).copy()
if exp_inner_mask is not None and exp_inner_mask.any():
    exp_segmented_bucket_mask = exp_inner_mask.astype(bool).copy() if exp_segmented_bucket_mask is None else np.logical_or(exp_segmented_bucket_mask, exp_inner_mask.astype(bool))
if exp_material_mask is not None and exp_material_mask.any():
    exp_segmented_bucket_mask = exp_material_mask.astype(bool).copy() if exp_segmented_bucket_mask is None else np.logical_or(exp_segmented_bucket_mask, exp_material_mask.astype(bool))
if exp_segmented_bucket_mask is None:
    exp_segmented_bucket_mask = np.ones((exp_h, exp_w), dtype=bool)

exp_sampling_mask = exp_segmented_bucket_mask.copy()
if exp_bucket_hull_mask is not None:
    exp_sampling_mask = np.logical_and(exp_sampling_mask, exp_bucket_hull_mask.astype(bool))
exp_material_mask_for_volume = np.logical_and(exp_material_mask.astype(bool), exp_sampling_mask)
if exp_inner_mask is not None and exp_inner_mask.any():
    exp_reference_mask_for_capacity = np.logical_and(exp_inner_mask.astype(bool), exp_sampling_mask)
else:
    exp_reference_mask_for_capacity = exp_sampling_mask.copy()
if not np.any(exp_reference_mask_for_capacity):
    exp_reference_mask_for_capacity = exp_sampling_mask.copy()

exp_top_pts_scale = exp_sample_points3d(
    exp_point_map_raw,
    exp_pose_for_analysis,
    exp_top_ids,
    exp_w,
    exp_h,
    window_radius=EXP_ROBUST_KPT_WINDOW_PX,
    sample_mask=exp_sampling_mask,
)
if not all(pid in exp_top_pts_scale for pid in exp_top_ids):
    exp_top_pts_scale_nomask = exp_sample_points3d(
        exp_point_map_raw,
        exp_pose_for_analysis,
        exp_top_ids,
        exp_w,
        exp_h,
        window_radius=EXP_ROBUST_KPT_WINDOW_PX,
        sample_mask=None,
    )
    for pid in exp_top_ids:
        if pid not in exp_top_pts_scale and pid in exp_top_pts_scale_nomask:
            exp_top_pts_scale[pid] = exp_top_pts_scale_nomask[pid].astype(np.float32)
if not all(pid in exp_top_pts_scale for pid in exp_top_ids):
    raise RuntimeError("Cannot scale full-frame geometry: missing top points")

exp_width_far_raw = float(np.linalg.norm(exp_top_pts_scale[exp_trf_id] - exp_top_pts_scale[exp_tlf_id]))
exp_width_close_raw = float(np.linalg.norm(exp_top_pts_scale[exp_trc_id] - exp_top_pts_scale[exp_tlc_id]))
exp_width_mean_raw = 0.5 * (exp_width_far_raw + exp_width_close_raw)
if not np.isfinite(exp_width_mean_raw) or exp_width_mean_raw <= 1e-6:
    raise RuntimeError("Invalid full-frame top width for scaling")

exp_scale_to_metric = float(EXP_TARGET_BUCKET_WIDTH_M / exp_width_mean_raw)
exp_point_map_metric = exp_point_map_raw.astype(np.float32).copy() * exp_scale_to_metric
exp_depth_z_metric = exp_point_map_metric[..., 2].astype(np.float32)

exp_top_pts3d = exp_sample_points3d(
    exp_point_map_metric,
    exp_pose_for_analysis,
    exp_top_ids,
    exp_w,
    exp_h,
    window_radius=EXP_ROBUST_KPT_WINDOW_PX,
    sample_mask=exp_sampling_mask,
)
if not all(pid in exp_top_pts3d for pid in exp_top_ids):
    exp_top_pts3d_nomask = exp_sample_points3d(
        exp_point_map_metric,
        exp_pose_for_analysis,
        exp_top_ids,
        exp_w,
        exp_h,
        window_radius=EXP_ROBUST_KPT_WINDOW_PX,
        sample_mask=None,
    )
    for pid in exp_top_ids:
        if pid not in exp_top_pts3d and pid in exp_top_pts3d_nomask:
            exp_top_pts3d[pid] = exp_top_pts3d_nomask[pid].astype(np.float32)
exp_bottom_observed_pts3d = exp_sample_points3d(
    exp_point_map_metric,
    exp_pose_for_analysis,
    exp_bottom_ids,
    exp_w,
    exp_h,
    window_radius=EXP_ROBUST_KPT_WINDOW_PX,
    sample_mask=exp_sampling_mask,
)
if not all(pid in exp_top_pts3d for pid in exp_top_ids):
    raise RuntimeError("Missing top 3D points on full frame")

exp_center_full, exp_u_full, exp_v_full, exp_n_full = exp_build_top_basis(
    exp_top_pts3d,
    exp_bottom_observed_pts3d,
    prefer_n=exp_calib_n,
)

exp_bottom_pred = {}
for bid in exp_bottom_ids:
    if bid not in exp_bottom_local_coords:
        continue
    cu, cv, cw = exp_bottom_local_coords[bid]
    exp_bottom_pred[bid] = (exp_center_full + cu * exp_u_full + cv * exp_v_full + cw * exp_n_full).astype(np.float32)
if not all(pid in exp_bottom_pred for pid in exp_bottom_ids):
    raise RuntimeError("Predicted bottom points are incomplete after transfer from calibration")

exp_bottom_pred_initial = {k: v.copy() for k, v in exp_bottom_pred.items()}
exp_parallel_fix_applied = 0
if exp_blf_id in exp_bottom_pred and exp_blc_id in exp_bottom_pred and exp_brc_id in exp_bottom_pred:
    exp_v_close = (exp_bottom_pred[exp_brc_id] - exp_bottom_pred[exp_blc_id]).astype(np.float32)
    exp_bottom_pred[exp_brf_id] = (exp_bottom_pred[exp_blf_id] + exp_v_close).astype(np.float32)
    exp_parallel_fix_applied = 1

exp_bottom_arr_pred = np.array([exp_bottom_pred[pid] for pid in exp_bottom_ids if pid in exp_bottom_pred], dtype=np.float32)
exp_bottom_plane_pred = bp.fit_plane(exp_bottom_arr_pred) if exp_bottom_arr_pred.shape[0] >= 3 else None
if exp_bottom_plane_pred is None:
    exp_n_bottom_pred = exp_n_full.astype(np.float32)
    exp_d_bottom_pred = float(-np.mean(exp_bottom_arr_pred @ exp_n_bottom_pred))
else:
    exp_n_bottom_pred, exp_d_bottom_pred = exp_bottom_plane_pred
    exp_n_bottom_pred = exp_n_bottom_pred.astype(np.float32)
    if float(np.dot(exp_n_bottom_pred, exp_n_full)) < 0.0:
        exp_n_bottom_pred = (-exp_n_bottom_pred).astype(np.float32)
        exp_d_bottom_pred = float(-exp_d_bottom_pred)
for pid in list(exp_bottom_pred.keys()):
    exp_bottom_pred[pid] = exp_project_to_plane(exp_bottom_pred[pid], exp_n_bottom_pred, exp_d_bottom_pred)

exp_top_arr = np.array([exp_top_pts3d[pid] for pid in exp_top_ids], dtype=np.float32)
exp_top_plane = bp.fit_plane(exp_top_arr)
if exp_top_plane is None:
    raise RuntimeError("Failed to fit top plane on full frame")
exp_n_top, exp_d_top = exp_top_plane
exp_n_top = exp_n_top.astype(np.float32)
exp_top_signed_map = np.tensordot(exp_point_map_metric, exp_n_top, axes=([2], [0])) + exp_d_top
exp_material_orient_mask = np.logical_and(exp_material_mask_for_volume, np.isfinite(exp_top_signed_map))
exp_material_top_vals = exp_top_signed_map[exp_material_orient_mask]
exp_material_top_median = float(np.median(exp_material_top_vals)) if exp_material_top_vals.size else float("nan")
if np.isfinite(exp_material_top_median) and exp_material_top_median > 0.0:
    exp_n_top = (-exp_n_top).astype(np.float32)
    exp_d_top = float(-exp_d_top)
    exp_top_signed_map = -exp_top_signed_map
    exp_material_top_vals = -exp_material_top_vals
    exp_material_top_median = float(np.median(exp_material_top_vals)) if exp_material_top_vals.size else float("nan")

exp_pair_depths = []
for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
    if tid in exp_top_pts3d and bid in exp_bottom_pred:
        exp_depth_i = -float(np.dot(exp_bottom_pred[bid] - exp_top_pts3d[tid], exp_n_top))
        if np.isfinite(exp_depth_i):
            exp_pair_depths.append(exp_depth_i)
exp_pair_depths = np.array(exp_pair_depths, dtype=np.float32)
exp_pair_depths_pos = exp_pair_depths[exp_pair_depths > 1e-4]
if exp_pair_depths_pos.size:
    exp_bucket_depth_proxy_m = float(np.median(exp_pair_depths_pos))
else:
    exp_bucket_depth_proxy_m = float(EXP_DEFAULT_BUCKET_HEIGHT_M)
exp_bucket_depth_proxy_m = float(np.clip(exp_bucket_depth_proxy_m, 0.25 * EXP_DEFAULT_BUCKET_HEIGHT_M, 2.50 * EXP_DEFAULT_BUCKET_HEIGHT_M))

exp_skeleton_top = {pid: exp_project_to_plane(exp_top_pts3d[pid], exp_n_top, exp_d_top) for pid in exp_top_ids if pid in exp_top_pts3d}
exp_skeleton_bottom = {pid: exp_project_to_plane(exp_bottom_pred[pid], exp_n_bottom_pred, exp_d_bottom_pred) for pid in exp_bottom_ids if pid in exp_bottom_pred}
exp_skeleton_source = "transferred_bottom_from_empty_via_top_basis"

exp_bottom_parallel_vector_error_before_m = float("nan")
exp_bottom_parallel_vector_error_after_m = float("nan")
exp_bottom_parallel_cosine_after = float("nan")
if all(pid in exp_bottom_pred_initial for pid in [exp_blf_id, exp_brf_id, exp_blc_id, exp_brc_id]):
    exp_v_close_before = (exp_bottom_pred_initial[exp_brc_id] - exp_bottom_pred_initial[exp_blc_id]).astype(np.float32)
    exp_v_far_before = (exp_bottom_pred_initial[exp_brf_id] - exp_bottom_pred_initial[exp_blf_id]).astype(np.float32)
    exp_bottom_parallel_vector_error_before_m = float(np.linalg.norm(exp_v_far_before - exp_v_close_before))
if all(pid in exp_skeleton_bottom for pid in [exp_blf_id, exp_brf_id, exp_blc_id, exp_brc_id]):
    exp_v_close_after = (exp_skeleton_bottom[exp_brc_id] - exp_skeleton_bottom[exp_blc_id]).astype(np.float32)
    exp_v_far_after = (exp_skeleton_bottom[exp_brf_id] - exp_skeleton_bottom[exp_blf_id]).astype(np.float32)
    exp_bottom_parallel_vector_error_after_m = float(np.linalg.norm(exp_v_far_after - exp_v_close_after))
    exp_denom_after = float(np.linalg.norm(exp_v_far_after) * np.linalg.norm(exp_v_close_after))
    if exp_denom_after > 1e-9:
        exp_bottom_parallel_cosine_after = float(np.dot(exp_v_far_after, exp_v_close_after) / exp_denom_after)

exp_valid_xyz = np.all(np.isfinite(exp_point_map_metric), axis=2)
exp_bucket_recon_mask = np.logical_and(exp_sampling_mask, exp_valid_xyz)
exp_bucket_shell_recon_mask = np.logical_and(exp_bucket_recon_mask, np.logical_not(exp_material_mask_for_volume))
if int(exp_bucket_shell_recon_mask.sum()) < 500:
    exp_bucket_shell_recon_mask = exp_bucket_recon_mask.copy()

exp_ys_bucket, exp_xs_bucket = np.where(exp_bucket_shell_recon_mask)
exp_bucket_pts3d = exp_point_map_metric[exp_ys_bucket, exp_xs_bucket].astype(np.float32)
exp_bucket_pts3d = exp_bucket_pts3d[np.all(np.isfinite(exp_bucket_pts3d), axis=1)]
if exp_bucket_pts3d.shape[0] > 120000:
    exp_rng_bucket = np.random.default_rng(13)
    exp_idx_bucket = exp_rng_bucket.choice(exp_bucket_pts3d.shape[0], size=120000, replace=False)
    exp_bucket_pts3d_plot = exp_bucket_pts3d[exp_idx_bucket]
else:
    exp_bucket_pts3d_plot = exp_bucket_pts3d

exp_ys_mat, exp_xs_mat = np.where(np.logical_and(exp_material_mask_for_volume, np.isfinite(exp_top_signed_map)))
exp_material_pts3d = exp_point_map_metric[exp_ys_mat, exp_xs_mat].astype(np.float32)
exp_material_pts3d = exp_material_pts3d[np.all(np.isfinite(exp_material_pts3d), axis=1)]
if exp_material_pts3d.shape[0] > 50000:
    exp_idx_mat = np.linspace(0, exp_material_pts3d.shape[0] - 1, 50000).astype(np.int32)
    exp_material_pts3d_plot = exp_material_pts3d[exp_idx_mat]
else:
    exp_material_pts3d_plot = exp_material_pts3d

exp_control_pts3d_depth = {}
for pid in exp_top_ids:
    if pid in exp_skeleton_top:
        exp_control_pts3d_depth[pid] = exp_skeleton_top[pid].astype(np.float32)
for pid in exp_bottom_ids:
    if pid in exp_skeleton_bottom:
        exp_control_pts3d_depth[pid] = exp_skeleton_bottom[pid].astype(np.float32)

display(pd.DataFrame([
    {"metric": "calibration_frame", "value": CALIB_FRAME_EMPTY},
    {"metric": "experiment_frame", "value": EXP_FRAME_FULL},
    {"metric": "image_size", "value": f"{exp_w}x{exp_h}"},
    {"metric": "pose_raw_count", "value": int(len(exp_pose_raw))},
    {"metric": "missing_kpt_filled", "value": int(len([k for k in exp_pose_for_analysis if k not in exp_pose_raw]))},
    {"metric": "scale_to_metric", "value": float(exp_scale_to_metric)},
    {"metric": "parallel_fix_applied", "value": int(exp_parallel_fix_applied)},
    {"metric": "bucket_recon_points_plot", "value": int(exp_bucket_pts3d_plot.shape[0])},
    {"metric": "material_points_plot", "value": int(exp_material_pts3d_plot.shape[0])},
]))
