# --- Additional experiment: compute fill, export metrics and transferred skeleton ---
def exp_face_plane(face_pts: np.ndarray, interior_point: np.ndarray):
    n = np.cross(face_pts[1] - face_pts[0], face_pts[2] - face_pts[0]).astype(np.float32)
    n = exp_unit(n)
    if n is None:
        return None
    d = -float(np.dot(n, face_pts[0]))
    if float(np.dot(n, interior_point) + d) < 0.0:
        n = (-n).astype(np.float32)
        d = -d
    return n, float(d)

def exp_points_in_convex_polygon_2d(points_uv: np.ndarray, poly_uv: np.ndarray, eps: float = 1e-7):
    if points_uv.size == 0:
        return np.zeros((0,), dtype=bool)
    edges = np.roll(poly_uv, -1, axis=0) - poly_uv
    rel = points_uv[:, None, :] - poly_uv[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    area2 = float(np.dot(poly_uv[:, 0], np.roll(poly_uv[:, 1], -1)) - np.dot(poly_uv[:, 1], np.roll(poly_uv[:, 0], -1)))
    if area2 >= 0.0:
        return np.all(cross >= -eps, axis=1)
    return np.all(cross <= eps, axis=1)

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

exp_ys_mat, exp_xs_mat = np.where(np.logical_and(exp_material_mask_for_volume, exp_valid_xyz))
exp_material_pts3d = exp_point_map_metric[exp_ys_mat, exp_xs_mat].astype(np.float32)
exp_material_pts3d = exp_material_pts3d[np.all(np.isfinite(exp_material_pts3d), axis=1)]
if exp_material_pts3d.shape[0] > 50000:
    exp_idx_mat = np.linspace(0, exp_material_pts3d.shape[0] - 1, 50000).astype(np.int32)
    exp_material_pts3d_plot = exp_material_pts3d[exp_idx_mat]
else:
    exp_material_pts3d_plot = exp_material_pts3d

exp_pair_depth_median_m = float(np.median(exp_pair_depths_pos)) if exp_pair_depths_pos.size else float("nan")
exp_pair_depth_std_m = float(np.std(exp_pair_depths_pos)) if exp_pair_depths_pos.size else float("nan")

exp_top_quad = np.array([
    exp_skeleton_top[exp_tlf_id],
    exp_skeleton_top[exp_trf_id],
    exp_skeleton_top[exp_trc_id],
    exp_skeleton_top[exp_tlc_id],
], dtype=np.float32)
exp_bottom_quad = np.array([
    exp_skeleton_bottom[exp_blf_id],
    exp_skeleton_bottom[exp_brf_id],
    exp_skeleton_bottom[exp_brc_id],
    exp_skeleton_bottom[exp_blc_id],
], dtype=np.float32)
exp_bucket_vertices = np.vstack([exp_top_quad, exp_bottom_quad]).astype(np.float32)
exp_bucket_center = np.mean(exp_bucket_vertices, axis=0).astype(np.float32)

exp_faces = {
    "top": np.array([exp_skeleton_top[exp_tlf_id], exp_skeleton_top[exp_trf_id], exp_skeleton_top[exp_trc_id], exp_skeleton_top[exp_tlc_id]], dtype=np.float32),
    "bottom": np.array([exp_skeleton_bottom[exp_blf_id], exp_skeleton_bottom[exp_brf_id], exp_skeleton_bottom[exp_brc_id], exp_skeleton_bottom[exp_blc_id]], dtype=np.float32),
    "far": np.array([exp_skeleton_top[exp_tlf_id], exp_skeleton_top[exp_trf_id], exp_skeleton_bottom[exp_brf_id], exp_skeleton_bottom[exp_blf_id]], dtype=np.float32),
    "right": np.array([exp_skeleton_top[exp_trf_id], exp_skeleton_top[exp_trc_id], exp_skeleton_bottom[exp_brc_id], exp_skeleton_bottom[exp_brf_id]], dtype=np.float32),
    "close": np.array([exp_skeleton_top[exp_trc_id], exp_skeleton_top[exp_tlc_id], exp_skeleton_bottom[exp_blc_id], exp_skeleton_bottom[exp_brc_id]], dtype=np.float32),
    "left": np.array([exp_skeleton_top[exp_tlc_id], exp_skeleton_top[exp_tlf_id], exp_skeleton_bottom[exp_blf_id], exp_skeleton_bottom[exp_blc_id]], dtype=np.float32),
}
exp_plane_names = []
exp_plane_normals = []
exp_plane_ds = []
for exp_name, exp_face_pts in exp_faces.items():
    exp_plane = exp_face_plane(exp_face_pts, exp_bucket_center)
    if exp_plane is None:
        continue
    exp_n_i, exp_d_i = exp_plane
    exp_plane_names.append(exp_name)
    exp_plane_normals.append(exp_n_i.astype(np.float32))
    exp_plane_ds.append(float(exp_d_i))
if len(exp_plane_normals) < 5:
    raise RuntimeError("Failed to build enough bucket boundary planes from transferred skeleton")
exp_plane_normals = np.stack(exp_plane_normals, axis=0).astype(np.float32)
exp_plane_ds = np.array(exp_plane_ds, dtype=np.float32)

exp_n_bottom = exp_n_bottom_pred.astype(np.float32)
exp_n_bottom_norm = float(np.linalg.norm(exp_n_bottom))
if exp_n_bottom_norm <= 1e-9:
    raise RuntimeError("Degenerate bottom normal in transfer experiment")
exp_n_bottom = (exp_n_bottom / exp_n_bottom_norm).astype(np.float32)
exp_d_bottom = float(exp_d_bottom_pred / exp_n_bottom_norm)

exp_top_minus_bottom = []
for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
    if tid in exp_skeleton_top and bid in exp_skeleton_bottom:
        exp_top_minus_bottom.append((exp_skeleton_top[tid] - exp_skeleton_bottom[bid]).astype(np.float32))
if exp_top_minus_bottom:
    exp_top_minus_bottom_mean = np.mean(np.stack(exp_top_minus_bottom, axis=0), axis=0).astype(np.float32)
else:
    exp_top_minus_bottom_mean = (np.mean(exp_top_quad, axis=0) - np.mean(exp_bottom_quad, axis=0)).astype(np.float32)
if float(np.dot(exp_n_bottom, exp_top_minus_bottom_mean)) < 0.0:
    exp_n_bottom = (-exp_n_bottom).astype(np.float32)
    exp_d_bottom = -exp_d_bottom
exp_n_fill = np.array([0.0, 0.0, 1.0], dtype=np.float32)
if float(np.dot(exp_n_fill, exp_top_minus_bottom_mean)) < 0.0:
    exp_n_fill = (-exp_n_fill).astype(np.float32)

exp_bottom_center = exp_bucket_center.astype(np.float32).copy()
exp_u_bottom = np.array([1.0, 0.0, 0.0], dtype=np.float32)
exp_v_bottom = np.array([0.0, 1.0, 0.0], dtype=np.float32)
if float(np.dot(np.cross(exp_u_bottom, exp_v_bottom), exp_n_fill)) < 0.0:
    exp_v_bottom = (-exp_v_bottom).astype(np.float32)

def exp_world_to_bottom_uv(points_xyz: np.ndarray):
    dlt = points_xyz - exp_bottom_center[None, :]
    return np.stack([dlt @ exp_u_bottom, dlt @ exp_v_bottom], axis=1).astype(np.float32)

exp_bottom_uv_poly = exp_world_to_bottom_uv(exp_bottom_quad)
exp_bottom_area_m2 = float(
    0.5 * np.linalg.norm(np.cross(exp_bottom_quad[1] - exp_bottom_quad[0], exp_bottom_quad[2] - exp_bottom_quad[0]))
    + 0.5 * np.linalg.norm(np.cross(exp_bottom_quad[3] - exp_bottom_quad[0], exp_bottom_quad[2] - exp_bottom_quad[0]))
)
if not np.isfinite(exp_bottom_area_m2) or exp_bottom_area_m2 <= 1e-9:
    raise RuntimeError("Invalid bottom polygon area for fill integration")
exp_bucket_uv_vertices = exp_world_to_bottom_uv(exp_bucket_vertices)
if exp_bucket_uv_vertices.shape[0] < 3:
    raise RuntimeError("Not enough projected vertices for ray integration domain")
exp_bucket_uv_hull = cv2.convexHull(exp_bucket_uv_vertices.reshape(-1, 1, 2).astype(np.float32))
exp_bucket_uv_poly = exp_bucket_uv_hull.reshape(-1, 2).astype(np.float32)
exp_bucket_proj_area2 = float(np.dot(exp_bucket_uv_poly[:, 0], np.roll(exp_bucket_uv_poly[:, 1], -1)) - np.dot(exp_bucket_uv_poly[:, 1], np.roll(exp_bucket_uv_poly[:, 0], -1)))
exp_bucket_projection_area_m2 = 0.5 * abs(exp_bucket_proj_area2)
if not np.isfinite(exp_bucket_projection_area_m2) or exp_bucket_projection_area_m2 <= 1e-9:
    raise RuntimeError("Invalid projected bucket area for ray integration")

exp_mat_inside_poly_mask = np.zeros((exp_material_pts3d.shape[0],), dtype=bool)
if exp_material_pts3d.shape[0]:
    exp_plane_vals_mat = exp_material_pts3d @ exp_plane_normals.T + exp_plane_ds[None, :]
    exp_mat_inside_poly_mask = np.all(exp_plane_vals_mat >= -0.03, axis=1)
exp_material_inside_planes_ratio = float(np.mean(exp_mat_inside_poly_mask)) if exp_material_pts3d.shape[0] else float("nan")

if exp_material_pts3d.shape[0]:
    exp_mat_uv_all = exp_world_to_bottom_uv(exp_material_pts3d)
    exp_mat_t_all = ((exp_material_pts3d - exp_bottom_center[None, :]) @ exp_n_fill).astype(np.float32)
else:
    exp_mat_uv_all = np.zeros((0, 2), dtype=np.float32)
    exp_mat_t_all = np.zeros((0,), dtype=np.float32)

exp_u_min = float(np.min(exp_bucket_uv_poly[:, 0]))
exp_u_max = float(np.max(exp_bucket_uv_poly[:, 0]))
exp_v_min = float(np.min(exp_bucket_uv_poly[:, 1]))
exp_v_max = float(np.max(exp_bucket_uv_poly[:, 1]))

exp_target_cells = int(np.clip(exp_bucket_projection_area_m2 / (0.03 ** 2), 2500, 90000))
exp_grid_cell_m = float(np.sqrt(exp_bucket_projection_area_m2 / max(exp_target_cells, 1)))
exp_grid_cell_m = float(np.clip(exp_grid_cell_m, 0.012, 0.060))
exp_nx = int(max(8, np.ceil((exp_u_max - exp_u_min) / max(exp_grid_cell_m, 1e-6))))
exp_ny = int(max(8, np.ceil((exp_v_max - exp_v_min) / max(exp_grid_cell_m, 1e-6))))
exp_du = float((exp_u_max - exp_u_min) / max(exp_nx, 1))
exp_dv = float((exp_v_max - exp_v_min) / max(exp_ny, 1))
exp_cell_area_m2 = float(exp_du * exp_dv)

exp_u_centers = (exp_u_min + (np.arange(exp_nx, dtype=np.float32) + 0.5) * exp_du).astype(np.float32)
exp_v_centers = (exp_v_min + (np.arange(exp_ny, dtype=np.float32) + 0.5) * exp_dv).astype(np.float32)
exp_uu, exp_vv = np.meshgrid(exp_u_centers, exp_v_centers, indexing="xy")
exp_grid_uv = np.stack([exp_uu.ravel(), exp_vv.ravel()], axis=1).astype(np.float32)
exp_inside_bucket_flat = exp_points_in_convex_polygon_2d(exp_grid_uv, exp_bucket_uv_poly, eps=1e-6)
exp_inside_bucket_mask = exp_inside_bucket_flat.reshape(exp_ny, exp_nx)
exp_interval_lower_flat = np.full((exp_nx * exp_ny,), np.nan, dtype=np.float32)
exp_interval_upper_flat = np.full((exp_nx * exp_ny,), np.nan, dtype=np.float32)

exp_capacity_flat = np.full((exp_nx * exp_ny,), np.nan, dtype=np.float32)
if int(exp_inside_bucket_flat.sum()) > 0:
    exp_grid_uv_inside = exp_grid_uv[exp_inside_bucket_flat]
    exp_p0_inside = (exp_bottom_center[None, :] + exp_grid_uv_inside[:, 0:1] * exp_u_bottom[None, :] + exp_grid_uv_inside[:, 1:2] * exp_v_bottom[None, :]).astype(np.float32)
    exp_a = exp_p0_inside @ exp_plane_normals.T + exp_plane_ds[None, :]
    exp_b = (exp_plane_normals @ exp_n_fill).astype(np.float32)
    exp_lower = np.full((exp_p0_inside.shape[0],), -np.inf, dtype=np.float32)
    exp_upper = np.full((exp_p0_inside.shape[0],), np.inf, dtype=np.float32)
    exp_ok = np.ones((exp_p0_inside.shape[0],), dtype=bool)
    eps_dir = 1e-7
    for j in range(exp_plane_normals.shape[0]):
        bj = float(exp_b[j])
        aj = exp_a[:, j]
        if bj < -eps_dir:
            exp_upper = np.minimum(exp_upper, aj / (-bj))
        elif bj > eps_dir:
            exp_lower = np.maximum(exp_lower, -aj / bj)
        else:
            exp_ok[aj < -1e-4] = False
    exp_valid_cap = np.logical_and.reduce([
        exp_ok,
        np.isfinite(exp_lower),
        np.isfinite(exp_upper),
        exp_upper > exp_lower + 1e-4,
    ])
    exp_cap_inside = np.full((exp_p0_inside.shape[0],), np.nan, dtype=np.float32)
    exp_low_inside = np.full((exp_p0_inside.shape[0],), np.nan, dtype=np.float32)
    exp_up_inside = np.full((exp_p0_inside.shape[0],), np.nan, dtype=np.float32)
    exp_cap_inside[exp_valid_cap] = (exp_upper[exp_valid_cap] - exp_lower[exp_valid_cap]).astype(np.float32)
    exp_low_inside[exp_valid_cap] = exp_lower[exp_valid_cap].astype(np.float32)
    exp_up_inside[exp_valid_cap] = exp_upper[exp_valid_cap].astype(np.float32)
    exp_capacity_flat[exp_inside_bucket_flat] = exp_cap_inside
    exp_interval_lower_flat[exp_inside_bucket_flat] = exp_low_inside
    exp_interval_upper_flat[exp_inside_bucket_flat] = exp_up_inside

exp_height_flat = np.zeros((exp_nx * exp_ny,), dtype=np.float32)
exp_tmax_flat = np.full((exp_nx * exp_ny,), -np.inf, dtype=np.float32)
exp_points_used_for_fill = 0
if exp_mat_uv_all.shape[0]:
    exp_ui = np.floor((exp_mat_uv_all[:, 0] - exp_u_min) / max(exp_du, 1e-9)).astype(np.int32)
    exp_vi = np.floor((exp_mat_uv_all[:, 1] - exp_v_min) / max(exp_dv, 1e-9)).astype(np.int32)
    exp_in_grid = np.logical_and.reduce([exp_ui >= 0, exp_ui < exp_nx, exp_vi >= 0, exp_vi < exp_ny])
    exp_ui = exp_ui[exp_in_grid]
    exp_vi = exp_vi[exp_in_grid]
    exp_t_pts = exp_mat_t_all[exp_in_grid].astype(np.float32)
    exp_flat_idx = (exp_vi * exp_nx + exp_ui).astype(np.int64)
    exp_cell_inside = exp_inside_bucket_flat[exp_flat_idx]
    exp_flat_idx = exp_flat_idx[exp_cell_inside]
    exp_t_pts = exp_t_pts[exp_cell_inside]
    if exp_flat_idx.size:
        exp_cap_at_pts = exp_capacity_flat[exp_flat_idx]
        exp_low_at_pts = exp_interval_lower_flat[exp_flat_idx]
        exp_up_at_pts = exp_interval_upper_flat[exp_flat_idx]
        exp_pts_in_valid_cols = np.logical_and.reduce([
            np.isfinite(exp_cap_at_pts),
            exp_cap_at_pts > 0.0,
            np.isfinite(exp_low_at_pts),
            np.isfinite(exp_up_at_pts),
        ])
        exp_flat_idx = exp_flat_idx[exp_pts_in_valid_cols]
        exp_t_pts = exp_t_pts[exp_pts_in_valid_cols]
        exp_low_at_pts = exp_low_at_pts[exp_pts_in_valid_cols]
        exp_up_at_pts = exp_up_at_pts[exp_pts_in_valid_cols]
        exp_t_pts = np.minimum(exp_t_pts, exp_up_at_pts).astype(np.float32)
        exp_points_used_for_fill = int(np.sum(exp_t_pts > (exp_low_at_pts + 1e-4)))
        np.maximum.at(exp_tmax_flat, exp_flat_idx, exp_t_pts)
exp_material_outside_ratio = float(1.0 - (exp_points_used_for_fill / max(int(exp_material_pts3d.shape[0]), 1)))

exp_capacity_valid = np.logical_and(np.isfinite(exp_capacity_flat), exp_capacity_flat > 0.0)
if int(exp_capacity_valid.sum()) > 0:
    exp_low_valid = exp_interval_lower_flat[exp_capacity_valid]
    exp_up_valid = exp_interval_upper_flat[exp_capacity_valid]
    exp_tmax_valid = exp_tmax_flat[exp_capacity_valid]
    exp_t_clip_valid = np.minimum(exp_tmax_valid, exp_up_valid)
    exp_t_clip_valid = np.maximum(exp_t_clip_valid, exp_low_valid)
    exp_fill_len_valid = np.where(
        np.isfinite(exp_tmax_valid),
        np.maximum(exp_t_clip_valid - exp_low_valid, 0.0),
        0.0,
    ).astype(np.float32)
    exp_height_flat[exp_capacity_valid] = exp_fill_len_valid

exp_column_hole_fill_applied = 0
exp_column_hole_fill_count = 0
exp_column_hole_fill_ratio_ref = float("nan")
exp_inside_material_proj = np.zeros((exp_grid_uv.shape[0],), dtype=bool)
if int(exp_capacity_valid.sum()) > 0 and exp_mat_uv_all.shape[0] >= 20:
    exp_mat_uv_hull = cv2.convexHull(exp_mat_uv_all.reshape(-1, 1, 2).astype(np.float32)).reshape(-1, 2).astype(np.float32)
    if exp_mat_uv_hull.shape[0] >= 3:
        exp_inside_material_proj = exp_points_in_convex_polygon_2d(exp_grid_uv, exp_mat_uv_hull, eps=1e-6)
        exp_obs_cols = np.logical_and(exp_capacity_valid, exp_height_flat > 1e-6)
        exp_obs_in_mat = np.logical_and(exp_obs_cols, exp_inside_material_proj)
        exp_missing_in_mat = np.logical_and.reduce([
            exp_capacity_valid,
            exp_inside_material_proj,
            np.logical_not(exp_obs_cols),
        ])
        if int(exp_missing_in_mat.sum()) > 0 and int(exp_obs_in_mat.sum()) >= 20:
            exp_obs_ratio = (exp_height_flat[exp_obs_in_mat] / np.maximum(exp_capacity_flat[exp_obs_in_mat], 1e-9)).astype(np.float32)
            exp_obs_ratio = exp_obs_ratio[np.isfinite(exp_obs_ratio)]
            if exp_obs_ratio.size:
                exp_ratio_ref = float(np.clip(np.percentile(exp_obs_ratio, 80), 0.0, 1.0))
                exp_height_flat[exp_missing_in_mat] = (exp_ratio_ref * exp_capacity_flat[exp_missing_in_mat]).astype(np.float32)
                exp_tmax_flat[exp_missing_in_mat] = (exp_interval_lower_flat[exp_missing_in_mat] + exp_height_flat[exp_missing_in_mat]).astype(np.float32)
                exp_column_hole_fill_applied = 1
                exp_column_hole_fill_count = int(exp_missing_in_mat.sum())
                exp_column_hole_fill_ratio_ref = exp_ratio_ref

exp_surface_floor_applied = 0
exp_surface_floor_count = 0
exp_surface_floor_ratio = float("nan")
exp_surface_floor_trigger = 0
exp_mat_cols = np.logical_and(exp_capacity_valid, exp_inside_material_proj)
if int(exp_mat_cols.sum()) >= 100:
    exp_mat_ratio = (exp_height_flat[exp_mat_cols] / np.maximum(exp_capacity_flat[exp_mat_cols], 1e-9)).astype(np.float32)
    exp_mat_ratio = exp_mat_ratio[np.isfinite(exp_mat_ratio)]
    if exp_mat_ratio.size:
        exp_med_ratio = float(np.percentile(exp_mat_ratio, 50))
        exp_hi_cov = float(np.mean(exp_mat_ratio > 0.70))
        if exp_med_ratio >= 0.82 and exp_hi_cov >= 0.80:
            exp_surface_floor_trigger = 1
            exp_floor_ratio = float(np.clip(np.percentile(exp_mat_ratio, 85), 0.0, 1.0))
            exp_h_before = exp_height_flat[exp_mat_cols].copy()
            exp_h_floor = (exp_floor_ratio * exp_capacity_flat[exp_mat_cols]).astype(np.float32)
            exp_h_after = np.maximum(exp_h_before, exp_h_floor).astype(np.float32)
            exp_height_flat[exp_mat_cols] = exp_h_after
            exp_tmax_flat[exp_mat_cols] = np.maximum(
                exp_tmax_flat[exp_mat_cols],
                exp_interval_lower_flat[exp_mat_cols] + exp_h_after,
            ).astype(np.float32)
            exp_surface_floor_applied = 1
            exp_surface_floor_count = int(np.sum(exp_h_after > (exp_h_before + 1e-6)))
            exp_surface_floor_ratio = exp_floor_ratio

exp_capacity_volume = float(np.sum(exp_capacity_flat[exp_capacity_valid]) * exp_cell_area_m2) if int(exp_capacity_valid.sum()) > 0 else float("nan")
exp_fill_volume = float(np.sum(exp_height_flat[exp_capacity_valid]) * exp_cell_area_m2) if int(exp_capacity_valid.sum()) > 0 else float("nan")
exp_fill_percent_raw = float(100.0 * exp_fill_volume / max(exp_capacity_volume, 1e-9)) if np.isfinite(exp_capacity_volume) and exp_capacity_volume > 0.0 else float("nan")
exp_fill_percent_clip_0_100 = float(np.clip(exp_fill_percent_raw, 0.0, 100.0)) if np.isfinite(exp_fill_percent_raw) else float("nan")
exp_columns_with_material = int(np.sum(np.logical_and(exp_capacity_valid, exp_height_flat > 1e-6)))
exp_base_coverage_ratio = float(exp_columns_with_material / max(int(np.sum(exp_capacity_valid)), 1))

exp_height_map_full = np.tensordot(exp_point_map_metric, exp_n_bottom, axes=([2], [0])) + exp_d_bottom
exp_signed_dist = exp_height_map_full.astype(np.float32)
exp_signed_dist[~exp_valid_xyz] = np.nan

exp_ref_area_valid = int(np.sum(exp_capacity_valid))
exp_pseudo_volume = float(exp_fill_volume) if np.isfinite(exp_fill_volume) else float("nan")
exp_pseudo_capacity = float(exp_capacity_volume) if np.isfinite(exp_capacity_volume) else float("nan")

exp_width_far_top = float(np.linalg.norm(exp_skeleton_top[exp_trf_id] - exp_skeleton_top[exp_tlf_id])) if (exp_trf_id in exp_skeleton_top and exp_tlf_id in exp_skeleton_top) else float("nan")
exp_width_close_top = float(np.linalg.norm(exp_skeleton_top[exp_trc_id] - exp_skeleton_top[exp_tlc_id])) if (exp_trc_id in exp_skeleton_top and exp_tlc_id in exp_skeleton_top) else float("nan")
exp_width_far_bottom = float(np.linalg.norm(exp_skeleton_bottom[exp_brf_id] - exp_skeleton_bottom[exp_blf_id])) if (exp_brf_id in exp_skeleton_bottom and exp_blf_id in exp_skeleton_bottom) else float("nan")
exp_width_close_bottom = float(np.linalg.norm(exp_skeleton_bottom[exp_brc_id] - exp_skeleton_bottom[exp_blc_id])) if (exp_brc_id in exp_skeleton_bottom and exp_blc_id in exp_skeleton_bottom) else float("nan")

exp_height_mean = float(np.mean([
    np.linalg.norm(exp_skeleton_bottom[bid] - exp_skeleton_top[tid])
    for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items()
    if tid in exp_skeleton_top and bid in exp_skeleton_bottom
])) if exp_skeleton_bottom else float("nan")

exp_metrics_df = pd.DataFrame([
    {"metric": "calibration_frame", "value": CALIB_FRAME_EMPTY},
    {"metric": "experiment_frame", "value": EXP_FRAME_FULL},
    {"metric": "skeleton_source", "value": exp_skeleton_source},
    {"metric": "fill_method", "value": "ray_cast_along_z_axis_polyhedron_intervals"},
    {"metric": "target_bucket_width_m", "value": EXP_TARGET_BUCKET_WIDTH_M},
    {"metric": "scale_to_metric", "value": exp_scale_to_metric},
    {"metric": "pair_depth_median_m", "value": exp_pair_depth_median_m},
    {"metric": "pair_depth_std_m", "value": exp_pair_depth_std_m},
    {"metric": "bucket_depth_proxy_m", "value": exp_bucket_depth_proxy_m},
    {"metric": "parallel_fix_applied", "value": int(exp_parallel_fix_applied)},
    {"metric": "bottom_parallel_vector_error_before_m", "value": exp_bottom_parallel_vector_error_before_m},
    {"metric": "bottom_parallel_vector_error_after_m", "value": exp_bottom_parallel_vector_error_after_m},
    {"metric": "bottom_parallel_cosine_after", "value": exp_bottom_parallel_cosine_after},
    {"metric": "top_width_far_m", "value": exp_width_far_top},
    {"metric": "top_width_close_m", "value": exp_width_close_top},
    {"metric": "bottom_width_far_m", "value": exp_width_far_bottom},
    {"metric": "bottom_width_close_m", "value": exp_width_close_bottom},
    {"metric": "height_mean_m", "value": exp_height_mean},
    {"metric": "bucket_bottom_area_m2", "value": exp_bottom_area_m2},
    {"metric": "bucket_projection_area_m2", "value": exp_bucket_projection_area_m2},
    {"metric": "integration_cell_m", "value": exp_grid_cell_m},
    {"metric": "integration_grid_nx", "value": int(exp_nx)},
    {"metric": "integration_grid_ny", "value": int(exp_ny)},
    {"metric": "integration_columns_valid", "value": int(np.sum(exp_capacity_valid))},
    {"metric": "integration_columns_with_material", "value": int(exp_columns_with_material)},
    {"metric": "integration_base_coverage_ratio", "value": exp_base_coverage_ratio},
    {"metric": "column_hole_fill_applied", "value": int(exp_column_hole_fill_applied)},
    {"metric": "column_hole_fill_count", "value": int(exp_column_hole_fill_count)},
    {"metric": "column_hole_fill_ratio_ref", "value": exp_column_hole_fill_ratio_ref},
    {"metric": "surface_floor_trigger", "value": int(exp_surface_floor_trigger)},
    {"metric": "surface_floor_applied", "value": int(exp_surface_floor_applied)},
    {"metric": "surface_floor_count", "value": int(exp_surface_floor_count)},
    {"metric": "surface_floor_ratio", "value": exp_surface_floor_ratio},
    {"metric": "bucket_recon_points_plot", "value": int(exp_bucket_pts3d_plot.shape[0])},
    {"metric": "material_points_plot", "value": int(exp_material_pts3d_plot.shape[0])},
    {"metric": "material_pixels_in_roi", "value": int(exp_material_mask_for_volume.sum())},
    {"metric": "reference_area_valid_px", "value": int(exp_ref_area_valid)},
    {"metric": "material_inside_planes_ratio", "value": exp_material_inside_planes_ratio},
    {"metric": "material_outside_height_ratio", "value": exp_material_outside_ratio},
    {"metric": "pseudo_volume_px_m", "value": exp_pseudo_volume},
    {"metric": "pseudo_capacity_px_m", "value": exp_pseudo_capacity},
    {"metric": "fill_percent_raw", "value": exp_fill_percent_raw},
    {"metric": "fill_percent_clip_0_100", "value": exp_fill_percent_clip_0_100},
])

exp_vertices_rows = []
for pid in exp_top_ids:
    if pid in exp_skeleton_top:
        p = exp_skeleton_top[pid]
        exp_vertices_rows.append({
            "vertex": bp.KPT_NAMES.get(pid, str(pid)),
            "group": "top",
            "kpt_id": int(pid),
            "x_m": float(p[0]),
            "y_m": float(p[1]),
            "z_m": float(p[2]),
            "source": exp_skeleton_source,
        })
for pid in exp_bottom_ids:
    if pid in exp_skeleton_bottom:
        p = exp_skeleton_bottom[pid]
        exp_vertices_rows.append({
            "vertex": bp.KPT_NAMES.get(pid, str(pid)),
            "group": "bottom",
            "kpt_id": int(pid),
            "x_m": float(p[0]),
            "y_m": float(p[1]),
            "z_m": float(p[2]),
            "source": exp_skeleton_source,
        })
exp_vertices_df = pd.DataFrame(exp_vertices_rows)

exp_metrics_path = OUTPUT_DIR / f"{EXP_PREFIX}_metrics.csv"
exp_vertices_path = OUTPUT_DIR / f"{EXP_PREFIX}_vertices.csv"
exp_signed_dist_path = OUTPUT_DIR / f"{EXP_PREFIX}_signed_dist.npy"

exp_metrics_df.to_csv(exp_metrics_path, index=False)
exp_vertices_df.to_csv(exp_vertices_path, index=False)
np.save(str(exp_signed_dist_path), exp_signed_dist)

display(exp_metrics_df.round(6))
display(exp_vertices_df.round(6))
print("saved metrics:", exp_metrics_path)
print("saved vertices:", exp_vertices_path)
print("saved signed_dist:", exp_signed_dist_path)
