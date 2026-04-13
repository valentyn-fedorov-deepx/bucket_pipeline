# --- Additional experiment: visualize transferred skeleton and save summary ---
if "colorize_depth" in globals():
    exp_colorize_depth = colorize_depth
else:
    def exp_colorize_depth(depth_2d, mask=None, pclip=(2, 98)):
        d = depth_2d.astype(np.float32).copy()
        if mask is not None:
            d[~mask] = np.nan
        valid = np.isfinite(d)
        out = np.zeros((d.shape[0], d.shape[1], 3), dtype=np.uint8)
        if valid.sum() == 0:
            return out
        lo = float(np.percentile(d[valid], pclip[0]))
        hi = float(np.percentile(d[valid], pclip[1]))
        if hi <= lo:
            hi = lo + 1e-6
        norm = np.clip((d - lo) / (hi - lo), 0, 1)
        gray = (np.nan_to_num(norm, nan=0.0) * 255).astype(np.uint8)
        color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
        color[~valid] = 0
        return color

exp_overlay = exp_colorize_depth(exp_depth_z_metric)
exp_tint = exp_overlay.copy()
exp_tint[exp_material_mask_for_volume] = (40, 230, 40)
exp_overlay = cv2.addWeighted(exp_tint, 0.28, exp_overlay, 0.72, 0)

if exp_reference_mask_for_capacity is not None and exp_reference_mask_for_capacity.any():
    exp_ref_tint = exp_overlay.copy()
    exp_ref_tint[exp_reference_mask_for_capacity] = (255, 210, 30)
    exp_overlay = cv2.addWeighted(exp_ref_tint, 0.12, exp_overlay, 0.88, 0)

if exp_bucket_hull_mask is not None and exp_bucket_hull_mask.any():
    exp_cnts, _ = cv2.findContours(exp_bucket_hull_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(exp_overlay, exp_cnts, -1, (255, 255, 255), 2, cv2.LINE_AA)

for pid, p_norm in exp_pose_for_analysis.items():
    exp_arr = np.asarray(p_norm, dtype=np.float32).reshape(-1)
    if exp_arr.size < 2 or not np.all(np.isfinite(exp_arr[:2])):
        continue
    exp_px = bp.norm_to_px(exp_arr[:2], exp_w, exp_h).astype(int)
    exp_color = (0, 255, 0) if pid in exp_pose_raw else (0, 165, 255)
    cv2.circle(exp_overlay, tuple(exp_px), 5, exp_color, -1, cv2.LINE_AA)

exp_line1 = f"transfer fill% raw={exp_fill_percent_raw:.2f}" if np.isfinite(exp_fill_percent_raw) else "transfer fill% raw=nan"
exp_line2 = f"depth={exp_bucket_depth_proxy_m:.3f}m | scale={exp_scale_to_metric:.3f} | calib={CALIB_FRAME_EMPTY}"
exp_line3 = f"parallel cos={exp_bottom_parallel_cosine_after:.4f} | after_err={exp_bottom_parallel_vector_error_after_m:.6f}m"
cv2.putText(exp_overlay, exp_line1, (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(exp_overlay, exp_line2, (24, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(exp_overlay, exp_line3, (24, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

fig_exp_overlay = plt.figure(figsize=(10, 6), dpi=120)
ax_exp_overlay = fig_exp_overlay.add_subplot(1, 1, 1)
ax_exp_overlay.imshow(cv2.cvtColor(exp_overlay, cv2.COLOR_BGR2RGB))
ax_exp_overlay.set_title("Transfer experiment: full bucket frame overlay")
ax_exp_overlay.axis("off")
plt.tight_layout()
plt.show()
plt.close(fig_exp_overlay)

try:
    import plotly.graph_objects as go
except Exception as exc:
    raise RuntimeError("Plotly is required for experiment 3D plot. Please install `plotly`.") from exc

exp_fig = go.Figure()
if exp_bucket_pts3d_plot.size:
    exp_fig.add_trace(
        go.Scatter3d(
            x=exp_bucket_pts3d_plot[:, 0],
            y=exp_bucket_pts3d_plot[:, 1],
            z=exp_bucket_pts3d_plot[:, 2],
            mode="markers",
            name="bucket depth reconstruction",
            marker=dict(size=1.6, color=exp_bucket_pts3d_plot[:, 2], colorscale="Blues", opacity=0.11, showscale=False),
        )
    )
if exp_material_pts3d_plot.size:
    exp_fig.add_trace(
        go.Scatter3d(
            x=exp_material_pts3d_plot[:, 0],
            y=exp_material_pts3d_plot[:, 1],
            z=exp_material_pts3d_plot[:, 2],
            mode="markers",
            name="material points",
            marker=dict(size=2.2, color=exp_material_pts3d_plot[:, 2], colorscale="Viridis", opacity=0.44, colorbar=dict(title="Z (m)")),
        )
    )

def exp_sample_indices_even(idx_arr: np.ndarray, max_count: int):
    if idx_arr.size == 0 or max_count <= 0:
        return np.zeros((0,), dtype=np.int64)
    if idx_arr.size <= max_count:
        return idx_arr.astype(np.int64)
    sel = np.linspace(0, idx_arr.size - 1, max_count).astype(np.int64)
    return idx_arr[sel]

def exp_build_ray_segments(col_indices: np.ndarray, mode: str = "capacity"):
    xs = []
    ys = []
    zs = []
    used = 0
    for flat_idx in col_indices:
        idx = int(flat_idx)
        low = float(exp_interval_lower_flat[idx])
        up = float(exp_interval_upper_flat[idx])
        if not (np.isfinite(low) and np.isfinite(up) and (up > low + 1e-6)):
            continue
        uv = exp_grid_uv[idx].astype(np.float32)
        p0 = (exp_bottom_center + float(uv[0]) * exp_u_bottom + float(uv[1]) * exp_v_bottom).astype(np.float32)
        t0 = low
        if mode == "capacity":
            t1 = up
        else:
            tmax = float(exp_tmax_flat[idx])
            if not np.isfinite(tmax):
                continue
            t1 = min(max(tmax, low), up)
            if t1 <= t0 + 1e-6:
                continue
        p_start = (p0 + t0 * exp_n_fill).astype(np.float32)
        p_end = (p0 + t1 * exp_n_fill).astype(np.float32)
        xs.extend([float(p_start[0]), float(p_end[0]), None])
        ys.extend([float(p_start[1]), float(p_end[1]), None])
        zs.extend([float(p_start[2]), float(p_end[2]), None])
        used += 1
    return xs, ys, zs, used

if "exp_capacity_valid" in globals() and "exp_interval_lower_flat" in globals() and "exp_interval_upper_flat" in globals() and "exp_grid_uv" in globals():
    exp_valid_cols = np.where(exp_capacity_valid)[0].astype(np.int64)
    exp_filled_cols = exp_valid_cols[exp_height_flat[exp_valid_cols] > 1e-6] if exp_valid_cols.size else np.zeros((0,), dtype=np.int64)

    exp_cap_sample = exp_sample_indices_even(exp_valid_cols, max_count=1200)
    exp_fill_sample = exp_sample_indices_even(exp_filled_cols, max_count=1200)

    exp_cap_x, exp_cap_y, exp_cap_z, exp_cap_used = exp_build_ray_segments(exp_cap_sample, mode="capacity")
    if exp_cap_used > 0:
        exp_fig.add_trace(
            go.Scatter3d(
                x=exp_cap_x,
                y=exp_cap_y,
                z=exp_cap_z,
                mode="lines",
                name=f"ray columns capacity (sampled {exp_cap_used})",
                line=dict(color="rgba(255,255,255,0.22)", width=2),
            )
        )

    exp_fill_x, exp_fill_y, exp_fill_z, exp_fill_used = exp_build_ray_segments(exp_fill_sample, mode="fill")
    if exp_fill_used > 0:
        exp_fig.add_trace(
            go.Scatter3d(
                x=exp_fill_x,
                y=exp_fill_y,
                z=exp_fill_z,
                mode="lines",
                name=f"ray columns filled (sampled {exp_fill_used})",
                line=dict(color="rgba(0,255,153,0.95)", width=4),
            )
        )

def exp_add_edge(fig, p1, p2, color, name, width=5, showlegend=False):
    fig.add_trace(
        go.Scatter3d(
            x=[float(p1[0]), float(p2[0])],
            y=[float(p1[1]), float(p2[1])],
            z=[float(p1[2]), float(p2[2])],
            mode="lines",
            line=dict(color=color, width=width),
            name=name,
            showlegend=showlegend,
        )
    )

exp_edge_top = list(exp_top_ids) + [exp_top_ids[0]]
exp_edge_bottom = list(exp_bottom_ids) + [exp_bottom_ids[0]]
for i in range(len(exp_edge_top) - 1):
    a, b = exp_edge_top[i], exp_edge_top[i + 1]
    if a in exp_skeleton_top and b in exp_skeleton_top:
        exp_add_edge(exp_fig, exp_skeleton_top[a], exp_skeleton_top[b], "#e53935", "transferred top edge", showlegend=(i == 0))
for i in range(len(exp_edge_bottom) - 1):
    a, b = exp_edge_bottom[i], exp_edge_bottom[i + 1]
    if a in exp_skeleton_bottom and b in exp_skeleton_bottom:
        exp_add_edge(exp_fig, exp_skeleton_bottom[a], exp_skeleton_bottom[b], "#fb8c00", "transferred bottom edge", showlegend=(i == 0))

exp_first_vertical = True
for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
    if tid in exp_skeleton_top and bid in exp_skeleton_bottom:
        exp_add_edge(
            exp_fig,
            exp_skeleton_top[tid],
            exp_skeleton_bottom[bid],
            "#00bcd4",
            "transferred side edge",
            width=4,
            showlegend=exp_first_vertical,
        )
        exp_first_vertical = False

if exp_control_pts3d_depth:
    exp_items = sorted(exp_control_pts3d_depth.items(), key=lambda kv: int(kv[0]))
    exp_xyz = np.array([np.asarray(p, dtype=np.float32) for _, p in exp_items], dtype=np.float32)
    exp_text = [bp.KPT_NAMES.get(int(pid), str(pid)) for pid, _ in exp_items]
    exp_colors = ["#00e676" if int(pid) in exp_pose_raw else "#ffb300" for pid, _ in exp_items]
    exp_fig.add_trace(
        go.Scatter3d(
            x=exp_xyz[:, 0],
            y=exp_xyz[:, 1],
            z=exp_xyz[:, 2],
            mode="markers+text",
            text=exp_text,
            textposition="top center",
            textfont=dict(size=11, color="#ffffff"),
            marker=dict(size=6, color=exp_colors, line=dict(color="#111111", width=2)),
            name="transferred control points",
        )
    )

exp_fig.update_layout(
    title="Transfer experiment: full bucket skeleton from empty-bucket top->bottom relation",
    scene=dict(
        xaxis_title="X (m)",
        yaxis_title="Y (m)",
        zaxis_title="Z (m)",
        aspectmode="data",
        camera=dict(eye=dict(x=1.75, y=-1.90, z=1.20)),
    ),
    legend=dict(orientation="h"),
    margin=dict(l=10, r=10, t=70, b=10),
)
try:
    exp_fig.show()
except Exception as exc:
    print(f"Plotly show skipped: {exc}")

exp_overlay_path = OUTPUT_DIR / f"{EXP_PREFIX}_overlay.png"
exp_plotly_html_path = OUTPUT_DIR / f"{EXP_PREFIX}_3d_plotly.html"
exp_plotly_png_path = OUTPUT_DIR / f"{EXP_PREFIX}_3d_plotly.png"
exp_summary_path = OUTPUT_DIR / f"{EXP_PREFIX}_summary.json"

cv2.imwrite(str(exp_overlay_path), exp_overlay)
exp_fig.write_html(str(exp_plotly_html_path), include_plotlyjs="cdn", full_html=True)
try:
    exp_fig.write_image(str(exp_plotly_png_path), width=1700, height=1000, scale=1)
    exp_plotly_png_artifact = str(exp_plotly_png_path)
except Exception:
    exp_plotly_png_artifact = None

exp_summary = {
    "experiment_frame": EXP_FRAME_FULL,
    "calibration_frame": CALIB_FRAME_EMPTY,
    "skeleton_source": exp_skeleton_source,
    "target_bucket_width_m": float(EXP_TARGET_BUCKET_WIDTH_M),
    "scale_to_metric": float(exp_scale_to_metric),
    "bucket_depth_proxy_m": float(exp_bucket_depth_proxy_m),
    "bottom_parallel_vector_error_before_m": float(exp_bottom_parallel_vector_error_before_m) if np.isfinite(exp_bottom_parallel_vector_error_before_m) else None,
    "bottom_parallel_vector_error_after_m": float(exp_bottom_parallel_vector_error_after_m) if np.isfinite(exp_bottom_parallel_vector_error_after_m) else None,
    "bottom_parallel_cosine_after": float(exp_bottom_parallel_cosine_after) if np.isfinite(exp_bottom_parallel_cosine_after) else None,
    "fill_percent_raw": float(exp_fill_percent_raw) if np.isfinite(exp_fill_percent_raw) else None,
    "fill_percent_clip_0_100": float(exp_fill_percent_clip_0_100) if np.isfinite(exp_fill_percent_clip_0_100) else None,
    "material_outside_height_ratio": float(exp_material_outside_ratio) if np.isfinite(exp_material_outside_ratio) else None,
    "bucket_depth_recon_points": int(exp_bucket_pts3d_plot.shape[0]),
    "material_depth_points": int(exp_material_pts3d_plot.shape[0]),
    "control_points_depth_count": int(len(exp_control_pts3d_depth)),
    "artifacts": {
        "metrics_csv": str(exp_metrics_path),
        "vertices_csv": str(exp_vertices_path),
        "signed_dist_npy": str(exp_signed_dist_path),
        "overlay_png": str(exp_overlay_path),
        "plotly_html": str(exp_plotly_html_path),
        "plotly_png": exp_plotly_png_artifact,
    },
}
exp_summary_path.write_text(json.dumps(exp_summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(exp_summary, indent=2, ensure_ascii=False))
