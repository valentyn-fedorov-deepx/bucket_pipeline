overlay_step4 = colorize_depth(depth_z_metric)

tint = overlay_step4.copy()
tint[material_mask_for_volume] = (40, 230, 40)
overlay_step4 = cv2.addWeighted(tint, 0.30, overlay_step4, 0.70, 0)

if reference_mask_for_capacity is not None and reference_mask_for_capacity.any():
    ref_tint = overlay_step4.copy()
    ref_tint[reference_mask_for_capacity] = (255, 210, 30)
    overlay_step4 = cv2.addWeighted(ref_tint, 0.15, overlay_step4, 0.85, 0)

if bucket_hull_mask is not None and bucket_hull_mask.any():
    cnts, _ = cv2.findContours(bucket_hull_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay_step4, cnts, -1, (255, 255, 255), 2, cv2.LINE_AA)

for k, p_norm in pose_for_analysis.items():
    px = bp.norm_to_px(p_norm, w, h).astype(int)
    c = (0, 255, 0) if k in pose_raw else (0, 165, 255)
    cv2.circle(overlay_step4, tuple(px), 5, c, -1, cv2.LINE_AA)

line1 = f"fill% raw={fill_percent_raw:.2f}" if np.isfinite(fill_percent_raw) else "fill% raw=nan"
line2 = (
    f"depth={bucket_depth_proxy_m:.3f}m | side={pair_side_median_m:.3f}m | width-r={bottom_width_ratio:.3f}"
    if np.isfinite(pair_depth_median_m) and np.isfinite(pair_side_median_m)
    else f"depth={bucket_depth_proxy_m:.3f}m | width-r={bottom_width_ratio:.3f}"
)
line2b = (
    f"pair-med={pair_depth_median_m:.3f}m | angle={parallel_angle_deg:.2f}deg"
    if np.isfinite(pair_depth_median_m)
    else f"depth={bucket_depth_proxy_m:.3f}m | angle={parallel_angle_deg:.2f}deg"
)
line3 = (
    f"material outside-height ratio={material_outside_ratio:.3f}"
    if np.isfinite(material_outside_ratio)
    else "material outside-height ratio=nan"
)
cv2.putText(overlay_step4, line1, (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(overlay_step4, line2, (24, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(overlay_step4, line2b, (24, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2, cv2.LINE_AA)
cv2.putText(overlay_step4, line3, (24, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2, cv2.LINE_AA)

ys_mat, xs_mat = np.where(np.logical_and(material_mask_for_volume, np.isfinite(signed_dist)))
material_pts3d = point_map_metric[ys_mat, xs_mat]
material_pts3d = material_pts3d[np.all(np.isfinite(material_pts3d), axis=1)]
if material_pts3d.shape[0] > 40000:
    idx = np.linspace(0, material_pts3d.shape[0] - 1, 40000).astype(np.int32)
    material_pts3d_plot = material_pts3d[idx]
else:
    material_pts3d_plot = material_pts3d

fig_overlay = plt.figure(figsize=(10, 6), dpi=120)
ax_overlay = fig_overlay.add_subplot(1, 1, 1)
ax_overlay.imshow(cv2.cvtColor(overlay_step4, cv2.COLOR_BGR2RGB))
ax_overlay.set_title("Step 4 overlay: robust depth-aware points + top/bottom planes")
ax_overlay.axis("off")
plt.tight_layout()
plt.show()
plt.close(fig_overlay)

try:
    import plotly.graph_objects as go
except Exception as exc:
    raise RuntimeError("Plotly is required for Step 4 interactive 3D plot. Please install `plotly`.") from exc

plotly_fig = go.Figure()

if "bucket_pts3d_plot" not in globals() or bucket_pts3d_plot is None:
    valid_xyz = np.all(np.isfinite(point_map_metric), axis=2)
    bucket_recon_mask_local = np.logical_and(sampling_mask, valid_xyz)
    bucket_shell_mask_local = np.logical_and(bucket_recon_mask_local, np.logical_not(material_mask_for_volume))
    if int(bucket_shell_mask_local.sum()) < 500:
        bucket_shell_mask_local = bucket_recon_mask_local
    ys_bucket_local, xs_bucket_local = np.where(bucket_shell_mask_local)
    bucket_pts3d_plot = point_map_metric[ys_bucket_local, xs_bucket_local].astype(np.float32)
    bucket_pts3d_plot = bucket_pts3d_plot[np.all(np.isfinite(bucket_pts3d_plot), axis=1)]
    if bucket_pts3d_plot.shape[0] > 120000:
        idx_bucket_local = np.linspace(0, bucket_pts3d_plot.shape[0] - 1, 120000).astype(np.int32)
        bucket_pts3d_plot = bucket_pts3d_plot[idx_bucket_local]

if bucket_pts3d_plot.size:
    plotly_fig.add_trace(
        go.Scatter3d(
            x=bucket_pts3d_plot[:, 0],
            y=bucket_pts3d_plot[:, 1],
            z=bucket_pts3d_plot[:, 2],
            mode="markers",
            name="bucket depth reconstruction",
            marker=dict(
                size=1.7,
                color=bucket_pts3d_plot[:, 2],
                colorscale="Blues",
                opacity=0.12,
                showscale=False,
            ),
        )
    )

if material_pts3d_plot.size:
    plotly_fig.add_trace(
        go.Scatter3d(
            x=material_pts3d_plot[:, 0],
            y=material_pts3d_plot[:, 1],
            z=material_pts3d_plot[:, 2],
            mode="markers",
            name="material points",
            marker=dict(
                size=2,
                color=material_pts3d_plot[:, 2],
                colorscale="Viridis",
                opacity=0.42,
                colorbar=dict(title="Z (m)"),
            ),
        )
    )

def _add_edge_line(fig, p1, p2, color, name, width=5, showlegend=False):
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

edge_order_top = list(bp.TOP_IDS) + [bp.TOP_IDS[0]]
edge_order_bottom = list(bp.BOTTOM_IDS) + [bp.BOTTOM_IDS[0]]
skel_top = prism_top if isinstance(prism_top, dict) else {}
skel_bottom = prism_bottom if isinstance(prism_bottom, dict) else {}

for i in range(len(edge_order_top) - 1):
    a, b = edge_order_top[i], edge_order_top[i + 1]
    if a in skel_top and b in skel_top:
        _add_edge_line(plotly_fig, skel_top[a], skel_top[b], color="#e53935", name="depth skeleton top edge", showlegend=(i == 0))

for i in range(len(edge_order_bottom) - 1):
    a, b = edge_order_bottom[i], edge_order_bottom[i + 1]
    if a in skel_bottom and b in skel_bottom:
        _add_edge_line(plotly_fig, skel_bottom[a], skel_bottom[b], color="#fb8c00", name="depth skeleton bottom edge", showlegend=(i == 0))

first_vertical = True
for top_id, bottom_id in bp.PAIR_TOP_TO_BOTTOM.items():
    if top_id in skel_top and bottom_id in skel_bottom:
        _add_edge_line(
            plotly_fig,
            skel_top[top_id],
            skel_bottom[bottom_id],
            color="#00bcd4",
            name="depth skeleton side edge",
            width=4,
            showlegend=first_vertical,
        )
        first_vertical = False
top_marker_xyz = np.array([skel_top[k] for k in required_top_ids if k in skel_top], dtype=np.float32)
bottom_marker_xyz = np.array([skel_bottom[k] for k in required_bottom_ids if k in skel_bottom], dtype=np.float32)

if top_marker_xyz.size:
    plotly_fig.add_trace(
        go.Scatter3d(
            x=top_marker_xyz[:, 0],
            y=top_marker_xyz[:, 1],
            z=top_marker_xyz[:, 2],
            mode="markers",
            marker=dict(size=5, color="#d32f2f"),
            name="depth skeleton top vertices",
        )
    )
if bottom_marker_xyz.size:
    plotly_fig.add_trace(
        go.Scatter3d(
            x=bottom_marker_xyz[:, 0],
            y=bottom_marker_xyz[:, 1],
            z=bottom_marker_xyz[:, 2],
            mode="markers",
            marker=dict(size=5, color="#ef6c00"),
            name="depth skeleton bottom vertices",
        )
    )

control_items = []
if "control_pts3d_depth" in globals() and isinstance(control_pts3d_depth, dict):
    control_items = sorted(control_pts3d_depth.items(), key=lambda kv: int(kv[0]))
if not control_items:
    for pid in required_top_ids:
        if pid in top_pts3d:
            control_items.append((pid, top_pts3d[pid]))
    for pid in required_bottom_ids:
        if pid in bottom_pts3d:
            control_items.append((pid, bottom_pts3d[pid]))

if control_items:
    control_xyz = np.array([np.asarray(p, dtype=np.float32) for _, p in control_items], dtype=np.float32)
    control_text = [bp.KPT_NAMES.get(int(pid), str(pid)) for pid, _ in control_items]
    control_colors = ["#00e676" if int(pid) in pose_raw else "#ffb300" for pid, _ in control_items]
    plotly_fig.add_trace(
        go.Scatter3d(
            x=control_xyz[:, 0],
            y=control_xyz[:, 1],
            z=control_xyz[:, 2],
            mode="markers+text",
            text=control_text,
            textposition="top center",
            textfont=dict(size=11, color="#ffffff"),
            marker=dict(size=6, color=control_colors, line=dict(color="#111111", width=2)),
            name="control points (depth)",
        )
    )

plotly_fig.update_layout(
    title="Step 4: Depth-based bucket reconstruction + material + control points",
    scene=dict(
        xaxis_title="X (m)",
        yaxis_title="Y (m)",
        zaxis_title="Z (m)",
        aspectmode="data",
        camera=dict(eye=dict(x=1.65, y=-1.85, z=1.15)),
    ),
    legend=dict(orientation="h"),
    margin=dict(l=10, r=10, t=60, b=10),
)
try:
    plotly_fig.show()
except Exception as exc:
    print(f"Plotly show skipped: {exc}")

overlay_path = OUTPUT_DIR / f"{FRAME}_step4_overlay.png"
plotly_html_path = OUTPUT_DIR / f"{FRAME}_step4_prism_3d_plotly.html"
prism3d_png_path = OUTPUT_DIR / f"{FRAME}_step4_prism_3d.png"

cv2.imwrite(str(overlay_path), overlay_step4)
plotly_fig.write_html(str(plotly_html_path), include_plotlyjs="cdn", full_html=True)

try:
    plotly_fig.write_image(str(prism3d_png_path), width=1600, height=1000, scale=1)
    prism3d_png_artifact = str(prism3d_png_path)
except Exception:
    prism3d_png_artifact = None

step4_summary = {
    "frame": FRAME,
    "skeleton_source": str(skeleton_source) if "skeleton_source" in globals() else "unknown",
    "target_bucket_width_m": float(TARGET_BUCKET_WIDTH_M),
    "scale_to_metric": float(scale_to_metric),
    "parallel_angle_top_vs_bottom_raw_deg": float(parallel_angle_deg),
    "bottom_plane_parallel_fit_rmse_m": float(bottom_plane_rmse_m),
    "pair_depth_median_m": float(pair_depth_median_m) if np.isfinite(pair_depth_median_m) else None,
    "pair_depth_std_m": float(pair_depth_std_m) if np.isfinite(pair_depth_std_m) else None,
    "pair_side_length_median_m": float(pair_side_median_m) if np.isfinite(pair_side_median_m) else None,
    "pair_side_length_std_m": float(pair_side_std_m) if np.isfinite(pair_side_std_m) else None,
    "bottom_width_ratio_from_pose": float(bottom_width_ratio),
    "bottom_depth_ratio_from_pose": float(bottom_depth_ratio),
    "target_bottom_width_m": float(target_bottom_width_m),
    "bucket_depth_proxy_m": float(bucket_depth_proxy_m),
    "material_outside_height_ratio": float(material_outside_ratio) if np.isfinite(material_outside_ratio) else None,
    "bucket_depth_recon_points": int(bucket_pts3d_plot.shape[0]) if bucket_pts3d_plot is not None else 0,
    "material_depth_points": int(material_pts3d_plot.shape[0]) if material_pts3d_plot is not None else 0,
    "control_points_depth_count": int(len(control_items)),
    "pseudo_volume_px_m": float(pseudo_volume),
    "pseudo_capacity_px_m": float(pseudo_capacity) if np.isfinite(pseudo_capacity) else None,
    "fill_percent_raw": float(fill_percent_raw) if np.isfinite(fill_percent_raw) else None,
    "fill_percent_clip_0_100": float(fill_percent_clip_0_100) if np.isfinite(fill_percent_clip_0_100) else None,
    "artifacts": {
        "metrics_csv": str(OUTPUT_DIR / f"{FRAME}_step4_metrics.csv"),
        "prism_vertices_csv": str(OUTPUT_DIR / f"{FRAME}_step4_prism_vertices.csv"),
        "signed_dist_npy": str(OUTPUT_DIR / f"{FRAME}_step4_signed_dist.npy"),
        "overlay_png": str(overlay_path),
        "prism3d_plotly_html": str(plotly_html_path),
        "prism3d_png": prism3d_png_artifact,
    },
}
summary_path = OUTPUT_DIR / f"{FRAME}_step4_summary.json"
summary_path.write_text(json.dumps(step4_summary, indent=2, ensure_ascii=False), encoding="utf-8")

print(json.dumps(step4_summary, indent=2, ensure_ascii=False))
