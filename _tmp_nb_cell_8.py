# Step 3 keypoints: keep raw points fixed, infer only missing.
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

# Verify: raw points are NOT shifted.
max_raw_shift_px = 0.0
for k, p in pose_raw.items():
    p0 = bp.norm_to_px(np.array(p, dtype=np.float32), w, h)
    p1 = bp.norm_to_px(np.array(pose_for_analysis[k], dtype=np.float32), w, h)
    max_raw_shift_px = max(max_raw_shift_px, float(np.linalg.norm(p1 - p0)))

kpt_rows = []
for k, p_norm in sorted(pose_for_analysis.items()):
    px = bp.norm_to_px(p_norm, w, h)
    d = float(bp.bilinear_sample(depth_z, float(px[0]), float(px[1])))
    kpt_rows.append({
        "kpt_id": int(k),
        "kpt_name": bp.KPT_NAMES.get(k, str(k)),
        "source": "raw" if k in pose_raw else "inferred_only_for_missing",
        "x_norm": float(p_norm[0]),
        "y_norm": float(p_norm[1]),
        "x_px": float(px[0]),
        "y_px": float(px[1]),
        "depth_z": d,
    })

kpt_depth_df = pd.DataFrame(kpt_rows).sort_values("kpt_id").reset_index(drop=True)
display(kpt_depth_df.round(5))
print("raw_points_fixed:", len(pose_raw), "missing_filled:", len([k for k in pose_for_analysis if k not in pose_raw]))
print("max_raw_shift_px:", max_raw_shift_px)

if not kpt_depth_df.empty:
    kpt_nearest = kpt_depth_df.loc[kpt_depth_df["depth_z"].idxmin()].to_dict()
    kpt_farthest = kpt_depth_df.loc[kpt_depth_df["depth_z"].idxmax()].to_dict()
else:
    kpt_nearest, kpt_farthest = None, None

kpt_depth_df.to_csv(OUTPUT_DIR / f"{FRAME}_step3_keypoint_depths.csv", index=False)
