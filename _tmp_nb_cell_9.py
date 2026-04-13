
mat_valid = material_mask & np.isfinite(depth_z)
ys, xs = np.where(mat_valid)
if xs.size == 0:
    raise RuntimeError("Material mask has no valid depth pixels")

vals = depth_z[ys, xs]
i_left = int(np.argmin(xs)); i_right = int(np.argmax(xs))
i_top = int(np.argmin(ys)); i_bottom = int(np.argmax(ys))
i_near = int(np.argmin(vals)); i_far = int(np.argmax(vals))

cx = float(np.mean(xs)); cy = float(np.mean(ys))
cdepth = float(bp.bilinear_sample(depth_z, cx, cy))

material_points_df = pd.DataFrame([
    {"point": "leftmost",        "x_px": int(xs[i_left]),   "y_px": int(ys[i_left]),   "depth_z": float(vals[i_left])},
    {"point": "rightmost",       "x_px": int(xs[i_right]),  "y_px": int(ys[i_right]),  "depth_z": float(vals[i_right])},
    {"point": "topmost",         "x_px": int(xs[i_top]),    "y_px": int(ys[i_top]),    "depth_z": float(vals[i_top])},
    {"point": "bottommost",      "x_px": int(xs[i_bottom]), "y_px": int(ys[i_bottom]), "depth_z": float(vals[i_bottom])},
    {"point": "nearest_depth",   "x_px": int(xs[i_near]),   "y_px": int(ys[i_near]),   "depth_z": float(vals[i_near])},
    {"point": "farthest_depth",  "x_px": int(xs[i_far]),    "y_px": int(ys[i_far]),    "depth_z": float(vals[i_far])},
    {"point": "centroid",        "x_px": float(cx),         "y_px": float(cy),         "depth_z": cdepth},
])

a = float(np.min(vals)); b = float(np.median(vals)); c = float(np.max(vals))
material_summary_df = pd.DataFrame([
    {"metric": "material_pixels",        "value": int(vals.size)},
    {"metric": "material_depth_min",     "value": a},
    {"metric": "material_depth_median",  "value": b},
    {"metric": "material_depth_max",     "value": c},
    {"metric": "material_depth_mean",    "value": float(np.mean(vals))},
    {"metric": "material_depth_std",     "value": float(np.std(vals))},
])

display(material_points_df.round(5))
display(material_summary_df.round(6))

material_points_df.to_csv(OUTPUT_DIR / f"{FRAME}_step3_material_points.csv", index=False)
material_summary_df.to_csv(OUTPUT_DIR / f"{FRAME}_step3_material_summary.csv", index=False)
