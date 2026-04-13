
def colorize_depth(depth_2d, mask=None, pclip=(2, 98)):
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

depth_rgb = colorize_depth(depth_z)
overlay = depth_rgb.copy()

tint = overlay.copy(); tint[material_mask] = (30, 255, 30)
overlay = cv2.addWeighted(tint, 0.22, overlay, 0.78, 0)

for _, row in kpt_depth_df.iterrows():
    x, y = int(round(row["x_px"])), int(round(row["y_px"]))
    color = (0, 255, 0) if row["source"] == "raw" else (0, 165, 255)
    cv2.circle(overlay, (x, y), 6, color, -1, cv2.LINE_AA)
    cv2.putText(overlay, f"{row['kpt_name']}:{row['depth_z']:.3f}", (x + 7, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)

for _, r in material_points_df.iterrows():
    x, y = int(round(float(r["x_px"]))), int(round(float(r["y_px"])))
    cv2.circle(overlay, (x, y), 7, (255, 255, 255), 2, cv2.LINE_AA)

fig, ax = plt.subplots(1, 2, figsize=(18, 8), dpi=100)
ax[0].imshow(cv2.cvtColor(depth_rgb, cv2.COLOR_BGR2RGB)); ax[0].set_title("Depth (full frame)"); ax[0].axis("off")
ax[1].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)); ax[1].set_title("Step 3: depth + keypoints + material"); ax[1].axis("off")
plt.tight_layout(); plt.show()

cv2.imwrite(str(OUTPUT_DIR / f"{FRAME}_step3_overlay.png"), overlay)

summary_rows = []
if kpt_nearest is not None and kpt_farthest is not None:
    summary_rows.extend([
        {"item": "keypoint_nearest", "name": kpt_nearest["kpt_name"], "depth_z": float(kpt_nearest["depth_z"]), "x_px": float(kpt_nearest["x_px"]), "y_px": float(kpt_nearest["y_px"])},
        {"item": "keypoint_farthest", "name": kpt_farthest["kpt_name"], "depth_z": float(kpt_farthest["depth_z"]), "x_px": float(kpt_farthest["x_px"]), "y_px": float(kpt_farthest["y_px"])},
    ])
for _, r in material_points_df.iterrows():
    summary_rows.append({"item": f"material_{r['point']}", "name": r['point'], "depth_z": float(r['depth_z']), "x_px": float(r['x_px']), "y_px": float(r['y_px'])})
step3_summary_df = pd.DataFrame(summary_rows)
step3_summary_df.to_csv(OUTPUT_DIR / f"{FRAME}_step3_summary.csv", index=False)
