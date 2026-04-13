
class_masks = {
    "material": material_mask,
    "inner": inner_mask,
    "outer": outer_mask,
    "bucket": bucket_mask,
}

rows = []
for name, mask in class_masks.items():
    vals = depth_z[mask & np.isfinite(depth_z)]
    if vals.size == 0:
        rows.append({"class": name, "pixels": 0, "min": np.nan, "p05": np.nan,
                     "median": np.nan, "p95": np.nan, "max": np.nan, "mean": np.nan, "std": np.nan})
    else:
        rows.append({
            "class": name,
            "pixels": int(vals.size),
            "min": float(np.min(vals)),
            "p05": float(np.percentile(vals, 5)),
            "median": float(np.median(vals)),
            "p95": float(np.percentile(vals, 95)),
            "max": float(np.max(vals)),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
        })

depth_stats = pd.DataFrame(rows)
display(depth_stats.round(6))

depth_stats.to_csv(OUTPUT_DIR / f"{FRAME}_depth_stats.csv", index=False)
np.save(str(OUTPUT_DIR / f"{FRAME}_depth_z.npy"), depth_z)
np.save(str(OUTPUT_DIR / f"{FRAME}_point_map.npy"), point_map_raw)
