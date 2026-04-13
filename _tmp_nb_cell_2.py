
# ?? Step 1: load image + pose + segmentation ??
image_path = bp.get_frame_image_path(FRAME, SEG_IMAGES_DIR, POSE_IMAGES_DIR)
image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
if image_bgr is None:
    raise RuntimeError(f"Failed to read image: {image_path}")

h, w = image_bgr.shape[:2]
pose_raw = bp.parse_pose_label_file(POSE_LABELS_DIR / f"{FRAME}.txt")
seg_raw  = bp.parse_seg_label_file(SEG_LABELS_DIR / f"{FRAME}.txt")

material_poly = bp.choose_largest_polygon(seg_raw.get(MATERIAL_CLASS, []))
inner_poly    = bp.choose_largest_polygon(seg_raw.get(INNER_CLASS, []))
outer_poly    = bp.choose_largest_polygon(seg_raw.get(OUTER_CLASS, []))

material_mask = bp.rasterize_poly_mask(material_poly, w, h) if material_poly is not None else np.zeros((h, w), dtype=bool)
inner_mask    = bp.rasterize_poly_mask(inner_poly, w, h) if inner_poly is not None else np.zeros((h, w), dtype=bool)
outer_mask    = bp.rasterize_poly_mask(outer_poly, w, h) if outer_poly is not None else np.zeros((h, w), dtype=bool)
bucket_mask   = material_mask | inner_mask | outer_mask

meta_df = pd.DataFrame([
    {"metric": "image",            "value": image_path.name},
    {"metric": "size",             "value": f"{w}x{h}"},
    {"metric": "pose_raw_count",   "value": len(pose_raw)},
    {"metric": "material_area_px", "value": int(material_mask.sum())},
    {"metric": "inner_area_px",    "value": int(inner_mask.sum())},
    {"metric": "outer_area_px",    "value": int(outer_mask.sum())},
    {"metric": "bucket_area_px",   "value": int(bucket_mask.sum())},
])
display(meta_df)
