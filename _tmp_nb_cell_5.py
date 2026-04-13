
def init_moge_backend_with_fallback():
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

backend, backend_device = init_moge_backend_with_fallback()
print("backend_device:", backend_device)

point_map_raw, depth_map_raw = backend.infer(FRAME, image_bgr)
if point_map_raw.shape[:2] != (h, w):
    point_map_raw = cv2.resize(point_map_raw, (w, h), interpolation=cv2.INTER_LINEAR)
if depth_map_raw.shape[:2] != (h, w):
    depth_map_raw = cv2.resize(depth_map_raw, (w, h), interpolation=cv2.INTER_LINEAR)

point_map_raw = point_map_raw.astype(np.float32)
depth_map_raw = depth_map_raw.astype(np.float32)
depth_z = point_map_raw[..., 2].astype(np.float32)

print("point_map:", point_map_raw.shape)
print("depth_z range:", float(np.nanmin(depth_z)), "..", float(np.nanmax(depth_z)))
