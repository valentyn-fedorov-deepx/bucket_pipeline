"""Fix cells 27-28 and batch: normal flip + nearest-neighbor backprojection."""
import json

raw = open('pipeline_bucket_step_by_step.ipynb', 'rb').read()
nb = json.loads(raw)

# ── Cell 27: fix backprojection → nearest-neighbor in point_map ──
cell27_src = '''# -- EXP Step 3: keypoint inference + transfer bottom from reference --

# Ensure all 4 top keypoints are available
exp_pose_for_analysis = {k: v.copy() for k, v in exp_pose_raw.items()}
_top_missing = [k for k in bp.TOP_IDS if k not in exp_pose_for_analysis]
if _top_missing:
    _all_inferred = bp.infer_missing_points(
        exp_pose_raw, exp_w, exp_h, pnp_fov_deg=90.0, pnp_focal_scale=0.0)
    for k in _top_missing:
        if k in _all_inferred:
            exp_pose_for_analysis[k] = _all_inferred[k].astype(np.float32)

# Sample 3D at top keypoints from raw point map
exp_top_pts3d_raw = exp_sample_points3d(
    exp_point_map_raw, exp_pose_for_analysis, bp.TOP_IDS,
    exp_w, exp_h, window_radius=ROBUST_KPT_WINDOW_PX, sample_mask=None)

if not all(k in exp_top_pts3d_raw for k in bp.TOP_IDS):
    raise RuntimeError(f'Missing top 3D: {[k for k in bp.TOP_IDS if k not in exp_top_pts3d_raw]}')

# Scale to metric
_wf = float(np.linalg.norm(exp_top_pts3d_raw[bp.TOP_IDS[1]] - exp_top_pts3d_raw[bp.TOP_IDS[0]]))
_wc = float(np.linalg.norm(exp_top_pts3d_raw[bp.TOP_IDS[3]] - exp_top_pts3d_raw[bp.TOP_IDS[2]]))
_wm = (_wf + _wc) / 2
exp_scale = TARGET_BUCKET_WIDTH_M / _wm if _wm > 1e-6 else 1.0

exp_pm_metric = exp_point_map_raw * exp_scale
exp_dz_metric = exp_pm_metric[:, :, 2]

exp_top_m = {k: v * exp_scale for k, v in exp_top_pts3d_raw.items()}

# Build top basis on this frame and transfer bottom from calibration
exp_center_cur, exp_u_cur, exp_v_cur, exp_n_cur = exp_build_top_basis(
    exp_top_m, None, prefer_n=exp_calib_n)

exp_bot_m = {}
for bid in bp.BOTTOM_IDS:
    if bid in exp_bottom_local_coords:
        cu, cv, cw = exp_bottom_local_coords[bid]
        exp_bot_m[bid] = (exp_center_cur + cu*exp_u_cur + cv*exp_v_cur + cw*exp_n_cur).astype(np.float32)

# Parallel fix: enforce bottom far edge parallel to bottom close edge (same as cell 16)
if all(bid in exp_bot_m for bid in bp.BOTTOM_IDS):
    _blf = bp.PAIR_TOP_TO_BOTTOM[bp.TOP_IDS[0]]  # bot_left_far
    _brf = bp.PAIR_TOP_TO_BOTTOM[bp.TOP_IDS[1]]  # bot_right_far
    _brc = bp.PAIR_TOP_TO_BOTTOM[bp.TOP_IDS[2]]  # bot_right_close
    _blc = bp.PAIR_TOP_TO_BOTTOM[bp.TOP_IDS[3]]  # bot_left_close
    _v_close = (exp_bot_m[_brc] - exp_bot_m[_blc]).astype(np.float32)
    exp_bot_m[_brf] = (exp_bot_m[_blf] + _v_close).astype(np.float32)

# Project bottom onto bottom plane (same as cell 16)
_bot_arr = np.array([exp_bot_m[bid] for bid in bp.BOTTOM_IDS if bid in exp_bot_m], dtype=np.float32)
_bot_plane = bp.fit_plane(_bot_arr) if _bot_arr.shape[0] >= 3 else None
if _bot_plane is not None:
    _nb, _db = _bot_plane
    _nb = _nb.astype(np.float32)
    if float(np.dot(_nb, exp_n_cur)) < 0:
        _nb = -_nb; _db = -_db
    for bid in list(exp_bot_m.keys()):
        exp_bot_m[bid] = exp_project_to_plane(exp_bot_m[bid], _nb, _db)

# Backproject transferred bottom 3D -> 2D via nearest-neighbor in point_map
# For each transferred 3D bottom point, find the pixel in the depth map whose
# 3D value is closest. This handles non-pinhole MoGe projection correctly.
_mask_ys, _mask_xs = np.where(exp_bucket_mask > 0)
if len(_mask_ys) > 0:
    _pm_at_mask = exp_pm_metric[_mask_ys, _mask_xs]
    _valid_3d = np.all(np.isfinite(_pm_at_mask), axis=1)
    _pm_valid = _pm_at_mask[_valid_3d]
    _ys_valid = _mask_ys[_valid_3d]
    _xs_valid = _mask_xs[_valid_3d]

    for kid in bp.BOTTOM_IDS:
        if kid in exp_bot_m:
            _dists = np.linalg.norm(_pm_valid - exp_bot_m[kid][None, :], axis=1)
            _best = int(np.argmin(_dists))
            _bx, _by = int(_xs_valid[_best]), int(_ys_valid[_best])
            exp_pose_for_analysis[kid] = np.array([
                _bx / max(exp_w - 1, 1), _by / max(exp_h - 1, 1)
            ], dtype=np.float32)
else:
    # Fallback: use centroid contraction
    _top_cent = np.mean([exp_pose_for_analysis[k] for k in bp.TOP_IDS], axis=0)
    for kid in bp.BOTTOM_IDS:
        if kid in exp_bot_m:
            tid = [t for t, b in bp.PAIR_TOP_TO_BOTTOM.items() if b == kid][0]
            exp_pose_for_analysis[kid] = (0.3*_top_cent + 0.7*exp_pose_for_analysis[tid]).astype(np.float32)

# Display keypoint table
_kpt_rows = []
for _kid in sorted(exp_pose_for_analysis.keys()):
    _pt = exp_pose_for_analysis[_kid]
    _src_type = 'raw' if _kid in exp_pose_raw else ('transferred' if _kid in set(bp.BOTTOM_IDS) else 'inferred')
    _px, _py = _pt[0]*(exp_w-1), _pt[1]*(exp_h-1)
    _d = bp.bilinear_sample(exp_dz_metric, _px, _py) if 0<=_px<exp_w and 0<=_py<exp_h else float('nan')
    _kpt_rows.append({'id': _kid, 'name': bp.KPT_NAMES[_kid],
        'source': _src_type,
        'x_norm': round(float(_pt[0]),6), 'y_norm': round(float(_pt[1]),6),
        'px_x': round(_px,1), 'px_y': round(_py,1), 'depth_z': round(float(_d),6)})
exp_kpt_df = pd.DataFrame(_kpt_rows)
exp_kpt_df.to_csv(OUTPUT_DIR / f'{EXP_FRAME}_step3_keypoint_depths.csv', index=False)

print(f'EXP Step 3: {len(exp_pose_raw)} raw + transferred bottom = {len(exp_pose_for_analysis)} total')
print(f'  Scale: {exp_scale:.4f}')
display(exp_kpt_df)
'''

# ── Cell 28: fix normal orientation ──
cell28_src = '''# -- EXP Step 4: 3D reconstruction + fill % (transferred skeleton) --

exp_bucket_hull_mask = bp.build_bucket_mask_from_points(exp_pose_for_analysis, exp_w, exp_h)
exp_segmented_bucket = np.clip(
    exp_material_mask.astype(int) + exp_inner_mask + exp_outer_mask, 0, 1
).astype(np.uint8)
exp_sampling_mask     = exp_segmented_bucket & exp_bucket_hull_mask
exp_material_for_vol  = exp_material_mask & exp_sampling_mask
exp_reference_for_cap = exp_inner_mask & exp_sampling_mask

# Fit top plane
exp_top_arr = np.array([exp_top_m[k] for k in bp.TOP_IDS])
exp_normal, exp_d_plane = bp.fit_plane(exp_top_arr)
exp_signed_dist = (exp_pm_metric @ exp_normal + exp_d_plane).astype(np.float32)

# *** Fix normal orientation: material should be BELOW the top plane (negative signed dist) ***
_mat_sd = exp_signed_dist[exp_material_for_vol > 0]
_mat_sd = _mat_sd[np.isfinite(_mat_sd)]
if len(_mat_sd) > 0 and float(np.median(_mat_sd)) > 0:
    exp_normal = -exp_normal
    exp_d_plane = -exp_d_plane
    exp_signed_dist = -exp_signed_dist
    print("  (normal flipped: material was above plane)")

# Bucket depth from transferred skeleton
_pdepths = []
for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
    if tid in exp_top_m and bid in exp_bot_m:
        # Depth = distance from top to bottom along top normal
        _pdepths.append(float(-np.dot(exp_bot_m[bid] - exp_top_m[tid], exp_normal)))
exp_bucket_depth_m = float(np.median(_pdepths)) if _pdepths else TARGET_BUCKET_WIDTH_M * 0.4276
exp_bucket_depth_m = float(np.clip(exp_bucket_depth_m, 0.25 * DEFAULT_BUCKET_HEIGHT_M,
                                     2.50 * DEFAULT_BUCKET_HEIGHT_M))

# Fill %
_ms = exp_signed_dist[exp_material_for_vol > 0]
_mh = np.clip(-_ms, 0, exp_bucket_depth_m)
exp_pseudo_vol = float(_mh.sum())
exp_ref_count  = int((exp_reference_for_cap > 0).sum())
exp_mat_count  = int((exp_material_for_vol > 0).sum())

if exp_ref_count > 0:
    exp_pseudo_cap = exp_bucket_depth_m * exp_ref_count
    exp_fill_pct = 100.0 * exp_pseudo_vol / exp_pseudo_cap
else:
    _hc = int((exp_sampling_mask > 0).sum())
    exp_pseudo_cap = exp_bucket_depth_m * _hc
    exp_fill_pct = 100.0 * exp_pseudo_vol / exp_pseudo_cap if _hc > 0 else 0.0
exp_fill_pct = float(np.clip(exp_fill_pct, 0, 100))

# Parallel angle
_angles = []
for (a, b), (c, dk) in bp.TOP_BOTTOM_PARALLEL_EDGE_PAIRS:
    if all(k in exp_pose_for_analysis for k in [a, b, c, dk]):
        vt = exp_pose_for_analysis[b] - exp_pose_for_analysis[a]
        vb = exp_pose_for_analysis[dk] - exp_pose_for_analysis[c]
        cos = float(np.dot(vt, vb) / (np.linalg.norm(vt)*np.linalg.norm(vb)+1e-9))
        _angles.append(float(np.degrees(np.arccos(np.clip(abs(cos), 0, 1)))))
exp_parallel_deg = float(np.mean(_angles)) if _angles else float('nan')

print(f'EXP Step 4 (transferred skeleton):')
print(f'  Scale:     {exp_scale:.4f}')
print(f'  Width far: {_wf*exp_scale:.3f} m')
print(f'  Width cls: {_wc*exp_scale:.3f} m')
print(f'  Depth:     {exp_bucket_depth_m:.3f} m')
print(f'  Parallel:  {exp_parallel_deg:.2f} deg')
print(f'  Material:  {exp_mat_count} px')
print(f'  Reference: {exp_ref_count} px')
print(f'\\n  >>> FILL: {exp_fill_pct:.1f}% <<<')

# Save
pd.DataFrame([{
    'frame': EXP_FRAME, 'fill_percent': round(exp_fill_pct,2),
    'bucket_depth_m': round(exp_bucket_depth_m,4), 'scale': round(exp_scale,4),
    'width_far_m': round(_wf*exp_scale,4), 'width_close_m': round(_wc*exp_scale,4),
    'parallel_deg': round(exp_parallel_deg,2),
    'material_px': exp_mat_count, 'reference_px': exp_ref_count,
    'pose_raw': len(exp_pose_raw), 'pose_total': len(exp_pose_for_analysis),
    'skeleton_source': 'transferred',
}]).to_csv(OUTPUT_DIR / f'{EXP_FRAME}_step4_metrics.csv', index=False)
np.save(OUTPUT_DIR / f'{EXP_FRAME}_step4_signed_dist.npy', exp_signed_dist)
_vr = []
for kid in bp.TOP_IDS:
    p = exp_top_m[kid]; _vr.append({'id':kid,'name':bp.KPT_NAMES[kid],'group':'top','X':p[0],'Y':p[1],'Z':p[2]})
for kid in bp.BOTTOM_IDS:
    if kid in exp_bot_m:
        p = exp_bot_m[kid]; _vr.append({'id':kid,'name':bp.KPT_NAMES[kid],'group':'bottom','X':p[0],'Y':p[1],'Z':p[2]})
pd.DataFrame(_vr).to_csv(OUTPUT_DIR / f'{EXP_FRAME}_step4_prism_vertices.csv', index=False)
'''

# ── Cell 32: batch with same fixes ──
cell32_src = '''# -- Batch: transferred pipeline on all candidate frames --

BATCH_POSE_DIR  = Path(r"C:\\Users\\valik\\OneDrive\\Desktop\\1-pose\\labels\\train\\frames")
BATCH_IMAGE_DIR = Path(r"C:\\Users\\valik\\OneDrive\\Desktop\\1-pose\\images\\train\\frames")
BATCH_SEG_DIR   = Path(r"C:\\Users\\valik\\OneDrive\\Desktop\\1-seg\\labels\\train\\frames")

def run_transferred_pipeline(frame_name, pose_dir, image_dir, seg_dir, backend_ref, output_dir):
    """Run Steps 1-4 with transferred bottom skeleton on a single frame."""
    import traceback as _tb

    pose_label = pose_dir / f"{frame_name}.txt"
    seg_label  = seg_dir  / f"{frame_name}.txt"
    img_path   = None
    for ext in ('.jpg', '.png', '.jpeg'):
        p = image_dir / f"{frame_name}{ext}"
        if p.exists():
            img_path = p; break
    if img_path is None:
        print(f"  [{frame_name}] SKIP: image not found"); return None

    try:
        # Step 1: load
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  [{frame_name}] SKIP: cannot read image"); return None
        fh, fw = img_bgr.shape[:2]

        f_pose_raw = bp.parse_pose_label_file(pose_label)
        f_seg_raw  = bp.parse_seg_label_file(seg_label)

        def mk_mask(cls):
            if cls not in f_seg_raw or not f_seg_raw[cls]:
                return np.zeros((fh, fw), dtype=np.uint8)
            poly = bp.choose_largest_polygon(f_seg_raw[cls])
            return bp.rasterize_poly_mask(poly, fw, fh)

        f_mat = mk_mask(MATERIAL_CLASS)
        f_inn = mk_mask(INNER_CLASS)
        f_out = mk_mask(OUTER_CLASS)
        f_bkt = np.clip(f_mat.astype(int)+f_inn+f_out, 0, 1).astype(np.uint8)

        # Step 2: depth
        f_pm_raw, _ = backend_ref.infer(frame_name, img_bgr)
        if f_pm_raw.shape[:2] != (fh, fw):
            f_pm_raw = cv2.resize(f_pm_raw, (fw, fh), interpolation=cv2.INTER_LINEAR)
        f_pm_raw = f_pm_raw.astype(np.float32)

        # Step 3: transfer
        f_pose = {k: v.copy() for k, v in f_pose_raw.items()}
        for k in bp.TOP_IDS:
            if k not in f_pose:
                _inf = bp.infer_missing_points(f_pose_raw, fw, fh,
                                                pnp_fov_deg=90.0, pnp_focal_scale=0.0)
                for kk in bp.TOP_IDS:
                    if kk not in f_pose and kk in _inf:
                        f_pose[kk] = _inf[kk].astype(np.float32)
                break

        f_top3d_raw = exp_sample_points3d(f_pm_raw, f_pose, bp.TOP_IDS, fw, fh,
                                           window_radius=ROBUST_KPT_WINDOW_PX, sample_mask=None)
        if not all(k in f_top3d_raw for k in bp.TOP_IDS):
            print(f"  [{frame_name}] SKIP: missing top 3D"); return None

        wf = float(np.linalg.norm(f_top3d_raw[bp.TOP_IDS[1]] - f_top3d_raw[bp.TOP_IDS[0]]))
        wc = float(np.linalg.norm(f_top3d_raw[bp.TOP_IDS[3]] - f_top3d_raw[bp.TOP_IDS[2]]))
        wm = (wf + wc) / 2
        f_scale = TARGET_BUCKET_WIDTH_M / wm if wm > 1e-6 else 1.0

        f_pm_m = f_pm_raw * f_scale
        f_top_m = {k: v*f_scale for k, v in f_top3d_raw.items()}

        # Transfer bottom from calibration
        f_cen, f_u, f_v, f_n = exp_build_top_basis(f_top_m, None, prefer_n=exp_calib_n)
        f_bot_m = {}
        for bid in bp.BOTTOM_IDS:
            if bid in exp_bottom_local_coords:
                cu, cv, cw = exp_bottom_local_coords[bid]
                f_bot_m[bid] = (f_cen + cu*f_u + cv*f_v + cw*f_n).astype(np.float32)

        # Parallel fix
        if all(bid in f_bot_m for bid in bp.BOTTOM_IDS):
            _blf = bp.PAIR_TOP_TO_BOTTOM[bp.TOP_IDS[0]]
            _brf = bp.PAIR_TOP_TO_BOTTOM[bp.TOP_IDS[1]]
            _brc = bp.PAIR_TOP_TO_BOTTOM[bp.TOP_IDS[2]]
            _blc = bp.PAIR_TOP_TO_BOTTOM[bp.TOP_IDS[3]]
            _vc = (f_bot_m[_brc] - f_bot_m[_blc]).astype(np.float32)
            f_bot_m[_brf] = (f_bot_m[_blf] + _vc).astype(np.float32)

        # Project bottom onto bottom plane
        _ba = np.array([f_bot_m[bid] for bid in bp.BOTTOM_IDS if bid in f_bot_m], dtype=np.float32)
        _bp_plane = bp.fit_plane(_ba) if _ba.shape[0] >= 3 else None
        if _bp_plane is not None:
            _nb, _db = _bp_plane
            _nb = _nb.astype(np.float32)
            if float(np.dot(_nb, f_n)) < 0:
                _nb = -_nb; _db = -_db
            for bid in list(f_bot_m.keys()):
                f_bot_m[bid] = exp_project_to_plane(f_bot_m[bid], _nb, _db)

        # Backproject bottom 3D -> 2D via nearest-neighbor in point_map
        _mys, _mxs = np.where(f_bkt > 0)
        if len(_mys) > 0:
            _pm_at = f_pm_m[_mys, _mxs]
            _val = np.all(np.isfinite(_pm_at), axis=1)
            _pm_v = _pm_at[_val]; _ys_v = _mys[_val]; _xs_v = _mxs[_val]
            for kid in bp.BOTTOM_IDS:
                if kid in f_bot_m and len(_pm_v) > 0:
                    _d = np.linalg.norm(_pm_v - f_bot_m[kid][None,:], axis=1)
                    _b = int(np.argmin(_d))
                    f_pose[kid] = np.array([int(_xs_v[_b])/max(fw-1,1),
                                            int(_ys_v[_b])/max(fh-1,1)], dtype=np.float32)

        # Step 4: reconstruction
        f_hull = bp.build_bucket_mask_from_points(f_pose, fw, fh)
        f_seg_bkt = np.clip(f_mat.astype(int)+f_inn+f_out, 0, 1).astype(np.uint8)
        f_samp = f_seg_bkt & f_hull
        f_mat_vol = f_mat & f_samp
        f_ref_cap = f_inn & f_samp

        f_top_arr = np.array([f_top_m[k] for k in bp.TOP_IDS])
        f_norm, f_d = bp.fit_plane(f_top_arr)
        f_sdist = (f_pm_m @ f_norm + f_d).astype(np.float32)

        # Fix normal orientation
        _msd = f_sdist[f_mat_vol > 0]
        _msd = _msd[np.isfinite(_msd)]
        if len(_msd) > 0 and float(np.median(_msd)) > 0:
            f_norm = -f_norm; f_d = -f_d; f_sdist = -f_sdist

        # Bucket depth along normal
        pdepths = []
        for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
            if tid in f_top_m and bid in f_bot_m:
                pdepths.append(float(-np.dot(f_bot_m[bid] - f_top_m[tid], f_norm)))
        f_depth_m = float(np.median(pdepths)) if pdepths else TARGET_BUCKET_WIDTH_M * 0.4276
        f_depth_m = float(np.clip(f_depth_m, 0.25*DEFAULT_BUCKET_HEIGHT_M,
                                    2.50*DEFAULT_BUCKET_HEIGHT_M))

        ms = f_sdist[f_mat_vol > 0]
        mh = np.clip(-ms, 0, f_depth_m)
        pvol = float(mh.sum())
        ref_cnt = int((f_ref_cap > 0).sum())
        mat_cnt = int((f_mat_vol > 0).sum())

        if ref_cnt > 0:
            pcap = f_depth_m * ref_cnt
            fill = 100.0 * pvol / pcap
        else:
            hc = int((f_samp > 0).sum())
            pcap = f_depth_m * hc
            fill = 100.0 * pvol / pcap if hc > 0 else 0.0
        fill = float(np.clip(fill, 0, 100))

        # Visualization
        def _col(dm, mask=None, pl=5, ph=95):
            v = dm[np.isfinite(dm)]
            if len(v)==0: return np.zeros((*dm.shape,3), np.uint8)
            lo,hi = np.percentile(v,pl), np.percentile(v,ph)
            n = np.clip((dm-lo)/max(hi-lo,1e-6),0,1)
            c = cv2.applyColorMap((n*255).astype(np.uint8), cv2.COLORMAP_TURBO)
            if mask is not None: c[mask==0] = 0
            return c

        ov = _col(f_pm_m[:,:,2], f_bkt)
        ov[f_mat_vol>0] = (0.6*ov[f_mat_vol>0]+0.4*np.array([0,200,0])).astype(np.uint8)
        if ref_cnt>0:
            ov[f_ref_cap>0] = (0.7*ov[f_ref_cap>0]+0.3*np.array([200,200,0])).astype(np.uint8)
        for a,b in bp.SKELETON_EDGES:
            if a in f_pose and b in f_pose:
                pa = (int(f_pose[a][0]*(fw-1)), int(f_pose[a][1]*(fh-1)))
                pb = (int(f_pose[b][0]*(fw-1)), int(f_pose[b][1]*(fh-1)))
                is_top = a in set(bp.TOP_IDS) and b in set(bp.TOP_IDS)
                is_bot = a in set(bp.BOTTOM_IDS) and b in set(bp.BOTTOM_IDS)
                ec = (0,255,0) if is_top else ((255,200,0) if is_bot else (0,200,200))
                cv2.line(ov, pa, pb, ec, 2)
        for kid, pt in f_pose.items():
            px, py = int(pt[0]*(fw-1)), int(pt[1]*(fh-1))
            c = (0,255,255) if kid in f_pose_raw and kid in set(bp.TOP_IDS) else \\
                (255,100,0) if kid in f_pose_raw else (255,165,0)
            cv2.circle(ov, (px,py), 8, c, -1)
            cv2.circle(ov, (px,py), 8, (0,0,0), 2)
        cv2.putText(ov, f'FILL: {fill:.1f}%', (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3)
        cv2.putText(ov, f'depth:{f_depth_m:.2f}m scale:{f_scale:.1f}x',
                    (20,90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.imwrite(str(output_dir / f'{frame_name}_step4_overlay.png'),
                    np.hstack([img_bgr, ov]))

        metrics = {
            'frame': frame_name, 'fill_percent': round(fill, 2),
            'bucket_depth_m': round(f_depth_m, 4), 'scale': round(f_scale, 4),
            'width_far_m': round(wf*f_scale, 4), 'width_close_m': round(wc*f_scale, 4),
            'material_px': mat_cnt, 'reference_px': ref_cnt,
            'pose_raw': len(f_pose_raw), 'pose_total': len(f_pose),
            'skeleton_source': 'transferred',
        }
        pd.DataFrame([metrics]).to_csv(output_dir / f'{frame_name}_step4_metrics.csv', index=False)

        print(f"  [{frame_name}] FILL: {fill:.1f}%  depth={f_depth_m:.2f}m  "
              f"scale={f_scale:.1f}x  mat={mat_cnt}  ref={ref_cnt}")
        return metrics

    except Exception as e:
        print(f"  [{frame_name}] ERROR: {e}")
        _tb.print_exc()
        return None


# -- Run batch --
batch_frames = sorted([p.stem for p in BATCH_POSE_DIR.glob("*.txt")])
print(f"Batch: {len(batch_frames)} frames in {BATCH_POSE_DIR}")
print(f"  Frames: {batch_frames}\\n")

batch_results = []
for fname in batch_frames:
    m = run_transferred_pipeline(fname, BATCH_POSE_DIR, BATCH_IMAGE_DIR, BATCH_SEG_DIR,
                                  backend, OUTPUT_DIR)
    if m is not None:
        batch_results.append(m)

print(f"\\n{'='*60}")
print(f"  BATCH DONE: {len(batch_results)} / {len(batch_frames)} frames")
print(f"{'='*60}")
'''


def make_code_cell(source):
    lines = source.split('\n')
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + '\n' for line in lines]
    }

# Apply
nb['cells'][27] = make_code_cell(cell27_src)
nb['cells'][28] = make_code_cell(cell28_src)
nb['cells'][32] = make_code_cell(cell32_src)

with open('pipeline_bucket_step_by_step.ipynb', 'wb') as f:
    f.write(json.dumps(nb, ensure_ascii=False, indent=1).encode('utf-8'))

print(f"Updated cells 27, 28, 32 in notebook ({len(nb['cells'])} cells)")
print("Fixes applied:")
print("  1. Cell 27: nearest-neighbor backprojection + parallel fix + bottom plane projection")
print("  2. Cell 28: normal orientation flip check + depth along normal")
print("  3. Cell 32: same fixes in batch function")
