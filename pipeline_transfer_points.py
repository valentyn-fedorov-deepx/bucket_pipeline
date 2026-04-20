"""
Method A CLI:  TRANSFER 4 bottom keypoints from a reference (empty) frame to
every target, then compute fill% from the (top, bottom) prism.

The reference frame gives us a calibration: it has 4 top keypoints + 4 bottom
keypoints whose positions in the reference's local (u, v, n) basis are fixed
parameters of the bucket shape. For a target frame we only need 4 top
keypoints; the bottom keypoints are synthesised by placing them at the same
(cu, cv, cn) offsets in the target's own local basis. Fill% is then an
integral of material height below the top plane, clipped to the transferred
bucket depth.

Usage
-----
python pipeline_transfer_points.py \
    --pose-root  /path/to/bucket-pose \
    --seg-root   /path/to/bucket-seg \
    --pose-split bucket_new \
    --seg-split  bucket_new \
    --output-dir transfer_outputs \
    --device auto \
    --resolution-level 9 \
    --save-3d --save-overlay --cache-pointmaps
"""
from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import bucket_volume_pipeline as bp
import pipeline_common as pc


# ---------------------------------------------------------------------------
# Reference calibration (top + bottom 3D in metric world + local basis)
# ---------------------------------------------------------------------------
def build_reference_calibration(
    layout: pc.DatasetLayout,
    reference_frame: str,
    backend: Any,
    cache_dir: Optional[Path],
    output_dir: Path,
    cache_suffix: str = "",
) -> Dict[str, Any]:
    ref = pc.load_frame(reference_frame, layout)
    w, h = ref["width"], ref["height"]
    pose_full = pc.ensure_pose_complete(ref["pose_raw"], w, h)
    pm, _ = pc.infer_point_map(reference_frame, ref["image_bgr"], backend, cache_dir=cache_dir,
                                cache_suffix=cache_suffix)

    top_raw = pc.robust_sample_points3d(pm, pose_full, bp.TOP_IDS, w, h)
    bot_raw = pc.robust_sample_points3d(pm, pose_full, bp.BOTTOM_IDS, w, h)
    if set(bp.TOP_IDS) - set(top_raw.keys()):
        raise RuntimeError(f"reference top 3D missing: {set(bp.TOP_IDS) - set(top_raw.keys())}")

    ref_scale = pc.scale_to_metric(top_raw)
    top_m = {k: v * ref_scale for k, v in top_raw.items()}
    bot_m_raw = {k: v * ref_scale for k, v in bot_raw.items()}

    frame_local = pc.build_local_frame(top_m)
    mat_world = (pm * ref_scale)[ref["material_mask"] & np.all(np.isfinite(pm), axis=2)]
    sign = pc.decide_into_bucket_sign(mat_world, frame_local, bot_m_raw)
    frame_local["into_bucket_sign"] = sign

    raw_visible_bottom = sorted(set(int(k) for k in ref["pose_raw"].keys()) & set(bp.BOTTOM_IDS))
    D_ref, D_src = pc.estimate_D_ref(top_m, bot_m_raw, frame_local["n_top"], sign, raw_visible_bottom)

    # Symmetric bottom in world coords: translate top by D_ref along n_in
    n_in = (-sign * frame_local["n_top"]).astype(np.float32)
    n_in = n_in / max(float(np.linalg.norm(n_in)), 1e-9)
    bot_m_sym = {
        bp.PAIR_TOP_TO_BOTTOM[tid]: (top_m[tid] + D_ref * n_in).astype(np.float32)
        for tid in bp.TOP_IDS
    }

    # Reference bottom in local basis: (cu, cv, cn) per bottom id
    # We use the SYMMETRIC bottom (not the noisy raw-sampled one) as the
    # canonical skeleton shape to transfer.
    local_basis = np.stack([frame_local["u_hat"], frame_local["v_hat"], n_in], axis=1)  # 3x3
    center = frame_local["center"].astype(np.float32)
    bot_local_coords: Dict[int, np.ndarray] = {}
    for bid, p in bot_m_sym.items():
        rel = (p - center).astype(np.float32)
        # project rel onto (u_hat, v_hat, n_in)
        cu = float(rel @ frame_local["u_hat"])
        cv = float(rel @ frame_local["v_hat"])
        cn = float(rel @ n_in)
        bot_local_coords[int(bid)] = np.array([cu, cv, cn], dtype=np.float32)

    calib = dict(
        frame=reference_frame,
        scale_to_metric=float(ref_scale),
        bucket_width_m=float(pc.TARGET_BUCKET_WIDTH_M),
        bucket_v_span_m=float(frame_local["v_span_mean"]),
        bucket_depth_m=float(D_ref),
        depth_source=D_src,
        raw_visible_bottom_ids=raw_visible_bottom,
        top_points_m={int(k): v.astype(np.float32).tolist() for k, v in top_m.items()},
        bottom_points_m_symmetric={int(k): v.astype(np.float32).tolist() for k, v in bot_m_sym.items()},
        bottom_points_m_raw_sampled={int(k): v.astype(np.float32).tolist() for k, v in bot_m_raw.items()},
        bot_local_coords={int(k): v.astype(np.float32).tolist() for k, v in bot_local_coords.items()},
        local_frame={
            "center": frame_local["center"].tolist(),
            "u_hat": frame_local["u_hat"].tolist(),
            "v_hat": frame_local["v_hat"].tolist(),
            "n_top": frame_local["n_top"].tolist(),
            "n_in": n_in.tolist(),
            "into_bucket_sign": float(sign),
        },
    )
    (output_dir / "reference_calibration.json").write_text(
        json.dumps(pc.jsonable(calib), indent=2), encoding="utf-8"
    )
    print(f"[reference] D_ref={D_ref:.3f} m ({D_src})  top width mean={pc.TARGET_BUCKET_WIDTH_M:.3f} m  "
          f"v_span_mean={frame_local['v_span_mean']:.3f} m", flush=True)
    return calib


# ---------------------------------------------------------------------------
# Transfer points + compute fill%
# ---------------------------------------------------------------------------
def transfer_and_fill(
    target: Dict[str, Any],
    calib: Dict[str, Any],
    backend: Any,
    cache_dir: Optional[Path],
    cache_suffix: str = "",
) -> Dict[str, Any]:
    w, h = target["width"], target["height"]
    pose_full = pc.ensure_pose_complete(target["pose_raw"], w, h)

    pm, moge_dt = pc.infer_point_map(target["frame"], target["image_bgr"], backend, cache_dir=cache_dir,
                                      cache_suffix=cache_suffix)

    top_raw = pc.robust_sample_points3d(pm, pose_full, bp.TOP_IDS, w, h)
    if set(bp.TOP_IDS) - set(top_raw.keys()):
        raise RuntimeError(f"target top 3D missing: {set(bp.TOP_IDS) - set(top_raw.keys())}")

    t_scale = pc.scale_to_metric(top_raw)
    pm_m = pm * t_scale
    top_m = {k: v * t_scale for k, v in top_raw.items()}
    t_frame = pc.build_local_frame(top_m)

    # Sign decision from material direction
    mat_valid = target["material_mask"] & np.all(np.isfinite(pm_m), axis=2)
    mat_world = pm_m[mat_valid]
    if len(mat_world) == 0:
        raise RuntimeError("no finite depth under material mask")
    sign = pc.decide_into_bucket_sign(mat_world, t_frame)
    t_frame["into_bucket_sign"] = sign

    # Target n_in direction
    n_in_t = (-sign * t_frame["n_top"]).astype(np.float32)
    n_in_t = n_in_t / max(float(np.linalg.norm(n_in_t)), 1e-9)
    u_t = t_frame["u_hat"]
    v_t = t_frame["v_hat"]
    center_t = t_frame["center"]

    # TRANSFER bottom points: place them at the same (cu, cv, cn) offsets
    # in target's local basis as they have in reference.
    bot_local_coords = calib["bot_local_coords"]
    bot_transferred: Dict[int, np.ndarray] = {}
    for bid_str, (cu, cv, cn) in bot_local_coords.items():
        bid = int(bid_str)
        p = (center_t + cu * u_t + cv * v_t + cn * n_in_t).astype(np.float32)
        bot_transferred[bid] = p

    # Fit top & bottom planes from transferred points
    top_arr = np.stack([top_m[k] for k in bp.TOP_IDS])
    bot_arr = np.stack([bot_transferred[k] for k in bp.BOTTOM_IDS])
    n_top_fit, d_top_fit = bp.fit_plane(top_arr)
    n_top_fit = n_top_fit.astype(np.float32)

    # Signed distance of every material pixel to the top plane (orient so
    # material is negative -> inside bucket below the plane)
    sd = (pm_m @ n_top_fit + d_top_fit).astype(np.float32)
    mat_sd = sd[mat_valid]
    if float(np.nanmedian(mat_sd)) > 0:
        n_top_fit = -n_top_fit; d_top_fit = -d_top_fit; sd = -sd
        mat_sd = -mat_sd

    # Bucket depth: median of transferred top-to-bottom distances along the
    # (newly oriented) top normal
    pair_depths: List[float] = []
    for tid, bid in bp.PAIR_TOP_TO_BOTTOM.items():
        if tid in top_m and bid in bot_transferred:
            dd = float(-np.dot(bot_transferred[bid] - top_m[tid], n_top_fit))
            if np.isfinite(dd):
                pair_depths.append(dd)
    bucket_depth_m = float(np.median(pair_depths)) if pair_depths else float(calib["bucket_depth_m"])
    bucket_depth_m = float(np.clip(bucket_depth_m, 0.25 * pc.DEFAULT_BUCKET_DEPTH_M, 2.5 * pc.DEFAULT_BUCKET_DEPTH_M))

    # Prism pixel masks (convex hull from projected 8 keypoints) to keep
    # sampling inside the bucket
    hull_mask = bp.build_bucket_mask_from_points(pose_full, w, h,
                                                  point_ids=bp.TOP_IDS + bp.BOTTOM_IDS,
                                                  min_points=4)
    bucket_shell = target["bucket_mask"]
    sampling_mask = bucket_shell & hull_mask.astype(bool)
    material_for_vol = target["material_mask"] & sampling_mask
    reference_for_cap = target["inner_mask"] & sampling_mask
    if not reference_for_cap.any():
        reference_for_cap = sampling_mask

    # Fill % (pseudo-volume / pseudo-capacity)
    mat_pixels_sd = sd[material_for_vol]
    mat_pixels_sd = mat_pixels_sd[np.isfinite(mat_pixels_sd)]
    mat_heights = np.clip(-mat_pixels_sd, 0.0, bucket_depth_m)
    pseudo_volume = float(mat_heights.sum())
    ref_count = int(reference_for_cap.sum())
    mat_count = int(material_for_vol.sum())

    if ref_count > 0:
        pseudo_capacity = bucket_depth_m * ref_count
    else:
        hull_count = int(sampling_mask.sum())
        pseudo_capacity = bucket_depth_m * max(hull_count, 1)
    fill_pct = float(np.clip(100.0 * pseudo_volume / max(pseudo_capacity, 1e-9), 0, 100))

    # parallel-edge check (target's transferred bottom should be parallel to top)
    angles: List[float] = []
    for (a, b), (c, d) in bp.TOP_BOTTOM_PARALLEL_EDGE_PAIRS:
        if a in top_m and b in top_m and c in bot_transferred and d in bot_transferred:
            vt = top_m[b] - top_m[a]
            vb = bot_transferred[d] - bot_transferred[c]
            cos = float(np.dot(vt, vb) / (np.linalg.norm(vt) * np.linalg.norm(vb) + 1e-9))
            angles.append(float(np.degrees(np.arccos(np.clip(abs(cos), 0, 1)))))
    parallel_deg = float(np.mean(angles)) if angles else float("nan")

    return dict(
        frame=target["frame"],
        moge_s=moge_dt,
        target_scale=t_scale,
        target_width_far_m=float(np.linalg.norm(top_m[bp.TOP_IDS[1]] - top_m[bp.TOP_IDS[0]])),
        target_width_close_m=float(np.linalg.norm(top_m[bp.TOP_IDS[2]] - top_m[bp.TOP_IDS[3]])),
        target_v_span_m=float(t_frame["v_span_mean"]),
        material_pixels=mat_count,
        reference_pixels=ref_count,
        bucket_depth_m=bucket_depth_m,
        parallel_deg=parallel_deg,
        pseudo_volume=pseudo_volume,
        pseudo_capacity=pseudo_capacity,
        fill_percent=fill_pct,
        top_m=top_m,
        bot_transferred=bot_transferred,
        pose_full=pose_full,
        pm_m=pm_m,
        signed_dist=sd,
        sampling_mask=sampling_mask,
        material_mask_used=material_for_vol,
        reference_mask_used=reference_for_cap,
        n_top=n_top_fit,
        d_top=d_top_fit,
        into_bucket_sign=sign,
    )


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
def _overlay_png(target: Dict[str, Any], res: Dict[str, Any], calib: Dict[str, Any],
                 out_path: Path) -> None:
    img = target["image_bgr"].copy()
    w, h = target["width"], target["height"]
    shade = img.copy()
    shade[target["material_mask"]] = (40, 230, 40)
    img = cv2.addWeighted(shade, 0.28, img, 0.72, 0)

    # Project transferred bottom 2D positions via nearest point in the depth map
    ys, xs = np.where(target["bucket_mask"])
    pm_at = res["pm_m"][ys, xs]
    valid3d = np.all(np.isfinite(pm_at), axis=1)
    pm_valid = pm_at[valid3d]
    ys_v = ys[valid3d]; xs_v = xs[valid3d]
    bot_2d: Dict[int, np.ndarray] = {}
    for bid, p in res["bot_transferred"].items():
        if len(pm_valid) == 0:
            continue
        d = np.linalg.norm(pm_valid - p[None, :], axis=1)
        best = int(np.argmin(d))
        bot_2d[int(bid)] = np.array([xs_v[best] / max(w - 1, 1),
                                      ys_v[best] / max(h - 1, 1)], dtype=np.float32)

    pose_with_bottom = dict(res["pose_full"])
    pose_with_bottom.update(bot_2d)

    for a, b in bp.SKELETON_EDGES:
        if a in pose_with_bottom and b in pose_with_bottom:
            pa = bp.norm_to_px(pose_with_bottom[a], w, h).astype(int)
            pb = bp.norm_to_px(pose_with_bottom[b], w, h).astype(int)
            if a in bp.TOP_IDS and b in bp.TOP_IDS:
                color = (60, 230, 60)
            elif a in bp.BOTTOM_IDS and b in bp.BOTTOM_IDS:
                color = (255, 200, 20)
            else:
                color = (200, 200, 200)
            cv2.line(img, tuple(pa), tuple(pb), color, 2, cv2.LINE_AA)
    for pid, pt in pose_with_bottom.items():
        px = bp.norm_to_px(pt, w, h).astype(int)
        col = (60, 230, 60) if pid in bp.TOP_IDS else (255, 200, 20)
        cv2.circle(img, tuple(px), 5, col, -1, cv2.LINE_AA)

    lines = [
        f"FILL (transfer-points): {res['fill_percent']:.1f}%",
        f"pseudo_volume={res['pseudo_volume']:.1f}   pseudo_capacity={res['pseudo_capacity']:.1f}",
        f"bucket_depth = {res['bucket_depth_m']:.3f} m  parallel_angle={res['parallel_deg']:.2f} deg",
        f"scale={res['target_scale']:.3f}  top width far={res['target_width_far_m']:.2f}m close={res['target_width_close_m']:.2f}m",
        f"material px = {res['material_pixels']}   reference px = {res['reference_pixels']}   MoGe: {res['moge_s']:.2f}s",
    ]
    y = 34
    for ln in lines:
        cv2.putText(img, ln, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, ln, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
    cv2.imwrite(str(out_path), img)


def _skeleton_3d(res: Dict[str, Any], calib: Dict[str, Any], out_path: Path) -> None:
    top_m = res["top_m"]
    bot = res["bot_transferred"]
    fig = go.Figure()
    for pa, pb, col in pc.skeleton_edges_world(top_m, bot):
        fig.add_trace(go.Scatter3d(
            x=[pa[0], pb[0]], y=[pa[1], pb[1]], z=[pa[2], pb[2]],
            mode="lines", line=dict(color=col, width=7), showlegend=False, hoverinfo="skip",
        ))
    for pool, name, color in [(top_m, "top", "#2ecc40"), (bot, "bottom (transferred)", "#ff851b")]:
        arr = np.stack(list(pool.values()))
        fig.add_trace(go.Scatter3d(
            x=arr[:, 0], y=arr[:, 1], z=arr[:, 2], mode="markers",
            marker=dict(size=6, color=color), name=name,
        ))
    fig.update_layout(
        title=(
            f"<b>Transferred skeleton</b> &mdash; {res['frame'][:48]}<br>"
            f"<sub>fill = <b>{res['fill_percent']:.1f}%</b>   bucket_depth = {res['bucket_depth_m']:.3f} m   "
            f"parallel = {res['parallel_deg']:.2f}&deg;</sub>"
        ),
        scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)", aspectmode="data"),
        height=720, margin=dict(l=0, r=0, t=80, b=0),
    )
    fig.write_html(str(out_path))


def _full_recon_3d(target: Dict[str, Any], res: Dict[str, Any], out_path: Path,
                    max_points: int = 80000, mat_cap: int = 40000) -> None:
    img_rgb = cv2.cvtColor(target["image_bgr"], cv2.COLOR_BGR2RGB)
    pm_m = res["pm_m"]
    finite = np.all(np.isfinite(pm_m), axis=2)
    mask_mat = target["material_mask"] & finite
    mask_inner = target["inner_mask"] & finite & ~target["material_mask"]
    mask_outer = target["outer_mask"] & finite & ~target["material_mask"] & ~target["inner_mask"]
    rng = np.random.default_rng(13)

    def _sample(mask, cap):
        ys, xs = np.where(mask)
        if len(ys) > cap:
            idx = rng.choice(len(ys), size=cap, replace=False)
            return ys[idx], xs[idx]
        return ys, xs

    fig = go.Figure()
    for mask, name, cap, size, op in [
        (mask_outer, "outer", max_points // 4, 1.2, 0.75),
        (mask_inner, "inner", max_points // 2, 1.4, 0.85),
        (mask_mat, "material", mat_cap, 1.6, 0.95),
    ]:
        ys, xs = _sample(mask, cap)
        if len(ys) == 0:
            continue
        pts = pm_m[ys, xs]
        rgb = img_rgb[ys, xs]
        colors = ["rgb({},{},{})".format(int(r), int(g), int(b)) for r, g, b in rgb]
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers", name=name,
            marker=dict(size=size, color=colors, opacity=op),
        ))
    for pa, pb, col in pc.skeleton_edges_world(res["top_m"], res["bot_transferred"]):
        fig.add_trace(go.Scatter3d(
            x=[pa[0], pb[0]], y=[pa[1], pb[1]], z=[pa[2], pb[2]],
            mode="lines", line=dict(color=col, width=7), showlegend=False, hoverinfo="skip",
        ))
    fig.update_layout(
        title=(
            f"<b>Full 3D reconstruction (transfer-points)</b> &mdash; {target['frame'][:48]}<br>"
            f"<sub>RGB point cloud + transferred skeleton.  fill = <b>{res['fill_percent']:.1f}%</b></sub>"
        ),
        scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)", aspectmode="data"),
        height=720, margin=dict(l=0, r=0, t=80, b=0),
    )
    fig.write_html(str(out_path))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Transfer 4 bottom keypoints from reference (Method A)")
    pc.add_common_cli(ap)
    args = ap.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (output_dir / "_cache_pointmaps") if args.cache_pointmaps else None

    layout = pc.resolve_layout(args)
    pc.load_keypoint_schema(args.pose_root)
    reference = pc.pick_reference(layout, args.reference_frame)
    print(f"[transfer-points] reference = {reference}", flush=True)

    backend, device, backend_name = pc.init_depth_backend(
        backend=args.backend,
        device=args.device,
        resolution_level=args.resolution_level,
        marigold_steps=args.marigold_steps,
        marigold_ensemble=args.marigold_ensemble,
        marigold_resolution=args.marigold_resolution,
        marigold_invert_depth=args.marigold_invert_depth,
        marigold_fov_deg=args.marigold_fov_deg,
        preprocess_profile=args.preprocess,
    )
    cache_suffix = pc.backend_cache_suffix(args)
    monitor = pc.ResourceMonitor(device=device)
    monitor.start()

    calib = build_reference_calibration(layout, reference, backend, cache_dir, output_dir,
                                         cache_suffix=cache_suffix)

    all_frames = layout.list_frames()
    targets = [f for f in all_frames if f != reference or args.include_reference_in_batch]
    if args.max_frames and args.max_frames > 0:
        targets = targets[: args.max_frames]
    print(f"[transfer-points] processing {len(targets)} frames", flush=True)

    rows: List[Dict[str, Any]] = []
    for i, fr in enumerate(targets):
        print(f"[{i+1:>4}/{len(targets)}] {fr[:60]}", flush=True)
        ft = pc.FrameTimings()
        try:
            with pc.timer() as t:
                tgt = pc.load_frame(fr, layout)
            ft.load_s = t()
            with pc.timer() as t:
                res = transfer_and_fill(tgt, calib, backend, cache_dir, cache_suffix=cache_suffix)
            ft.compute_s = t() - res["moge_s"]
            ft.moge_s = res["moge_s"]
            with pc.timer() as t:
                if args.save_overlay:
                    _overlay_png(tgt, res, calib, output_dir / f"{fr}_overlay.png")
                if args.save_3d:
                    _skeleton_3d(res, calib, output_dir / f"{fr}_skeleton_3d.html")
                if args.save_full_3d:
                    _full_recon_3d(tgt, res, output_dir / f"{fr}_full_3d_reconstruction.html",
                                    max_points=int(args.full_3d_points),
                                    mat_cap=int(args.full_3d_points // 2))
            ft.viz_s = t()
            ft.total_s = ft.load_s + ft.moge_s + ft.compute_s + ft.viz_s
            monitor.record_frame(ft)

            row = {k: v for k, v in res.items()
                   if not isinstance(v, np.ndarray) and not isinstance(v, dict)}
            row["load_s"] = round(ft.load_s, 4)
            row["moge_s"] = round(ft.moge_s, 4)
            row["compute_s"] = round(ft.compute_s, 4)
            row["viz_s"] = round(ft.viz_s, 4)
            row["total_s"] = round(ft.total_s, 4)
            row["is_reference"] = (fr == reference)
            (output_dir / f"{fr}_metrics.json").write_text(
                json.dumps(pc.jsonable(row), indent=2), encoding="utf-8"
            )
            rows.append(row)
            print(f"    fill={res['fill_percent']:5.1f}%  depth={res['bucket_depth_m']:.2f}m  "
                  f"parallel={res['parallel_deg']:.1f}  moge={ft.moge_s:.2f}s compute={ft.compute_s:.2f}s viz={ft.viz_s:.2f}s  total={ft.total_s:.2f}s",
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR: {exc}", flush=True)
            traceback.print_exc()
            rows.append(dict(frame=fr, error=str(exc)))

    stats = monitor.stop()
    if rows:
        df = pd.DataFrame(rows)
        if "fill_percent" in df.columns:
            df = df.sort_values("fill_percent", ascending=False, na_position="last")
        df.to_csv(output_dir / "summary.csv", index=False)

    report = dict(
        method="transfer_points",
        reference_frame=reference,
        backend=backend_name,
        device=device,
        resolution_level=int(args.resolution_level),
        marigold_steps=int(args.marigold_steps),
        marigold_ensemble=int(args.marigold_ensemble),
        marigold_resolution=int(args.marigold_resolution),
        torch_version=__import__("torch").__version__,
        cuda_available=bool(__import__("torch").cuda.is_available()),
        n_frames_requested=len(targets),
        n_frames_ok=int(sum(1 for r in rows if "error" not in r)),
        n_frames_failed=int(sum(1 for r in rows if "error" in r)),
        resource_stats=asdict(stats),
    )
    (output_dir / "resource_report.json").write_text(
        json.dumps(pc.jsonable(report), indent=2), encoding="utf-8"
    )
    print("")
    print(f"[transfer-points] DONE  {stats.n_frames} frames in {stats.wall_time_s:.1f}s  "
          f"({stats.frames_per_second:.2f} fps)  peak_rss={stats.peak_rss_mb:.0f} MB  "
          f"peak_vram={stats.peak_vram_mb:.0f} MB  device={device}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
