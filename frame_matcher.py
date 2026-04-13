"""
Frame matcher: find the video frame whose bucket pose best matches
the reference (empty-bucket) frame.

Metrics
-------
1. Procrustes distance  – shape similarity of top-4 keypoints
                          after removing translation + scale + rotation.
2. Scale ratio          – relative bucket size in image (closer to 1.0 = better).
3. Center offset        – how far the bucket centroid shifted in normalised coords.
4. Keypoint count       – how many of the 8 keypoints are visible (more = better).
5. Image sharpness      – Laplacian variance (higher = sharper).

Composite score = weighted combination (lower = better match).

Usage
-----
    python frame_matcher.py \
        --ref-label  _staging_pose_new/labels/train/bucket_frames/vid_...323.txt \
        --cand-dir   C:/Users/valik/Downloads/video-pose/labels/train/video-frames \
        --image-dir  C:/Users/valik/Downloads/video-pose/images/train/video-frames \
        --seg-dir    C:/Users/valik/Downloads/video-seg/labels/train/video-frames \
        --top-n 5 --output match_ranking.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Re-use constants and parser from the main pipeline
import bucket_volume_pipeline as bp

# ── Keypoint helpers ─────────────────────────────────────────────

TOP_IDS_SET = set(bp.TOP_IDS)       # {0, 1, 2, 3}
BOTTOM_IDS_SET = set(bp.BOTTOM_IDS) # {4, 5, 6, 7}


def load_pose(label_path: Path) -> Dict[int, np.ndarray]:
    """Load normalised keypoints from a YOLO-pose .txt label."""
    return bp.parse_pose_label_file(label_path)


# ── Procrustes ───────────────────────────────────────────────────

def procrustes_distance(
    pts_ref: Dict[int, np.ndarray],
    pts_cand: Dict[int, np.ndarray],
    use_ids: Optional[set] = None,
) -> Tuple[float, dict]:
    """
    Compute Procrustes distance on shared keypoints.

    Parameters
    ----------
    pts_ref, pts_cand : {kpt_id: [x, y]}  (normalised 0-1 coords)
    use_ids : restrict comparison to these IDs (default: TOP_IDS)

    Returns
    -------
    distance : float   (lower = more similar; inf if < 3 common points)
    info     : dict     with extra metrics
    """
    if use_ids is None:
        use_ids = TOP_IDS_SET

    common = sorted(set(pts_ref) & set(pts_cand) & use_ids)
    if len(common) < 3:
        return float("inf"), {"common_keypoints": len(common)}

    ref = np.array([pts_ref[k] for k in common], dtype=np.float64)
    cand = np.array([pts_cand[k] for k in common], dtype=np.float64)

    # centroid
    ref_mu = ref.mean(axis=0)
    cand_mu = cand.mean(axis=0)
    ref_c = ref - ref_mu
    cand_c = cand - cand_mu

    # scale (Frobenius norm)
    ref_s = np.linalg.norm(ref_c)
    cand_s = np.linalg.norm(cand_c)
    if ref_s < 1e-9 or cand_s < 1e-9:
        return float("inf"), {"common_keypoints": len(common)}

    ref_n = ref_c / ref_s
    cand_n = cand_c / cand_s

    # optimal rotation via SVD
    M = cand_n.T @ ref_n
    U, S, Vt = np.linalg.svd(M)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, np.sign(d)])
    R = Vt.T @ D @ U.T

    cand_aligned = cand_n @ R
    dist = float(np.sqrt(np.mean(np.sum((ref_n - cand_aligned) ** 2, axis=1))))

    return dist, {
        "common_keypoints": len(common),
        "scale_ratio": cand_s / ref_s,
        "center_offset": float(np.linalg.norm(ref_mu - cand_mu)),
        "rotation_deg": float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))),
    }


# ── Quality metrics ──────────────────────────────────────────────

def image_sharpness(image_path: Path) -> float:
    """Laplacian-variance sharpness (higher = sharper)."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def quad_regularity(pts: Dict[int, np.ndarray]) -> float:
    """
    How 'rectangular' the top quad is.
    Ratio of shorter diagonal / longer diagonal (1.0 = perfect rectangle).
    Returns 0 if < 4 top points.
    """
    top = sorted(set(pts) & TOP_IDS_SET)
    if len(top) < 4:
        return 0.0
    # order: TLF(2), TRF(0), TRC(1), TLC(3) — same as TOP_IDS
    corners = np.array([pts[k] for k in bp.TOP_IDS], dtype=np.float64)
    d1 = np.linalg.norm(corners[0] - corners[2])  # TLF-TRC
    d2 = np.linalg.norm(corners[1] - corners[3])  # TRF-TLC
    if max(d1, d2) < 1e-9:
        return 0.0
    return min(d1, d2) / max(d1, d2)


def seg_coverage(seg_label_path: Path) -> float:
    """
    Total polygon area from segmentation label (normalised, 0-1 space).
    Higher = better segmentation coverage.
    """
    if not seg_label_path.exists():
        return 0.0
    polys = bp.parse_seg_label_file(seg_label_path)
    total = 0.0
    for cls_id, poly_list in polys.items():
        for poly in poly_list:
            # Shoelace formula in normalised coords
            x, y = poly[:, 0], poly[:, 1]
            total += 0.5 * abs(float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
                                     + x[-1] * y[0] - x[0] * y[-1]))
    return total


# ── Composite scoring ────────────────────────────────────────────

def composite_score(
    procrustes_dist: float,
    scale_ratio: float,
    center_offset: float,
    n_keypoints: int,
    sharpness: float,
    max_sharpness: float,
    regularity: float,
    seg_area: float,
) -> float:
    """
    Weighted score (lower = better).

    Weights tuned for bucket matching:
      - pose shape is most important
      - scale/center matter for transfer quality
      - sharpness and keypoint count are tie-breakers
    """
    # scale deviation from 1.0
    scale_penalty = abs(scale_ratio - 1.0)

    # normalise sharpness to [0, 1], invert so lower = better
    sharp_norm = 1.0 - (sharpness / max(max_sharpness, 1.0))

    # keypoint bonus: 0 for 4 top points, penalty for fewer
    kpt_penalty = max(0, 4 - n_keypoints) * 0.2

    score = (
        3.0 * procrustes_dist
        + 1.5 * scale_penalty
        + 1.0 * center_offset
        + 0.5 * sharp_norm
        + 0.5 * kpt_penalty
        + 0.3 * (1.0 - regularity)
        + 0.3 * (1.0 - min(seg_area * 10, 1.0))  # seg coverage bonus
    )
    return score


# ── Main matching logic ──────────────────────────────────────────

def match_frames(
    ref_label: Path,
    cand_dir: Path,
    image_dir: Optional[Path] = None,
    seg_dir: Optional[Path] = None,
    top_n: int = 5,
) -> List[dict]:
    """
    Compare all candidate frames against reference and return ranked list.
    """
    ref_pose = load_pose(ref_label)
    if not ref_pose:
        print(f"ERROR: no keypoints in reference label {ref_label}")
        return []

    ref_top_count = len(set(ref_pose) & TOP_IDS_SET)
    print(f"Reference: {ref_label.stem}")
    print(f"  keypoints: {sorted(ref_pose.keys())} ({ref_top_count} top, {len(ref_pose) - ref_top_count} bottom)")
    print()

    # collect candidates
    cand_labels = sorted(cand_dir.glob("*.txt"))
    if not cand_labels:
        print(f"No .txt labels found in {cand_dir}")
        return []

    print(f"Candidates: {len(cand_labels)} frames in {cand_dir}")
    print()

    results = []
    for lbl in cand_labels:
        cand_pose = load_pose(lbl)
        if not cand_pose:
            continue

        dist, info = procrustes_distance(ref_pose, cand_pose)
        n_top = len(set(cand_pose) & TOP_IDS_SET)
        n_bot = len(set(cand_pose) & BOTTOM_IDS_SET)

        # sharpness (if images available)
        sharpness = 0.0
        if image_dir:
            for ext in (".png", ".jpg", ".jpeg"):
                img_path = image_dir / (lbl.stem + ext)
                if img_path.exists():
                    sharpness = image_sharpness(img_path)
                    break

        reg = quad_regularity(cand_pose)

        seg_area = 0.0
        if seg_dir:
            seg_path = seg_dir / lbl.name
            seg_area = seg_coverage(seg_path)

        results.append({
            "frame": lbl.stem,
            "procrustes_dist": dist,
            "scale_ratio": info.get("scale_ratio", 0.0),
            "center_offset": info.get("center_offset", 0.0),
            "rotation_deg": info.get("rotation_deg", 0.0),
            "common_top_kpts": info.get("common_keypoints", 0),
            "total_kpts": len(cand_pose),
            "top_kpts": n_top,
            "bot_kpts": n_bot,
            "sharpness": sharpness,
            "quad_regularity": reg,
            "seg_coverage": seg_area,
        })

    if not results:
        print("No valid candidates found.")
        return []

    # compute composite score
    max_sharp = max(r["sharpness"] for r in results) if results else 1.0
    for r in results:
        r["score"] = composite_score(
            r["procrustes_dist"],
            r["scale_ratio"],
            r["center_offset"],
            r["common_top_kpts"],
            r["sharpness"],
            max_sharp,
            r["quad_regularity"],
            r["seg_coverage"],
        )

    results.sort(key=lambda r: r["score"])

    # print top-N
    print(f"{'Rank':>4}  {'Frame':<40s}  {'Score':>6}  {'Procr':>6}  {'Scale':>6}  "
          f"{'CentOff':>7}  {'Rot°':>6}  {'Kpts':>4}  {'Sharp':>8}  {'SegCov':>6}")
    print("-" * 120)
    for i, r in enumerate(results[:top_n]):
        print(f"{i+1:>4}  {r['frame']:<40s}  {r['score']:6.4f}  {r['procrustes_dist']:6.4f}  "
              f"{r['scale_ratio']:6.3f}  {r['center_offset']:7.4f}  {r['rotation_deg']:6.1f}  "
              f"{r['total_kpts']:>4}  {r['sharpness']:8.1f}  {r['seg_coverage']:6.4f}")

    return results


# ── Visualisation ────────────────────────────────────────────────

def visualise_match(
    ref_label: Path,
    ref_image_dir: Path,
    cand_label: Path,
    cand_image_dir: Path,
    output_path: Path,
):
    """Side-by-side comparison of reference and best-match frames."""
    ref_pose = load_pose(ref_label)
    cand_pose = load_pose(cand_label)

    # find images
    ref_img = cand_img = None
    for ext in (".png", ".jpg", ".jpeg"):
        p = ref_image_dir / (ref_label.stem + ext)
        if p.exists():
            ref_img = cv2.imread(str(p))
            break
    for ext in (".png", ".jpg", ".jpeg"):
        p = cand_image_dir / (cand_label.stem + ext)
        if p.exists():
            cand_img = cv2.imread(str(p))
            break

    if ref_img is None or cand_img is None:
        print("Cannot create visualisation — image(s) not found.")
        return

    h1, w1 = ref_img.shape[:2]
    h2, w2 = cand_img.shape[:2]

    # draw keypoints on both
    colors = {
        "top": (0, 255, 255),     # yellow
        "bottom": (255, 100, 0),  # blue
    }
    for img, pose, (h, w) in [(ref_img, ref_pose, (h1, w1)),
                               (cand_img, cand_pose, (h2, w2))]:
        for kid, pt in pose.items():
            px, py = int(pt[0] * w), int(pt[1] * h)
            c = colors["top"] if kid in TOP_IDS_SET else colors["bottom"]
            cv2.circle(img, (px, py), 8, c, -1)
            cv2.circle(img, (px, py), 8, (0, 0, 0), 2)
            cv2.putText(img, bp.KPT_NAMES.get(kid, str(kid)),
                        (px + 10, py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)

        # draw skeleton
        for a, b in bp.SKELETON_EDGES:
            if a in pose and b in pose:
                pa = (int(pose[a][0] * w), int(pose[a][1] * h))
                pb = (int(pose[b][0] * w), int(pose[b][1] * h))
                cv2.line(img, pa, pb, (0, 200, 0), 2)

    # resize to same height
    target_h = max(h1, h2)
    if h1 != target_h:
        ref_img = cv2.resize(ref_img, (int(w1 * target_h / h1), target_h))
    if h2 != target_h:
        cand_img = cv2.resize(cand_img, (int(w2 * target_h / h2), target_h))

    # labels
    cv2.putText(ref_img, "REFERENCE (empty)", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.putText(cand_img, "BEST MATCH (full)", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2)

    combined = np.hstack([ref_img, cand_img])
    cv2.imwrite(str(output_path), combined)
    print(f"Visualisation saved: {output_path}")


# ── CLI ──────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Find best pose-matching frame from video")
    p.add_argument("--ref-label", type=Path, required=True,
                   help="Path to reference frame pose label (.txt)")
    p.add_argument("--cand-dir", type=Path, required=True,
                   help="Directory with candidate pose labels (.txt)")
    p.add_argument("--image-dir", type=Path, default=None,
                   help="Directory with candidate images (for sharpness)")
    p.add_argument("--seg-dir", type=Path, default=None,
                   help="Directory with candidate seg labels")
    p.add_argument("--top-n", type=int, default=10,
                   help="Show top N matches (default: 10)")
    p.add_argument("--output", type=Path, default=Path("match_ranking.csv"),
                   help="Output CSV path")
    args = p.parse_args()

    results = match_frames(
        ref_label=args.ref_label,
        cand_dir=args.cand_dir,
        image_dir=args.image_dir,
        seg_dir=args.seg_dir,
        top_n=args.top_n,
    )

    if results and args.output:
        keys = results[0].keys()
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(results)
        print(f"\nFull ranking saved: {args.output} ({len(results)} frames)")


if __name__ == "__main__":
    main()
