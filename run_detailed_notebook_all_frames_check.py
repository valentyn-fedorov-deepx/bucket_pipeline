from __future__ import annotations

from pathlib import Path
import json
import traceback

import numpy as np
import pandas as pd
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(r"G:\bucket_pipeline_baseline")
SOURCE_NOTEBOOK = PROJECT_ROOT / "pipeline_depth_locked_transfer_spatial_detailed.ipynb"
BATCH_OUTPUT_ROOT = PROJECT_ROOT / "depth_locked_transfer_outputs_all_frames_detailed_new_data"
BATCH_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
SEG_ROOT_OVERRIDE = Path(r"C:\Users\valik\OneDrive\Desktop\bucket-segmentation-new")
POSE_ROOT_OVERRIDE = Path(r"C:\Users\valik\OneDrive\Desktop\bucket-pose-new")

# None => all candidate frames
FRAME_LIMIT = None
INCLUDE_EMPTY_AS_FULL = False
FORCED_EMPTY_FRAME = None
FORCE_CPU = True


def load_source_code_cells(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code"]


def _replace_assignment_line(code: str, var_name: str, value_expr: str) -> str:
    out = []
    replaced = False
    for line in code.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(f"{var_name} ="):
            indent = line[: len(line) - len(stripped)]
            out.append(f"{indent}{var_name} = {value_expr}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        raise RuntimeError(f"Assignment for {var_name} not found in source cell0")
    return "\n".join(out)


def patch_source_cell0(
    cell0_code: str,
    output_dir: Path,
    full_frame_override: str | None,
    empty_frame_override: str | None,
) -> str:
    src = cell0_code
    if SEG_ROOT_OVERRIDE is not None:
        src = _replace_assignment_line(src, "SEG_ROOT", f'Path(r"{str(SEG_ROOT_OVERRIDE)}")')
    if POSE_ROOT_OVERRIDE is not None:
        src = _replace_assignment_line(src, "POSE_ROOT", f'Path(r"{str(POSE_ROOT_OVERRIDE)}")')
    src = _replace_assignment_line(src, "SEG_LABELS_DIR", 'SEG_ROOT / "labels" / "train" / "bucket_new"')
    src = _replace_assignment_line(src, "POSE_LABELS_DIR", 'POSE_ROOT / "labels" / "train" / "bucket_new"')
    src = _replace_assignment_line(src, "SEG_IMAGES_DIR", 'SEG_ROOT / "images" / "train" / "bucket_new"')
    src = _replace_assignment_line(src, "POSE_IMAGES_DIR", 'POSE_ROOT / "images" / "train" / "bucket-new"')
    src = _replace_assignment_line(src, "OUTPUT_DIR", f'Path(r"{str(output_dir)}")')
    full_expr = "None" if full_frame_override is None else json.dumps(str(full_frame_override))
    empty_expr = "None" if empty_frame_override is None else json.dumps(str(empty_frame_override))
    src = _replace_assignment_line(src, "FULL_FRAME_OVERRIDE", full_expr)
    src = _replace_assignment_line(src, "EMPTY_FRAME_OVERRIDE", empty_expr)
    return src


def sanitize_code_for_batch(code: str) -> str:
    code = code.replace("fig.show()", "pass  # suppressed in batch mode")
    code = code.replace("plt.show()", "plt.close('all')")
    if FORCE_CPU:
        code = code.replace('device="cuda"', 'device="cpu"')
        code = code.replace("device='cuda'", "device='cpu'")
        code = code.replace('device = "cuda"', 'device = "cpu"')
        code = code.replace("device = 'cuda'", "device = 'cpu'")
        code = code.replace("use_fp16=True", "use_fp16=False")
        code = code.replace("use_fp16 = True", "use_fp16 = False")
    return code


def execute_source_cells(
    source_cells: list[str],
    output_dir: Path,
    full_frame_override: str | None,
    empty_frame_override: str | None,
    max_cell_index: int | None = None,
):
    ns = {}
    for i, code in enumerate(source_cells):
        if max_cell_index is not None and i > int(max_cell_index):
            break
        c = code
        if i == 0:
            c = patch_source_cell0(
                cell0_code=c,
                output_dir=output_dir,
                full_frame_override=full_frame_override,
                empty_frame_override=empty_frame_override,
            )
        c = sanitize_code_for_batch(c)
        exec(compile(c, f"source_cell_{i}", "exec"), ns, ns)
    return ns


def save_points_selection_examples(ns: dict, out_png: Path):
    bp = ns["bp"]
    METHODS = ns["METHODS"]
    method_results = ns["method_results"]

    img_empty_bgr = ns["img_empty_bgr"]
    img_full_bgr = ns["img_full_bgr"]
    EMPTY_FRAME = ns["EMPTY_FRAME"]
    pose_empty_all = ns["pose_empty_all"]
    pose_empty_raw = ns["pose_empty_raw"]
    we, he = int(ns["we"]), int(ns["he"])
    wf, hf = int(ns["wf"]), int(ns["hf"])

    n_cols = 3
    n_rows = int(np.ceil((len(METHODS) + 1) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5.5 * n_rows))
    axes = np.array(axes).reshape(-1)

    ax0 = axes[0]
    ax0.imshow(cv2.cvtColor(img_empty_bgr, cv2.COLOR_BGR2RGB))
    ax0.set_title(f"EMPTY {EMPTY_FRAME}")
    for tid in bp.TOP_IDS:
        if tid in pose_empty_all:
            p = bp.norm_to_px(pose_empty_all[tid], we, he)
            ax0.scatter(p[0], p[1], c="red", s=55)
    for bid in bp.BOTTOM_IDS:
        if bid in pose_empty_raw:
            p = bp.norm_to_px(pose_empty_raw[bid], we, he)
            ax0.scatter(p[0], p[1], c="lime", s=55)
            ax0.text(p[0] + 3, p[1] - 3, bp.KPT_NAMES.get(bid, str(bid)), color="lime", fontsize=8)
    ax0.axis("off")

    for i, m in enumerate(METHODS, start=1):
        ax = axes[i]
        ax.imshow(cv2.cvtColor(img_full_bgr, cv2.COLOR_BGR2RGB))
        pose2d = method_results[m]["pose2d"]

        for tid in bp.TOP_IDS:
            if tid in pose2d:
                p = bp.norm_to_px(pose2d[tid], wf, hf)
                ax.scatter(p[0], p[1], c="red", s=55)
                ax.text(p[0] + 3, p[1] - 3, bp.KPT_NAMES.get(tid, str(tid)), color="red", fontsize=8)
        for bid in bp.BOTTOM_IDS:
            if bid in pose2d:
                p = bp.norm_to_px(pose2d[bid], wf, hf)
                ax.scatter(p[0], p[1], c="cyan", s=60)
                ax.text(p[0] + 3, p[1] - 3, bp.KPT_NAMES.get(bid, str(bid)), color="cyan", fontsize=8)

        title = (
            f"{m} | {method_results[m]['strategy']}\n"
            f"inside={method_results[m]['inside_ratio']:.2f}, "
            f"planes={method_results[m].get('n_side_planes', 0)}, "
            f"adj={method_results[m].get('parallel_plane_adjustments', 0)}"
        )
        ax.set_title(title)
        ax.axis("off")

    for j in range(len(METHODS) + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    fig.savefig(str(out_png), dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_run_row(ns: dict, output_dir: Path, points_png: Path) -> dict:
    method = ns.get("SELECT_METHOD_3D", ns.get("METHODS", [None])[0])
    mr = ns.get("method_results", {}).get(method, {})
    html_candidates = sorted(output_dir.glob("depth_locked_3d_*.html"))
    html_path = html_candidates[0] if html_candidates else None
    return {
        "frame": ns.get("FULL_FRAME"),
        "empty_frame": ns.get("EMPTY_FRAME"),
        "selected_method": method,
        "strategy": mr.get("strategy"),
        "fill_percent_locked": float(ns.get("fill_percent_locked", np.nan)),
        "coverage_fill_percent": float(ns.get("coverage_fill", np.nan)) if "coverage_fill" in ns else np.nan,
        "n_side_planes": int(mr.get("n_side_planes", 0)) if isinstance(mr, dict) else 0,
        "parallel_plane_adjustments": int(mr.get("parallel_plane_adjustments", 0)) if isinstance(mr, dict) else 0,
        "points_example_png": str(points_png),
        "plot3d_html": str(html_path) if html_path is not None else None,
        "output_dir": str(output_dir),
    }


def main() -> None:
    source_cells = load_source_code_cells(SOURCE_NOTEBOOK)

    probe_dir = BATCH_OUTPUT_ROOT / "_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    probe_ns = execute_source_cells(
        source_cells=source_cells,
        output_dir=probe_dir,
        full_frame_override=None,
        empty_frame_override=FORCED_EMPTY_FRAME,
        max_cell_index=1,
    )

    frames_df = probe_ns["frames_df"].copy()
    empty_frame = str(FORCED_EMPTY_FRAME) if FORCED_EMPTY_FRAME else str(probe_ns["EMPTY_FRAME"])
    frames_to_run_df = frames_df[frames_df["has_image"] == 1].copy().sort_values("coverage", ascending=False)
    if not INCLUDE_EMPTY_AS_FULL:
        frames_to_run_df = frames_to_run_df[frames_to_run_df["frame"] != empty_frame]
    if FRAME_LIMIT is not None:
        frames_to_run_df = frames_to_run_df.head(int(FRAME_LIMIT))
    frames_to_run = frames_to_run_df["frame"].tolist()

    print("SOURCE_NOTEBOOK:", SOURCE_NOTEBOOK)
    print("BATCH_OUTPUT_ROOT:", BATCH_OUTPUT_ROOT)
    print("EMPTY_FRAME used:", empty_frame)
    print("frames to run:", len(frames_to_run))
    print(frames_to_run_df.to_string(index=False))

    rows = []
    for i, frame in enumerate(frames_to_run, start=1):
        print(f"\n[{i}/{len(frames_to_run)}] frame={frame}")
        frame_out_dir = BATCH_OUTPUT_ROOT / frame
        frame_out_dir.mkdir(parents=True, exist_ok=True)
        try:
            ns = execute_source_cells(
                source_cells=source_cells,
                output_dir=frame_out_dir,
                full_frame_override=frame,
                empty_frame_override=empty_frame,
                max_cell_index=None,
            )
            points_png = frame_out_dir / f"points_selection_examples_{frame}.png"
            save_points_selection_examples(ns, points_png)
            row = build_run_row(ns, frame_out_dir, points_png)
            row["status"] = "ok"
            row["error"] = ""
        except Exception as exc:
            traceback.print_exc(limit=1)
            row = {
                "frame": frame,
                "empty_frame": empty_frame,
                "status": "error",
                "error": str(exc),
                "output_dir": str(frame_out_dir),
            }
        rows.append(row)

    batch_df = pd.DataFrame(rows)
    if not batch_df.empty and "status" in batch_df.columns:
        batch_df = batch_df.sort_values(["status", "frame"], ascending=[True, True])

    summary_path = BATCH_OUTPUT_ROOT / "batch_all_frames_summary.csv"
    batch_df.to_csv(summary_path, index=False)

    print("\nSaved summary:", summary_path)
    if not batch_df.empty:
        print(batch_df.to_string(index=False))
    ok_count = int((batch_df["status"] == "ok").sum()) if not batch_df.empty else 0
    print(f"\ndone: {ok_count}/{len(batch_df)} frames ok")


if __name__ == "__main__":
    main()
