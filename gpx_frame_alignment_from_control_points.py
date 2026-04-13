from __future__ import annotations

import csv
import json
import math
import re
import xml.etree.ElementTree as ET
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Iterable, List


@dataclass(frozen=True)
class GPXPoint:
    index: int
    time_utc: datetime
    lat: float
    lon: float
    ele: float | None


@dataclass(frozen=True)
class Anchor:
    frame_filename: str
    gpx_time_utc: datetime
    lat: float
    lon: float
    ele: float


@dataclass(frozen=True)
class FramePoint:
    global_index: int
    filename: str
    timestamp_utc: datetime


GPX_FILE = Path(r"C:\Users\valik\Downloads\02-Apr-2026-1524.gpx")
FRAMES_DIR = Path(
    r"C:\Users\valik\Downloads\meters_1200_Brandon_walk\2026_04_02_18_36_34_decoded_demosaic\rgb\8_bit"
)
OUTPUT_DIR = Path(r"G:\bucket_pipeline_baseline\gpx_alignment_outputs")

ANCHORS: List[Anchor] = [
    Anchor(
        frame_filename="2026_04_02_18_38_00_693764_et_766707_iso_100_rgb.png",
        gpx_time_utc=datetime.fromisoformat("2026-04-02T19:00:36+00:00"),
        lat=28.5587364134079,
        lon=-81.55822063090572,
        ele=39.75603996030986,
    ),
    Anchor(
        frame_filename="2026_04_02_18_38_34_109557_et_766707_iso_100_rgb.png",
        gpx_time_utc=datetime.fromisoformat("2026-04-02T19:01:09+00:00"),
        lat=28.558755591624646,
        lon=-81.55763085652588,
        ele=39.1481887223199,
    ),
    Anchor(
        frame_filename="2026_04_02_18_39_00_237837_et_766707_iso_100_rgb.png",
        gpx_time_utc=datetime.fromisoformat("2026-04-02T19:01:47+00:00"),
        lat=28.558762514310335,
        lon=-81.55698928389376,
        ele=39.733642218634486,
    ),
    Anchor(
        frame_filename="2026_04_02_18_39_30_068798_et_766707_iso_100_rgb.png",
        gpx_time_utc=datetime.fromisoformat("2026-04-02T19:02:15+00:00"),
        lat=28.558770694947192,
        lon=-81.5565035219172,
        ele=38.76198131311685,
    ),
    Anchor(
        frame_filename="2026_04_02_18_41_11_780957_et_766707_iso_100_rgb.png",
        gpx_time_utc=datetime.fromisoformat("2026-04-02T19:04:17+00:00"),
        lat=28.558826905067587,
        lon=-81.55508638935972,
        ele=38.5854467023164,
    ),
    Anchor(
        frame_filename="2026_04_02_18_42_31_708185_et_766707_iso_100_rgb.png",
        gpx_time_utc=datetime.fromisoformat("2026-04-02T19:05:29+00:00"),
        lat=28.55888217882734,
        lon=-81.55406448170538,
        ele=38.918172740377486,
    ),
]

FRAME_NAME_PATTERN = re.compile(r"^(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}_\d{6}).*\.png$")


def parse_gpx_points(gpx_path: Path) -> List[GPXPoint]:
    root = ET.parse(gpx_path).getroot()
    points: List[GPXPoint] = []
    for el in root.iter():
        if not el.tag.endswith("trkpt"):
            continue
        time_node = next((c for c in list(el) if c.tag.endswith("time")), None)
        if time_node is None or not time_node.text:
            continue
        ele_node = next((c for c in list(el) if c.tag.endswith("ele")), None)
        points.append(
            GPXPoint(
                index=len(points),
                time_utc=datetime.fromisoformat(time_node.text.replace("Z", "+00:00")),
                lat=float(el.attrib["lat"]),
                lon=float(el.attrib["lon"]),
                ele=(float(ele_node.text) if ele_node is not None and ele_node.text else None),
            )
        )
    if not points:
        raise RuntimeError(f"No GPX track points found: {gpx_path}")
    return points


def parse_frame_timestamp_utc(filename: str) -> datetime:
    m = FRAME_NAME_PATTERN.match(filename)
    if not m:
        raise ValueError(f"Cannot parse timestamp from frame name: {filename}")
    return datetime.strptime(m.group(1), "%Y_%m_%d_%H_%M_%S_%f").replace(tzinfo=timezone.utc)


def parse_frames(frames_dir: Path) -> List[FramePoint]:
    files = sorted(p for p in frames_dir.glob("*.png") if FRAME_NAME_PATTERN.match(p.name))
    points = [
        FramePoint(global_index=i, filename=p.name, timestamp_utc=parse_frame_timestamp_utc(p.name))
        for i, p in enumerate(files)
    ]
    if not points:
        raise RuntimeError(f"No timestamped PNG frames found: {frames_dir}")
    return points


def nearest_index_by_time(sorted_epoch_seconds: List[float], target: float, lo: int, hi: int) -> int:
    if lo >= hi:
        return lo
    left = bisect_left(sorted_epoch_seconds, target, lo, hi + 1)
    if left <= lo:
        return lo
    if left > hi:
        return hi
    cand_a = left - 1
    cand_b = left
    if abs(sorted_epoch_seconds[cand_a] - target) <= abs(sorted_epoch_seconds[cand_b] - target):
        return cand_a
    return cand_b

def interpolate_gpx_by_time(points: List[GPXPoint], times_sec: List[float], target_sec: float) -> dict:
    n = len(points)
    pos = bisect_left(times_sec, target_sec)
    if pos <= 0:
        p = points[0]
        return {
            "interp_lat": p.lat,
            "interp_lon": p.lon,
            "interp_ele": p.ele,
            "interp_from_gpx_index": p.index,
            "interp_to_gpx_index": p.index,
            "interp_alpha_0_1": 0.0,
        }
    if pos >= n:
        p = points[-1]
        return {
            "interp_lat": p.lat,
            "interp_lon": p.lon,
            "interp_ele": p.ele,
            "interp_from_gpx_index": p.index,
            "interp_to_gpx_index": p.index,
            "interp_alpha_0_1": 1.0,
        }
    p0 = points[pos - 1]
    p1 = points[pos]
    t0 = times_sec[pos - 1]
    t1 = times_sec[pos]
    if t1 <= t0:
        alpha = 0.0
    else:
        alpha = (target_sec - t0) / (t1 - t0)
    alpha = max(0.0, min(1.0, alpha))
    ele0 = p0.ele if p0.ele is not None else 0.0
    ele1 = p1.ele if p1.ele is not None else ele0
    return {
        "interp_lat": p0.lat + (p1.lat - p0.lat) * alpha,
        "interp_lon": p0.lon + (p1.lon - p0.lon) * alpha,
        "interp_ele": ele0 + (ele1 - ele0) * alpha,
        "interp_from_gpx_index": p0.index,
        "interp_to_gpx_index": p1.index,
        "interp_alpha_0_1": alpha,
    }


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def approx_equal(a: float, b: float, tol: float = 1e-8) -> bool:
    return abs(a - b) <= tol


def utc_iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def ensure_monotonic_increasing(values: Iterable[float], what: str) -> None:
    prev = -math.inf
    for idx, v in enumerate(values):
        if v <= prev:
            raise RuntimeError(f"{what} are not strictly increasing at position {idx}")
        prev = v


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    gpx_points = parse_gpx_points(GPX_FILE)
    gpx_times_sec = [p.time_utc.timestamp() for p in gpx_points]
    ensure_monotonic_increasing(gpx_times_sec, "GPX timestamps")

    frames = parse_frames(FRAMES_DIR)
    frame_by_name = {f.filename: f for f in frames}

    gpx_idx_by_time = {p.time_utc: p.index for p in gpx_points}

    anchors_sorted = sorted(ANCHORS, key=lambda a: parse_frame_timestamp_utc(a.frame_filename))
    require(len(anchors_sorted) >= 2, "Need at least 2 anchors")

    anchor_rows = []
    anchor_frame_global_indices: List[int] = []
    anchor_gpx_indices: List[int] = []
    anchor_frame_times_sec: List[float] = []
    anchor_gpx_times_sec: List[float] = []

    for a in anchors_sorted:
        require(a.frame_filename in frame_by_name, f"Anchor frame missing: {a.frame_filename}")
        require(a.gpx_time_utc in gpx_idx_by_time, f"Anchor GPX time missing: {a.gpx_time_utc.isoformat()}")
        gp = gpx_points[gpx_idx_by_time[a.gpx_time_utc]]
        require(approx_equal(gp.lat, a.lat, 1e-9), f"Anchor lat mismatch for {a.frame_filename}")
        require(approx_equal(gp.lon, a.lon, 1e-9), f"Anchor lon mismatch for {a.frame_filename}")
        if gp.ele is not None:
            require(approx_equal(gp.ele, a.ele, 1e-6), f"Anchor ele mismatch for {a.frame_filename}")

        frame = frame_by_name[a.frame_filename]
        anchor_frame_global_indices.append(frame.global_index)
        anchor_gpx_indices.append(gp.index)
        anchor_frame_times_sec.append(frame.timestamp_utc.timestamp())
        anchor_gpx_times_sec.append(gp.time_utc.timestamp())
        anchor_rows.append(
            {
                "frame_filename": a.frame_filename,
                "frame_time_utc": utc_iso(frame.timestamp_utc),
                "gpx_index": gp.index,
                "gpx_time_utc": utc_iso(gp.time_utc),
                "lat": gp.lat,
                "lon": gp.lon,
                "ele": gp.ele,
                "anchor_time_error_sec": 0.0,
            }
        )

    ensure_monotonic_increasing(anchor_frame_times_sec, "Anchor frame timestamps")
    ensure_monotonic_increasing(anchor_gpx_times_sec, "Anchor GPX timestamps")

    first_anchor_global = anchor_frame_global_indices[0]
    last_anchor_global = anchor_frame_global_indices[-1]
    aligned_frames = [f for f in frames if first_anchor_global <= f.global_index <= last_anchor_global]
    require(aligned_frames, "No frames in anchor range")

    aligned_idx_by_name = {f.filename: i for i, f in enumerate(aligned_frames)}
    anchor_local_indices = [aligned_idx_by_name[a.frame_filename] for a in anchors_sorted]

    rows = []
    segment_summaries = []
    abs_clock_offset_values: List[float] = []
    abs_model_residual_values: List[float] = []
    anchor_name_set = {a.frame_filename for a in anchors_sorted}
    frame_to_gpx_idx = {}
    frame_to_target_gpx_sec = {}

    for seg in range(len(anchors_sorted) - 1):
        start_local = anchor_local_indices[seg]
        end_local = anchor_local_indices[seg + 1]
        start_gpx_idx = anchor_gpx_indices[seg]
        end_gpx_idx = anchor_gpx_indices[seg + 1]

        require(start_local < end_local, f"Anchor frame order invalid in segment {seg}")
        require(start_gpx_idx < end_gpx_idx, f"Anchor GPX order invalid in segment {seg}")

        frame_t0 = aligned_frames[start_local].timestamp_utc.timestamp()
        frame_t1 = aligned_frames[end_local].timestamp_utc.timestamp()
        gpx_t0 = gpx_points[start_gpx_idx].time_utc.timestamp()
        gpx_t1 = gpx_points[end_gpx_idx].time_utc.timestamp()

        prev_j = start_gpx_idx
        for i in range(start_local, end_local + 1):
            frame = aligned_frames[i]
            if i == start_local:
                j = start_gpx_idx
                target_gpx_sec = gpx_t0
            elif i == end_local:
                j = end_gpx_idx
                target_gpx_sec = gpx_t1
            else:
                alpha = (frame.timestamp_utc.timestamp() - frame_t0) / (frame_t1 - frame_t0)
                target_gpx_sec = gpx_t0 + alpha * (gpx_t1 - gpx_t0)
                j = nearest_index_by_time(gpx_times_sec, target_gpx_sec, prev_j, end_gpx_idx)
            prev_j = j
            frame_to_gpx_idx[frame.filename] = j
            frame_to_target_gpx_sec[frame.filename] = target_gpx_sec

        segment_summaries.append(
            {
                "segment_index": seg,
                "frame_start": aligned_frames[start_local].filename,
                "frame_end": aligned_frames[end_local].filename,
                "gpx_index_start": start_gpx_idx,
                "gpx_index_end": end_gpx_idx,
                "frames_in_segment_inclusive": end_local - start_local + 1,
                "gpx_points_in_segment_inclusive": end_gpx_idx - start_gpx_idx + 1,
            }
        )

    for i, frame in enumerate(aligned_frames):
        j = frame_to_gpx_idx[frame.filename]
        target_gpx_sec = frame_to_target_gpx_sec[frame.filename]
        gp = gpx_points[j]
        interp = interpolate_gpx_by_time(gpx_points, gpx_times_sec, target_gpx_sec)
        clock_offset_sec = frame.timestamp_utc.timestamp() - gp.time_utc.timestamp()
        model_residual_sec = gp.time_utc.timestamp() - target_gpx_sec
        abs_clock_offset_values.append(abs(clock_offset_sec))
        abs_model_residual_values.append(abs(model_residual_sec))
        rows.append(
            {
                "frame_global_index": frame.global_index,
                "frame_filename": frame.filename,
                "frame_time_utc": utc_iso(frame.timestamp_utc),
                "target_gpx_time_utc": utc_iso(datetime.fromtimestamp(target_gpx_sec, tz=timezone.utc)),
                "matched_gpx_index": j,
                "matched_gpx_time_utc": utc_iso(gp.time_utc),
                "clock_offset_sec_frame_minus_gpx": round(clock_offset_sec, 6),
                "model_residual_sec_matched_minus_target": round(model_residual_sec, 6),
                "interp_lat": round(float(interp["interp_lat"]), 12),
                "interp_lon": round(float(interp["interp_lon"]), 12),
                "interp_ele": round(float(interp["interp_ele"]), 6),
                "interp_from_gpx_index": int(interp["interp_from_gpx_index"]),
                "interp_to_gpx_index": int(interp["interp_to_gpx_index"]),
                "interp_alpha_0_1": round(float(interp["interp_alpha_0_1"]), 6),
                "lat": gp.lat,
                "lon": gp.lon,
                "ele": gp.ele,
                "is_anchor": int(frame.filename in anchor_name_set),
            }
        )

    used_indices = sorted({r["matched_gpx_index"] for r in rows})
    summary = {
        "gpx_file": str(GPX_FILE),
        "frames_dir": str(FRAMES_DIR),
        "alignment_mode": "anchor_window_piecewise_time_interpolation_monotonic_nearest",
        "total_frames_in_dir": len(frames),
        "aligned_frame_count": len(aligned_frames),
        "aligned_frame_global_range": [first_anchor_global, last_anchor_global],
        "frame_time_window_utc": [utc_iso(aligned_frames[0].timestamp_utc), utc_iso(aligned_frames[-1].timestamp_utc)],
        "total_gpx_points": len(gpx_points),
        "used_gpx_index_range": [used_indices[0], used_indices[-1]],
        "used_gpx_point_count": len(used_indices),
        "anchor_count": len(anchors_sorted),
        "anchors": anchor_rows,
        "segments": segment_summaries,
        "model_residual_abs_stats_sec": {
            "mean": round(mean(abs_model_residual_values), 6),
            "max": round(max(abs_model_residual_values), 6),
            "p95_approx": round(sorted(abs_model_residual_values)[int(0.95 * (len(abs_model_residual_values) - 1))], 6),
        },
        "clock_offset_abs_stats_sec": {
            "mean": round(mean(abs_clock_offset_values), 6),
            "max": round(max(abs_clock_offset_values), 6),
            "p95_approx": round(sorted(abs_clock_offset_values)[int(0.95 * (len(abs_clock_offset_values) - 1))], 6),
        },
    }

    csv_path = OUTPUT_DIR / "meters_1200_Brandon_walk_frame_to_gpx_alignment.csv"
    json_path = OUTPUT_DIR / "meters_1200_Brandon_walk_frame_to_gpx_alignment_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_global_index",
                "frame_filename",
                "frame_time_utc",
                "target_gpx_time_utc",
                "matched_gpx_index",
                "matched_gpx_time_utc",
                "clock_offset_sec_frame_minus_gpx",
                "model_residual_sec_matched_minus_target",
                "interp_lat",
                "interp_lon",
                "interp_ele",
                "interp_from_gpx_index",
                "interp_to_gpx_index",
                "interp_alpha_0_1",
                "lat",
                "lon",
                "ele",
                "is_anchor",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved CSV: {csv_path}")
    print(f"Saved summary: {json_path}")
    print(f"Aligned frames: {len(aligned_frames)} | Used GPX points: {len(used_indices)}")
    print(
        "Abs(model residual) sec -> "
        f"mean={summary['model_residual_abs_stats_sec']['mean']}, "
        f"max={summary['model_residual_abs_stats_sec']['max']}, "
        f"p95~={summary['model_residual_abs_stats_sec']['p95_approx']}"
    )


if __name__ == "__main__":
    main()
