from __future__ import annotations

import csv
import json
import math
import re
import xml.etree.ElementTree as ET
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Iterable, List

import cv2
import numpy as np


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

REF_LAT = 28.5586672
REF_LON = -81.559426
DISTANCE_LAG_FRAMES = 12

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
    frames = [
        FramePoint(global_index=i, filename=p.name, timestamp_utc=parse_frame_timestamp_utc(p.name))
        for i, p in enumerate(files)
    ]
    if not frames:
        raise RuntimeError(f"No timestamped PNG frames found: {frames_dir}")
    return frames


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


def nearest_index_by_time(sorted_epoch_seconds: List[float], target: float) -> int:
    left = bisect_left(sorted_epoch_seconds, target)
    if left <= 0:
        return 0
    if left >= len(sorted_epoch_seconds):
        return len(sorted_epoch_seconds) - 1
    cand_a = left - 1
    cand_b = left
    if abs(sorted_epoch_seconds[cand_a] - target) <= abs(sorted_epoch_seconds[cand_b] - target):
        return cand_a
    return cand_b


def project_gpx_time(frame_sec: float, anchor_frame_sec: List[float], anchor_gpx_sec: List[float]) -> float:
    n = len(anchor_frame_sec)
    if frame_sec <= anchor_frame_sec[0]:
        i0, i1 = 0, 1
    elif frame_sec >= anchor_frame_sec[-1]:
        i0, i1 = n - 2, n - 1
    else:
        i0 = bisect_right(anchor_frame_sec, frame_sec) - 1
        i1 = i0 + 1
    f0, f1 = anchor_frame_sec[i0], anchor_frame_sec[i1]
    g0, g1 = anchor_gpx_sec[i0], anchor_gpx_sec[i1]
    alpha = 0.0 if f1 == f0 else (frame_sec - f0) / (f1 - f0)
    return g0 + alpha * (g1 - g0)


def interpolate_gpx_by_time(points: List[GPXPoint], times_sec: List[float], target_sec: float) -> dict:
    n = len(points)
    if n == 1:
        p = points[0]
        return {
            "lat": p.lat,
            "lon": p.lon,
            "ele": p.ele if p.ele is not None else 0.0,
            "from_gpx_index": p.index,
            "to_gpx_index": p.index,
            "alpha_0_1": 0.0,
        }

    pos = bisect_left(times_sec, target_sec)
    if pos <= 0:
        p0 = points[0]
        p1 = points[1]
        t0 = times_sec[0]
        t1 = times_sec[1]
    elif pos >= n:
        p0 = points[-2]
        p1 = points[-1]
        t0 = times_sec[-2]
        t1 = times_sec[-1]
    else:
        p0 = points[pos - 1]
        p1 = points[pos]
        t0 = times_sec[pos - 1]
        t1 = times_sec[pos]

    alpha = 0.0 if t1 <= t0 else (target_sec - t0) / (t1 - t0)
    ele0 = p0.ele if p0.ele is not None else 0.0
    ele1 = p1.ele if p1.ele is not None else ele0
    return {
        "lat": p0.lat + (p1.lat - p0.lat) * alpha,
        "lon": p0.lon + (p1.lon - p0.lon) * alpha,
        "ele": ele0 + (ele1 - ele0) * alpha,
        "from_gpx_index": p0.index,
        "to_gpx_index": p1.index,
        "alpha_0_1": alpha,
    }


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(1e-15, 1.0 - a)))
    return r * c


def compute_video_fps(frames: List[FramePoint]) -> float:
    if len(frames) < 2:
        return 2.0
    dts = [
        (frames[i + 1].timestamp_utc - frames[i].timestamp_utc).total_seconds()
        for i in range(len(frames) - 1)
        if (frames[i + 1].timestamp_utc - frames[i].timestamp_utc).total_seconds() > 0
    ]
    if not dts:
        return 2.0
    fps = 1.0 / median(dts)
    return float(max(1.0, min(60.0, fps)))


def draw_overlay(
    image: np.ndarray,
    idx: int,
    total: int,
    distance_m: float,
    interp_lat: float,
    interp_lon: float,
    distances: List[float],
) -> np.ndarray:
    h, w = image.shape[:2]
    out = image

    box_x0, box_y0 = 20, 20
    box_x1, box_y1 = min(w - 20, 840), min(h - 20, 220)
    cv2.rectangle(out, (box_x0, box_y0), (box_x1, box_y1), (0, 0, 0), -1)
    cv2.rectangle(out, (box_x0, box_y0), (box_x1, box_y1), (80, 80, 80), 2)

    cv2.putText(out, f"Frame {idx + 1}/{total}", (box_x0 + 14, box_y0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        out,
        f"Distance to ref: {distance_m:.2f} m",
        (box_x0 + 14, box_y0 + 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (80, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"Ref lat/lon: {REF_LAT:.7f}, {REF_LON:.6f}",
        (box_x0 + 14, box_y0 + 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (210, 210, 210),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"Frame lat/lon: {interp_lat:.7f}, {interp_lon:.6f}",
        (box_x0 + 14, box_y0 + 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (210, 210, 210),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"Applied lag: {DISTANCE_LAG_FRAMES} frames",
        (box_x0 + 14, box_y0 + 178),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (210, 210, 210),
        2,
        cv2.LINE_AA,
    )

    plot_pad = 20
    plot_h = min(190, max(120, h // 4))
    plot_w = min(w - 2 * plot_pad, 980)
    plot_x0 = plot_pad
    plot_x1 = plot_x0 + plot_w
    plot_y1 = h - plot_pad
    plot_y0 = plot_y1 - plot_h

    cv2.rectangle(out, (plot_x0, plot_y0), (plot_x1, plot_y1), (15, 15, 15), -1)
    cv2.rectangle(out, (plot_x0, plot_y0), (plot_x1, plot_y1), (100, 100, 100), 2)

    d_min = min(distances)
    d_max = max(distances)
    d_range = max(1e-9, d_max - d_min)

    cv2.putText(
        out,
        f"Distance trend (min={d_min:.2f}m, max={d_max:.2f}m)",
        (plot_x0 + 10, plot_y0 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 180, 180),
        2,
        cv2.LINE_AA,
    )

    if total > 1:
        points = np.zeros((idx + 1, 1, 2), dtype=np.int32)
        for j in range(idx + 1):
            x = plot_x0 + int((plot_w - 1) * (j / (total - 1)))
            y = plot_y1 - int((plot_h - 1) * ((distances[j] - d_min) / d_range))
            points[j, 0, 0] = x
            points[j, 0, 1] = y
        cv2.polylines(out, [points], False, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(out, (int(points[-1, 0, 0]), int(points[-1, 0, 1])), 5, (0, 0, 255), -1, cv2.LINE_AA)

    return out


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

    anchor_frame_sec: List[float] = []
    anchor_gpx_sec: List[float] = []
    anchor_rows = []

    for a in anchors_sorted:
        require(a.frame_filename in frame_by_name, f"Anchor frame missing: {a.frame_filename}")
        require(a.gpx_time_utc in gpx_idx_by_time, f"Anchor GPX time missing: {a.gpx_time_utc.isoformat()}")
        gp = gpx_points[gpx_idx_by_time[a.gpx_time_utc]]
        require(approx_equal(gp.lat, a.lat, 1e-9), f"Anchor lat mismatch for {a.frame_filename}")
        require(approx_equal(gp.lon, a.lon, 1e-9), f"Anchor lon mismatch for {a.frame_filename}")
        if gp.ele is not None:
            require(approx_equal(gp.ele, a.ele, 1e-6), f"Anchor ele mismatch for {a.frame_filename}")

        frame = frame_by_name[a.frame_filename]
        anchor_frame_sec.append(frame.timestamp_utc.timestamp())
        anchor_gpx_sec.append(gp.time_utc.timestamp())
        anchor_rows.append(
            {
                "frame_filename": frame.filename,
                "frame_time_utc": utc_iso(frame.timestamp_utc),
                "gpx_index": gp.index,
                "gpx_time_utc": utc_iso(gp.time_utc),
                "lat": gp.lat,
                "lon": gp.lon,
                "ele": gp.ele,
            }
        )

    ensure_monotonic_increasing(anchor_frame_sec, "Anchor frame timestamps")
    ensure_monotonic_increasing(anchor_gpx_sec, "Anchor GPX timestamps")

    rows = []
    distance_values: List[float] = []
    for i, f in enumerate(frames):
        alignment_source_frame_index = max(0, i - DISTANCE_LAG_FRAMES)
        frame_sec = frames[alignment_source_frame_index].timestamp_utc.timestamp()
        target_gpx_sec = project_gpx_time(frame_sec, anchor_frame_sec, anchor_gpx_sec)
        nearest_idx = nearest_index_by_time(gpx_times_sec, target_gpx_sec)
        nearest_gp = gpx_points[nearest_idx]
        interp = interpolate_gpx_by_time(gpx_points, gpx_times_sec, target_gpx_sec)
        dist_m = haversine_distance_m(REF_LAT, REF_LON, float(interp["lat"]), float(interp["lon"]))
        distance_values.append(dist_m)

        rows.append(
            {
                "frame_global_index": f.global_index,
                "frame_filename": f.filename,
                "frame_time_utc": utc_iso(f.timestamp_utc),
                "alignment_source_frame_index": alignment_source_frame_index,
                "alignment_source_frame_filename": frames[alignment_source_frame_index].filename,
                "target_gpx_time_utc": utc_iso(datetime.fromtimestamp(target_gpx_sec, tz=timezone.utc)),
                "nearest_gpx_index": nearest_idx,
                "nearest_gpx_time_utc": utc_iso(nearest_gp.time_utc),
                "nearest_gpx_lat": nearest_gp.lat,
                "nearest_gpx_lon": nearest_gp.lon,
                "interp_lat": round(float(interp["lat"]), 12),
                "interp_lon": round(float(interp["lon"]), 12),
                "interp_ele": round(float(interp["ele"]), 6),
                "interp_from_gpx_index": int(interp["from_gpx_index"]),
                "interp_to_gpx_index": int(interp["to_gpx_index"]),
                "interp_alpha": round(float(interp["alpha_0_1"]), 6),
                "distance_m": round(dist_m, 6),
            }
        )

    csv_distance_path = OUTPUT_DIR / "meters_1200_Brandon_walk_frame_distance.csv"
    csv_full_path = OUTPUT_DIR / "meters_1200_Brandon_walk_frame_distance_with_alignment.csv"
    summary_path = OUTPUT_DIR / "meters_1200_Brandon_walk_frame_distance_summary.json"
    video_path = OUTPUT_DIR / "meters_1200_Brandon_walk_distance_trend.mp4"

    with csv_distance_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_filename", "distance_m"])
        writer.writeheader()
        writer.writerows({"frame_filename": r["frame_filename"], "distance_m": r["distance_m"]} for r in rows)

    with csv_full_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_global_index",
                "frame_filename",
                "frame_time_utc",
                "alignment_source_frame_index",
                "alignment_source_frame_filename",
                "target_gpx_time_utc",
                "nearest_gpx_index",
                "nearest_gpx_time_utc",
                "nearest_gpx_lat",
                "nearest_gpx_lon",
                "interp_lat",
                "interp_lon",
                "interp_ele",
                "interp_from_gpx_index",
                "interp_to_gpx_index",
                "interp_alpha",
                "distance_m",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    first_image = cv2.imread(str(FRAMES_DIR / frames[0].filename))
    require(first_image is not None, f"Cannot read first frame: {frames[0].filename}")
    height, width = first_image.shape[:2]
    fps = compute_video_fps(frames)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    require(writer.isOpened(), f"Cannot open video writer: {video_path}")

    for i, f in enumerate(frames):
        img = cv2.imread(str(FRAMES_DIR / f.filename))
        if img is None:
            img = np.zeros((height, width, 3), dtype=np.uint8)
        elif img.shape[0] != height or img.shape[1] != width:
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)

        row = rows[i]
        rendered = draw_overlay(
            image=img,
            idx=i,
            total=len(frames),
            distance_m=float(row["distance_m"]),
            interp_lat=float(row["interp_lat"]),
            interp_lon=float(row["interp_lon"]),
            distances=distance_values,
        )
        writer.write(rendered)

    writer.release()

    summary = {
        "gpx_file": str(GPX_FILE),
        "frames_dir": str(FRAMES_DIR),
        "reference_point": {"lat": REF_LAT, "lon": REF_LON},
        "distance_lag_frames": DISTANCE_LAG_FRAMES,
        "anchor_count": len(anchors_sorted),
        "anchors": anchor_rows,
        "total_frames": len(frames),
        "distance_stats_m": {
            "min": round(min(distance_values), 6),
            "max": round(max(distance_values), 6),
            "mean": round(mean(distance_values), 6),
            "p95_approx": round(sorted(distance_values)[int(0.95 * (len(distance_values) - 1))], 6),
        },
        "video_fps": fps,
        "outputs": {
            "distance_csv": str(csv_distance_path),
            "distance_with_alignment_csv": str(csv_full_path),
            "video": str(video_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved distance CSV: {csv_distance_path}")
    print(f"Saved detailed CSV: {csv_full_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved video: {video_path}")
    print(f"Frames processed: {len(frames)}")
    print(f"Applied lag (frames): {DISTANCE_LAG_FRAMES}")
    print(
        "Distance stats (m): "
        f"min={summary['distance_stats_m']['min']}, "
        f"max={summary['distance_stats_m']['max']}, "
        f"mean={summary['distance_stats_m']['mean']}, "
        f"p95~={summary['distance_stats_m']['p95_approx']}"
    )


if __name__ == "__main__":
    main()
