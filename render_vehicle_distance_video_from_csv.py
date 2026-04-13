from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Dict, List

import cv2
import numpy as np


INPUT_DIR = Path(r"C:\Users\valik\Downloads\meters_1200_Brandon_walk\vehicle_distance_output")
FRAMES_DIR = Path(
    r"C:\Users\valik\Downloads\meters_1200_Brandon_walk\2026_04_02_18_36_34_decoded_demosaic\rgb\8_bit"
)
VEHICLE_CSV = INPUT_DIR / "vehicle_distances.csv"
FRAME_SUMMARY_CSV = INPUT_DIR / "frame_summary.csv"
OUTPUT_VIDEO = INPUT_DIR / "vehicle_distances_overlay.mp4"
OUTPUT_SUMMARY = INPUT_DIR / "vehicle_distances_overlay_summary.json"

TS_RE = re.compile(r"^(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}_\d{6}).*\.png$")


def parse_frame_ts_seconds(frame_name: str) -> float | None:
    m = TS_RE.match(frame_name)
    if not m:
        return None
    dt = datetime.strptime(m.group(1), "%Y_%m_%d_%H_%M_%S_%f")
    return dt.timestamp()


def color_for_id(idx: int) -> tuple[int, int, int]:
    return (
        int((37 * idx + 40) % 255),
        int((97 * idx + 80) % 255),
        int((17 * idx + 120) % 255),
    )


def load_vehicle_rows(path: Path) -> Dict[str, List[dict]]:
    if not path.exists():
        raise RuntimeError(f"Missing vehicle CSV: {path}")
    out: Dict[str, List[dict]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "frame_name",
            "vehicle_id",
            "vehicle_class",
            "vehicle_conf",
            "vx1",
            "vy1",
            "vx2",
            "vy2",
            "estimated_distance_m",
        }
        missing = required.difference(set(reader.fieldnames or []))
        if missing:
            raise RuntimeError(f"vehicle_distances.csv is missing columns: {sorted(missing)}")
        for row in reader:
            out[row["frame_name"]].append(row)
    return out


def load_frame_order(frame_summary_path: Path, vehicle_rows: Dict[str, List[dict]]) -> List[str]:
    if frame_summary_path.exists():
        rows = []
        with frame_summary_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            req = {"frame_index", "frame_name"}
            missing = req.difference(set(reader.fieldnames or []))
            if missing:
                raise RuntimeError(f"frame_summary.csv is missing columns: {sorted(missing)}")
            for row in reader:
                rows.append((int(row["frame_index"]), row["frame_name"]))
        rows.sort(key=lambda x: x[0])
        return [r[1] for r in rows]

    unique = set(vehicle_rows.keys())
    ranked = []
    for n in unique:
        ts = parse_frame_ts_seconds(n)
        ranked.append((float("inf") if ts is None else ts, n))
    ranked.sort(key=lambda x: (x[0], x[1]))
    return [r[1] for r in ranked]


def estimate_fps(frame_order: List[str]) -> float:
    ts = [parse_frame_ts_seconds(n) for n in frame_order]
    ts = [t for t in ts if t is not None]
    if len(ts) < 2:
        return 2.0
    dts = [b - a for a, b in zip(ts[:-1], ts[1:]) if b > a]
    if not dts:
        return 2.0
    fps = 1.0 / median(dts)
    return max(1.0, min(60.0, fps))


def draw_label(img: np.ndarray, x: int, y: int, text: str, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    y2 = max(th + 6, y)
    x2 = max(0, x)
    cv2.rectangle(img, (x2, y2 - th - 8), (x2 + tw + 8, y2 + 4), color, -1)
    cv2.putText(img, text, (x2 + 4, y2 - 3), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def main() -> None:
    vehicle_rows = load_vehicle_rows(VEHICLE_CSV)
    frame_order = load_frame_order(FRAME_SUMMARY_CSV, vehicle_rows)
    if not frame_order:
        raise RuntimeError("No frames to render")

    first_frame_path = FRAMES_DIR / frame_order[0]
    first_img = cv2.imread(str(first_frame_path))
    if first_img is None:
        raise RuntimeError(f"Cannot read first frame image: {first_frame_path}")
    h, w = first_img.shape[:2]

    fps = estimate_fps(frame_order)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {OUTPUT_VIDEO}")

    total_boxes = 0
    missing_images = 0
    for i, frame_name in enumerate(frame_order):
        frame_path = FRAMES_DIR / frame_name
        img = cv2.imread(str(frame_path))
        if img is None:
            missing_images += 1
            img = np.zeros((h, w, 3), dtype=np.uint8)
        elif img.shape[0] != h or img.shape[1] != w:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

        dets = vehicle_rows.get(frame_name, [])
        total_boxes += len(dets)

        for d in dets:
            vid = int(float(d["vehicle_id"]))
            cls = str(d["vehicle_class"])
            conf = float(d["vehicle_conf"])
            x1 = int(float(d["vx1"]))
            y1 = int(float(d["vy1"]))
            x2 = int(float(d["vx2"]))
            y2 = int(float(d["vy2"]))
            dist = float(d["estimated_distance_m"])

            x1 = max(0, min(w - 1, x1))
            x2 = max(0, min(w - 1, x2))
            y1 = max(0, min(h - 1, y1))
            y2 = max(0, min(h - 1, y2))
            if x2 <= x1 or y2 <= y1:
                continue

            color = color_for_id(vid)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{cls} {dist:.1f}m ({conf:.2f})"
            draw_label(img, x1, max(20, y1 - 4), label, color)

        header = f"Frame {i + 1}/{len(frame_order)} | Vehicles: {len(dets)}"
        cv2.rectangle(img, (10, 10), (min(w - 10, 860), 52), (0, 0, 0), -1)
        cv2.putText(img, header, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(img)

        if (i + 1) % 200 == 0:
            print(f"Rendered {i + 1}/{len(frame_order)}")

    writer.release()

    summary = {
        "input_dir": str(INPUT_DIR),
        "frames_dir": str(FRAMES_DIR),
        "vehicle_csv": str(VEHICLE_CSV),
        "frame_summary_csv": str(FRAME_SUMMARY_CSV) if FRAME_SUMMARY_CSV.exists() else None,
        "output_video": str(OUTPUT_VIDEO),
        "frames_rendered": len(frame_order),
        "total_boxes_from_csv": total_boxes,
        "missing_images": missing_images,
        "fps": fps,
    }
    with OUTPUT_SUMMARY.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved video: {OUTPUT_VIDEO}")
    print(f"Saved summary: {OUTPUT_SUMMARY}")
    print(f"Frames rendered: {len(frame_order)}, total boxes: {total_boxes}, missing images: {missing_images}")


if __name__ == "__main__":
    main()
