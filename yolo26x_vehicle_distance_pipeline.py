from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO


FRAMES_DIR = Path(
    r"C:\Users\valik\Downloads\meters_1200_Brandon_walk\2026_04_02_18_36_34_decoded_demosaic\rgb\8_bit"
)
PERSON_DISTANCE_CSV = Path(
    r"G:\bucket_pipeline_baseline\gpx_alignment_outputs\meters_1200_Brandon_walk_frame_distance.csv"
)
OUTPUT_DIR = Path(r"G:\bucket_pipeline_baseline\gpx_alignment_outputs")

MODEL_CANDIDATES = ["yolo26x.pt", "yolo11x.pt", "yolov8x.pt"]
TARGET_CLASSES = {"car", "truck", "bus", "motorcycle"}

YOLO_IMGSZ = 1280
YOLO_CONF = 0.10
YOLO_IOU = 0.60

TRACK_IOU_THRESHOLD = 0.30
TRACK_MAX_AGE = 20
DISTANCE_EMA_ALPHA = 0.30
DISTANCE_REL_SCALE_M = 10.0
DISTANCE_REL_CLIP_M = 140.0


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    area_norm: float
    depth_proxy: float
    raw_distance_m: float
    smooth_distance_m: float = 0.0
    track_id: int = -1


def load_person_distance_map(path: Path) -> Dict[str, float]:
    if not path.exists():
        raise RuntimeError(f"Person distance CSV not found: {path}")
    out: Dict[str, float] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"frame_filename", "distance_m"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise RuntimeError(f"CSV {path} must contain columns: {required}")
        for row in reader:
            out[row["frame_filename"]] = float(row["distance_m"])
    if not out:
        raise RuntimeError(f"No rows in person distance CSV: {path}")
    return out


def list_frame_paths(frames_dir: Path) -> List[Path]:
    files = sorted(frames_dir.glob("*.png"))
    if not files:
        raise RuntimeError(f"No PNG frames found in {frames_dir}")
    return files


def try_load_best_model(candidates: List[str]) -> Tuple[YOLO, str]:
    errs: List[str] = []
    for c in candidates:
        try:
            model = YOLO(c)
            return model, c
        except Exception as e:
            errs.append(f"{c}: {type(e).__name__}: {e}")
    raise RuntimeError("Could not load any YOLO model candidate.\n" + "\n".join(errs))


def get_vehicle_class_ids(model: YOLO, target_names: set[str]) -> Dict[int, str]:
    names = model.names if hasattr(model, "names") else getattr(model.model, "names", {})
    out: Dict[int, str] = {}
    for k, v in names.items():
        name = str(v).lower().strip()
        if name in target_names:
            out[int(k)] = name
    if not out:
        raise RuntimeError(f"No target classes found in model labels: {sorted(target_names)}")
    return out


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def color_for_track(track_id: int) -> Tuple[int, int, int]:
    return (
        int((37 * track_id) % 255),
        int((97 * track_id) % 255),
        int((17 * track_id) % 255),
    )


def assign_tracks(
    detections: List[Detection],
    tracks: Dict[int, dict],
    frame_idx: int,
    next_track_id: int,
) -> int:
    active_track_ids = [
        tid for tid, t in tracks.items() if (frame_idx - int(t["last_seen_frame"])) <= TRACK_MAX_AGE
    ]
    unmatched_det = set(range(len(detections)))
    unmatched_track = set(active_track_ids)

    pairs: List[Tuple[float, int, int]] = []
    for di, d in enumerate(detections):
        db = (d.x1, d.y1, d.x2, d.y2)
        for tid in active_track_ids:
            tb = tracks[tid]["bbox"]
            pairs.append((iou_xyxy(db, tb), di, tid))

    pairs.sort(key=lambda x: x[0], reverse=True)
    for iou, di, tid in pairs:
        if iou < TRACK_IOU_THRESHOLD:
            break
        if di in unmatched_det and tid in unmatched_track:
            detections[di].track_id = tid
            unmatched_det.remove(di)
            unmatched_track.remove(tid)

    for di in sorted(unmatched_det):
        detections[di].track_id = next_track_id
        next_track_id += 1

    for d in detections:
        tid = d.track_id
        tracks.setdefault(tid, {})
        tracks[tid]["bbox"] = (d.x1, d.y1, d.x2, d.y2)
        tracks[tid]["last_seen_frame"] = frame_idx

        prev = tracks[tid].get("smooth_distance_m")
        if prev is None:
            smooth = d.raw_distance_m
        else:
            smooth = (1.0 - DISTANCE_EMA_ALPHA) * float(prev) + DISTANCE_EMA_ALPHA * d.raw_distance_m
        tracks[tid]["smooth_distance_m"] = smooth
        d.smooth_distance_m = float(smooth)

    return next_track_id


def run() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame_paths = list_frame_paths(FRAMES_DIR)
    person_distance = load_person_distance_map(PERSON_DISTANCE_CSV)
    model, model_name = try_load_best_model(MODEL_CANDIDATES)
    vehicle_class_ids = get_vehicle_class_ids(model, TARGET_CLASSES)

    missing_person_rows = [p.name for p in frame_paths if p.name not in person_distance]
    if missing_person_rows:
        raise RuntimeError(
            f"Person distance missing for {len(missing_person_rows)} frames, e.g. {missing_person_rows[:5]}"
        )

    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = bool(torch.cuda.is_available())

    print(f"Using model: {model_name}")
    print(f"Device: {device}, half: {use_half}")
    print(f"Vehicle classes: {vehicle_class_ids}")
    print(f"Total frames: {len(frame_paths)}")

    distance_csv = OUTPUT_DIR / "vehicles_yolo26x_frame_car_distance.csv"
    detailed_csv = OUTPUT_DIR / "vehicles_yolo26x_frame_car_distance_detailed.csv"
    video_path = OUTPUT_DIR / "vehicles_yolo26x_distance_trend.mp4"
    summary_path = OUTPUT_DIR / "vehicles_yolo26x_distance_summary.json"

    first_img = cv2.imread(str(frame_paths[0]))
    if first_img is None:
        raise RuntimeError(f"Cannot read first frame: {frame_paths[0]}")
    h, w = first_img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (w, h))
    if not video_writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {video_path}")

    tracks: Dict[int, dict] = {}
    next_track_id = 1

    rows_simple: List[dict] = []
    rows_detailed: List[dict] = []

    all_distances: List[float] = []
    detections_total = 0
    frames_with_cars = 0

    results = model.predict(
        source=str(FRAMES_DIR),
        stream=True,
        imgsz=YOLO_IMGSZ,
        conf=YOLO_CONF,
        iou=YOLO_IOU,
        classes=sorted(vehicle_class_ids.keys()),
        device=device,
        half=use_half,
        batch=1,
        verbose=False,
    )
    for frame_idx, res in enumerate(results):
        frame_name = Path(res.path).name
        frame_path = FRAMES_DIR / frame_name
        img = res.orig_img
        if img is None:
            img = cv2.imread(str(frame_path))
            if img is None:
                img = np.zeros((h, w, 3), dtype=np.uint8)
        if img.shape[0] != h or img.shape[1] != w:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

        boxes = res.boxes
        detections: List[Detection] = []
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            clss = boxes.cls.detach().cpu().numpy().astype(int)

            for i in range(len(xyxy)):
                cls_id = int(clss[i])
                if cls_id not in vehicle_class_ids:
                    continue
                x1, y1, x2, y2 = map(float, xyxy[i].tolist())
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                area_norm = (bw * bh) / float(w * h)
                area_norm = max(area_norm, 1e-8)

                # Larger box + lower position => closer vehicle.
                y2_norm = min(1.0, max(0.0, y2 / h))
                closeness = (math.sqrt(area_norm) * 0.75) + (y2_norm * 0.25)
                depth_proxy = 1.0 / max(closeness, 1e-4)

                detections.append(
                    Detection(
                        cls_id=cls_id,
                        cls_name=vehicle_class_ids[cls_id],
                        conf=float(confs[i]),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        area_norm=area_norm,
                        depth_proxy=depth_proxy,
                        raw_distance_m=0.0,
                    )
                )

        if frame_name not in person_distance:
            raise RuntimeError(f"Missing person distance for streamed frame: {frame_name}")
        person_distance_m = float(person_distance[frame_name])
        if detections:
            frames_with_cars += 1
            min_proxy = min(d.depth_proxy for d in detections)
            for d in detections:
                rel = max(0.0, d.depth_proxy - min_proxy)
                rel_m = min(DISTANCE_REL_CLIP_M, rel * DISTANCE_REL_SCALE_M)
                d.raw_distance_m = person_distance_m + rel_m

        next_track_id = assign_tracks(detections, tracks, frame_idx, next_track_id)

        for d in detections:
            detections_total += 1
            all_distances.append(d.smooth_distance_m)
            rows_simple.append(
                {
                    "frame_filename": frame_name,
                    "car_id": d.track_id,
                    "distance_m": round(d.smooth_distance_m, 6),
                }
            )
            rows_detailed.append(
                {
                    "frame_index": frame_idx,
                    "frame_filename": frame_name,
                    "car_id": d.track_id,
                    "class_name": d.cls_name,
                    "confidence": round(d.conf, 6),
                    "x1": round(d.x1, 2),
                    "y1": round(d.y1, 2),
                    "x2": round(d.x2, 2),
                    "y2": round(d.y2, 2),
                    "person_distance_m": round(person_distance_m, 6),
                    "car_distance_raw_m": round(d.raw_distance_m, 6),
                    "car_distance_m": round(d.smooth_distance_m, 6),
                }
            )

            color = color_for_track(d.track_id)
            cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 2)
            label = f"{d.cls_name}#{d.track_id} {d.smooth_distance_m:.1f}m"
            tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
            ty = max(20, int(d.y1) - 8)
            cv2.rectangle(img, (int(d.x1), ty - th - 6), (int(d.x1) + tw + 6, ty + 4), color, -1)
            cv2.putText(
                img,
                label,
                (int(d.x1) + 3, ty - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

        header = f"Frame {frame_idx + 1}/{len(frame_paths)} | Cars: {len(detections)} | PersonDist: {person_distance_m:.1f}m"
        cv2.rectangle(img, (10, 10), (min(w - 10, 980), 52), (0, 0, 0), -1)
        cv2.putText(img, header, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        video_writer.write(img)

        if (frame_idx + 1) % 100 == 0:
            print(f"Processed {frame_idx + 1}/{len(frame_paths)} frames...")

    video_writer.release()

    with distance_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_filename", "car_id", "distance_m"])
        writer.writeheader()
        writer.writerows(rows_simple)

    with detailed_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_index",
                "frame_filename",
                "car_id",
                "class_name",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2",
                "person_distance_m",
                "car_distance_raw_m",
                "car_distance_m",
            ],
        )
        writer.writeheader()
        writer.writerows(rows_detailed)

    summary = {
        "model_used": model_name,
        "frames_dir": str(FRAMES_DIR),
        "person_distance_csv": str(PERSON_DISTANCE_CSV),
        "total_frames": len(frame_paths),
        "frames_with_cars": frames_with_cars,
        "total_vehicle_detections": detections_total,
        "unique_vehicle_tracks": len(tracks),
        "distance_estimation": {
            "mode": "person_distance_plus_relative_depth_proxy",
            "relative_scale_m": DISTANCE_REL_SCALE_M,
            "relative_clip_m": DISTANCE_REL_CLIP_M,
            "ema_alpha": DISTANCE_EMA_ALPHA,
        },
        "distance_stats_m": (
            {
                "min": round(min(all_distances), 6),
                "max": round(max(all_distances), 6),
                "mean": round(mean(all_distances), 6),
            }
            if all_distances
            else None
        ),
        "outputs": {
            "distance_csv": str(distance_csv),
            "detailed_csv": str(detailed_csv),
            "video": str(video_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved simple CSV: {distance_csv}")
    print(f"Saved detailed CSV: {detailed_csv}")
    print(f"Saved video: {video_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Total detections: {detections_total}, unique tracks: {len(tracks)}")


if __name__ == "__main__":
    run()
