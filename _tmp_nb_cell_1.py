
from pathlib import Path
import argparse
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

import bucket_volume_pipeline as bp
import bucket_analysis_helpers as bah

PROJECT_ROOT = Path.cwd()
POSE_ROOT = PROJECT_ROOT / "_staging_pose_new"
SEG_ROOT  = PROJECT_ROOT / "_staging_seg_new"

POSE_LABELS_DIR = POSE_ROOT / "labels" / "train" / "bucket_frames"
SEG_LABELS_DIR  = SEG_ROOT  / "labels" / "train"
POSE_IMAGES_DIR = POSE_ROOT / "images" / "train" / "bucket_frames"
SEG_IMAGES_DIR  = SEG_ROOT  / "images" / "train"

OUTPUT_DIR = PROJECT_ROOT / "step_by_step_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MATERIAL_CLASS = 0
INNER_CLASS = 1
OUTER_CLASS = 2

FRAME = "vid_2550801L_000008637_1751373480488.mp4_snapshot_00.20.323"

if (POSE_ROOT / "data.yaml").exists():
    bah.configure_keypoint_schema_from_data_yaml(bp, POSE_ROOT)

for p in [POSE_LABELS_DIR, SEG_LABELS_DIR, POSE_IMAGES_DIR, SEG_IMAGES_DIR]:
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {p}")

print("FRAME:", FRAME)
print("OUTPUT_DIR:", OUTPUT_DIR)
