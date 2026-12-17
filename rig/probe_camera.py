#!/usr/bin/env python3
"""Grab one frame from a camera at several requested sizes, to compare field of view.

Usage: .venv/bin/python rig/probe_camera.py [index] [name]     # defaults: 0 wrist
Writes outputs/camera_check/<name>_<W>x<H>.png and prints what the camera really delivered.
Run it in your own terminal (the Claude app has no camera permission).
Keep the scene the same for the whole run (don't move the arm).
"""

import sys
import time
from pathlib import Path

import cv2

index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
name = sys.argv[2] if len(sys.argv) > 2 else "wrist"
out = Path(__file__).resolve().parents[1] / "outputs" / "camera_check"
out.mkdir(parents=True, exist_ok=True)

SIZES = [(640, 480), (800, 600), (1280, 720), (1280, 960), (1600, 1200), (1920, 1080)]

for w, h in SIZES:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"{w}x{h}: could not open camera {index}")
        continue
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(w))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(h))
    cap.set(cv2.CAP_PROP_FPS, 30.0)
    frame = None
    t0 = time.time()
    for _ in range(30):  # let auto-exposure settle
        ok, f = cap.read()
        if ok:
            frame = f
    fps = cap.get(cv2.CAP_PROP_FPS)
    cc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((cc >> 8 * i) & 0xFF) for i in range(4)) if cc else "?"
    cap.release()
    if frame is None:
        print(f"{w}x{h}: no frames")
        continue
    fh, fw = frame.shape[:2]
    path = out / f"{name}_{w}x{h}.png"
    cv2.imwrite(str(path), frame)
    print(f"asked {w}x{h} -> got {fw}x{fh}  fps={fps:.0f}  fourcc={fourcc}  {path.name}")
