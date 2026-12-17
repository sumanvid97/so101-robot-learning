#!/usr/bin/env python3
"""Measure the real frame rate and stalls of one or more cameras read at the same time.

Usage: .venv/bin/python rig/camera_fps.py <indices> [WxH] [seconds]
  e.g. .venv/bin/python rig/camera_fps.py 0,1 1920x1080 15
Reports, per camera: frames/s delivered, longest gap between frames, and the number of
gaps over 200 ms. lerobot-record fails when a camera's newest frame is older than 500 ms.
Run in your own terminal (the Claude app has no camera permission); keep the arms idle.
"""

import sys
import threading
import time

import cv2

indices = [int(i) for i in (sys.argv[1] if len(sys.argv) > 1 else "0,1").split(",")]
w, h = (int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "1920x1080").split("x"))
seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 15.0
results = {}


def run(index: int, ready: threading.Barrier) -> None:
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(w))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(h))
    cap.set(cv2.CAP_PROP_FPS, 30.0)
    for _ in range(15):  # warm-up, not measured
        cap.read()
    ready.wait()
    stamps = []
    size = None
    end = time.time() + seconds
    while time.time() < end:
        ok, frame = cap.read()
        if ok:
            stamps.append(time.time())
            size = frame.shape[1], frame.shape[0]
    cap.release()
    gaps = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
    results[index] = (size, len(stamps) / seconds, max(gaps, default=0), sum(g > 200 for g in gaps))


barrier = threading.Barrier(len(indices))
threads = [threading.Thread(target=run, args=(i, barrier)) for i in indices]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(f"asked {w}x{h}, {seconds:.0f} s, cameras read together: {indices}")
for i in indices:
    size, fps, worst, stalls = results[i]
    print(f"  camera {i}: got {size}  {fps:5.1f} fps   longest gap {worst:6.0f} ms   gaps >200 ms: {stalls}")
