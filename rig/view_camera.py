#!/usr/bin/env python3
"""Plain live view of one camera, no overlays. Usage: .venv-0.7/bin/python rig/view_camera.py [index=0 (wrist)] [name]
q quits, s saves the current full-resolution frame to outputs/camera_check/<name>.png (default view_<index>).
Run it in your own terminal (the Claude app has no camera permission)."""

import sys
from pathlib import Path

import cv2

index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
name = sys.argv[2] if len(sys.argv) > 2 else f"view_{index}"
cap = cv2.VideoCapture(index)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 30)
if not cap.isOpened():
    raise SystemExit(f"could not open camera {index}")
while True:
    ok, frame = cap.read()
    if not ok:
        continue
    cv2.imshow(f"camera {index} (q quit, s save)", cv2.resize(frame, (1280, 720)))
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("s"):
        p = Path(__file__).resolve().parents[1] / f"outputs/camera_check/{name}.png"
        cv2.imwrite(str(p), frame)
        print("saved", p, flush=True)
cap.release()
cv2.destroyAllWindows()
