#!/usr/bin/env python3
"""Line the scene webcam back up with the view the training data was recorded in.

Usage: .venv-0.7/bin/python rig/align_camera.py [camera_index=1] [reference png] [save path]
  save path (where `s` writes the frame, default outputs/camera_check/scene_aligned.png): use it to
  photograph benchmark test setups, e.g. outputs/benchmark/t1_test_03.png. A path with {n} saves a
  numbered series, one file per `s` press (e.g. outputs/camera_check/board/board_{n}.png -> board_01.png, ...)
Shows the live 1920x1080 feed blended 50/50 with the reference frame (default: the median of the first frames
of bb_t1_block episodes 0-4, no block; the pose of all benchmark levels. The pose of block_bowl_base50 is
outputs/camera_check/scene_reference_base50_ep49.png, about 22 px right and 10 px up of the benchmark pose at 1920x1080; judged a tolerable difference), and the live pixel shift of two fixed points (table back-left
corner, arm base). Nudge the webcam until both read within a few px, then line up the bowl.
Keys: q quit, s save the current frame to outputs/camera_check/scene_aligned.png,
      b show the live view only / blended (toggle).
Run it in your own terminal (the Claude app has no camera permission).
"""

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]  # repo root
index = int(sys.argv[1]) if len(sys.argv) > 1 else 1
ref_path = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "outputs/camera_check/scene_reference_bb_t1.png")
out_path = sys.argv[3] if len(sys.argv) > 3 else str(HERE / "outputs/camera_check/scene_aligned.png")
ref = cv2.imread(ref_path)
if ref is None:
    raise SystemExit(f"can't read {ref_path}")

# Fixed points in the reference frame (x, y, w, h at 1920x1080). Matched at half size for speed.
POINTS = {"table corner": (400, 130, 160, 160), "arm base": (440, 230, 140, 140)}
gray_half = lambda im: cv2.GaussianBlur(cv2.cvtColor(cv2.resize(im, (960, 540)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
R = gray_half(ref)
templates = {k: R[y // 2:(y + h) // 2, x // 2:(x + w) // 2] for k, (x, y, w, h) in POINTS.items()}

cap = cv2.VideoCapture(index)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 30)
if not cap.isOpened():
    raise SystemExit(f"could not open camera {index}")

blend = True
win = "align scene camera (q quit, s save, b blend)"
while True:
    ok, frame = cap.read()
    if not ok:
        continue
    if frame.shape[:2] != (1080, 1920):
        frame = cv2.resize(frame, (1920, 1080))
    N = gray_half(frame)
    lines = []
    for name, t in templates.items():
        x, y = POINTS[name][:2]
        res = cv2.matchTemplate(N, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, (mx, my) = cv2.minMaxLoc(res)
        dx, dy = mx * 2 - x, my * 2 - y
        # Say which way the picture must move (unambiguous wherever the user stands), not which way to turn.
        hint = (f"move image RIGHT {-dx}" if dx < -5 else f"move image LEFT {dx}" if dx > 5 else "x ok") + ", " + \
               (f"UP {dy}" if dy > 5 else f"DOWN {-dy}" if dy < -5 else "y ok")
        lines.append(f"{name}: dx={dx:+4d} dy={dy:+4d} px  match {score:.2f}  -> {hint}")
    show = cv2.addWeighted(ref, 0.5, frame, 0.5, 0) if blend else frame.copy()
    for i, s in enumerate(lines):
        cv2.putText(show, s, (30, 60 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
    cv2.putText(show, "match < 0.8 = too far off to trust the numbers; use the overlay", (30, 1050),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imshow(win, cv2.resize(show, (1280, 720)))
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("b"):
        blend = not blend
    if k == ord("s"):
        p = Path(out_path)
        if "{n}" in out_path:                 # numbered series: next unused number
            n = 1
            while Path(out_path.format(n=f"{n:02d}")).exists():
                n += 1
            p = Path(out_path.format(n=f"{n:02d}"))
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), frame)
        print("saved", p, "|", " | ".join(lines), flush=True)
cap.release()
cv2.destroyAllWindows()
