#!/usr/bin/env python3
"""Put the wrist camera's lens (focus / zoom) back to where it was for the training data.

Usage: .venv-0.7/bin/python rig/align_wrist.py [camera_index=0] [save path]       live, in your own terminal
       .venv-0.7/bin/python rig/align_wrist.py --file <frame.png> [...]          measure saved frames (no camera)
The gripper's fixed jaw (the LEFT one in the image; the right one moves when the gripper opens) is part of the
camera's mount, so where its outline falls in the image depends on the lens, not on the arm's pose.
Reference: wrist frame 0 of bb_t3_obst episode 4 (gripper closed), outputs/camera_check/wrist_reference_bb.png.
Shown: the live view blended 50/50 with the reference (b toggles), a green box on the fixed jaw, and
  scale   jaw size relative to the training data, about the image centre (1.00 = median of 32 training frames).
          Rough: same-lens training frames scatter 1.00 +- 0.05 (shadows, compressed video). Trust the overlay.
  shift   jaw shift in px at 1920x1080
  sharp   jaw-edge sharpness relative to the training median (training frames: 0.73-1.56 of it, p10-p90; they
          are compressed video, so a live frame at the same focus reads somewhat higher).
Use: gripper closed, white table behind the jaws. Turn the lens until the jaw edges look sharpest and the live
jaw outlines sit on the reference ones; press s to save the frame for Claude to check. Keys: q quit, s, b.
Check of the method (2026-12-07): a training frame zoomed by 0.98 / 1.02 / 1.05 reads 0.980 / 1.020 / 1.050.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]  # repo root
REF = HERE / "outputs/camera_check/wrist_reference_bb.png"
JAW = (640, 700, 300, 380)  # fixed-jaw box (x, y, w, h) at 1920x1080
REF_SCALE_VS_TRAINING = 1.035  # the reference frame's jaw is this much smaller than the training median
TRAINING_SHARP = 48.1  # median jaw-edge sharpness of the 40 training frames (bb_t3_obst, gripper closed)


def _gray(im):
    g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (1920, 1080), interpolation=cv2.INTER_CUBIC) if g.shape != (1080, 1920) else g


def _grad(g):
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def sharpness(g):
    x, y, w, h = JAW
    return float(np.percentile(_grad(g)[y:y + h, x:x + w], 99))


def measure(ref, live, scales=np.arange(0.88, 1.1501, 0.005), win=60):
    """Zoom about the image centre + shift that best maps the live fixed jaw onto the reference: (score, s, dx, dy)."""
    x, y, w, h = JAW
    T = _grad(ref)[y:y + h, x:x + w]
    best = (-1.0, float("nan"), 0, 0)
    y0, y1, x0, x1 = max(0, y - win), min(1080, y + h + win), x - win, x + w + win
    for s in scales:
        M = cv2.getRotationMatrix2D((960, 540), 0, 1 / s)  # undo a zoom of s
        M[:, 2] -= (x0, y0)  # warp only the search window
        L = _grad(cv2.warpAffine(live, M, (x1 - x0, y1 - y0), borderMode=cv2.BORDER_REPLICATE))
        _, sc, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(L, T, cv2.TM_CCOEFF_NORMED))
        if sc > best[0]:
            best = (float(sc), float(s), mx + x0 - x, my + y0 - y)
    return best


def report(ref, g):
    sc, s, dx, dy = measure(ref, g)
    return (f"scale {s / REF_SCALE_VS_TRAINING:.3f}  shift {dx:+d},{dy:+d} px  sharp {sharpness(g) / TRAINING_SHARP:.2f}"
            f"  (match {sc:.2f}{'' if sc > 0.6 else ': too low, numbers unreliable'})")


ref = cv2.imread(str(REF), cv2.IMREAD_GRAYSCALE)
if ref is None:
    raise SystemExit(f"can't read {REF}")

if len(sys.argv) > 1 and sys.argv[1] == "--file":
    for p in sys.argv[2:]:
        print(p, report(ref, _gray(cv2.imread(p))))
    raise SystemExit

index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out_path = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "outputs/camera_check/wrist_aligned.png")
cap = cv2.VideoCapture(index)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 30)
if not cap.isOpened():
    raise SystemExit(f"could not open camera {index}")
ref_bgr = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)
blend, n, line = True, 0, ""
win = "align wrist camera (q quit, s save, b blend)"
print("camera window open: click it, then press keys there (q quit, s save, b blend toggle)", flush=True)
while True:
    ok, frame = cap.read()
    if not ok:
        continue
    if frame.shape[:2] != (1080, 1920):
        frame = cv2.resize(frame, (1920, 1080))
    if n % 15 == 0:  # the scale search takes a few hundred ms
        line = report(ref, _gray(frame))
    n += 1
    show = cv2.addWeighted(ref_bgr, 0.5, frame, 0.5, 0) if blend else frame.copy()
    x, y, w, h = JAW
    cv2.rectangle(show, (x, y), (x + w, y + h - 2), (0, 255, 0), 3)
    cv2.putText(show, line, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
    cv2.putText(show, "gripper closed, table behind the jaws; green box = fixed jaw", (30, 1050),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imshow(win, cv2.resize(show, (1280, 720)))
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("b"):
        blend = not blend
    if k == ord("s"):
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), frame)
        print("saved", p, "|", line, flush=True)
cap.release()
cv2.destroyAllWindows()
