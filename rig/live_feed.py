#!/usr/bin/env python3
"""Live camera feed for SO-101 cameras.

Controls:
  q         quit
  s         save current frames
  Sharpness trackbar — software unsharp mask (works on any camera)
"""

import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".venv/lib/python3.13/site-packages"))

import cv2
import numpy as np
from pathlib import Path
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "live_captures"  # repo root
FPS = 30
WIDTH = 640
HEIGHT = 480
WINDOW = "SO-101 Live Feed"


def sharpen(img: np.ndarray, strength: int) -> np.ndarray:
    """Unsharp mask: strength 0 = no effect, 100 = strong sharpening."""
    if strength == 0:
        return img
    alpha = strength / 25.0  # scale to a useful range
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=3)
    return cv2.addWeighted(img, 1 + alpha, blurred, -alpha, 0)


def main():
    print("Scanning for cameras...")
    cameras_info = OpenCVCamera.find_cameras()
    if not cameras_info:
        print("No cameras found. Check macOS camera permissions in System Settings → Privacy & Security → Camera.")
        sys.exit(1)

    # Allow filtering by index via CLI args: python rig/live_feed.py 0 1
    requested = [int(a) for a in sys.argv[1:]]
    if requested:
        cameras_info = [c for c in cameras_info if c["id"] in requested]
        if not cameras_info:
            print(f"None of the requested camera indices {requested} were found.")
            sys.exit(1)

    print(f"Opening {len(cameras_info)} camera(s)...")
    cams = []
    for info in cameras_info:
        idx = info["id"]
        cfg = OpenCVCameraConfig(index_or_path=idx, fps=FPS, width=WIDTH, height=HEIGHT)
        cam = OpenCVCamera(cfg)
        cam.connect()
        print(f"  Connected: camera {idx}")
        cams.append((idx, cam))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_counter = 0

    cv2.namedWindow(WINDOW)
    cv2.createTrackbar("Sharpness", WINDOW, 0, 100, lambda _: None)

    print("\nLive feed running. Press 'q' to quit, 's' to save frames.")

    try:
        while True:
            strength = cv2.getTrackbarPos("Sharpness", WINDOW)

            frames = []
            for idx, cam in cams:
                frame = cam.read()
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                bgr = sharpen(bgr, strength)
                cv2.putText(bgr, f"Camera {idx}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                frames.append((idx, bgr))

            if len(frames) == 1:
                combined = frames[0][1]
            else:
                h = HEIGHT
                resized = [cv2.resize(f, (int(f.shape[1] * h / f.shape[0]), h)) for _, f in frames]
                combined = np.hstack(resized)

            cv2.imshow(WINDOW, combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                ts = int(time.time())
                for idx, bgr in frames:
                    path = OUTPUT_DIR / f"cam{idx}_{ts}_{save_counter:04d}.png"
                    cv2.imwrite(str(path), bgr)
                    print(f"  Saved {path}")
                save_counter += 1

    finally:
        for _, cam in cams:
            cam.disconnect()
        cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
