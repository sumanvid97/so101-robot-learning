#!/usr/bin/env python3
"""Quick test for the camera attached to the SO-101 follower arm."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".venv/lib/python3.13/site-packages"))

from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig


def find_cameras():
    """Print available cameras."""
    print("Scanning for cameras...")
    cameras = OpenCVCamera.find_cameras()
    if not cameras:
        print("No cameras found. Check macOS camera permissions in System Settings → Privacy & Security → Camera.")
        return []
    for cam in cameras:
        print(f"  Found camera: {cam}")
    return cameras


def test_camera(index: int, fps: int = 30, width: int = 640, height: int = 480, num_frames: int = 30):
    """Connect to a camera, grab frames, and report stats."""
    config = OpenCVCameraConfig(index_or_path=index, fps=fps, width=width, height=height)
    cam = OpenCVCamera(config)

    print(f"\nConnecting to camera index={index} ({width}x{height} @ {fps}fps)...")
    cam.connect()
    print(f"Connected: {cam}")

    print(f"Capturing {num_frames} frames...")
    latencies = []
    for i in range(num_frames):
        t0 = time.perf_counter()
        frame = cam.read()
        latency = (time.perf_counter() - t0) * 1000
        latencies.append(latency)
        if i == 0:
            print(f"  Frame shape: {frame.shape}, dtype: {frame.dtype}")

    cam.disconnect()

    avg_ms = sum(latencies) / len(latencies)
    min_ms = min(latencies)
    max_ms = max(latencies)
    measured_fps = 1000 / avg_ms
    print(f"\nResults over {num_frames} frames:")
    print(f"  Latency  avg={avg_ms:.1f}ms  min={min_ms:.1f}ms  max={max_ms:.1f}ms")
    print(f"  Measured FPS: {measured_fps:.1f}")
    print("Camera test passed.")


if __name__ == "__main__":
    cameras = find_cameras()
    if not cameras:
        sys.exit(1)

    # Use first camera found, or pass index as CLI arg
    index = int(sys.argv[1]) if len(sys.argv) > 1 else cameras[0]["id"]
    test_camera(index)
