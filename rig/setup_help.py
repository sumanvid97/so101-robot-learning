#!/usr/bin/env python3
"""Discover SO-101 hardware: arm USB ports + camera indices.

Usage:
  python rig/setup_help.py            # list cameras only
  python rig/setup_help.py --port     # walk you through identifying one arm port
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".venv/lib/python3.13/site-packages"))

from lerobot.cameras.opencv import OpenCVCamera


def list_serial_ports() -> list[str]:
    return sorted(str(p) for p in Path("/dev").glob("tty.usb*"))


def identify_port(label: str) -> str:
    """Same trick as lerobot-find-port: snapshot, ask the user to unplug, diff."""
    print(f"\n=== Identifying USB port for the {label} arm ===")
    before = set(list_serial_ports())
    print(f"Ports currently visible: {sorted(before) or '(none)'}")
    print(f"Unplug ONLY the {label} arm USB cable, then press Enter...")
    input()
    time.sleep(0.5)
    after = set(list_serial_ports())
    diff = before - after

    if len(diff) == 1:
        port = next(iter(diff))
        print(f"-> {label} port: {port}")
        print("Reconnect the USB cable now.")
        return port
    if not diff:
        raise SystemExit("No port disappeared. Try again.")
    raise SystemExit(f"More than one port disappeared: {diff}. Unplug exactly one.")


def list_cameras() -> None:
    print("=== Scanning OpenCV cameras ===")
    cams = OpenCVCamera.find_cameras()
    if not cams:
        print("No cameras found. Check System Settings -> Privacy & Security -> Camera.")
        return
    for c in cams:
        print(f"  index={c['id']}  name={c.get('name', '?')}  default={c.get('default_stream_profile', '?')}")
    print("\nPick two indices for your `record/record_dataset.sh` (one wrist, one scene).")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", action="store_true", help="walk through identifying one arm port")
    p.add_argument("--label", default="leader", help="label shown during port discovery")
    args = p.parse_args()

    list_cameras()
    if args.port:
        identify_port(args.label)


if __name__ == "__main__":
    main()
