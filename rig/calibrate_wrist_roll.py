#!/usr/bin/env python3
"""LeRobot's SO-101 calibration, exactly as `SOFollower.calibrate` / `SOLeader.calibrate` do it in lerobot 0.7.0,
restricted to the wrist_roll motor. The other five joints keep their calibration from the file.

Usage (your own terminal, nothing else using the arm's port):
  .venv-0.7/bin/python rig/calibrate_wrist_roll.py follower
  .venv-0.7/bin/python rig/calibrate_wrist_roll.py leader
What LeRobot does, and this does for wrist_roll only:
  calibration = bus.record_calibration("position", full_turn_motors=["wrist_roll"])   # here: motors=["wrist_roll"]
  bus.write_calibration(calibration); save to the calibration file
i.e. hold the joint at the middle of its range and press ENTER (sets the zero: that pose becomes a half turn), then
LeRobot's range step (wrist_roll is a full-turn joint, so nothing is recorded for it: range 0-4095), ENTER.
Afterwards it prints how far this joint's readings moved against the old calibration (log it: training data used
the old one). Undo: copy back outputs/calibration_backup_2026-12-08/<id>.json.
"""

import importlib
import sys
from dataclasses import replace

from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig

J = "wrist_roll"
arm = sys.argv[1] if len(sys.argv) > 1 else ""
if arm == "follower":
    dev = SOFollower(SOFollowerRobotConfig(port="/dev/tty.usbmodem5B141106511", id="follower_maga"))
elif arm == "leader":
    dev = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B141157671", id="leader_trump"))
else:
    raise SystemExit("usage: rig/calibrate_wrist_roll.py follower|leader")
bus = dev.bus
old_cal = {m: replace(c) for m, c in dev.calibration.items()}  # from the file
print(f"{arm}: current {J} calibration {old_cal[J]}")
print(getattr(importlib.import_module(type(dev).__module__), "_HOMING_POSITION_DIAGRAM", ""))
print("Video walkthrough: https://huggingface.co/docs/lerobot/main/en/so101#calibration-video")
bus.connect()  # port only; torque is not enabled
touched = False
try:
    touched = True
    new = bus.record_calibration("position", full_turn_motors=[J], motors=[J])[J]
    cal = dict(old_cal)
    cal[J] = new
    bus.write_calibration({J: new})
    bus.calibration = cal
    dev.calibration = cal
    dev._save_calibration()
    print("Calibration saved to", dev.calibration_fpath, "| motors match the file:", bus.is_calibrated)
    # Full turn before and after: degrees = (actual - offset - 2047.5) * 360 / 4095, so at any pose the reading moves by
    # (old offset - new offset) * 360 / 4095, taken modulo a turn.
    def shift(old_offset):
        return ((old_offset - new.homing_offset) * 360 / 4095 + 180) % 360 - 180

    import json
    from pathlib import Path
    backup = Path(__file__).resolve().parents[1] / "outputs/calibration_backup_2026-12-08" / dev.calibration_fpath.name
    print(f"{J}: homing offset {old_cal[J].homing_offset} -> {new.homing_offset}; "
          f"readings shift by {shift(old_cal[J].homing_offset):+.1f} deg against the file before this run")
    if backup.exists():
        b = json.load(open(backup))[J]
        assert (b["range_min"], b["range_max"]) == (0, 4095), "backup range is not a full turn: shift formula invalid"
        print(f"against the 2026-12-08 backup (the calibration the training data used): offset {b['homing_offset']}, "
              f"shift {shift(b['homing_offset']):+.1f} deg")
except KeyboardInterrupt:
    if touched:
        bus.write_calibration({J: old_cal[J]})
        bus.calibration = old_cal
        print(f"\naborted: {J} restored to the old calibration on the motor (file unchanged)")
finally:
    bus.disconnect(disable_torque=False)
