#!/usr/bin/env python3
"""Print the follower's joint positions live, read only: never writes to the motors or changes torque.

Usage: .venv-0.7/bin/python rig/arm_positions.py [leader]   (default: the follower; "leader" reads the leader arm)
Prints, about 5 times a second, the positions in the units the datasets use (degrees; gripper 0-100) and the
gripper's raw servo value. At start it says whether the calibration stored in the
motors matches the calibration file. Ctrl-C to stop; at the end it prints the min and max seen per joint.
Gripper check after re-attaching the jaw (2026-12-07): with torque off, close the follower's gripper fully by
hand, then open it fully, then hold the block between the jaws as in a grasp; compare with the training data.
Run it in your own terminal, with no other program using the follower's port.
"""

import sys
import time

from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

if len(sys.argv) > 1 and sys.argv[1] == "leader":
    from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig

    robot = SOLeader(SOLeaderTeleopConfig(port="/dev/tty.usbmodem5B141157671", id="leader_trump"))
else:
    robot = SOFollower(SOFollowerRobotConfig(port="/dev/tty.usbmodem5B141106511", id="follower_maga"))
bus = robot.bus
bus.connect()  # opens the port and pings the motors; robot.connect() is not used because it enables torque
try:
    print("calibration in motors matches the file:", bus.is_calibrated)
    names = list(bus.motors)
    lo, hi = {}, {}
    print("   " + "  ".join(f"{n[:11]:>11s}" for n in names) + "   gripper raw")
    while True:
        pos = bus.sync_read("Present_Position")
        raw = bus.sync_read("Present_Position", ["gripper"], normalize=False)["gripper"]
        for n in names:
            lo[n], hi[n] = min(lo.get(n, 1e9), pos[n]), max(hi.get(n, -1e9), pos[n])
        print("   " + "  ".join(f"{pos[n]:11.1f}" for n in names) + f"   {raw:6d}", flush=True)
        time.sleep(0.2)
except KeyboardInterrupt:
    print("\nmin " + "  ".join(f"{n}={lo[n]:.1f}" for n in names))
    print("max " + "  ".join(f"{n}={hi[n]:.1f}" for n in names))
finally:
    bus.disconnect(disable_torque=False)  # leave torque as it was
