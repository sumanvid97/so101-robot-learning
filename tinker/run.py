#!/usr/bin/env python3
"""Run a lerobot CLI with the `opencv_crop` camera type registered.

Usage (from the repo root): <venv>/bin/python -m tinker.run <record|rollout> [lerobot args...]
  record   lerobot-record  (lerobot 0.5: also runs policies, via --policy.path)
  rollout  lerobot-rollout (lerobot 0.7+: the only CLI that runs policies)

The CLIs parse their arguments before any plugin of ours could load, so we import
`tinker.cams` first and then call the same main(). Used by eval/eval_policy.sh only:
recordings for training stay full frame.
"""

import importlib
import os
import sys
from pathlib import Path

import tinker.cams  # noqa: F401  (registers the camera type)

# FLUX3_HISTORY=1: send FLUX 3 its true 30 Hz history with every remote request (cluster/serving/flux3_history.py;
# the server must run SERVER_CONFIG=server_flux3_hist.yaml). Off by default; stock behaviour otherwise.
if os.environ.get("FLUX3_HISTORY") == "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster" / "serving"))
    import flux3_history

    flux3_history.install()

# SAFETY (default on; SAFETY=off disables): joint limits, step cap, oscillation / tracking / space-bar stop at
# SOFollower.send_action, one JSON line per trial in $SAFETY_LOG (tinker/safety.py, 2026-12-17). Installed before SMOOTH
# so it sits closest to the motors.
if os.environ.get("SAFETY", "on") != "off":
    import tinker.safety as tinker_safety

    tinker_safety.install(os.environ.get("SAFETY", "on"))

# QUEUE_SMOOTH="sigma=2,fade=20": smoothing + crossfade at every chunk switch for LeRobot 0.7's queued engines
# (local async ACT via --inference.type=rtc --inference.rtc.enabled=false, remote pi0.5 / FLUX 3). tinker/chunk.py.
if os.environ.get("QUEUE_SMOOTH"):
    import tinker.chunk as tinker_chunk_q

    tinker_chunk_q.install_queue(os.environ["QUEUE_SMOOTH"])

# SMOOTH="mincut=2,beta=0.03": one-euro filter + per-frame rate limit on every command sent to the follower
# (tinker/smooth.py, 2026-12-09). Off by default.
if os.environ.get("SMOOTH"):
    import tinker.smooth as tinker_smooth

    tinker_smooth.install(os.environ["SMOOTH"])

# CHUNK_SMOOTH="sigma=2,fade=20": local ACT only. Zero-phase Gaussian along each predicted chunk plus a crossfade from
# the old chunk's unplayed tail at each switch (needs --policy.n_action_steps below 100). tinker/chunk.py, 2026-12-16.
if os.environ.get("CHUNK_SMOOTH"):
    import tinker.chunk as tinker_chunk

    tinker_chunk.install(os.environ["CHUNK_SMOOTH"])

# Guided RTC: LeRobot 0.7's client sends delay = ceil(turnaround / interval) uncapped (only trained RTC is capped),
# and the server rejects delay > prediction_steps. One 1.5 s request (46 steps > FLUX 3's 42) ended a rollout
# on 2026-12-14. Cap it at the unplayed steps of the old plan: past that there is nothing left to keep frozen.
try:
    from lerobot.inference import execution as _execution  # lerobot 0.7+ only
except ImportError:
    _execution = None
if _execution is not None:
    _estimate_delay = _execution.estimate_delay

    def _capped_delay(turnaround, interval, mode, training_max_delay, available):
        delay = _estimate_delay(turnaround, interval, mode, training_max_delay, available)
        return min(delay, available) if mode is _execution.ExecutionMode.RTC_GUIDED else delay

    _execution.estimate_delay = _capped_delay

COMMANDS = {"record": "lerobot.scripts.lerobot_record", "rollout": "lerobot.scripts.lerobot_rollout"}

if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
    raise SystemExit(f"usage (from the repo root): python -m tinker.run <{'|'.join(COMMANDS)}> [lerobot args...]")

command = sys.argv.pop(1)
try:
    module = importlib.import_module(COMMANDS[command])
except ModuleNotFoundError as e:
    raise SystemExit(f"'{command}' is not available in this lerobot version ({e}).") from e
module.main()
