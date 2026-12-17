"""Client side of the FLUX 3 true-history path (lerobot 0.7.0, Mac), 2026-12-04.

Why: the stock remote client sends one observation per chunk request, so the server could only give FLUX 3 a
stationary history (8 copies of the current frame). On the arm the policy then froze after its first lift.
This module keeps the last 8 control ticks on the Mac and sends them with every request, as the extra
features a server started with SERVER_CONFIG=server_flux3_hist.yaml declares (see that file and
serve_flux3.py, Flux3Runner._batch, which replays them through the checkpoint's own history step).

Sent per request (only what the checkpoint reads: n_obs_steps 8, history_snapshots 2 -> frames t-7 and t):
  observation.hist.<cam>_t7  the camera frame 7 ticks before the current one
  observation.hist.state     measured states of ticks t-7..t, oldest first
  observation.hist.commands  the commands in force at ticks t-8..t-1 (the action popped at each tick,
                             repeated on held ticks; before the first action, the measured state)
Fewer than 8 ticks since the start or a reset: the oldest one is repeated, as the checkpoint's own cold start does.

Install before the rollout starts (lerobot_run.py does it when FLUX3_HISTORY=1). It patches, in this process only:
  RemoteClient.__init__  hides the observation.hist.* features from the rollout's robot-feature check
  RemoteClient.admit     declares them again, in the server's order, so the session contract matches
  RemoteInferenceEngine.submit_observation  records every tick and attaches the history
  RemoteInferenceEngine.get_action          records the command popped for the robot
  RemoteInferenceEngine.reset / pause / resume  clear the buffer (new episode, or motion the policy didn't drive)
With a server that declares no observation.hist.* features, everything behaves as stock.
"""

from collections import deque
from dataclasses import replace
import time

import numpy as np

HIST = "observation.hist."
N_OBS = 8
MAX_GAP_S = 0.5  # a longer pause between ticks means the buffer is stale (reset phase, stall)


class _Buffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.frames = deque(maxlen=N_OBS)  # per tick: {camera feature name: HxWx3 uint8}
        self.states = deque(maxlen=N_OBS)
        self.commands = deque(maxlen=N_OBS)  # command in force at the tick before each recorded tick
        self.last_command = None
        self.last_time = None


def _pad(rows, n):
    rows = list(rows)
    return np.stack([rows[0]] * (n - len(rows)) + rows).astype(np.float32)


def _hist_specs(caps):
    return tuple(f for f in caps.features if f.name.startswith(HIST))


def install():
    from lerobot.remote_inference import RemoteInferenceEngine
    from lerobot.remote_inference.client import RemoteClient

    if getattr(RemoteClient, "_tinker_flux3_history", False):
        return
    RemoteClient._tinker_flux3_history = True

    client_init = RemoteClient.__init__

    def __init__(self, *args, **kwargs):
        client_init(self, *args, **kwargs)
        self._tinker_full_caps = self.capabilities
        hist = _hist_specs(self.capabilities)
        if hist:
            names = [f.name for f in hist]
            print(f"[flux3_history] server wants history features {names}; sending the last {N_OBS} ticks", flush=True)
            self.capabilities = replace(
                self.capabilities, features=tuple(f for f in self.capabilities.features if f not in hist)
            )

    client_admit = RemoteClient.admit

    def admit(self, *, features, **kwargs):
        full = getattr(self, "_tinker_full_caps", self.capabilities)
        hist = _hist_specs(full)
        if hist:
            self.capabilities = full
            features = tuple(f for f in features if not f.name.startswith(HIST)) + hist
        return client_admit(self, features=features, **kwargs)

    RemoteClient.__init__ = __init__
    RemoteClient.admit = admit

    def buffer(engine):
        if not hasattr(engine, "_tinker_hist"):
            hist = _hist_specs(engine.client.capabilities)
            engine._tinker_hist = _Buffer() if hist else None
            engine._tinker_hist_cams = [f.name[len(HIST) : -len("_t7")] for f in hist if f.name.endswith("_t7")]
        return engine._tinker_hist

    engine_submit = RemoteInferenceEngine.submit_observation

    def submit_observation(self, features, capture_time=None):
        buf = buffer(self)
        if buf is None:
            return engine_submit(self, features, capture_time)
        now = time.monotonic()
        if buf.last_time is not None and now - buf.last_time > MAX_GAP_S:
            buf.clear()
        buf.last_time = now
        state = np.asarray(features["observation.state"], dtype=np.float32).copy()
        buf.commands.append(state if buf.last_command is None else buf.last_command)
        buf.states.append(state)
        buf.frames.append({c: np.asarray(features[f"observation.images.{c}"]) for c in self._tinker_hist_cams})
        out = dict(features)
        oldest = buf.frames[0]  # t-7 once 8 ticks are in; else the first tick (the cold-start repeat)
        for c in self._tinker_hist_cams:
            out[f"{HIST}{c}_t7"] = oldest[c]
        out[f"{HIST}state"] = _pad(buf.states, N_OBS)
        out[f"{HIST}commands"] = _pad(buf.commands, N_OBS)
        return engine_submit(self, out, capture_time)

    engine_get_action = RemoteInferenceEngine.get_action

    def get_action(self, obs_frame):
        action = engine_get_action(self, obs_frame)
        buf = buffer(self)
        if buf is not None and action is not None:
            buf.last_command = action.detach().to("cpu").float().numpy().copy()
        return action

    RemoteInferenceEngine.submit_observation = submit_observation
    RemoteInferenceEngine.get_action = get_action

    for name in ("reset", "pause", "resume"):
        original = getattr(RemoteInferenceEngine, name)

        def wrapped(self, *args, _original=original, **kwargs):
            buf = buffer(self)
            if buf is not None:
                buf.clear()
            return _original(self, *args, **kwargs)

        setattr(RemoteInferenceEngine, name, wrapped)
