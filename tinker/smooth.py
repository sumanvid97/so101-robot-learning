#!/usr/bin/env python3
"""Command smoothing for the follower (2026-12-09): a one-euro filter per joint, then a per-frame rate limit.

One-euro filter (Casiez, Roussel and Vogel, CHI 2012): a first-order low-pass whose cutoff rises with speed,
cutoff = min_cutoff + beta * |filtered speed|. Slow motion gets a low cutoff (removes the 15 Hz zig-zag the
policies emit inside a chunk); fast motion gets a high cutoff (keeps lag small). Then each joint's step per frame is
capped (default 10 deg for the arm joints, 8 for the gripper: the teleop demos' largest steps are 11.2 / 7.3,
99.9th percentile 5.6 / 5.1), which spreads a chunk-switch jump over a few frames instead of one.
Used live through tinker/run.py (SMOOTH=...) and offline by `python -m tinker.smooth` (tuning on recorded
commands; prints the smoothness metrics of eval/smoothness.py plus the lag and the change to the demos).
"""

import math
import sys
from pathlib import Path

import numpy as np

ARM_MAX_STEP, GRIPPER_MAX_STEP = 10.0, 8.0


class CommandSmoother:
    def __init__(self, fps=30.0, min_cutoff=2.0, beta=0.02, d_cutoff=1.0, max_step=None, n=6):
        self.dt, self.min_cutoff, self.beta, self.d_cutoff = 1.0 / fps, min_cutoff, beta, d_cutoff
        self.max_step = np.asarray(max_step if max_step is not None else [ARM_MAX_STEP] * 5 + [GRIPPER_MAX_STEP][:n - 5],
                                   dtype=float)[:n]
        self.reset()

    def _alpha(self, cutoff):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / self.dt)

    def reset(self):
        self.x = None  # filtered value
        self.dx = None  # filtered speed
        self.out = None  # last sent value (after the rate limit)

    def __call__(self, a):
        a = np.asarray(a, dtype=float)
        if self.x is None:
            self.x, self.dx, self.out = a.copy(), np.zeros_like(a), a.copy()
            return a.copy()
        dx = (a - self.x) / self.dt
        self.dx = self.dx + self._alpha(self.d_cutoff) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        alpha = np.array([self._alpha(c) for c in cutoff])
        self.x = self.x + alpha * (a - self.x)
        if self.max_step.size:
            k = self.max_step.size
            self.x[:k] = self.out[:k] + np.clip(self.x[:k] - self.out[:k], -self.max_step, self.max_step)
        self.out = self.x.copy()
        return self.out.copy()


def parse(spec):
    """'mincut=2,beta=0.02,maxstep=10,gripstep=8' -> CommandSmoother kwargs."""
    kw = dict(kv.split("=") for kv in spec.split(",") if kv)
    arm, grip = float(kw.pop("maxstep", ARM_MAX_STEP)), float(kw.pop("gripstep", GRIPPER_MAX_STEP))
    names = {"mincut": "min_cutoff", "beta": "beta", "dcut": "d_cutoff", "fps": "fps"}
    return dict({names[k]: float(v) for k, v in kw.items()}, max_step=[arm] * 5 + [grip])


def install(spec):
    """Filter every command the SO follower sends (patches SOFollower.send_action, this process only).

    spec: 'mincut=2,beta=0.03' plus optional maxstep (arm joints, deg/frame), gripstep, dcut, fps. Use fps=60 with
    --interpolation_multiplier=2 (send_action is then called at 60 Hz). The filter restarts after a pause of more than
    0.5 s between sends (episode ends, resets). Recorded datasets keep the policy's unfiltered action; the measured
    state shows the effect."""
    import logging
    import time

    from lerobot.robots.so_follower import SOFollower

    kw = parse(spec)
    if "fps" in kw:
        kw["max_step"] = [m * 30.0 / kw["fps"] for m in kw["max_step"]]  # the caps are per 30 Hz frame
    smoother = CommandSmoother(**kw)
    logging.getLogger("tinker.smooth").warning("command smoothing on: %s", kw)
    original = SOFollower.send_action
    state = {"t": -1e9}

    def send_action(self, action):
        keys = [f"{m}.pos" for m in self.bus.motors]
        if all(k in action for k in keys):
            now = time.monotonic()
            if now - state["t"] > 0.5:
                smoother.reset()
            state["t"] = now
            out = smoother([float(action[k]) for k in keys])
            action = {**action, **{k: float(v) for k, v in zip(keys, out)}}
        return original(self, action)

    SOFollower.send_action = send_action
    return smoother


def filter_episode(a, **kw):
    f = CommandSmoother(**kw)
    return np.stack([f(x) for x in a])


def lag_frames(orig, filt, max_lag=10):
    """Shift k (frames) that best aligns filt(t) with orig(t - k), arm joints pooled."""
    errs = [np.abs(filt[k:, :5] - orig[: len(orig) - k, :5]).mean() for k in range(max_lag + 1)]
    return int(np.argmin(errs))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    import smoothness as S

    sets = sys.argv[1:] or ["block_bowl_base50", "eval_act-base50-40k", "eval_smoke_pi05_s8k_rtc", "eval_smoke_flux3_hist"]
    data = {ds: S.load(ds) for ds in sets}
    grid = [(None, None)] + [(mc, b) for mc in (1.0, 2.0, 3.0) for b in (0.0, 0.01, 0.03)]
    print("filtered COMMANDS (open loop: what would be sent), arm joints; demos: change = |filtered - original| p99")
    for mc, b in grid:
        label = "unfiltered" if mc is None else f"mincut {mc} beta {b}"
        for ds, eps in data.items():
            if mc is None:
                f_eps = eps
                lags, change = [0], [0.0]
            else:
                kw = dict(min_cutoff=mc, beta=b)
                f_eps = [(e, s, filter_episode(a, **kw)) for e, s, a in eps]
                lags = [lag_frames(a, fa) for (_, _, a), (_, _, fa) in zip(eps, f_eps)]
                change = [np.percentile(np.abs(fa[:, :5] - a[:, :5]), 99) for (_, _, a), (_, _, fa) in zip(eps, f_eps)]
            c = [S.command_metrics(a[:, :5]) for _, _, a in f_eps]
            step = np.percentile(np.concatenate([x["step"] for x in c]), 99)
            print(f"{label:22s} {ds:28s} cmd>3Hz {100 * np.median([x['cmd_hf'] for x in c]):4.0f}%  flips/s {np.median([x['flips'] for x in c]):5.1f}"
                  f"  step p99 {step:5.1f}°  lag {np.median(lags):3.0f} frames  change p99 {np.median(change):4.1f}°")
