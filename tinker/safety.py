#!/usr/bin/env python3
"""Safety layer for every policy on the follower (roadmap A1, 2026-12-17), applied at SOFollower.send_action.

Per command (arm joints 0-4, gripper 5), in this order:
  limits    clamp each joint into the teleop demos' range plus a margin (tinker/safety_limits.json)
  step      cap the change from the last sent command per frame: 10 deg arm, 8 gripper (the teleop demos'
            largest steps are 11.2 / 7.3, 99.9th percentile 5.6 / 5.1; same caps as tinker/smooth.py)
  starved   a gap of over 0.3 s between commands inside a trial is logged (the servos hold their last goal on
            their own; the step cap limits the jump when commands resume)
Trips (latched for the rest of the trial: the arm holds the measured pose at the trip, the gripper its last command,
and every later command is ignored; end the trial with the right arrow as usual):
  oscillation  a joint reverses direction at over 150 deg/s (measured, 2-frame mean), twice within 2 s, each
               reversal within 0.7 s of the previous fast motion. Offline: trips at 11.4 s on the 2026-12-16
               ramp-only crash (fast swings from about 10.5 s), never on the teleop demos or any other eval trial.
  gripper      the measured gripper closes (falls below 12 after being above 20) 3 times within 2.5 s; the arm and the
               gripper hold their measured pose (2026-12-18). Offline: trips at 12.3 s on the FLUX 3 trial whose gripper
               cycled every 1.05 s from 10.1 s (eval_flux3-bb-all-ramp8fit ep 2), never on the teleop demos or any
               other eval trial (closest legitimate pattern: closes 1.0 s then 4.4 s apart, a successful FLUX 3 trial).
  tracking     clamped command minus measured above 60 deg on an arm joint for 10 frames in a row (arm blocked or far
               behind; good trials stay under 42 for 5 frames)
  keyboard     space bar (pynput, like LeRobot's arrow keys)
Return to the start pose after each trial (LeRobot: a straight line in a fixed 1 s, whatever the distance): replaced
by a minimum-jerk move whose duration keeps every joint under 90 deg/s (`returnspeed`), 2026-12-18.
LeRobot's own guard is SOFollowerConfig.max_relative_target (clamps |goal - present| per send, with an extra bus
read); this layer generalizes it and logs every intervention. Deviation from LeRobot defaults, which have no guard.

Live: SAFETY=on (default in eval/eval_policy.sh; SAFETY=off disables it), installed by tinker/run.py. Overrides as
SAFETY="speed=150,reversals=2,window=2,track=60,trackframes=10,maxstep=10,gripstep=8,gripcycles=3,gripwindow=2.5". One JSON line per trial goes
to $SAFETY_LOG (eval_policy.sh: outputs/safety/eval_<run>.jsonl). Recorded actions stay the policy's commands.
Offline: python -m tinker.safety replay <dataset> [...]   (would-be trips and clamps on recorded trials)
         python -m tinker.safety limits <teleop dataset> [...]   (rewrites tinker/safety_limits.json)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

LIMITS_FILE = Path(__file__).with_name("safety_limits.json")
FPS = 30.0
DEFAULTS = dict(speed=150.0, reversals=2, window=2.0, reversal_gap=0.7, track=60.0, trackframes=10,
                maxstep=10.0, gripstep=8.0, starve=0.3, gripclose=12.0, gripopen=20.0, gripcycles=3, gripwindow=2.5,
                returnspeed=90.0)


def load_limits():
    d = json.loads(LIMITS_FILE.read_text())
    return np.array(d["low"], float), np.array(d["high"], float)


class SafetyMonitor:
    """Pure numpy; one instance per process. __call__(command, measured, t) -> command to send."""

    def __init__(self, low=None, high=None, **kw):
        p = {**DEFAULTS, **kw}
        self.p = p
        if low is None:
            low, high = load_limits()
        self.low, self.high = np.asarray(low, float), np.asarray(high, float)
        self.max_step = np.array([p["maxstep"]] * 5 + [p["gripstep"]])
        self.begin_episode(None)

    def begin_episode(self, episode):
        self.episode, self.t0 = episode, None
        self.last_sent = self.last_t = None
        self.prev_meas = self.prev_meas_t = None
        self.prev_v = np.zeros(5)
        self.fast_sign, self.fast_t = np.zeros(5), np.full(5, -1e9)
        self.reversals = []  # times of fast reversals
        self.track_run = np.zeros(5, int)
        self.grip_open, self.grip_closes = False, []  # gripper hysteresis state, times of closes
        self.trip = None  # dict once tripped
        self.hold = None
        self.counts = {"frames": 0, "limit": 0, "step": 0, "starved": 0}
        self.max_cut = 0.0
        self.starved_s = 0.0
        self.events = []

    def _event(self, kind, t, **detail):
        if len(self.events) < 200:
            self.events.append({"type": kind, "t": round(t - self.t0, 3), **detail})

    def stop(self, reason, t=None, **detail):
        """Trip: hold the current measured arm pose (or the last command if none) for the rest of the trial."""
        if self.trip is not None:
            return
        t = time.monotonic() if t is None else t
        t0 = self.t0 if self.t0 is not None else t
        self.trip = {"type": reason, "t": round(t - t0, 3), **detail}
        base = self.last_sent if self.last_sent is not None else self.prev_meas
        if base is not None:
            self.hold = base.copy()
            if self.prev_meas is not None:
                self.hold[:5] = self.prev_meas[:5]
                if reason == "gripper":  # chatter: freeze the jaw where it is, not at its last (cycling) command
                    self.hold[5] = self.prev_meas[5]
        print(f"\n[tinker.safety] STOP ({reason}) at {self.trip['t']:.2f} s: holding position. {detail}\n"
              "                 End the trial with the right arrow.", flush=True)

    def observe(self, meas, t):
        """Measured joint positions (6,) at time t: oscillation detector."""
        meas = np.asarray(meas, float)
        if self.t0 is None:
            self.t0 = t
        if self.prev_meas is not None and self.trip is None:
            dt = max(t - self.prev_meas_t, 1.0 / (2 * FPS))
            v_raw = (meas[:5] - self.prev_meas[:5]) / dt
            v = (v_raw + self.prev_v) / 2
            self.prev_v = v_raw
            for j in np.where(np.abs(v) > self.p["speed"])[0]:
                sg = np.sign(v[j])
                if self.fast_sign[j] and sg != self.fast_sign[j] and t - self.fast_t[j] <= self.p["reversal_gap"]:
                    self.reversals.append(t)
                    self._event("reversal", t, joint=int(j), speed=round(float(v[j]), 1))
                self.fast_sign[j], self.fast_t[j] = sg, t
            self.reversals = [r for r in self.reversals if t - r <= self.p["window"]]
            if len(self.reversals) >= self.p["reversals"]:
                self.prev_meas, self.prev_meas_t = meas, t
                self.stop("oscillation", t, reversals=len(self.reversals))
        if self.trip is None:  # gripper chatter: count closes with hysteresis on the measured opening
            g = meas[5]
            if g > self.p["gripopen"]:
                self.grip_open = True
            elif g < self.p["gripclose"] and self.grip_open:
                self.grip_open = False
                self.grip_closes = [c for c in self.grip_closes if t - c <= self.p["gripwindow"]] + [t]
                self._event("grip_close", t, value=round(float(g), 1))
                if len(self.grip_closes) >= self.p["gripcycles"]:
                    self.prev_meas, self.prev_meas_t = meas, t
                    self.stop("gripper", t, closes=len(self.grip_closes), window_s=self.p["gripwindow"])
        self.prev_meas, self.prev_meas_t = meas, t

    def __call__(self, cmd, t):
        cmd = np.asarray(cmd, float)
        if self.t0 is None:
            self.t0 = t
        self.counts["frames"] += 1
        if self.last_t is not None and t - self.last_t > self.p["starve"]:
            self.counts["starved"] += 1
            self.starved_s += t - self.last_t
            self._event("starved", t, gap_s=round(t - self.last_t, 3))
        self.last_t = t
        clamped = np.clip(cmd, self.low, self.high)
        if self.trip is None and self.prev_meas is not None:  # on the clamped command: what the servo is asked for
            err = np.abs(clamped[:5] - self.prev_meas[:5])
            self.track_run = np.where(err > self.p["track"], self.track_run + 1, 0)
            if self.track_run.max() >= self.p["trackframes"]:
                j = int(self.track_run.argmax())
                self.stop("tracking", t, joint=j, error=round(float(err[j]), 1))
        if self.trip is not None:
            if self.hold is not None:
                self.last_sent = self.hold.copy()
                return self.hold.copy()
            return cmd  # nothing measured or sent yet: nothing better to hold
        out = clamped
        if np.any(out != cmd):
            self.counts["limit"] += 1
            self._event("limit", t, joints=[int(j) for j in np.where(out != cmd)[0]])
        if self.last_sent is not None:
            capped = self.last_sent + np.clip(out - self.last_sent, -self.max_step, self.max_step)
            cut = np.abs(capped - out).max()
            if cut > 0:
                self.counts["step"] += 1
                self.max_cut = max(self.max_cut, float(cut))
            out = capped
        self.last_sent = out.copy()
        return out

    def summary(self):
        return {"episode": self.episode, "duration_s": round((self.last_t or 0) - (self.t0 or 0), 2),
                **self.counts, "max_step_cut_deg": round(self.max_cut, 1), "starved_s": round(self.starved_s, 2),
                "trip": self.trip, "events": self.events}


def parse(spec):
    kw = {}
    for kv in filter(None, (spec or "").split(",")):
        if kv.strip() == "on":
            continue
        k, v = kv.split("=")
        kw[k.strip()] = type(DEFAULTS[k.strip()])(float(v))
    return kw


def install(spec):
    """Patch SOFollower.send_action / get_observation (this process only) and, if present, the episodic rollout's
    policy loop (the layer acts only inside it: the 1 s return to the start pose and resets pass through)."""
    import logging

    from lerobot.robots.so_follower import SOFollower

    mon = SafetyMonitor(**parse(spec))
    log_path = os.environ.get("SAFETY_LOG")
    logging.getLogger("tinker.safety").warning("safety layer on: %s; log %s", mon.p, log_path)
    print(f"[tinker.safety] on: limits {np.round(mon.low, 0).tolist()} .. {np.round(mon.high, 0).tolist()}, "
          f"{ {k: mon.p[k] for k in ('speed', 'reversals', 'track', 'maxstep', 'gripcycles', 'gripwindow')} }; space bar = stop", flush=True)
    state = {"active": True, "episodic": False}

    orig_obs, orig_send = SOFollower.get_observation, SOFollower.send_action

    def get_observation(self, *a, **k):
        obs = orig_obs(self, *a, **k)
        if state["active"]:
            keys = [f"{m}.pos" for m in self.bus.motors]
            if all(key in obs for key in keys):
                mon.observe([float(obs[key]) for key in keys], time.monotonic())
        return obs

    def send_action(self, action):
        keys = [f"{m}.pos" for m in self.bus.motors]
        if state["active"] and all(k in action for k in keys):
            now = time.monotonic()
            if not state["episodic"] and mon.last_t is not None and now - mon.last_t > 2.0:
                mon.begin_episode(None)  # lerobot-record (0.5): a long pause means a new trial
            out = mon([float(action[k]) for k in keys], now)
            action = {**action, **{k: float(v) for k, v in zip(keys, out)}}
        return orig_send(self, action)

    SOFollower.get_observation, SOFollower.send_action = get_observation, send_action

    def write(summary):
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **summary}) + "\n")
        trip = summary["trip"]
        print(f"[tinker.safety] trial {summary['episode']}: limit {summary['limit']}, step {summary['step']} "
              f"(max cut {summary['max_step_cut_deg']} deg), starved {summary['starved']} ({summary['starved_s']} s), "
              f"trip {trip['type'] + ' at ' + str(trip['t']) + ' s' if trip else 'none'}", flush=True)

    _patch_return(float(mon.p["returnspeed"]))

    try:
        from lerobot.rollout.strategies.episodic import EpisodicStrategy
    except ImportError:
        EpisodicStrategy = None
    if EpisodicStrategy is not None:
        state["episodic"], state["active"] = True, False
        orig_loop = EpisodicStrategy._policy_loop

        def _policy_loop(self, ctx, robot, events, features, timer, control_time_s, dataset):
            mon.begin_episode(dataset.num_episodes)
            state["active"] = True
            try:
                return orig_loop(self, ctx, robot, events, features, timer, control_time_s, dataset)
            finally:
                state["active"] = False
                write(mon.summary())

        EpisodicStrategy._policy_loop = _policy_loop
    else:
        import atexit

        atexit.register(lambda: write(mon.summary()))

    try:
        from pynput import keyboard

        def on_press(key):
            if key == keyboard.Key.space and state["active"]:
                mon.stop("keyboard")

        keyboard.Listener(on_press=on_press, daemon=True).start()
    except Exception as e:  # no display / permission: the arrow keys and esc still work
        print(f"[tinker.safety] keyboard stop unavailable ({e})", flush=True)
    return mon


def min_jerk(t):
    """Minimum-jerk position profile (Flash and Hogan 1985), 0..1 -> 0..1; peak speed 1.875x the mean."""
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def _patch_return(peak_speed):
    """LeRobot 0.7 moves the arm back to its start pose after each trial in a fixed time (1 s in the episodic
    strategy) on a straight line, whatever the distance: after a timed-out trial that was up to 163 deg in 1 s
    (2026-12-18, FLUX 3), starting and stopping abruptly, outside the policy loop (so unrecorded and unguarded).
    Here the duration grows with the distance so no joint exceeds `peak_speed` deg/s (default 90, the demos'
    median retraction peak), on a minimum-jerk profile. The given duration stays the minimum."""
    import logging
    import math

    from lerobot.rollout.strategies.core import RolloutStrategy
    from lerobot.utils.robot_utils import precise_sleep

    log = logging.getLogger("tinker.safety")

    def return_to_initial_position(hw, duration_s=3.0, fps=50):
        robot = hw.robot_wrapper
        if robot.hardware_failure is not None:
            log.warning("Cannot return to initial position after robot I/O failure: %s", robot.hardware_failure)
            return False
        target = hw.initial_position
        if target is None:
            log.warning("Could not return to initial position: none was captured at connect time")
            return False
        try:
            obs = robot.get_observation()
            current = {k: float(obs[k]) for k in target}
            if not all(math.isfinite(current[k]) and math.isfinite(target[k]) for k in target):
                raise ValueError("Return movement requires finite current and initial positions")
            dist = max(abs(target[k] - current[k]) for k in target)
            duration = max(duration_s, 1.875 * dist / peak_speed)
            steps = max(int(duration * fps), 1)
            print(f"[tinker.safety] return to the start pose: {dist:.0f} deg in {duration:.1f} s "
                  f"(peak {1.875 * dist / duration:.0f} deg/s)", flush=True)
            for step in range(1, steps + 1):
                w = min_jerk(step / steps)
                robot.send_action({k: current[k] * (1 - w) + target[k] * w for k in current})
                precise_sleep(1 / fps)
        except Exception as e:
            log.warning("Could not return to initial position: %s", e)
            return False
        return True

    RolloutStrategy.return_to_initial_position = staticmethod(return_to_initial_position)


def replay(eps, mon=None):
    """Recorded (state, action) per frame through the monitor: observation first, then the command, as live."""
    mon = mon or SafetyMonitor()
    out = []
    for e, s, a in eps:
        mon.begin_episode(e)
        for i in range(len(a)):
            t = i / FPS
            mon.observe(s[i], t)
            mon(a[i], t)
        out.append(mon.summary())
    return out


def fast_onset(s, speed=150.0):
    v = np.abs(np.diff(s[:, :5], axis=0)).max(1) * FPS
    i = np.where(v > speed)[0]
    return float(i[0] + 1) / FPS if len(i) else None


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    import smoothness as S

    if len(sys.argv) < 3 or sys.argv[1] not in ("replay", "limits"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "limits":
        margin = 10.0
        eps = [x for ds in sys.argv[2:] for x in S.load(ds)]
        a = np.concatenate([np.concatenate([x[1], x[2]]) for x in eps])
        low, high = a.min(0) - margin, a.max(0) + margin
        low[5] = max(low[5], -2.0)
        LIMITS_FILE.write_text(json.dumps({  # noqa: E501
            "joints": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
            "low": [round(float(x), 1) for x in low], "high": [round(float(x), 1) for x in high], "margin_deg": margin,
            "source": sys.argv[2:], "episodes": len(eps), "made": time.strftime("%Y-%m-%d"),
            "note": "commands and measured states of the teleop demos, min/max per joint, plus the margin"}, indent=1) + "\n")
        print(LIMITS_FILE.read_text())
    else:
        tot = {"episodes": 0, "trips": 0, "limit": 0, "step": 0, "frames": 0}
        for ds in sys.argv[2:]:
            try:
                eps = S.load(ds)
            except ValueError:  # no saved episodes
                print(f"{Path(ds).name:36s} no episodes")
                continue
            res = replay(eps)
            for (e, s, a), r in zip(eps, res):
                tot["episodes"] += 1
                tot["trips"] += r["trip"] is not None
                for k in ("limit", "step", "frames"):
                    tot[k] += r[k]
                trip = f"{r['trip']['type']} at {r['trip']['t']:.2f} s" if r["trip"] else "-"
                onset = fast_onset(s)
                print(f"{Path(ds).name:36s} ep {e:3d} {len(a) / FPS:5.1f} s  trip {trip:26s} "
                      f"first move >150 deg/s {onset if onset is None else round(onset, 2)}  "
                      f"limit {r['limit']:4d} step {r['step']:4d} (max cut {r['max_step_cut_deg']:4.1f})", flush=True)
        print(f"TOTAL {tot['episodes']} episodes, {tot['trips']} with a trip; frames clamped by limits "
              f"{tot['limit']}, by the step cap {tot['step']} of {tot['frames']}")
