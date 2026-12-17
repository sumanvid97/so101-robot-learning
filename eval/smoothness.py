#!/usr/bin/env python3
"""Smoothness of recorded arm motion: policy eval datasets against teleop demos (2026-12-09).

Usage: .venv-0.7/bin/python eval/smoothness.py <dataset folder or name> [...]   (names are looked up in outputs/datasets/)
Per dataset, medians over episodes of at least 3 s, arm joints 0-4 (gripper excluded):
  cmd>3Hz     share of command-velocity power above 3 Hz (demos about 2%)
  flips/s     command velocity sign changes per second while moving (demos under 1)
  step p99    99th percentile of the per-frame command step, deg (demos 4-6)
  jump period median gap between command steps over 5 deg, frames (shows the chunk-switch period)
  meas>3Hz    the same power share for the measured joint positions (demos about 1%)
  jerk        RMS of the measured third derivative, deg/s^3 (demos 4.7k-5.2k)
  acc p99     99th percentile of the measured acceleration, deg/s^2 (demos 700-950)
The functions are reused by tinker/smooth.py to score filtered commands.
"""

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]  # repo root
FPS = 30


def load(ds):
    """[(episode, state (T,6), action (T,6))] for episodes of at least 3 s."""
    root = Path(ds) if Path(ds).exists() else HERE / "outputs/datasets" / ds
    d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{root}/data/*/*.parquet"))])
    out = []
    for e, g in d.groupby("episode_index"):
        g = g.sort_values("frame_index")
        if len(g) >= 3 * FPS:
            out.append((int(e), np.stack(g["observation.state"].values), np.stack(g["action"].values)))
    return out


def high_band(x, lo=3.0):
    """Share of velocity power above `lo` Hz, all joints of x (T, J) pooled."""
    v = np.diff(x, axis=0)
    p = np.abs(np.fft.rfft(v - v.mean(0), axis=0)) ** 2
    f = np.fft.rfftfreq(len(v), 1 / FPS)
    return float(p[f >= lo].sum() / max(p.sum(), 1e-12))


def command_metrics(a):
    """Metrics of one episode's commands a (T, J) (arm joints only)."""
    va = np.diff(a, axis=0) * FPS
    moving = np.abs(va) > 3
    sg = np.sign(va)
    flips = ((sg[1:] * sg[:-1]) < 0) & moving[1:] & moving[:-1]
    step = np.abs(np.diff(a, axis=0)).max(1)
    jumps = np.where(step > 5)[0]
    return dict(cmd_hf=high_band(a), flips=flips.sum() / (len(a) / FPS), step=step,
                gaps=list(np.diff(jumps)))


def measured_metrics(s):
    v = np.diff(s, axis=0) * FPS
    acc = np.diff(v, axis=0) * FPS
    jerk = np.diff(acc, axis=0) * FPS
    return dict(meas_hf=high_band(s), jerk=float(np.sqrt((jerk ** 2).mean())), acc=np.abs(acc).max(1))


def summarize(eps):
    c = [command_metrics(a[:, :5]) for _, _, a in eps]
    m = [measured_metrics(s[:, :5]) for _, s, _ in eps]
    gaps = sum((x["gaps"] for x in c), [])
    return dict(n=len(eps), cmd_hf=np.median([x["cmd_hf"] for x in c]), flips=np.median([x["flips"] for x in c]),
                step99=np.percentile(np.concatenate([x["step"] for x in c]), 99),
                period=float(np.median(gaps)) if gaps else float("nan"),
                meas_hf=np.median([x["meas_hf"] for x in m]), jerk=np.median([x["jerk"] for x in m]),
                acc99=np.percentile(np.concatenate([x["acc"] for x in m]), 99),
                length=np.median([len(a) / FPS for _, _, a in eps]))


HEADER = f"{'dataset':34s} {'n':>3s} {'cmd>3Hz':>8s} {'flips/s':>8s} {'step p99':>9s} {'jump period':>11s} {'meas>3Hz':>9s} {'jerk':>7s} {'acc p99':>8s} {'length':>7s}"


def row(name, r):
    return (f"{name:34s} {r['n']:3d} {100 * r['cmd_hf']:7.0f}% {r['flips']:8.1f} {r['step99']:7.1f}° {r['period']:11.0f} "
            f"{100 * r['meas_hf']:8.0f}% {r['jerk'] / 1000:6.1f}k {r['acc99']:8.0f} {r['length']:6.1f}s")


if __name__ == "__main__":
    print(HEADER)
    for ds in sys.argv[1:] or ["block_bowl_base50"]:
        print(row(Path(ds).name, summarize(load(ds))), flush=True)
