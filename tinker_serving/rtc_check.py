#!/usr/bin/env python3
"""Offline comparison of chunk-switching methods for the flux3 server (pod, in-process, no network, no arm).

Replays one recorded episode with the arm's asynchronous timing: one request in flight, each request takes
`--delay` ticks (17 = the 560 ms round trip measured 2026-12-04), so chunk k (observation at tick t_k) plays
its actions d..2d-1 at ticks t_k+d .. t_k+2d-1 and the next request is sent at t_{k+1} = t_k + d.
Observations (frames, states) come from the recording; the command history the model conditions on is the
policy's OWN executed commands (as on the arm), so chunk anchors and RTC prefixes are self-consistent.

Methods (--methods, comma separated):
  chunk       aligned replacement, the current serving (baseline)
  blendN      chunk + LeRobot's client crossfade: first N overlapping steps = 0.5 old + 0.5 new
  rtcW        guided RTC (serve_flux3.py), max_guidance_weight W (e.g. rtc1, rtc3, rtc10)
  rampN       server-side linear crossfade from the old plan over N steps after the switch (FLUX3_RAMP)
  rtcW+rampN  both
  bidK        bidirectional decoding, backward coherence only (Liu et al. 2024): K seeds, keep the chunk
              closest to the old chunk's unexecuted actions over the overlap
Metrics over the executed command stream (arm joints, deg): step at each chunk switch (median, p90, max),
step p99 elsewhere, share of command-velocity power above 3 Hz (demos about 2-3%), mean abs error against
the recorded commands (plausibility, teacher-forced observations), gripper error.
Also checks the RTC prefix encoding: re-encoding a predicted chunk must reproduce the model's own output.

Usage (pod, venv-0.7-flux3, in scripts/tinker_serving):
  rtc_check.py --ckpt <pretrained_model> [--episode 24] [--delay 17] [--methods chunk,rtc1,rtc10,blend6,bid4]
               [--set guidance_scale=1.0 num_inference_steps=2] [--out x.json]
"""
import argparse, io, json, os, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image

import serve_flux3  # noqa: F401  (patches: chunk spec, client history, RTC)
import draccus
from lerobot.inference import ObservationSnapshot
from lerobot.inference.contracts import ExecutionMode
from lerobot.remote_inference import ServerConfig, load_deployment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--config", default="server_flux3_hist42_rtc.yaml")
ap.add_argument("--episode", type=int, default=24)
ap.add_argument("--delay", type=int, default=17)
ap.add_argument("--methods", default="chunk,rtc1,rtc3,rtc10,blend6,bid4")
ap.add_argument("--jpeg", type=int, default=90)
ap.add_argument("--history", default="demo", choices=["demo", "policy"],
                help="past commands the model conditions on: recorded (consistent with the recorded observations) or its own")
ap.add_argument("--set", nargs="*", default=["guidance_scale=1.0", "num_inference_steps=2"])
ap.add_argument("--out", default="")
a = ap.parse_args()

cfg = draccus.parse(ServerConfig, config_path=a.config, args=[f"--model.repo_or_path={a.ckpt}"])
runner, _ = load_deployment(cfg)
policy = runner.policy
for kv in a.set:
    k, v = kv.split("=")
    old = getattr(policy.config, k)
    setattr(policy.config, k, v if isinstance(old, str) else type(old)(v))
print("set", {kv.split("=")[0]: getattr(policy.config, kv.split("=")[0]) for kv in a.set}, flush=True)
# Chunk mode as on the arm (server_flux3_hist42.yaml plays all 42; RTC keeps the full horizon anyway).
from dataclasses import replace
runner._policy_spec = replace(runner._policy_spec, execution_steps=runner._policy_spec.prediction_steps)
d = a.delay

CLUSTER_ROOT = os.environ.get("TINKER_CLUSTER_ROOT") or str(Path(__file__).resolve().parents[2])  # this file is in $T/scripts/tinker_serving/
z = np.load(f"{CLUSTER_ROOT}/tmp/ep{a.episode}_raw.npz")  # written by replay_check.py
scene, wrist, states, actions = z["scene"], z["wrist"], z["states"].astype(np.float32), z["actions"].astype(np.float32)
T = len(states)
task = "Put the black block in the mini bowl"


def jpeg(x):
    if not a.jpeg:
        return x
    b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=a.jpeg)
    return np.array(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))


frames = [{"scene": jpeg(scene[i]), "wrist": jpeg(wrist[i])} for i in range(T)]
print("episode", a.episode, "frames", T, "delay", d, flush=True)


def snapshot(t, E):
    f = {"observation.images.scene": frames[t]["scene"], "observation.images.wrist": frames[t]["wrist"],
         "observation.state": states[t]}
    for cam in ("scene", "wrist"):
        f[f"observation.hist.{cam}_t7"] = frames[t - 7][cam]
    f["observation.hist.state"] = states[t - 7: t + 1]
    C = actions if a.history == "demo" else E
    f["observation.hist.commands"] = C[t - 8: t].astype(np.float32)
    return ObservationSnapshot(f, 0.0, task, observation_id=str(t))


def predict(t, E, mode, cont=None, delay=0, seed=0):
    policy.config.inference_seed = seed
    ch = runner.predict(snapshot(t, E), mode=mode, inference_delay=delay,
                        model_continuation=None if cont is None else cont[1],
                        canonical_continuation=None if cont is None else cont[0])
    policy.config.inference_seed = 0
    return ch


def run(method):
    E = actions.copy()  # ticks before the first command: recorded commands (history warm start)
    t0 = 8
    # rtcW, rampN, rtcW+rampN: all use the RTC protocol (old plan + delay sent); ramp alone without guidance
    parts = dict((p_[:3] if p_.startswith("rtc") else p_[:4], p_[3:] if p_.startswith("rtc") else p_[4:]) for p_ in method.split("+"))
    rtc = "rtc" in parts or "ramp" in parts
    os.environ["FLUX3_RTC_GUIDE"] = "1" if "rtc" in parts else "0"
    os.environ["FLUX3_RAMP"] = parts.get("ramp", "0")
    if "rtc" in parts:
        policy.config.rtc_config.max_guidance_weight = float(parts["rtc"])
    mode = ExecutionMode.RTC_GUIDED if rtc else ExecutionMode.CHUNK
    runner.reset(full=True)
    t, prev, prev_t, switches, times = t0, None, None, [], []
    while t + 2 * d < T:
        cont = None
        if prev is not None:
            off = t - prev_t  # = d: the old chunk's actions from this request's observation tick on
            cont = (torch.from_numpy(prev[0][off:]).float(), None if prev[1] is None else torch.from_numpy(prev[1][off:]).float())
        t1 = time.perf_counter()
        if method.startswith("bid") and prev is not None:
            best = None
            for seed in range(int(method[3:])):
                c = predict(t, E, mode, seed=seed).canonical_actions.numpy()
                dist = np.abs(c[d:len(cont[0])] - cont[0].numpy()[d:]).mean()  # overlap after the switch
                if best is None or dist < best[0]:
                    best = (dist, c)
            canon, model = best[1], None
        else:
            ch = predict(t, E, mode, cont=cont if rtc else None, delay=d if (rtc and cont is not None) else 0)
            canon = ch.canonical_actions.numpy()
            model = None if ch.model_actions is None else ch.model_actions.numpy()
        times.append(time.perf_counter() - t1)
        if prev is None:
            E[t: t + d] = canon[:d]  # first chunk: played from its start (the arm waits on the real rig)
        seg = canon[d: 2 * d].copy()
        if method.startswith("blend") and prev is not None:
            n = min(int(method[5:]), len(prev[0]) - (t - prev_t) - d)
            old = prev[0][(t - prev_t) + d: (t - prev_t) + d + n]
            seg[:n, :5] = 0.5 * old[:, :5] + 0.5 * seg[:n, :5]  # LeRobot blend: incoming weight 0.5, arm joints
        E[t + d: t + 2 * d] = seg
        if prev is not None:
            switches.append(t + d)
        prev, prev_t = (canon, model), t
        t += d
    end = t + d
    seg = E[t0 + d: end]
    step = np.abs(np.diff(E[t0: end, :5], axis=0)).max(1)  # step[i] = E[t0+i+1] - E[t0+i]
    sw = np.array([s - t0 - 1 for s in switches])
    mask = np.zeros(len(step), bool); mask[sw] = True
    v = np.diff(E[t0 + d: end, :5], axis=0)
    spec = np.abs(np.fft.rfft(v - v.mean(0), axis=0)) ** 2
    f = np.fft.rfftfreq(len(v), 1 / 30)
    return dict(
        switch_step_median=float(np.median(step[mask])), switch_step_p90=float(np.percentile(step[mask], 90)),
        switch_step_max=float(step[mask].max()), other_step_p99=float(np.percentile(step[~mask], 99)),
        power_above_3hz=float(spec[f > 3].sum() / spec.sum()),
        err_joints=float(np.abs(seg[:, :5] - actions[t0 + d: end, :5]).mean()),
        err_gripper=float(np.abs(seg[:, 5] - actions[t0 + d: end, 5]).mean()),
        n_switches=len(switches), predict_s=float(np.mean(times)), commands=E[t0:end].tolist())


# Prefix encoding check: re-encode a predicted chunk against the anchor it was predicted with.
runner.reset(full=True)
ch = predict(40, actions.copy(), ExecutionMode.RTC_GUIDED)
re = serve_flux3._canonical_to_model(runner._hist, ch.canonical_actions, runner._hist.output_anchor[0]).cpu()
print("prefix encoding check: max |re-encoded - model actions| =", float((re - ch.model_actions).abs().max()), flush=True)

res = {}
for m in a.methods.split(","):
    r = run(m)
    res[m] = r
    print(f"{m:8s} switch step median {r['switch_step_median']:5.2f} p90 {r['switch_step_p90']:5.2f} max {r['switch_step_max']:5.1f}"
          f" | other p99 {r['other_step_p99']:4.2f} | >3Hz {100 * r['power_above_3hz']:4.1f}% | err joints {r['err_joints']:5.2f}"
          f" gripper {r['err_gripper']:5.2f} | n {r['n_switches']} | {r['predict_s']:.2f} s/request", flush=True)
demo_v = np.diff(actions[:, :5], axis=0)
print("recorded commands: step p99 %.2f deg" % np.percentile(np.abs(demo_v).max(1), 99))
if a.out:
    json.dump(dict(episode=a.episode, delay=d, set=a.set, results=res), open(a.out, "w"))
