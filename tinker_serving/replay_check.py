#!/usr/bin/env python3
"""Replay one recorded episode through the flux3 serving path (in-process on the pod, no network, no arm).

For evaluation points t (every --stride frames) it predicts a chunk of 32 absolute commands and compares it
with the recorded actions[t:t+32] (mean abs error, degrees; gripper in percent), for:
  serve         the serving path as deployed: Flux3Runner, stationary history, anchor = measured state
  serve_anchor  same, but anchor = recorded action[t-1] (oracle command; isolates the anchor offset)
  native        the model's own synchronous path: history of 8 consecutive 30 Hz frames, past commands =
                recorded actions (teacher forced), i.e. what training saw (upper bound for the serving path)
plus hold baselines (repeat action[t-1]; repeat measured state).
Usage (pod): replay_check.py --ckpt <pretrained_model dir> [--episode 24] [--stride 16] [--jpeg 90]
"""
import argparse, io, json, os, time
from pathlib import Path
import numpy as np, torch
from PIL import Image

import serve_flux3  # noqa: F401  (patches the policy spec and PolicyRunner)
import draccus
from lerobot.datasets import LeRobotDataset
from lerobot.inference import ObservationSnapshot
from lerobot.remote_inference import ServerConfig, load_deployment

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--config", default="server_flux3.yaml")
CLUSTER_ROOT = os.environ.get("TINKER_CLUSTER_ROOT") or str(Path(__file__).resolve().parents[2])  # cluster project root; this file is in $T/scripts/tinker_serving/
ap.add_argument("--dataset", default=f"{CLUSTER_ROOT}/datasets/bb_all_c640")
ap.add_argument("--episode", type=int, default=24)
ap.add_argument("--stride", type=int, default=16)
ap.add_argument("--jpeg", type=int, default=90, help="JPEG round trip quality like the client's wire encoding (0 = off)")
ap.add_argument("--modes", default="serve,serve_anchor,native")
ap.add_argument("--max_points", type=int, default=0)
ap.add_argument("--out", default="")
ap.add_argument("--set", nargs="*", default=[], help="policy.config overrides after loading, e.g. guidance_scale=1.0 num_inference_steps=2")
a = ap.parse_args()

cfg = draccus.parse(ServerConfig, config_path=a.config, args=[f"--model.repo_or_path={a.ckpt}"])
runner, _ = load_deployment(cfg)
policy, pre, post = runner.policy, runner.preprocessor, runner.postprocessor
for kv in a.set:
    k, v = kv.split("=")
    old = getattr(policy.config, k)
    setattr(policy.config, k, v if isinstance(old, str) else type(old)(v))
    print("set", k, getattr(policy.config, k), flush=True)
print("loaded; gpu mem GB", torch.cuda.max_memory_allocated() / 1e9, flush=True)

ds = LeRobotDataset("videsh-suman2/bb_all_c640", root=a.dataset, episodes=[a.episode], video_backend="pyav")
T = len(ds)
task = ds[0]["task"]
print("episode", a.episode, "frames", T, "task", repr(task), flush=True)


import os
cache = f"{CLUSTER_ROOT}/tmp/ep{a.episode}_raw.npz"
if os.path.exists(cache):
    z = np.load(cache)
    raw_scene, raw_wrist, states, actions = z["scene"], z["wrist"], z["states"], z["actions"]
else:
    sc, wr, states, actions = [], [], [], []
    for i in range(T):
        it = ds[i]
        sc.append((it["observation.images.scene"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
        wr.append((it["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
        states.append(it["observation.state"].numpy().astype(np.float32))
        actions.append(it["action"].numpy().astype(np.float32))
    raw_scene, raw_wrist, states, actions = np.stack(sc), np.stack(wr), np.stack(states), np.stack(actions)
    np.savez(cache, scene=raw_scene, wrist=raw_wrist, states=states, actions=actions)


def jpeg(arr):
    if not a.jpeg:
        return arr
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "JPEG", quality=a.jpeg)
    return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


frames = [{"observation.images.scene": jpeg(raw_scene[i]), "observation.images.wrist": jpeg(raw_wrist[i])} for i in range(T)]
print("decoded", flush=True)
dev = policy.config.device
N = runner.capabilities.execution_steps
pts = list(range(8, T - N, a.stride))
if a.max_points:
    pts = pts[: a.max_points]
modes = a.modes.split(",")
pred = {m: {} for m in modes}
timing = []


def snap(t):
    f = dict(frames[t]); f["observation.state"] = states[t]
    return ObservationSnapshot(f, 0.0, task, observation_id=str(t))


if "serve" in modes or "serve_anchor" in modes:
    for t in pts:
        for m in ("serve", "serve_anchor"):
            if m not in modes:
                continue
            runner.reset(full=True)
            runner.anchor_override = None if m == "serve" else torch.from_numpy(actions[t - 1])[None].to(policy.config.device)
            t0 = time.perf_counter()
            ch = runner.predict(snap(t))
            if m == "serve":
                timing.append((time.perf_counter() - t0, ch.server_durations))
            print(m, t, flush=True) if t % 96 == 8 else None
            pred[m][t] = ch.canonical_actions.numpy()
    runner.anchor_override = None

if "client" in modes:
    # The request the Mac sends with tinker_serving/flux3_history.py (needs --config server_flux3_hist.yaml):
    # frame t-7 per camera, recorded states t-7..t, recorded actions t-8..t-1 as the commands sent.
    for t in pts:
        f = dict(frames[t]); f["observation.state"] = states[t]
        for cam in ("scene", "wrist"):
            f[f"observation.hist.{cam}_t7"] = frames[t - 7][f"observation.images.{cam}"]
        f["observation.hist.state"] = states[t - 7 : t + 1].astype(np.float32)
        f["observation.hist.commands"] = actions[t - 8 : t].astype(np.float32)
        runner.reset(full=True)
        t0 = time.perf_counter()
        ch = runner.predict(ObservationSnapshot(f, 0.0, task, observation_id=str(t)))
        timing.append((time.perf_counter() - t0, ch.server_durations))
        pred["client"][t] = ch.canonical_actions.numpy()

if "native" in modes:
    runner.reset(full=True)
    hist = runner._hist
    dev = policy.config.device
    pts_set = set(pts)
    for t in range(T):
        batch = {k: torch.from_numpy(v).permute(2, 0, 1).float().div(255)[None] for k, v in frames[t].items()}
        batch["observation.state"] = torch.from_numpy(states[t])[None]
        batch["task"] = [task]
        hist.last_command = None if t == 0 else torch.from_numpy(actions[t - 1])[None].to(dev)  # teacher-forced command
        with torch.no_grad():
            prepared = pre(batch)
            if t in pts_set:
                out = policy.predict_action_chunk(prepared)
                pred["native"][t] = post(out)[0, :N].cpu().numpy()

def mae(p, t, k):
    return np.abs(p[:k] - actions[t : t + k]).mean(0)

rows = {}
for m in modes + ["hold_action", "hold_state"]:
    errs8, errs32 = [], []
    for t in pts:
        if m == "hold_action": p = np.repeat(actions[t - 1][None], N, 0)
        elif m == "hold_state": p = np.repeat(states[t][None], N, 0)
        else: p = pred[m][t]
        errs8.append(mae(p, t, 8)); errs32.append(mae(p, t, N))
    e8, e32 = np.mean(errs8, 0), np.mean(errs32, 0)
    rows[m] = dict(first8_joints=float(e8[:5].mean()), first32_joints=float(e32[:5].mean()),
                   first32_per_joint=[round(float(x), 2) for x in e32], first8_gripper=float(e8[5]), first32_gripper=float(e32[5]))
    print(f"{m:13s} first8 joints {e8[:5].mean():6.2f} deg  first32 joints {e32[:5].mean():6.2f} deg  gripper first32 {e32[5]:6.2f}  per-joint32 {np.round(e32,1)}")
allp = np.concatenate([pred[m][t] for m in modes for t in pts])
print("finite:", bool(np.isfinite(allp).all()), "pred min", np.round(allp.min(0), 1), "max", np.round(allp.max(0), 1))
print("recorded action min", np.round(actions.min(0), 1), "max", np.round(actions.max(0), 1))
if timing:
    tt = np.array([x[0] for x in timing]); print(f"serve predict time s: mean {tt.mean():.3f} p50 {np.median(tt):.3f} max {tt.max():.3f}; last breakdown {timing[-1][1]}")
print("peak gpu mem GB", torch.cuda.max_memory_allocated() / 1e9)
if a.out:
    json.dump(dict(rows=rows, n_points=len(pts), episode=a.episode, ckpt=a.ckpt), open(a.out, "w"), indent=1)
