#!/usr/bin/env python3
"""Where do the ~1 s of a flux3 chunk go? Times the VAE encodes, DiT forwards and the rest (GPU synced). Pod, one GPU.
Usage: profile_flux3.py --ckpt <dir> [--n 5] [--set guidance_scale=1.0 num_inference_steps=2 attn_mode=cudnn ...]"""
import argparse, time, os
import numpy as np, torch
import serve_flux3  # noqa: F401
import draccus
from lerobot.inference import ObservationSnapshot
from lerobot.remote_inference import ServerConfig, load_deployment

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--n", type=int, default=5)
ap.add_argument("--config", default="server_flux3.yaml"); ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
cfg = draccus.parse(ServerConfig, config_path=a.config, args=[f"--model.repo_or_path={a.ckpt}"])
runner, _ = load_deployment(cfg)
pol = runner.policy
for kv in a.set:
    k, v = kv.split("="); old = getattr(pol.config, k); setattr(pol.config, k, type(old)(v) if not isinstance(old, str) else v); print("set", k, getattr(pol.config, k))
acc = {}
def timed(name, fn):
    def w(*args, **kw):
        torch.cuda.synchronize(); t = time.perf_counter(); out = fn(*args, **kw); torch.cuda.synchronize()
        acc.setdefault(name, []).append(time.perf_counter() - t); return out
    return w
vae = pol.frozen.video_vae
vae.encode_task = timed("vae.encode_task", vae.encode_task)
pol.dit.forward = timed("dit.forward", pol.dit.forward)
obs = {"observation.state": np.array([0, -100, 100, 70, -70, 1], np.float32),
       "observation.images.scene": np.random.randint(0, 255, (480, 640, 3), np.uint8),
       "observation.images.wrist": np.random.randint(0, 255, (360, 640, 3), np.uint8)}
snap = ObservationSnapshot(obs, 0.0, "Put the black block in the mini bowl")
runner.predict(snap); acc.clear()
tot = []
for _ in range(a.n):
    torch.cuda.synchronize(); t = time.perf_counter(); runner.predict(snap); torch.cuda.synchronize(); tot.append(time.perf_counter() - t)
print("total per chunk s", np.round(tot, 3))
for k, v in acc.items():
    print(f"{k}: calls/chunk {len(v)/a.n:.1f}  mean {np.mean(v)*1000:.0f} ms  total/chunk {sum(v)/a.n*1000:.0f} ms")
print("peak mem GB", torch.cuda.max_memory_allocated() / 1e9)
