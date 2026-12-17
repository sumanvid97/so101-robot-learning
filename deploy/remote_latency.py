#!/usr/bin/env python3
"""Measure LeRobot remote-inference turnaround from the Mac, without the arm.

Plays one recorded episode of a cropped (*_c640) dataset at 30 Hz into the same client
engine lerobot-rollout uses (`--inference.type=remote`), with a fake robot that only
records what it is sent. Reports, per completed request: turnaround (observation sent ->
chunk accepted), the server's own timing, and how often the fake robot had to hold
because no action was ready (starvation).

Needs a running lerobot-policy-server reachable at --endpoint, e.g. through
    ssh -N -L 7447:127.0.0.1:7447 "$TINKER_REMOTE_HOST"

Usage: .venv-0.7/bin/python deploy/remote_latency.py [--encoding raw|jpeg] [--seconds 60]
         [--dataset block_bowl_pilot_c640] [--episode 0] [--endpoint tcp/127.0.0.1:7447]
"""

import argparse
import glob
import json
import statistics
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]  # repo root


def episode_frames(root: Path, episode: int):
    """Yield (state, {camera: rgb uint8 HxWx3}) for one episode, looping forever."""
    ep = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))])
    r = ep[ep.episode_index == episode].iloc[0]
    data = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(root / "data/*/*.parquet")))])
    states = np.stack(data[data.episode_index == episode].sort_values("index")["observation.state"].values)
    cams = {}
    for key in ("wrist", "scene"):
        k = f"observation.images.{key}"
        path = root / "videos" / k / f"chunk-{int(r[f'videos/{k}/chunk_index']):03d}" / f"file-{int(r[f'videos/{k}/file_index']):03d}.mp4"
        start = float(r[f"videos/{k}/from_timestamp"])
        frames = []
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            for f in c.decode(s):
                if float(f.pts * s.time_base) < start - 1e-3:
                    continue
                frames.append(f.to_ndarray(format="rgb24"))
                if len(frames) == len(states):
                    break
        cams[k] = frames
    while True:
        for i in range(len(states)):
            yield states[i].astype(np.float32), {k: v[i] for k, v in cams.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="tcp/127.0.0.1:7447")
    ap.add_argument("--deployment", default="tinker-act")
    ap.add_argument("--encoding", choices=["raw", "jpeg"], default="raw")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--dataset", default="block_bowl_pilot_c640")
    ap.add_argument("--episode", type=int, default=0)
    args = ap.parse_args()

    import torch
    from lerobot.inference import RemoteInferenceConfig, dispatch_tick
    from lerobot.remote_inference import RemoteClient, RemoteInferenceEngine
    from lerobot.utils.action_interpolator import ActionInterpolator

    print(f"decoding episode {args.episode} of {args.dataset} ...", flush=True)
    frames = episode_frames(HERE / "outputs" / "datasets" / args.dataset, args.episode)

    config = RemoteInferenceConfig(endpoint=args.endpoint, deployment=args.deployment,
                                   semantics="so101-degrees-gripper-percent-v1", encoding=args.encoding)
    t_connect = time.monotonic()
    client = RemoteClient.connect(config)
    caps = client.capabilities
    client.admit(features=caps.features, action_feature=caps.action_feature, semantics=config.semantics,
                 action_interval=caps.action_interval, mode=config.mode)
    print(f"connected and admitted in {time.monotonic() - t_connect:.2f} s; action interval {caps.action_interval}",
          flush=True)

    results = []
    engine = RemoteInferenceEngine(client, config, task="Put the black block in the mini bowl")
    original_event = engine._event

    def capture_event(name, **event):
        if name == "result":
            results.append(event)
        return original_event(name, **event)

    engine._event = capture_event
    sent, holds_after_first = [], 0
    interpolator = ActionInterpolator(multiplier=1)
    engine.start()
    engine.resume()
    t0 = time.monotonic()
    first_action_at = None
    tick = 1.0 / 30.0
    try:
        next_tick = t0
        while time.monotonic() - t0 < args.seconds:
            state, images = next(frames)
            obs = {"observation.state": state, **images}
            engine.submit_observation(obs, capture_time=time.monotonic())
            target = dispatch_tick(engine, interpolator, send=lambda a: sent.append(a.clone()), hold=lambda: None)
            if target is not None and first_action_at is None:
                first_action_at = time.monotonic()
            elif target is None and first_action_at is not None:
                holds_after_first += 1
            next_tick += tick
            time.sleep(max(0.0, next_tick - time.monotonic()))
    finally:
        engine.stop()

    ta = [r["turnaround_s"] * 1000 for r in results]
    print(json.dumps({
        "encoding": args.encoding,
        "seconds": args.seconds,
        "first_action_after_s": round(first_action_at - t0, 3) if first_action_at else None,
        "requests_completed": len(ta),
        "turnaround_ms": {"mean": round(statistics.mean(ta), 1), "p50": round(statistics.median(ta), 1),
                          "p95": round(sorted(ta)[int(0.95 * (len(ta) - 1))], 1), "max": round(max(ta), 1)} if ta else None,
        "server_durations_example": results[-1].get("server_durations") if results else None,
        "actions_sent": len(sent),
        "ticks_held_after_first_action": holds_after_first,
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
