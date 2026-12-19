#!/usr/bin/env python3
"""Copy of deploy/remote_latency.py (2026-11-29) for the pi0.5 / FLUX 3 deployments: adds --rename (client-side camera
renaming, as rollout --rename_map), --task, and reports min/max/finiteness of the returned actions
(and saves them with --save). Original docstring follows.

Measure LeRobot remote-inference turnaround from the Mac, without the arm.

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
import os
import glob
import json
import statistics
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]  # repo root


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
    ap.add_argument("--rename", default="{}", help='JSON, e.g. {"observation.images.scene": "observation.images.base_0_rgb"}')
    ap.add_argument("--task", default="Put the black block in the mini bowl")
    ap.add_argument("--save", default="")
    ap.add_argument("--grace", type=float, default=None, help="client action_starvation_grace_s (default 1.0)")
    ap.add_argument("--chunk_merge", default="auto", choices=["auto", "append", "aligned"], help="auto = aligned for chunk mode (the rollout default)")
    ap.add_argument("--mode", default="chunk", choices=["chunk", "rtc_guided"], help="rtc_guided needs a server with it in execution.supported_modes (2026-12-04)")
    ap.add_argument("--history", action="store_true", help="send FLUX 3 the true history (flux3_history.py; server: server_flux3_hist.yaml)")
    ap.add_argument("--refill", type=float, default=None, help="client refill_seconds: request the next chunk when this much playback is left (default 0.5)")
    ap.add_argument("--queue-smooth", default="", help='e.g. "sigma=2,fade=20": tinker/chunk.py queue smoothing (2026-12-17)')
    args = ap.parse_args()
    if args.queue_smooth:
        import sys
        sys.path[:0] = [str(HERE), str(HERE / "eval")]
        import tinker.chunk
        tinker.chunk.install_queue(args.queue_smooth)
    if args.history:
        import flux3_history
        flux3_history.install()

    import torch
    from lerobot.inference import RemoteInferenceConfig, dispatch_tick
    from lerobot.remote_inference import RemoteClient, RemoteInferenceEngine
    from lerobot.utils.action_interpolator import ActionInterpolator

    print(f"decoding episode {args.episode} of {args.dataset} ...", flush=True)
    rename = json.loads(args.rename)
    frames = episode_frames(HERE / "outputs" / "datasets" / args.dataset, args.episode)
    import itertools
    frames = itertools.chain([next(frames)], frames)  # decode the videos now, not inside the timed loop

    config = RemoteInferenceConfig(endpoint=args.endpoint, deployment=args.deployment,
                                   semantics="so101-degrees-gripper-percent-v1", encoding=args.encoding,
                                   chunk_merge=args.chunk_merge, mode=args.mode,
                                   **({} if args.grace is None else {"action_starvation_grace_s": args.grace}),
                                   **({} if args.refill is None else {"refill_seconds": args.refill}))
    t_connect = time.monotonic()
    client = RemoteClient.connect(config)
    caps = client.capabilities
    client.admit(features=caps.features, action_feature=caps.action_feature, semantics=config.semantics,
                 action_interval=caps.action_interval, mode=config.mode)
    print(f"connected and admitted in {time.monotonic() - t_connect:.2f} s; action interval {caps.action_interval}",
          flush=True)

    t0 = time.monotonic()
    results = []
    engine = RemoteInferenceEngine(client, config, task=args.task)
    original_event = engine._event

    def capture_event(name, **event):
        if name == "result":
            results.append(event)
        if os.environ.get("EVENTS"):
            print(f"[{time.monotonic() - t0:7.3f}s] {name} {({k: v for k, v in event.items() if k in ("turnaround_s", "delay", "reason", "wait_s")})}", flush=True)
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
            obs = {rename.get(k, k): v for k, v in {"observation.state": state, **images}.items()}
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

    A = torch.stack(sent).numpy() if sent else np.zeros((0, 6))
    print("actions finite:", bool(np.isfinite(A).all()), "n", len(A), "\n min", np.round(A.min(0), 1) if len(A) else None, "\n max", np.round(A.max(0), 1) if len(A) else None)
    if args.save:
        np.save(args.save, A)
    if len(A) > 90:  # smoothness of what was sent (arm joints); the fake ignores the commands, so this is the stream only
        import sys
        sys.path[:0] = [str(HERE / "eval")]
        import smoothness
        m = smoothness.command_metrics(A[:, :5])
        st = np.abs(np.diff(A[:, :5], axis=0)).max(1)
        print(f"sent stream: power>3Hz {100 * m['cmd_hf']:.0f}%  flips/s {m['flips']:.1f}  step p99 {np.percentile(st, 99):.1f}  "
              f"max {st.max():.1f} deg  steps>5deg {(st > 5).sum()}  (demos 2%, <1, 4-6, steps>5deg few)")
    ta = [r["turnaround_s"] * 1000 for r in results]
    print(json.dumps({
        "encoding": args.encoding, "chunk_merge": args.chunk_merge,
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
