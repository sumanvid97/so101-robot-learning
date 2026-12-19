#!/usr/bin/env python3
"""Offline check of LeRobot 0.7's LOCAL inference engines for ACT, no arm (2026-12-17).

Plays a recorded episode of a cropped (*_c640) dataset at 30 Hz through the engine lerobot-rollout would build
(`create_inference_engine`), with a fake robot that only records what it is sent; same per-tick order as the rollout
loop (notify_observation, then dispatch_tick). One setting per process (the tinker.chunk patches are process-global):
  A  sync-stock          SyncInferenceConfig, n_action_steps 100 (LeRobot default)
  B  sync-chunksmooth    sync + tinker.chunk.install("sigma=2,fade=20"), n_action_steps 80 (adopted 2026-12-16)
  C  async-queuesmooth   RTCInferenceConfig(rtc.enabled=False, queue_threshold 25) on the worker thread
                         + tinker.chunk.install_queue("sigma=2,fade=20"), n_action_steps 100
Per setting and episode: main-thread time of dispatch_tick (median, p99, max, ticks over 33 ms), ticks with no
action after the first one, model calls, command smoothness of the dispatched stream (eval/smoothness.py
command_metrics, arm joints 0-4), and tinker.chunk.SWITCHES (raw jump at each switch before the crossfade).

Usage: .venv-0.7/bin/python eval/engine_check.py --setting A|B|C [--episodes 0 1] [--seconds 20]
       .venv-0.7/bin/python eval/engine_check.py --all      (runs A, B, C in separate processes, prints one table)
"""

import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]  # repo root
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "eval"))
CKPT = HERE / "outputs/train/act-base50-80k/040000/pretrained_model"
SETTINGS = {"A": "sync-stock", "B": "sync-chunksmooth", "C": "async-queuesmooth"}
FPS = 30


def episode_frames(root: Path, episode: int):
    """(state (6,), {camera: rgb uint8 HxWx3}) per frame of one episode (as cluster/serving/remote_check.py)."""
    ep = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))])
    r = ep[ep.episode_index == episode].iloc[0]
    data = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(root / "data/*/*.parquet")))])
    states = np.stack(data[data.episode_index == episode].sort_values("index")["observation.state"].values)
    cams = {}
    for key in ("wrist", "scene"):
        k = f"observation.images.{key}"
        path = root / "videos" / k / f"chunk-{int(r[f'videos/{k}/chunk_index']):03d}" / f"file-{int(r[f'videos/{k}/file_index']):03d}.mp4"
        start, frames = float(r[f"videos/{k}/from_timestamp"]), []
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            for f in c.decode(s):
                if float(f.pts * s.time_base) < start - 1e-3:
                    continue
                frames.append(f.to_ndarray(format="rgb24"))
                if len(frames) == len(states):
                    break
        cams[key] = frames
    return [(states[i].astype(np.float32), {k: v[i] for k, v in cams.items()}) for i in range(len(states))]


class FakeRobot:
    """Just what RTCInferenceEngine reads from its robot wrapper; holds are no-ops (the arm keeps its last target)."""
    robot_type = "so_follower"
    observation_time = None
    supports_hold = supports_command_hold = supports_position_hold = True

    def __init__(self, names):
        self.action_features = {n: float for n in names}

    def configure_hold(self): pass
    def hold(self): pass


def run(setting, episodes, seconds, dataset, task, save=""):
    import torch
    import tinker.chunk as chunk
    from lerobot.configs import PreTrainedConfig
    from lerobot.inference import RTCInferenceConfig, SyncInferenceConfig, create_inference_engine, dispatch_tick
    from lerobot.policies import RTCConfig, get_policy_class, make_pre_post_processors, prepare_observation_for_inference
    from lerobot.processor import bind_relative_anchor
    from lerobot.utils.action_interpolator import ActionInterpolator
    from lerobot.utils.feature_utils import build_dataset_frame
    from smoothness import command_metrics

    root = HERE / "outputs/datasets" / dataset
    feats = {k: v for k, v in json.load(open(root / "meta/info.json"))["features"].items() if k.startswith("observation")}
    names = feats["observation.state"]["names"]
    if setting == "B":
        chunk.install("sigma=2,fade=20")
    if setting == "C":
        chunk.install_queue("sigma=2,fade=20")
    pc = PreTrainedConfig.from_pretrained(CKPT)
    pc.pretrained_path, pc.device = str(CKPT), "mps"
    pc.n_action_steps = 80 if setting == "B" else 100
    policy = get_policy_class(pc.type).from_pretrained(str(CKPT), config=pc).to("mps").eval()
    pre, post = make_pre_post_processors(policy_cfg=pc, pretrained_path=str(CKPT), dataset_stats=None,
                                         preprocessor_overrides={"device_processor": {"device": "mps"},
                                                                 "rename_observations_processor": {"rename_map": {}}})
    bind_relative_anchor(policy, pre)
    calls = []  # (tick wall time when called, duration) of every model call, on whichever thread
    orig_predict = policy.predict_action_chunk

    def timed_predict(*a, **k):
        t = time.monotonic()
        out = orig_predict(*a, **k)
        calls.append((t, time.monotonic() - t))
        return out

    policy.predict_action_chunk = timed_predict
    robot = FakeRobot(names)
    cfg = SyncInferenceConfig() if setting != "C" else RTCInferenceConfig(rtc=RTCConfig(enabled=False), queue_threshold=25)
    out = []
    for ep in episodes:
        frames = episode_frames(root, ep)
        n = min(len(frames), int(seconds * FPS)) if seconds > 0 else len(frames)
        raw = lambda s, im: {**{nm: float(s[i]) for i, nm in enumerate(names)}, **im}  # robot observation, raw keys
        # One untimed model call so MPS kernel compilation is not counted, then a clean policy state.
        warm = pre(prepare_observation_for_inference(build_dataset_frame(feats, raw(*frames[0]), "observation"),
                                                     torch.device("mps"), task, robot.robot_type))
        with torch.inference_mode():
            policy.predict_action_chunk(warm)
        policy.reset(); pre.reset(); post.reset(); calls.clear(); chunk.SWITCHES.clear()
        engine = create_inference_engine(cfg, policy=policy, preprocessor=pre, postprocessor=post, robot_wrapper=robot,
                                         dataset_features=feats | {"action": {"dtype": "float32", "shape": (6,), "names": names}},
                                         ordered_action_keys=names, task=task, fps=FPS, device="mps")
        interp, sent, tick_ms, starved, first = ActionInterpolator(multiplier=1), [], [], 0, None
        engine.start(); engine.resume()
        t0 = next_tick = time.monotonic()
        try:
            for i in range(n):
                obs = raw(*frames[i])
                t = time.monotonic()
                if setting == "C":
                    engine.notify_observation(obs)  # rollout does this each tick before dispatch (core.py)
                target = dispatch_tick(engine, interp, lambda: build_dataset_frame(feats, obs, "observation"),
                                       send=lambda a: sent.append(a.clone()), hold=lambda: None)
                tick_ms.append((time.monotonic() - t) * 1000)
                if target is not None and first is None:
                    first = i
                starved += target is None and first is not None
                next_tick += 1 / FPS
                time.sleep(max(0.0, next_tick - time.monotonic()))
        finally:
            engine.stop()
        A = torch.stack(sent).numpy()
        if save:
            np.save(f"{save}_{setting}_ep{ep}.npy", A)
        m = command_metrics(A[:, :5])
        tm = np.array(tick_ms[first:] if first is not None else tick_ms)
        sw = np.array(chunk.SWITCHES)
        out.append(dict(setting=setting, name=SETTINGS[setting], episode=ep, ticks=n, first_action_tick=first,
                        tick_median_ms=round(float(np.median(tm)), 2), tick_p99_ms=round(float(np.percentile(tm, 99)), 1),
                        tick_max_ms=round(float(tm.max()), 1), ticks_over_33ms=int((tm > 33).sum()), starved_ticks=int(starved),
                        model_calls=len(calls), model_call_ms=round(1000 * float(np.median([d for _, d in calls])), 1),
                        cmd_hf_pct=round(100 * m["cmd_hf"], 1), flips_per_s=round(float(m["flips"]), 2),
                        step_p99=round(float(np.percentile(m["step"], 99)), 2), step_max=round(float(m["step"].max()), 2),
                        n_switches=len(sw), switch_median=round(float(np.median(sw)), 1) if len(sw) else None,
                        switch_max=round(float(sw.max()), 1) if len(sw) else None,
                        finite=bool(np.isfinite(A).all()), act_min=A.min().round(1).item(), act_max=A.max().round(1).item()))
        print(json.dumps(out[-1]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=list(SETTINGS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--episodes", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--seconds", type=float, default=20.0, help="0 = whole episode")
    ap.add_argument("--dataset", default="block_bowl_pilot_c640")
    ap.add_argument("--save", default="", help="prefix: saves the dispatched actions as <prefix>_<setting>_ep<N>.npy")
    ap.add_argument("--task", default="Put the black block in the mini bowl")
    a = ap.parse_args()
    if a.all:
        rows = []
        for s in SETTINGS:
            p = subprocess.run([sys.executable, __file__, "--setting", s, "--seconds", str(a.seconds), "--dataset", a.dataset,
                                "--task", a.task, "--save", a.save, "--episodes", *map(str, a.episodes)], capture_output=True, text=True)
            rows += [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
            if p.returncode:
                print(f"setting {s} failed:\n{p.stderr[-2000:]}")
        print(pd.DataFrame(rows).set_index(["name", "episode"]).T.to_string())
    elif a.setting:
        run(a.setting, a.episodes, a.seconds, a.dataset, a.task, a.save)
    else:
        ap.error("give --setting or --all")


if __name__ == "__main__":
    main()
