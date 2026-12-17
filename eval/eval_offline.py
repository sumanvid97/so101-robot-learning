#!/usr/bin/env python3
"""Offline evaluation of policy checkpoints (ACT, pi0.5, FLUX 3, ...) on recorded episodes (no robot).

The policy class comes from the checkpoint's config.json (`type`), so any LeRobot policy loads.
Observation history (pi0.5 memory, FLUX 3) is loaded through the policy's own delta timestamps.

For every frame of the chosen episodes, predict the full action chunk from the recorded
observation, then compare with the recorded (demonstrated) actions:
  * L1 error per joint (degrees; gripper 0-100) at horizon 0 (next action), over the first
    30 steps (1 s) and over the full chunk (masked past the episode end);
  * gripper timing: frames between the demo's and the prediction's gripper crossings of
    its mid-level (close and open events), from the next-action predictions;
  * three ways to execute the chunks, simulated open-loop on the recorded observations:
    full chunks (100 for ACT, 50 for pi0.5, 32 for FLUX 3; named chunk<H>), 25-step chunks,
    and temporal ensembling (coeff 0.01, as in ACT);
    error vs the demo, mean per-step change, and the mean jump at chunk boundaries.

Caveat: open-loop on demo observations. On the arm the policy sees the results of its own
actions, so errors compound; these numbers rank checkpoints, they don't predict success.

Usage: .venv-0.7/bin/python eval/eval_offline.py --ckpt LABEL=DIR [--ckpt LABEL=DIR ...]
         [--heldout block_bowl_pilot_c640 [--heldout-episodes 39,40,...]] [--train block_bowl_base50_c640 --train-episodes 0,5,...]
         [--unseen-episodes 0,8,...]  (episodes of --train that the run never trained on: same-day unseen)
         [--max-episodes N] [--out results.json]
"""

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parents[1]  # repo root
JOINTS = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll", "gripper"]


def load_actions(root: Path) -> dict[int, np.ndarray]:
    data = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(root / "data/*/*.parquet")))])
    data = data.sort_values("index")
    return {int(e): np.stack(g["action"].values).astype(np.float32) for e, g in data.groupby("episode_index")}


def predict_chunks(policy, pre, post, ds, episodes, batch_size, device) -> dict[int, np.ndarray]:
    """Return {episode: [T, chunk, 6]} chunk predictions, one per recorded frame."""
    ep_index = ds.meta.episodes
    out = {}
    for e in episodes:
        start, end = int(ep_index[e]["dataset_from_index"]), int(ep_index[e]["dataset_to_index"])
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, range(start, end)), batch_size=batch_size,
                                             shuffle=False, num_workers=4)
        chunks = []
        for batch in loader:
            obs = {k: v for k, v in batch.items() if k.startswith("observation.")}
            obs["task"] = batch["task"]
            with torch.inference_mode():
                pred = policy.predict_action_chunk(pre(obs))
                pred = pred["action"] if isinstance(pred, dict) else pred
                chunks.append(post(pred).float().cpu().numpy())
        out[e] = np.concatenate(chunks)
    return out


def horizon_l1(chunks: np.ndarray, gt: np.ndarray, h0: int, h1: int) -> np.ndarray:
    """Mean |pred - gt| per joint over horizons h0..h1-1, masked past the episode end."""
    T, H, _ = chunks.shape
    err, cnt = np.zeros(6), 0
    for h in range(h0, min(h1, H)):
        n = T - h
        if n <= 0:
            break
        err += np.abs(chunks[:n, h] - gt[h:h + n]).sum(0)
        cnt += n
    return err / max(cnt, 1)


def crossings(x: np.ndarray, level: float) -> np.ndarray:
    s = np.sign(x - level)
    return np.where(np.diff(s) != 0)[0] + 1


def execute(chunks: np.ndarray, every: int) -> np.ndarray:
    T = len(chunks)
    return np.stack([chunks[(t // every) * every, t % every] for t in range(T)])


def ensemble(chunks: np.ndarray, coeff: float = 0.01) -> np.ndarray:
    """ACT temporal ensembling: average all predictions for step t, oldest weighted most."""
    T, H, D = chunks.shape
    out = np.zeros((T, D))
    for t in range(T):
        starts = np.arange(max(0, t - H + 1), t + 1)  # oldest first
        acts = chunks[starts, t - starts]
        w = np.exp(-coeff * np.arange(len(starts)))
        out[t] = (w[:, None] * acts).sum(0) / w.sum()
    return out


def episode_metrics(chunks: np.ndarray, gt: np.ndarray) -> dict:
    m = {"frames": len(gt),
         "l1_h0": horizon_l1(chunks, gt, 0, 1), "l1_1s": horizon_l1(chunks, gt, 0, 30),
         "l1_chunk": horizon_l1(chunks, gt, 0, 100)}
    g, p = gt[:, 5], chunks[:, 0, 5]
    level = (g.max() + g.min()) / 2
    cg, cp = crossings(g, level), crossings(p, level)
    m["gripper_events_demo"], m["gripper_events_pred"] = len(cg), len(cp)
    m["gripper_timing_err_frames"] = [int(abs(int(cp[np.argmin(np.abs(cp - c))]) - int(c))) if len(cp) else None for c in cg]
    demo_step = np.abs(np.diff(gt, axis=0)).mean(0)
    m["demo_step"] = demo_step
    H = chunks.shape[1]
    modes = [(f"chunk{H}", execute(chunks, H), H)]
    if H > 25:
        modes.append(("chunk25", execute(chunks, 25), 25))
    modes.append(("ensemble", ensemble(chunks), None))
    for name, traj, every in modes:
        d = np.abs(np.diff(traj, axis=0))
        r = {"l1": np.abs(traj - gt).mean(0), "step": d.mean(0)}
        if every:
            b = np.arange(every, len(traj), every)
            r["boundary_jump"] = np.abs(traj[b] - traj[b - 1]).mean(0) if len(b) else np.zeros(6)
        m[name] = r
    return m


def mode_names(m: dict) -> list[str]:
    return [k for k, v in m.items() if isinstance(v, dict) and "l1" in v]


def average(ms: list[dict]) -> dict:
    """Frame-weighted average of per-episode metrics (arrays per joint)."""
    w = np.array([m["frames"] for m in ms], float)
    w /= w.sum()

    def avg(get):
        return (np.stack([get(m) for m in ms]) * w[:, None]).sum(0)

    res = {k: avg(lambda m, k=k: m[k]) for k in ("l1_h0", "l1_1s", "l1_chunk", "demo_step")}
    for name in mode_names(ms[0]):
        res[name] = {k: avg(lambda m, k=k, n=name: m[n][k]) for k in ms[0][name]}
    errs = [e for m in ms for e in m["gripper_timing_err_frames"] if e is not None]
    res["gripper"] = {"demo_events": int(sum(m["gripper_events_demo"] for m in ms)),
                      "pred_events": int(sum(m["gripper_events_pred"] for m in ms)),
                      "timing_err_frames_median": float(np.median(errs)) if errs else None,
                      "timing_err_frames_p90": float(np.percentile(errs, 90)) if errs else None}
    return res


def tolist(x):
    if isinstance(x, dict):
        return {k: tolist(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return [round(float(v), 3) for v in x]
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="LABEL=pretrained_model dir")
    ap.add_argument("--heldout", default="block_bowl_pilot_c640")
    ap.add_argument("--heldout-episodes", default=None, help="only these episodes of --heldout (default all)")
    ap.add_argument("--train", default="block_bowl_base50_c640")
    ap.add_argument("--train-episodes", default="0,5,10,15,20,25,30,35,40,45")
    ap.add_argument("--unseen-episodes", default=None, help="third split: these episodes of --train")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    heldout_eps = [int(x) for x in args.heldout_episodes.split(",")] if args.heldout_episodes else None
    sets = {"heldout": (args.heldout, heldout_eps), "train": (args.train, [int(x) for x in args.train_episodes.split(",")])}
    if args.unseen_episodes:
        sets["unseen"] = (args.train, [int(x) for x in args.unseen_episodes.split(",")])

    results = {}
    for spec in args.ckpt:
        label, path = spec.split("=", 1)
        t0 = time.time()
        cfg = PreTrainedConfig.from_pretrained(path)
        policy = get_policy_class(cfg.type).from_pretrained(path).to(args.device).eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=path)
        data = {}
        for split, (name, eps) in sets.items():
            root = HERE / "outputs" / "datasets" / name
            meta = LeRobotDatasetMetadata(f"local/{name}", root=root)
            delta = resolve_delta_timestamps(policy.config, meta)
            # Observation history only: the chunk targets come from the recorded actions (load_actions).
            delta = {k: v for k, v in (delta or {}).items() if k.startswith("observation.")} or None
            ds = LeRobotDataset(f"local/{name}", root=root, delta_timestamps=delta)
            eps = eps if eps is not None else list(range(ds.num_episodes))
            if args.max_episodes:
                eps = eps[: args.max_episodes]
            data[split] = (name, ds, eps, load_actions(root))
        results[label] = {}
        for split, (name, ds, eps, gt) in data.items():
            chunks = predict_chunks(policy, pre, post, ds, eps, args.batch_size, args.device)
            ms = [episode_metrics(chunks[e], gt[e]) for e in eps]
            results[label][split] = {"dataset": name, "episodes": eps, **tolist(average(ms)),
                                     # per-episode errors (arm joints mean deg, gripper) for per-level breakdowns
                                     "per_episode": {int(e): {"l1_h0": tolist(m["l1_h0"]), "l1_1s": tolist(m["l1_1s"]),
                                                              "l1_chunk": tolist(m["l1_chunk"])} for e, m in zip(eps, ms)}}
        print(f"{label}: done in {time.time() - t0:.0f} s", flush=True)
        del policy

    # Compact table: mean over joints except gripper (degrees), gripper separately.
    print(f"\n{'checkpoint':<10} {'split':<8} {'next-step L1 (arm°/grip)':>26} {'1 s L1':>14} {'chunk L1':>14} "
          f"{'grip timing p50/p90 (frames)':>30}")
    for label, r in results.items():
        for split in r:
            s = r[split]
            fmt = lambda v: f"{np.mean(v[:5]):5.2f}/{v[5]:5.2f}"  # noqa: E731
            g = s["gripper"]
            print(f"{label:<10} {split:<8} {fmt(s['l1_h0']):>26} {fmt(s['l1_1s']):>14} {fmt(s['l1_chunk']):>14} "
                  f"{str(g['timing_err_frames_median']) + '/' + str(g['timing_err_frames_p90']):>30}")
    print(f"\nexecution (held-out, open-loop): L1 vs demo arm°/grip | mean step arm° | boundary jump arm° "
          f"(demo mean step arm°)")
    for label, r in results.items():
        s = r["heldout"]
        demo = np.mean(s["demo_step"][:5])
        for name in mode_names(s):
            e = s[name]
            bj = f"{np.mean(e['boundary_jump'][:5]):6.2f}" if "boundary_jump" in e else "     -"
            print(f"  {label:<10} {name:<10} {np.mean(e['l1'][:5]):6.2f}/{e['l1'][5]:5.2f} | "
                  f"{np.mean(e['step'][:5]):5.2f} | {bj}  ({demo:.2f})")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
