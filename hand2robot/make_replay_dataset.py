#!/usr/bin/env python3
"""Stage 3 replay test: write retargeted hand demos (retarget.py output) as a LeRobot dataset that
record/replay_episode.sh can play on the follower, plus one setup photo per demo for placing the block and bowl.

Dataset outputs/datasets/<name>: action and observation.state only (same names as bb3_tele), 30 fps,
no video (lerobot-replay reads only the action column). Built in ~/tmp/lerobot_staging, moved into
outputs/datasets/ only when complete; refuses to overwrite. Setup photos: the first scene frame of each
source demo, full frame, outputs/benchmark/replay_setup_ep<NNN>.png (reference for rig/align_camera.py).

Usage: .venv-0.7/bin/python hand2robot/make_replay_dataset.py 2,4,5 [--name hh3_pilot_replay]
"""

import argparse
import glob
import json
import shutil
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "outputs/datasets/hh3_pilot"
KEY = "observation.images.scene"


def first_frame(e):
    ep = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(SRC / "meta/episodes/*/*.parquet")))]).set_index("episode_index")
    r = ep.loc[e]
    path = SRC / f"videos/{KEY}/chunk-{int(r[f'videos/{KEY}/chunk_index']):03d}/file-{int(r[f'videos/{KEY}/file_index']):03d}.mp4"
    t0 = float(r[f"videos/{KEY}/from_timestamp"])
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(max(t0 - 1, 0) / s.time_base), stream=s)
        for fr in c.decode(s):
            if float(fr.pts * s.time_base) >= t0 - 1e-3:
                return fr.to_ndarray(format="bgr24")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes")
    ap.add_argument("--name", default="hh3_pilot_replay")
    ap.add_argument("--src", default=str(ROOT / "outputs/benchmark/retarget_pilot"), help="retarget.py output folder")
    a = ap.parse_args()
    eps = [int(x) for x in a.episodes.split(",")]
    dst = ROOT / "outputs/datasets" / a.name
    if dst.exists():
        raise SystemExit(f"{dst} exists; not overwriting")
    info = json.loads((ROOT / "outputs/datasets/bb3_tele/meta/info.json").read_text())
    feats = {k: info["features"][k] for k in ("action", "observation.state")}
    task = "Put the black block in the mini bowl"
    stage = Path.home() / "tmp/lerobot_staging" / a.name
    if stage.exists():
        shutil.rmtree(stage)
    ds = LeRobotDataset.create(repo_id=f"local/{a.name}", fps=30, features=feats, root=stage, robot_type="so_follower", use_videos=False)
    for e in eps:
        o = np.load(Path(a.src) / f"ep{e:03d}.npz")
        for s, act in zip(o["state"], o["action"]):
            ds.add_frame({"observation.state": s.astype(np.float32), "action": act.astype(np.float32), "task": task})
        ds.save_episode()
        cv2.imwrite(str(ROOT / f"outputs/benchmark/replay_setup_ep{e:03d}.png"), first_frame(e))
        print(f"replay episode {eps.index(e)} = hh3_pilot ep{e}: {len(o['action'])} frames ({len(o['action']) / 30:.1f} s)")
    ds.finalize()
    shutil.move(str(stage), str(dst))
    (ROOT / f"outputs/benchmark/{a.name}_episode_map.json").write_text(json.dumps({str(i): f"hh3_pilot ep{e}" for i, e in enumerate(eps)}, indent=1))
    chk = LeRobotDataset(f"local/{a.name}", root=dst)
    print(f"wrote {dst}: {chk.num_episodes} episodes, {chk.num_frames} frames; setup photos outputs/benchmark/replay_setup_ep*.png")


if __name__ == "__main__":
    main()
