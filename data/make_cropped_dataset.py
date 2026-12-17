#!/usr/bin/env python3
"""Write a cropped, resized copy of one or more recorded datasets for training.

Usage: .venv-0.7/bin/python data/make_cropped_dataset.py <src>[:<episodes>] [<src>[:<episodes>] ...]
           [--dst NAME] [--trim-idle KEEP]
  src:       outputs/datasets/<src>  (full-frame recording, left untouched)
  episodes:  optional keep list of source episodes, e.g. 0,1,5-9 (default: all)
  --dst:     outputs/datasets/<NAME>  (default <src>_c640 for a single source; required for several;
             must not exist). Sources are concatenated in the order given, episodes in the order
             listed, and renumbered 0..N-1 in the copy.
  --trim-idle KEEP:  drop the idle start of every episode: frames before the first move minus KEEP
             frames. "First move" = first frame where any of the 5 arm joints of the commanded
             action is more than 3 degrees from frame 0. Measured 2026-11-29: the demos idle
             a median of 52-63 frames, longer than the 50/32-step chunks of pi0.5 / FLUX 3.
  Also writes outputs/benchmark/<dst>_episode_map.json (copy episode -> source, source episode,
  frames kept, frames dropped).

Crop and output sizes come from config.env (SCENE_CROP_*, SCENE_OUT_*, WRIST_OUT_*), the
same values eval/eval_policy.sh uses on live frames, and the same function (tinker.cams.crop_resize).
The copy is written through LeRobot's own dataset API, so metadata, videos, timestamps and the
normalization stats are recomputed for the new image size and length.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]  # repo root
sys.path.insert(0, str(HERE))
from tinker.cams import crop_resize  # noqa: E402

MOVE_DEG = 3.0


def load_config_env() -> dict:
    # set -a exports every variable config.env sets, so `env` can see them.
    out = subprocess.run(["bash", "-c", "set -a; source ./config.env >/dev/null; env"], cwd=HERE,
                         capture_output=True, text=True, check=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def parse_episodes(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def first_move(actions: np.ndarray) -> int:
    d = np.abs(actions[:, :5] - actions[0, :5]).max(1)
    return int(np.argmax(d > MOVE_DEG)) if (d > MOVE_DEG).any() else len(d)


class SequentialVideo:
    """Decode one camera's video files in order; hand out each episode's frames."""

    def __init__(self, root: Path, key: str):
        self.root, self.key = root, key
        self.file_index, self.frames = None, None

    def episode(self, chunk: int, file_index: int, from_ts: float, n: int):
        if (chunk, file_index) != self.file_index:
            path = self.root / "videos" / self.key / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.mp4"
            container = av.open(str(path))
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            self.frames = ((float(f.pts * stream.time_base), f) for f in container.decode(stream))
            self.file_index = (chunk, file_index)
        out = []
        for t, f in self.frames:
            if t < from_ts - 1e-3:
                continue  # before this episode (an episode that was not selected)
            out.append(f.to_ndarray(format="rgb24"))
            if len(out) == n:
                return out
        raise RuntimeError(f"{self.key}: video ended after {len(out)} of {n} frames (file {file_index})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="+", help="<name>[:<episodes>]")
    ap.add_argument("--dst", default=None)
    ap.add_argument("--trim-idle", type=int, default=None, metavar="KEEP")
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    specs = []
    for s in args.src:
        name, _, eps = s.partition(":")
        specs.append((name, parse_episodes(eps) if eps else None))
    if args.dst is None and len(specs) > 1:
        raise SystemExit("--dst is required with several sources")
    dst_name = args.dst or f"{specs[0][0]}_c640"
    dst = HERE / "outputs" / "datasets" / dst_name
    if dst.exists():
        raise SystemExit(f"{dst} already exists; pick another name or remove it first.")

    env = load_config_env()
    g = lambda k: int(env[k])  # noqa: E731
    transforms = {
        "observation.images.scene": (g("SCENE_CROP_X"), g("SCENE_CROP_Y"), g("SCENE_CROP_W"), g("SCENE_CROP_H"),
                                     g("SCENE_OUT_W"), g("SCENE_OUT_H")),
        "observation.images.wrist": (0, 0, g("CAM_WIDTH"), g("CAM_HEIGHT"), g("WRIST_OUT_W"), g("WRIST_OUT_H")),
    }

    # All sources must have the same features and fps; the first one defines the copy.
    infos = [json.loads((HERE / "outputs" / "datasets" / n / "meta" / "info.json").read_text()) for n, _ in specs]
    info = infos[0]
    for (n, _), i in zip(specs, infos):
        if i["fps"] != info["fps"] or set(i["features"]) != set(info["features"]):
            raise SystemExit(f"{n}: fps or features differ from {specs[0][0]}")

    defaults = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
    features = {}
    for k, v in info["features"].items():
        if k in defaults:
            continue
        v = {kk: vv for kk, vv in v.items() if kk != "info"}  # video info is recomputed
        v["shape"] = tuple(v["shape"])  # JSON gives lists; LeRobot's frame check compares tuples
        if k in transforms:
            _, _, _, _, ow, oh = transforms[k]
            v["shape"] = (oh, ow, 3)
        features[k] = v
    missing = set(transforms) - set(features)
    if missing:
        raise SystemExit(f"source has no {missing}")

    # Build in a staging folder and move into outputs/datasets only when complete, so a
    # failed run never leaves a half-written dataset there.
    staging = Path.home() / "tmp" / "lerobot_staging" / dst_name
    if staging.exists():
        raise SystemExit(f"{staging} exists from an earlier failed run; remove it first.")
    staging.parent.mkdir(parents=True, exist_ok=True)
    out = LeRobotDataset.create(
        repo_id=f"{env.get('HF_USER', 'local')}/{dst_name}", fps=info["fps"], features=features,
        robot_type=info.get("robot_type"), root=staging, use_videos=True,
        # Big queue: the default 30 silently drops frames (shortening a video vs its data rows)
        # whenever the encoder falls behind; seen in 3 of 109 episodes on 2026-11-29.
        streaming_encoding=True, encoder_threads=2, encoder_queue_maxsize=2000,
    )

    t0 = time.time()
    episode_map, n_frames = [], 0
    for src_name, keep in specs:
        src = HERE / "outputs" / "datasets" / src_name
        episodes = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(src / "meta/episodes/*/*.parquet")))])
        episodes = episodes.sort_values("episode_index").reset_index(drop=True)
        data = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(src / "data/*/*.parquet")))])
        data = data.sort_values("index").reset_index(drop=True)
        tasks = pd.read_parquet(src / "meta" / "tasks.parquet")
        task_by_index = {int(i): t for t, i in zip(tasks.index, tasks["task_index"])}
        by_ep = {int(e["episode_index"]): e for _, e in episodes.iterrows()}
        order = keep if keep is not None else sorted(by_ep)
        if keep is not None and sorted(keep) != keep:
            raise SystemExit(f"{src_name}: list the kept episodes in increasing order (videos are read in order)")
        readers = {k: SequentialVideo(src, k) for k in transforms}
        for e in order:
            ep = by_ep[e]
            n = int(ep["length"])
            rows = data[data["episode_index"] == e]
            if len(rows) != n:
                raise SystemExit(f"{src_name} episode {e}: {len(rows)} data rows but length {n}")
            imgs = {}
            for k, r in readers.items():
                frames = r.episode(int(ep[f"videos/{k}/chunk_index"]), int(ep[f"videos/{k}/file_index"]),
                                   float(ep[f"videos/{k}/from_timestamp"]), n)
                imgs[k] = [crop_resize(f, *transforms[k]) for f in frames]
            start = 0
            if args.trim_idle is not None:
                acts = np.stack(rows["action"].values).astype(np.float32)
                start = max(0, first_move(acts) - args.trim_idle)
            for i, (_, row) in enumerate(rows.iterrows()):
                if i < start:
                    continue
                frame = {"task": task_by_index[int(row["task_index"])]}
                for k in features:
                    frame[k] = imgs[k][i] if k in imgs else np.asarray(row[k], dtype=np.float32)
                out.add_frame(frame)
            out.save_episode()
            episode_map.append({"episode": len(episode_map), "source": src_name, "source_episode": e,
                                "frames": n - start, "dropped_idle_frames": start})
            n_frames += n - start
            print(f"{src_name} episode {e} -> {len(episode_map) - 1}: {n - start} frames "
                  f"(dropped {start})  ({time.time() - t0:.0f} s)", flush=True)
    out.finalize()
    shutil.move(str(staging), str(dst))
    (HERE / "outputs" / "benchmark").mkdir(parents=True, exist_ok=True)
    (HERE / "outputs" / "benchmark" / f"{dst_name}_episode_map.json").write_text(json.dumps(episode_map, indent=1))
    print(f"wrote {dst} ({len(episode_map)} episodes, {n_frames} frames)")


if __name__ == "__main__":
    os.chdir(HERE)
    main()
