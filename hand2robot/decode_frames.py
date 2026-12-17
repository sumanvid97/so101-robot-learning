#!/usr/bin/env python3
"""Decode a LeRobot dataset's scene video to JPEG frames, one folder per episode, for hand_pose.py.

The hand env (venv-hand, Python 3.10) has no AV1 decoder; run this with the LeRobot env (venv-0.7, PyAV).
Writes <out>/<dataset>/ep<NNN>/<frame:05d>.jpg (full frame, quality 95). Skips episodes already complete.

Usage: python hand2robot/decode_frames.py <dataset dir> <out dir> [--episodes 0-4,7] [--stride 1]
"""

import argparse
import glob
from pathlib import Path

import av
import cv2
import pandas as pd

KEY = "observation.images.scene"


def parse_keep(s):
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--episodes", default=None)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    D = Path(a.dataset)
    ep = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(D / "meta/episodes/*/*.parquet")))]).set_index("episode_index")
    keep = parse_keep(a.episodes) if a.episodes else set(ep.index)
    for e, r in ep.iterrows():
        if e not in keep:
            continue
        n = int(r["length"])
        od = Path(a.out) / D.name / f"ep{e:03d}"
        if od.exists() and len(list(od.glob("*.jpg"))) >= (n + a.stride - 1) // a.stride:
            continue
        od.mkdir(parents=True, exist_ok=True)
        path = D / f"videos/{KEY}/chunk-{int(r[f'videos/{KEY}/chunk_index']):03d}/file-{int(r[f'videos/{KEY}/file_index']):03d}.mp4"
        t0 = float(r[f"videos/{KEY}/from_timestamp"])
        i = 0
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            c.seek(int(max(t0 - 1, 0) / s.time_base), stream=s)
            for fr in c.decode(s):
                if float(fr.pts * s.time_base) < t0 - 1e-3:
                    continue
                if i >= n:
                    break
                if i % a.stride == 0:
                    cv2.imwrite(str(od / f"{i:05d}.jpg"), fr.to_ndarray(format="bgr24"), [cv2.IMWRITE_JPEG_QUALITY, 95])
                i += 1
        print(f"{D.name} ep{e}: {i} frames decoded (episode length {n})", flush=True)


if __name__ == "__main__":
    main()
