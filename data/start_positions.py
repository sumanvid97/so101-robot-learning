#!/usr/bin/env python3
"""Where did each episode start? Block position/yaw and bowl position from the first scene frame.

Usage: .venv-0.7/bin/python data/start_positions.py <dataset folder> [--name NAME]
  e.g. .venv-0.7/bin/python data/start_positions.py outputs/datasets/bb_t1_block_c640

Works on the cropped training copy (`*_c640`, scene 640x480), on a full-frame recording (cropped
here the same way), or on any eval dataset, wherever the block and bowl are on the table. Writes to outputs/benchmark/ (never into the dataset folder):
  <name>_start_positions.csv   episode, block x y yaw area, bowl x y r  (pixels of the 640x480 crop)
  <name>_coverage.png          every start on one frame: block = dot + line along its long axis,
                               bowl = circle; a gap in the plot is a gap in the data
  <name>_check.png             per-episode crops with the detections drawn, to verify by eye
Block yaw: 0 = long axis along image x, 90 = along image y (axial, 0-180).

Detection is classical (dark blob; Hough circle for the bowl) and has two known blind spots:
a block that touches the resting arm's dark parts (x<375, y<225 in the crop) can be missed or merged
(the arm mask comes from the median of the first frames and needs >= 5 episodes), and the bowl is the least reliable
(white on white): check the *_check.png. Failed detections are listed and left blank in the CSV.
"""

import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]  # repo root
H, W = 480, 640
TABLE_X0, TABLE_Y0 = 130, 92          # table's left and back edges in the 640x480 crop
ARM_BOX = (0, 0, 375, 225)            # x0 y0 x1 y1: the follower at rest (always the same pose)
BLOCK_AREA = (700, 3500)              # px of a dark blob that can be the block
ELONG_MIN = 1.2                       # a blob rounder than this (can top) loses against an elongated one
BOWL_R = (54, 70)                    # radius range in px (base50 bowl: about 62)
yy, xx = np.mgrid[:H, :W]
# Full-frame recordings (1920x1080) are cropped like the training copy: same box and resize as
# tinker.cams.crop_resize (not imported: that pulls in lerobot). Values mirror config.env.
CROP = tuple(int(os.environ.get(k, d)) for k, d in
             (("SCENE_CROP_X", 220), ("SCENE_CROP_Y", 0), ("SCENE_CROP_W", 1300), ("SCENE_CROP_H", 975)))


def to_crop(im):
    if im.shape[:2] == (1080, 1920):
        x, y, w, h = CROP
        im = cv2.resize(im[y:y + h, x:x + w], (W, H), interpolation=cv2.INTER_AREA)
    return im


def first_frames(root: Path):
    """Yield (episode_index, bgr frame) for the first scene frame of each episode."""
    files = sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))
    ep = pd.concat([pd.read_parquet(p) for p in files]).set_index("episode_index").sort_index()
    k = "observation.images.scene"
    for e, r in ep.iterrows():
        path = root / f"videos/{k}/chunk-{int(r[f'videos/{k}/chunk_index']):03d}/file-{int(r[f'videos/{k}/file_index']):03d}.mp4"
        t0 = float(r[f"videos/{k}/from_timestamp"])
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            c.seek(int(max(t0 - 1, 0) / s.time_base), stream=s)
            for f in c.decode(s):
                if float(f.pts * s.time_base) >= t0 - 1e-3:
                    yield int(e), to_crop(f.to_ndarray(format="bgr24"))
                    break


def dark_thr(g):
    table = (xx > TABLE_X0) & (yy > TABLE_Y0)
    return min(60.0, 0.4 * float(np.median(g[table])))   # relative to the table brightness: dim lights


def arm_dark_mask(ims):
    """Dark pixels of the resting arm: dark in most first frames, inside ARM_BOX. With a block that
    starts in a different place each episode, the block drops out of the median and the arm stays."""
    gs = np.stack([cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in ims])
    med = np.median(gs, axis=0)
    x0, y0, x1, y1 = ARM_BOX
    m = ((med < dark_thr(med)) & (xx < x1) & (yy < y1)).astype(np.uint8)
    return cv2.dilate(m, np.ones((7, 7), np.uint8)).astype(bool)


def find_block(im, arm_dark=None):
    """arm_dark: mask from arm_dark_mask (needs >= 5 episodes); without it the whole ARM_BOX is ignored."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    table = (xx > TABLE_X0) & (yy > TABLE_Y0)
    if arm_dark is None:
        x0, y0, x1, y1 = ARM_BOX
        table &= ~((xx < x1) & (yy < y1))
    else:
        table &= ~arm_dark
    m = (table & (g < dark_thr(g))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    # the block is about 1500-2100 px here (up to 2800 with bowl shadow); a hand or the arm is much larger
    ok = [i for i in range(1, n) if BLOCK_AREA[0] <= st[i, cv2.CC_STAT_AREA] <= BLOCK_AREA[1]]
    if not ok:
        return None
    def elong(j):                                           # sqrt of the eigenvalue ratio: block about 1.4, round can top about 1
        yj, xj = np.nonzero(lab == j)
        e = np.linalg.eigvalsh(np.cov(np.stack([xj, yj])))
        return float(np.sqrt(e[1] / max(e[0], 1e-6)))
    # prefer an elongated blob (the block) over a round dark one (the coffee can's top in level 3), then the larger
    i = max(ok, key=lambda j: (elong(j) >= ELONG_MIN, st[j, cv2.CC_STAT_AREA]))
    area = int(st[i, cv2.CC_STAT_AREA])
    ys, xs = np.nonzero(lab == i)
    w, v = np.linalg.eigh(np.cov(np.stack([xs, ys])))
    yaw = float(np.degrees(np.arctan2(v[1, 1], v[0, 1])) % 180)   # long axis (largest eigenvalue)
    return dict(x=round(float(xs.mean())), y=round(float(ys.mean())), yaw=round(yaw), area=area)


def find_bowl(im, block):
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (9, 9), 2)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100, param1=80, param2=30,
                         minRadius=BOWL_R[0], maxRadius=BOWL_R[1])
    if c is None:
        return None
    for x, y, r in c[0]:                                   # best vote first; must be on the table, not on the block
        if x - r > TABLE_X0 - 20 and y - r > TABLE_Y0 - 30 and x + r < W + 20 and y + r < H + 20:
            if block is None or np.hypot(x - block["x"], y - block["y"]) > r * 0.6:
                return dict(bx=round(float(x)), by=round(float(y)), br=round(float(r)))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    name = a.name or root.name
    out = HERE / "outputs/benchmark"
    out.mkdir(parents=True, exist_ok=True)

    rows, frames = [], {}
    ims = list(first_frames(root))
    arm_dark = arm_dark_mask([im for _, im in ims]) if len(ims) >= 5 else None
    if arm_dark is None:
        print("  fewer than 5 episodes: the whole arm box is ignored (a block next to the gripper is missed)")
    for e, im in ims:
        b = find_block(im, arm_dark)
        w = find_bowl(im, b)
        rows.append(dict(episode=e, **(b or dict(x="", y="", yaw="", area="")), **(w or dict(bx="", by="", br=""))))
        frames[e] = (im, b, w)
    with open(out / f"{name}_start_positions.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["episode", "x", "y", "yaw", "area", "bx", "by", "br"])
        wr.writeheader()
        wr.writerows(rows)

    # coverage: all starts on a dimmed copy of the first frame
    bg = np.median(np.stack([f[0] for f in frames.values()]), axis=0) if len(frames) >= 3 else frames[min(frames)][0]
    base = (bg * 0.35 + 255 * 0.65).astype(np.uint8)   # median frame: the blocks and a stray hand drop out
    for e, (im, b, w) in frames.items():
        if w:
            cv2.circle(base, (w["bx"], w["by"]), w["br"], (200, 120, 40), 1)
        if b:
            d = np.radians(b["yaw"])
            dx, dy = 14 * np.cos(d), 14 * np.sin(d)
            cv2.line(base, (int(b["x"] - dx), int(b["y"] - dy)), (int(b["x"] + dx), int(b["y"] + dy)), (0, 0, 200), 2)
            cv2.circle(base, (b["x"], b["y"]), 3, (0, 0, 0), -1)
    cv2.imwrite(str(out / f"{name}_coverage.png"), base)

    # per-episode check sheet: the whole frame, small, with detections
    tiles = []
    for e, (im, b, w) in frames.items():
        t = im.copy()
        if b:
            cv2.circle(t, (b["x"], b["y"]), 18, (0, 0, 255), 2)
        if w:
            cv2.circle(t, (w["bx"], w["by"]), w["br"], (255, 120, 0), 2)
        t = cv2.resize(t, (213, 160))
        cv2.putText(t, str(e), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        tiles.append(t)
    cols = 5
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    cv2.imwrite(str(out / f"{name}_check.png"), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))

    bad_b = [r["episode"] for r in rows if r["x"] == ""]
    bad_w = [r["episode"] for r in rows if r["bx"] == ""]
    print(f"{name}: {len(rows)} episodes; block found in {len(rows) - len(bad_b)}, bowl found in {len(rows) - len(bad_w)}")
    if bad_b:
        print("  block not found in episodes:", bad_b)
    if bad_w:
        print("  bowl not found in episodes:", bad_w)
    for key, label in (("x", "block x"), ("y", "block y"), ("bx", "bowl x"), ("by", "bowl y")):
        v = [r[key] for r in rows if r[key] != ""]
        if v:
            print(f"  {label}: mean {np.mean(v):.0f}  std {np.std(v):.1f}  range {min(v)}-{max(v)}")
    print("  wrote", out / f"{name}_start_positions.csv", "|", out / f"{name}_coverage.png", "|", out / f"{name}_check.png")


if __name__ == "__main__":
    sys.exit(main())
