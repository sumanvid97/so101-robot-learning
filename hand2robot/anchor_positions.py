#!/usr/bin/env python3
"""Block and bowl pixels for anchoring retargeted hand demos (retarget.py --anchor-block), found near the hand.

Frame-0 detection (data/start_positions.py) fails on level 3 hand demos: the upside-down cup's round base passes the
bowl test, the can's dark top passes the block test, and some first frames still show the hand (2026-12-14:
block missed in 20 of 100 hh3_main episodes, many wrong picks on the check sheet). Here the hand says where to
look: the block is the dark blob nearest the pinch pixel at the grasp dwell, the bowl the Hough circle nearest
the pinch pixel at the release dwell, both in the last frames before the hand reaches the block (the block can
still move after frame 0, as in hh3_pilot ep 2).

Needs a first retarget.py pass (any anchors) for the grasp and release dwells: --pass1 DIR of ep<NNN>.npz.
Writes outputs/benchmark/<name>_anchors.csv (episode, x, y, bx, by in 640x480 crop px, as start_positions) and
check sheets <name>_anchors_check_<k>.png. Rows with a non-empty `flag` need a look; x/y or bx/by are left
empty when nothing is found (retarget.py then keeps the hand's own point for that end).

Usage: .venv-0.7/bin/python hand2robot/anchor_positions.py hh3_main --pass1 ~/tmp/retarget_main_pass1
"""

import argparse
import csv
import glob
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import start_positions as SP  # noqa: E402

KEY = "observation.images.scene"
R_BLOCK = 70          # crop px (about 6.5 cm): search radius around the grasp pinch pixel
R_BOWL = 55           # crop px: around the release pinch pixel (pilot: bowl 11-39 px from it, cup bases and other circles 70+)
HAND_CLEAR = 40       # crop px: the hand box must stay this far from the grasp pinch pixel in a frame used
N_FRAMES = 5          # frames used per episode (median)
AREA = (500, 4500)    # block blob px; larger than start_positions' 700-3500
AREA_OBST = 8000      # on an obstacle: closer to the camera, and on the can it merges with the can's dark top


def to_crop_xy(x, y):
    X, Y, W_, H_ = SP.CROP
    return (np.asarray(x) - X) * 640 / W_, (np.asarray(y) - Y) * 480 / H_


def frames(root, e, want):
    ep = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet")))]).set_index("episode_index")
    r = ep.loc[e]
    path = root / f"videos/{KEY}/chunk-{int(r[f'videos/{KEY}/chunk_index']):03d}/file-{int(r[f'videos/{KEY}/file_index']):03d}.mp4"
    t0 = float(r[f"videos/{KEY}/from_timestamp"])
    out, i = {}, -1
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(max(t0 - 1, 0) / s.time_base), stream=s)
        for f in c.decode(s):
            if float(f.pts * s.time_base) < t0 - 1e-3:
                continue
            i += 1
            if i in want:
                out[i] = SP.to_crop(f.to_ndarray(format="bgr24"))
            if i >= max(want):
                break
    return out


def blocks(im, arm_dark, amax=AREA[1]):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    m = ((SP.xx > SP.TABLE_X0) & (SP.yy > SP.TABLE_Y0) & ~arm_dark & (g < SP.dark_thr(g))).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for j in range(1, n):
        if AREA[0] <= st[j, cv2.CC_STAT_AREA] <= amax:
            cnt = cv2.findContours((lab == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
            (_, _), (w, h), ang = cv2.minAreaRect(cnt)
            out.append(dict(x=cen[j][0], y=cen[j][1], area=int(st[j, cv2.CC_STAT_AREA]),
                            rect=st[j, cv2.CC_STAT_AREA] / max(w * h, 1.0), yaw=ang))
    return out


def bowls(im):
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (9, 9), 2)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=60, param1=80, param2=25,
                         minRadius=SP.BOWL_R[0] - 4, maxRadius=SP.BOWL_R[1] + 4)
    if c is None:
        return []
    S = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1].astype(float)
    out = []
    for x, y, r in c[0]:
        inside = (SP.xx - x) ** 2 + (SP.yy - y) ** 2 < (0.6 * r) ** 2
        out.append(dict(bx=x, by=y, br=r, sat=float(S[inside].mean())))   # bowl: white glaze; cup base: tan
    return out


def clear_frames(H, spot, g0):
    """Up to N_FRAMES frames before g0, latest first, where the hand box is clear of spot (or no hand)."""
    out = []
    for f in range(g0 - 1, -1, -1):
        if H["found"][f]:
            x0, y0 = to_crop_xy(H["bbox"][f, 0], H["bbox"][f, 1])
            x1, y1 = to_crop_xy(H["bbox"][f, 2], H["bbox"][f, 3])
            if x0 - HAND_CLEAR < spot[0] < x1 + HAND_CLEAR and y0 - HAND_CLEAR < spot[1] < y1 + HAND_CLEAR:
                continue
        out.append(f)
        if len(out) == N_FRAMES:
            break
    return out


def pinch(H, f):
    idx = np.where(H["found"])[0]
    k = idx[np.argmin(np.abs(idx - f))]
    return to_crop_xy(*((H["kp2d"][k, 4] + H["kp2d"][k, 8]) / 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--pass1", required=True)
    ap.add_argument("--episodes", default=None)
    a = ap.parse_args()
    root = ROOT / "outputs/datasets" / a.name
    arm_dark = SP.arm_dark_mask([im for _, im in SP.first_frames(root)])
    eps = sorted(int(Path(p).stem[2:]) for p in glob.glob(f"{a.pass1}/ep*.npz"))
    if a.episodes:
        eps = [e for e in eps if e in {int(x) for x in a.episodes.split(",")}]
    rows, tiles = [], []
    for e in eps:
        R = np.load(f"{a.pass1}/ep{e:03d}.npz")
        H = np.load(ROOT / f"outputs/hand_pose/{a.name}/ep{e:03d}.npz")
        t = R["image_frames"]
        g0, g1 = int(t[R["grasp_dwell"][0]]), int(t[R["grasp_dwell"][1]])
        r0, r1 = int(t[R["release_dwell"][0]]), int(t[R["release_dwell"][1]])
        px, py = pinch(H, (g0 + g1) // 2)
        qx, qy = pinch(H, (r0 + r1) // 2)
        # frames before the grasp with the hand box clear of the grasp spot (block) / the release spot (bowl;
        # the forearm can cover it while reaching for the block)
        clear, clear_w = clear_frames(H, (px, py), g0), clear_frames(H, (qx, qy), g0)
        flag = []
        if not clear:
            flag.append("hand never clear")
            clear = [0]
        if not clear_w:
            clear_w = [0]
        ims = frames(root, e, set(clear) | set(clear_w) | {0})
        amax = AREA_OBST if str(R["surface"]) != "table" else AREA[1]
        B, W = [], []
        for f in clear:
            cand = [b for b in blocks(ims[f], arm_dark, amax) if np.hypot(b["x"] - px, b["y"] - py) < R_BLOCK]
            if cand:
                B.append(max(cand, key=lambda b: (b["rect"] > 0.8, -np.hypot(b["x"] - px, b["y"] - py))))
        for f in clear_w:
            cw = [w for w in bowls(ims[f]) if np.hypot(w["bx"] - qx, w["by"] - qy) < R_BOWL]
            if cw:
                W.append(min(cw, key=lambda w: np.hypot(w["bx"] - qx, w["by"] - qy)))
        row = dict(episode=e, x="", y="", yaw="", area="", rect="", bx="", by="", br="", sat="",
                   frame=clear[0], grasp_frame=g0, pinch_x=round(px), pinch_y=round(py),
                   surface=str(R["surface"]), d_pinch="", d_release="", moved="")
        if B:
            x, y = np.median([b["x"] for b in B]), np.median([b["y"] for b in B])
            bb = min(B, key=lambda b: np.hypot(b["x"] - x, b["y"] - y))
            row.update(x=round(x), y=round(y), yaw=round(bb["yaw"]), area=bb["area"], rect=round(bb["rect"], 2),
                       d_pinch=round(np.hypot(x - px, y - py)))
            if bb["rect"] < 0.8:
                flag.append("not rectangular")
            if bb["area"] > AREA[1]:
                flag.append(f"big blob {bb['area']} (merged with the obstacle?)")
            b0 = [b for b in blocks(ims[0], arm_dark, amax) if np.hypot(b["x"] - x, b["y"] - y) < R_BLOCK]
            if b0:
                d0 = min(np.hypot(b["x"] - x, b["y"] - y) for b in b0)
                row["moved"] = round(d0)
                if d0 > 10:
                    flag.append(f"moved {d0:.0f} px since frame 0")
        else:
            flag.append("no block")
        if W:
            bx, by = np.median([w["bx"] for w in W]), np.median([w["by"] for w in W])
            row.update(bx=round(bx), by=round(by), br=round(np.median([w["br"] for w in W])),
                       sat=round(np.median([w["sat"] for w in W])), d_release=round(np.hypot(bx - qx, by - qy)))
        else:
            flag.append("no bowl")
        row["flag"] = "; ".join(flag)
        rows.append(row)
        im = ims[clear[0]].copy()
        cv2.drawMarker(im, (int(px), int(py)), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.drawMarker(im, (int(qx), int(qy)), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
        if B:
            cv2.circle(im, (row["x"], row["y"]), 9, (0, 0, 255), 2)
        if W:
            cv2.circle(im, (row["bx"], row["by"]), row["br"], (255, 128, 0), 2)
        cv2.putText(im, f"{e} {row['surface'][:3]} f{clear[0]}", (6, 26), 0, 0.8, (0, 0, 255), 2)
        if flag:
            cv2.putText(im, row["flag"][:40], (6, 470), 0, 0.6, (0, 0, 255), 2)
        tiles.append(cv2.resize(im, (320, 240)))
        print(f"ep {e:2d}: block {row['x']},{row['y']} (pinch {row['d_pinch']} px, rect {row['rect']}), "
              f"bowl {row['bx']},{row['by']} (release {row['d_release']} px, sat {row['sat']}), frame {clear[0]} {row['flag']}")
    out = ROOT / f"outputs/benchmark/{a.name}_anchors.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in range(0, len(tiles), 20):
        part = tiles[k:k + 20]
        while len(part) % 5:
            part.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(ROOT / f"outputs/benchmark/{a.name}_anchors_check_{k // 20}.png"),
                    np.vstack([np.hstack(part[i:i + 5]) for i in range(0, len(part), 5)]))
    n = len(rows)
    print(f"\n{n} episodes: block found {sum(r['x'] != '' for r in rows)}, bowl found {sum(r['bx'] != '' for r in rows)}, "
          f"flagged {sum(bool(r['flag']) for r in rows)}; wrote {out}")


if __name__ == "__main__":
    main()
