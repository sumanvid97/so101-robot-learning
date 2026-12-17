#!/usr/bin/env python3
"""Checks on retargeted hand demos (retarget.py output) against their labels file: grasp and release pixels vs the
block and bowl anchors, joint range vs teleop, joint speed, grasp height by surface, hold time.

Usage: .venv-0.7/bin/python hand2robot/check_retarget.py outputs/benchmark/retarget_main outputs/benchmark/hh3_main_labels.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_camera as C  # noqa: E402
import retarget as R  # noqa: E402

NAMES = ["pan", "lift", "elbow", "flex", "roll", "grip"]


def main():
    ret, labels = Path(sys.argv[1]), sys.argv[2]
    L = {int(r["episode"]): r for r in csv.DictReader(open(labels)) if r["keep"] == "1"}
    dist = np.array(R.cal["dist"])
    gb, rb, outr, spd, rows = [], [], [], [], []
    below, above, tot = np.zeros(6), np.zeros(6), 0
    for e, r in sorted(L.items()):
        z = np.load(ret / f"ep{e:03d}.npz")
        A, S = z["action"], z["state"]
        h = np.where(A[:, 5] < 0.4)[0]
        h = h[h > 30]
        run = h[:np.argmax(np.diff(np.r_[h, 10 ** 9]) > 1) + 1]
        g0, g1 = run[0], run[-1]

        def px(q):
            p = R.gpoint(q[:5])[0]
            u = C.project(p[None], R.RV, R.TV, R.KM, dist)[0]
            return np.array([(u[0] - 220) * 640 / 1300, u[1] * 480 / 975]), p
        ug, pg = px(S[g0])
        ur, _ = px(S[g1])
        if r["x"]:
            gb.append(np.hypot(*(ug - [float(r["x"]), float(r["y"])])))
        if r["bx"]:
            rb.append(np.hypot(*(ur - [float(r["bx"]), float(r["by"])])))
        bad = (S < R.TELE_MIN) | (S > R.TELE_MAX)
        below += (S < R.TELE_MIN).sum(0); above += (S > R.TELE_MAX).sum(0); tot += len(S)
        outr.append(bad.any(1).mean())
        v = np.abs(np.diff(A[:, :5], axis=0)) * 30
        spd.append(v.max())
        rows.append((e, r["surface"], pg[2] * 100, (g1 - g0) / 30, v.max(), NAMES[int(np.argmax(v.max(0)))], float(z["ik_resid"].max() * 100)))
    gb, rb, outr, spd = map(np.array, (gb, rb, outr, spd))
    print(f"{len(L)} episodes")
    print(f"grasp pixel vs block (crop px): median {np.median(gb):.1f}, max {gb.max():.1f}, n={len(gb)}")
    print(f"release pixel vs bowl (crop px): median {np.median(rb):.1f}, max {rb.max():.1f}, n={len(rb)}")
    print(f"frames outside teleop joint range: median {np.median(outr):.1%}, episodes with any {np.mean(outr > 0):.0%}, max {outr.max():.1%}")
    print("  per joint % below / above:", {n: (round(b / tot * 100, 1), round(a / tot * 100, 1)) for n, b, a in zip(NAMES, below, above)})
    print(f"peak joint speed deg/s: median {np.median(spd):.0f}, p90 {np.percentile(spd, 90):.0f}, max {spd.max():.0f}")
    print(f"hold s: median {np.median([x[3] for x in rows]):.1f}, min {min(x[3] for x in rows):.1f}")
    for s in ("table", "cup", "can"):
        v = [x[2] for x in rows if x[1] == s]
        if v:
            print(f"  grasp point z cm, {s} (n={len(v)}): p10/50/90 {np.round(np.percentile(v, [10, 50, 90]), 1)}")
    print("fastest episodes (ep, surface, peak deg/s, joint, max IK residual cm):",
          [(x[0], x[1], int(x[4]), x[5], round(x[6], 1)) for x in sorted(rows, key=lambda x: -x[4])[:6]])


if __name__ == "__main__":
    main()
