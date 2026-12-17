#!/usr/bin/env python3
"""Stage 2 checks of the WiLoR output (hand_pose.py) against the robot, on hh_pairs and hh3_pilot.

1. Tracking (pilot): gaps in the right-hand detections count as misses only when the hand was away from
   its home spot (just above the frame) on both sides of the gap.
2. Pinch vs robot grasp (hh_pairs 0-14): the robot holds the block (gripper-hold rule), releases and
   goes back to rest; then the hand pinches the same block. Hand pinch point = midpoint of thumb tip (4)
   and index tip (8), taken over the stillest 20 frames within 200 px of the robot's grasp pixel. Robot grasp point =
   gripper_frame_link plus the grasp offset fitted with the camera (camera_calib.json), over the hold. Compared in the robot base frame with the
   camera pose of camera_calib.json, three ways:
     raw     WiLoR's depth as it is;
     scaled  one depth scale for all pairs, fitted on the table pairs (heights are tested on the others);
     plane   the pinch pixel's ray cut at the robot point's true height (tests the image position only);
   then one constant hand-to-robot offset in the base frame, scored leave-one-out.
3. Opening sweep (hh_pairs 15): hand thumb-index distance per gripper plateau; should rise with it.

Usage: .venv-0.7/bin/python hand2robot/check_hand_pose.py <hand_pose dir with hh_pairs/ and hh3_pilot/>
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import hand2robot.calibrate_camera as C  # noqa: E402
import hand2robot.kinematics as K  # noqa: E402

HEIGHT_EPS = {6: "cup", 7: "can", 13: "can"}


def _unused_runs(mask):
    """(start, end) of runs of False inside the span of True values."""
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return idx, []
    m = mask[idx[0]:idx[-1] + 1]
    gaps, i = [], 0
    while i < len(m):
        if not m[i]:
            j = i
            while j < len(m) and not m[j]:
                j += 1
            gaps.append(j - i)
            i = j
        else:
            i += 1
    return idx, gaps


def main():
    hp = Path(sys.argv[1])
    cal = json.loads((ROOT / "outputs/benchmark/camera_calib.json").read_text())
    Km, dist = np.array(cal["K"]), np.array(cal["dist"])
    rvec, tvec = np.array(cal["rvec"]), np.array(cal["tvec"])
    R, _ = cv2.Rodrigues(rvec)
    K.SIGN = np.array([cal["pan_sign"], 1, 1, 1, 1], float)
    goff = np.array(cal["grasp_offset_gripper_frame_m"])
    arm = K.SO101()
    to_cam = lambda X: X @ R.T + tvec          # base -> camera
    to_base = lambda X: (X - tvec) @ R          # camera -> base
    report = {}

    # 1. tracking on the pilot. The hand starts and ends at a home spot just outside the top of the frame
    # and is hidden at times, so a gap counts as a miss only if the wrist is away from home (>350 px) on
    # both sides of it: the hand can't leave the picture from the middle of the table.
    E = {f.stem: np.load(f) for f in sorted((hp / "hh3_pilot").glob("ep*.npz"))}
    ends = []
    for H in E.values():
        idx = np.nonzero(H["found"])[0]
        ends += [H["kp2d"][idx[0], 0], H["kp2d"][idx[-1], 0]]
        ends += [H["kp2d"][i, 0] for a, b in zip(idx[:-1], idx[1:]) if b - a > 1 for i in (a, b)]
    home = np.median(np.array(ends), axis=0)
    rows = []
    for name, H in E.items():
        w, idx = H["kp2d"][:, 0], np.nonzero(H["found"])[0]
        miss = sum(b - a - 1 for a, b in zip(idx[:-1], idx[1:])
                   if b - a > 1 and min(np.linalg.norm(w[a] - home), np.linalg.norm(w[b] - home)) > 350)
        rows.append((name, int(H["found"].sum()), int(miss)))
    vis, miss = sum(r[1] for r in rows), sum(r[2] for r in rows)
    print(f"1. pilot tracking: home spot (wrist) at pixel {home.round(0)}; hand found in {vis} frames, missed mid-table {miss}: "
          f"tracked {vis / (vis + miss):.1%} (pass if >= 95%)")
    report["tracking"] = dict(home_px=home.tolist(), found=vis, missed_mid_table=miss, tracked=vis / (vis + miss),
                              per_episode=[dict(ep=r[0], found=r[1], missed=r[2]) for r in rows])

    # 2. pinch vs robot grasp
    data = C.load("hh_pairs")
    P = []
    for e in range(15):
        A, St = data[e]
        hold = np.nonzero((A[:, 5] < St[:, 5] - 2.5) & (St[:, 5] > 3) & (St[:, 5] < 25))[0]   # squeezing on the block
        if len(hold) < 10:
            print(f"   pair ep{e}: no robot hold found"); continue
        Tm = [arm.fk(q) for q in St[hold, :5]]                         # grasp point as in the camera fit: TCP + offset
        Xr = np.mean([T[:3, 3] + T[:3, :3] @ goff for T in Tm], axis=0)
        uv_r = cv2.projectPoints(Xr[None], rvec, tvec, Km, dist)[0].reshape(2)
        H = np.load(hp / "hh_pairs" / f"ep{e:03d}.npz")
        after = np.arange(len(H["found"])) > hold[-1]
        pin2 = (H["kp2d"][:, 4] + H["kp2d"][:, 8]) / 2
        near = H["found"] & after & (np.linalg.norm(pin2 - uv_r, axis=1) < 200)
        cand = np.nonzero(near)[0]
        best = None
        for s in cand:
            w = np.arange(s, s + 20)
            if w[-1] >= len(near) or not near[w].all():
                continue
            mv = np.linalg.norm(np.diff(pin2[w], axis=0), axis=1).sum()
            if best is None or mv < best[0]:
                best = (mv, w)
        if best is None:
            print(f"   pair ep{e}: no 20-frame hand pinch near the grasp pixel ({len(cand)} frames near)"); continue
        w = best[1]
        pin3 = ((H["kp3d"][w, 4] + H["kp3d"][w, 8]) / 2).mean(0)          # camera frame, WiLoR depth
        ap = np.linalg.norm(H["kp3d"][w, 4] - H["kp3d"][w, 8], axis=1).mean()
        P.append(dict(ep=e, Xr=Xr, uv_r=uv_r, uv_h=pin2[w].mean(0), pin3=pin3, ap=ap, frames=(int(w[0]), int(w[-1])),
                      depth_true=float(to_cam(Xr[None])[0, 2])))
    table = [p for p in P if p["ep"] not in HEIGHT_EPS]
    s = np.median([p["depth_true"] / p["pin3"][2] for p in table])
    print(f"\n2. pinch vs robot grasp, {len(P)} pairs; depth scale fitted on {len(table)} table pairs: x{s:.3f} "
          f"(WiLoR depth {np.median([p['pin3'][2] for p in table]):.3f} m vs true {np.median([p['depth_true'] for p in table]):.3f} m)")
    print("   ep  where  pixel err  raw 3D   scaled 3D (dz)     plane 3D  aperture(scaled)")
    out = []
    for p in P:
        raw = to_base(p["pin3"][None])[0]
        sc = to_base(s * p["pin3"][None])[0]
        ray = p["pin3"] / p["pin3"][2]                                   # cut the pinch ray at the robot point's height
        o, dvec = to_base(np.zeros((1, 3)))[0], to_base(ray[None])[0] - to_base(np.zeros((1, 3)))[0]
        pl = o + dvec * (p["Xr"][2] - o[2]) / dvec[2]
        e2d = float(np.linalg.norm(p["uv_h"] - p["uv_r"]))
        r = dict(ep=p["ep"], where=HEIGHT_EPS.get(p["ep"], "table"), pixel_err=e2d,
                 raw_cm=float(np.linalg.norm(raw - p["Xr"]) * 100), scaled_cm=float(np.linalg.norm(sc - p["Xr"]) * 100),
                 scaled_dz_cm=float((sc[2] - p["Xr"][2]) * 100), plane_cm=float(np.linalg.norm(pl - p["Xr"]) * 100),
                 robot_z_cm=float(p["Xr"][2] * 100), aperture_cm=float(s * p["ap"] * 100), hand_frames=p["frames"])
        out.append(r)
        print(f"   {r['ep']:2d}  {r['where']:5s}  {e2d:6.1f} px  {r['raw_cm']:5.1f} cm  {r['scaled_cm']:5.1f} cm ({r['scaled_dz_cm']:+5.1f})  "
              f"{r['plane_cm']:5.1f} cm  {r['aperture_cm']:4.1f} cm")
    tb = [r for r in out if r["where"] == "table"]
    ht = [r for r in out if r["where"] != "table"]
    print(f"   table pairs: scaled median {np.median([r['scaled_cm'] for r in tb]):.1f} cm, plane median {np.median([r['plane_cm'] for r in tb]):.1f} cm; "
          f"within 1.5 cm (scaled): {sum(r['scaled_cm'] <= 1.5 for r in tb)}/{len(tb)}")
    if ht:
        print(f"   height pairs: |dz| scaled {[round(abs(r['scaled_dz_cm']), 1) for r in ht]} cm (pass if within 2 cm)")
    # one constant hand-to-robot offset in the base frame (the plan's paired-session offset), leave-one-out
    D = np.array([to_base(s * p["pin3"][None])[0] - p["Xr"] for p in P])
    off = D.mean(0)
    loo = np.array([np.linalg.norm(D[i] - np.delete(D, i, 0).mean(0)) for i in range(len(D))]) * 100
    loo_dz = np.array([(D[i] - np.delete(D, i, 0).mean(0))[2] for i in range(len(D))]) * 100
    print(f"   constant offset hand - robot (base frame) {np.round(off * 100, 1)} cm; after removing it (leave-one-out): "
          f"median {np.median(loo):.1f} cm, max {loo.max():.1f} cm, within 1.5 cm {int((loo <= 1.5).sum())}/{len(loo)}")
    for p, l, dz in zip(P, loo, loo_dz):
        if p["ep"] in HEIGHT_EPS:
            print(f"   height pair ep{p['ep']} ({HEIGHT_EPS[p['ep']]}, robot z {p['Xr'][2] * 100:.1f} cm): error {l:.1f} cm, dz {dz:+.1f} cm")
    report["pinch"] = dict(depth_scale=float(s), offset_base_m=off.tolist(), loo_cm=loo.tolist(), loo_dz_cm=loo_dz.tolist(),
                           eps=[p["ep"] for p in P], pairs=out)

    # 3. opening sweep
    A, St = data[15]
    H = np.load(hp / "hh_pairs/ep015.npz")
    g = St[:, 5]
    ap = s * np.linalg.norm(H["kp3d"][:, 4] - H["kp3d"][:, 8], axis=1) * 100
    plateaus, i = [], 0
    while i < len(g):
        j = i
        while j + 1 < len(g) and abs(g[j + 1] - g[i]) < 0.5:
            j += 1
        if j - i >= 30:
            m = H["found"][i + 10:j - 5]
            vals = ap[i + 10:j - 5][m]
            plateaus.append((float(np.median(g[i:j + 1])), int(j - i + 1), float(np.median(vals)) if len(vals) else np.nan, float(m.mean())))
        i = j + 1
    print("\n3. opening sweep: gripper value -> hand thumb-index distance (scaled)")
    for p in plateaus:
        print(f"   gripper {p[0]:5.1f} ({p[1]} frames): hand {p[2]:5.1f} cm, found {p[3]:.0%}")
    ok = [p for p in plateaus if not np.isnan(p[2])]
    if len(ok) >= 3:
        rk = lambda v: np.argsort(np.argsort(v))
        rho = np.corrcoef(rk([p[0] for p in ok]), rk([p[2] for p in ok]))[0, 1]
        print(f"   rank correlation {rho:.2f} over {len(ok)} plateaus")
        report["sweep"] = dict(plateaus=plateaus, rank_correlation=float(rho))
    (ROOT / "outputs/benchmark/hand_pose_check.json").write_text(json.dumps(report, indent=1))
    print("\nwrote outputs/benchmark/hand_pose_check.json")


if __name__ == "__main__":
    main()
