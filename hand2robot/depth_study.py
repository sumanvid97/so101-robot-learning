#!/usr/bin/env python3
"""Stage 2 follow-up: where the pinch-vs-robot error comes from, and which hand depth is best.

On the 15 hh_pairs pairs (same pairing as check_hand_pose.py: robot point = gripper_frame_link + the
camera fit's grasp offset over the hold; hand point = thumb/index tip midpoint over the stillest 20
frames within 200 px):
1. Reference noise: block centre (start_positions.find_block) in frame 0 (before the robot) and in the
   last frame (after the hand); robot point vs block at start, pinch vs block at the end, and how far
   the block moved. All cut at the robot point's height, in cm on that plane.
2. Depth estimators for the pinch point, each with one scale fitted on the table pairs and scored
   leave-one-out (3D error and height error dz).
3. Rank correlation of the signed height error with image position, bbox size, finger direction.

Usage: .venv-0.7/bin/python hand2robot/depth_study.py <frames dir holding tmp/frames/hh_pairs/epNNN/*.jpg>
Writes outputs/benchmark/depth_study.json.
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
sys.path.insert(0, str(ROOT / "data"))
import start_positions as SP  # noqa: E402

HEIGHT_EPS = {6: "cup", 7: "can", 13: "can"}
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def rank(v):
    return np.argsort(np.argsort(v))


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def main():
    fdir = Path(sys.argv[1]) / "tmp/frames/hh_pairs"
    cal = json.loads((ROOT / "outputs/benchmark/camera_calib.json").read_text())
    Km, dist = np.array(cal["K"]), np.array(cal["dist"])
    rvec, tvec = np.array(cal["rvec"]), np.array(cal["tvec"])
    R, _ = cv2.Rodrigues(rvec)
    K.SIGN = np.array([cal["pan_sign"], 1, 1, 1, 1], float)
    goff = np.array(cal["grasp_offset_gripper_frame_m"])
    arm = K.SO101()
    cam_o = -R.T @ tvec                                     # camera centre, base frame
    f0, cx0, cy0 = Km[0, 0], Km[0, 2], Km[1, 2]

    def ray(uv):                                            # unit-depth camera ray (z = 1), from a pixel
        p = cv2.undistortPoints(np.array([[uv]], np.float64), Km, dist).reshape(2)
        return np.array([p[0], p[1], 1.0])

    def cut(uv, z):                                         # pixel -> base-frame point at height z
        d = R.T @ ray(uv)
        return cam_o + d * (z - cam_o[2]) / d[2]

    def at_depth(uv, zc):                                   # pixel + camera-frame depth -> base frame
        return R.T @ (ray(uv) * zc - tvec)

    data = C.load("hh_pairs")
    hp = ROOT / "outputs/hand_pose/hh_pairs"
    # hand size reference: bone-length sum over all right-hand frames of hh_pairs and the pilot
    allL = []
    for f in list(hp.glob("ep*.npz")) + list((ROOT / "outputs/hand_pose/hh3_pilot").glob("ep*.npz")):
        H = np.load(f)
        X = H["kp3d"][H["found"]]
        allL.append(sum(np.linalg.norm(X[:, a] - X[:, b], axis=1) for a, b in BONES))
    allL = np.concatenate(allL)
    L_ref = float(np.median(allL))

    # first frames for the arm mask
    first = {e: SP.to_crop(cv2.imread(str(fdir / f"ep{e:03d}/00000.jpg"))) for e in range(15)}
    arm_dark = SP.arm_dark_mask(list(first.values()))

    P = []
    for e in range(15):
        A, St = data[e]
        hold = np.nonzero((A[:, 5] < St[:, 5] - 2.5) & (St[:, 5] > 3) & (St[:, 5] < 25))[0]
        Xr = np.mean([T[:3, 3] + T[:3, :3] @ goff for T in (arm.fk(q) for q in St[hold, :5])], axis=0)
        uv_r = cv2.projectPoints(Xr[None], rvec, tvec, Km, dist)[0].reshape(2)
        H = np.load(hp / f"ep{e:03d}.npz")
        n = len(H["found"])
        pin2 = (H["kp2d"][:, 4] + H["kp2d"][:, 8]) / 2
        near = H["found"] & (np.arange(n) > hold[-1]) & (np.linalg.norm(pin2 - uv_r, axis=1) < 200)
        best = None
        for s in np.nonzero(near)[0]:
            w = np.arange(s, s + 20)
            if w[-1] < n and near[w].all():
                mv = np.linalg.norm(np.diff(pin2[w], axis=0), axis=1).sum()
                if best is None or mv < best[0]:
                    best = (mv, w)
        w = best[1]
        # a longer still window: extend while the pinch stays within 15 px of the window's centre
        c2 = pin2[w].mean(0)
        lo, hi = w[0], w[-1]
        while lo - 1 > hold[-1] and H["found"][lo - 1] and np.linalg.norm(pin2[lo - 1] - c2) < 15:
            lo -= 1
        while hi + 1 < n and H["found"][hi + 1] and np.linalg.norm(pin2[hi + 1] - c2) < 15:
            hi += 1
        wl = np.arange(lo, hi + 1)
        wl = wl[H["found"][wl]]
        pz = (H["kp3d"][:, 4, 2] + H["kp3d"][:, 8, 2]) / 2
        Lf = sum(np.linalg.norm(H["kp3d"][:, a] - H["kp3d"][:, b], axis=1) for a, b in BONES)
        bb = H["bbox"]
        bsz = np.sqrt((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1]))
        ext2 = np.array([np.mean([np.linalg.norm(H["kp2d"][i, a] - H["kp2d"][i, b]) for a, b in BONES]) if H["found"][i] else np.nan
                         for i in range(n)])
        fing = H["kp3d"][:, 8] - H["kp3d"][:, 5]                       # index finger MCP -> tip, camera frame
        fing_b = fing @ R                                               # to base frame (direction)
        vert = np.degrees(np.arccos(np.clip(-fing_b[:, 2] / np.linalg.norm(fing_b, axis=1), -1, 1)))  # 0 = pointing straight down
        uv_h = pin2[w].mean(0)
        P.append(dict(ep=e, Xr=Xr, uv_r=uv_r, uv_h=uv_h, w=w, wl=wl,
                      z_raw=float(pz[w].mean()), z_med_long=float(np.median(pz[wl])),
                      z_size=float(np.median(pz[w] * L_ref / Lf[w])), z_size_long=float(np.median(pz[wl] * L_ref / Lf[wl])),
                      inv_bbox=float(1 / np.median(bsz[w])), inv_ext=float(1 / np.nanmedian(ext2[w])),
                      true_zc=float((R @ Xr + tvec)[2]), L=float(np.median(Lf[w])),
                      vert=float(np.median(vert[w])), bbox=float(np.median(bsz[w]))))

    # 1. reference noise
    print("1. reference noise on the robot point's plane (cm)")
    noise = []
    for p in P:
        e = p["ep"]
        b0 = SP.find_block(first[e], arm_dark)
        last = sorted((fdir / f"ep{e:03d}").glob("*.jpg"))[-1]
        b1 = SP.find_block(SP.to_crop(cv2.imread(str(last))), arm_dark)
        z = p["Xr"][2]
        r = dict(ep=e)
        hand_pl = cut(p["uv_h"], z)
        r["total"] = float(np.linalg.norm((hand_pl - p["Xr"])[:2]) * 100)
        if b0:
            B0 = cut(C.crop_to_full(b0["x"], b0["y"]), z)
            r["robot_vs_block0"] = float(np.linalg.norm((p["Xr"] - B0)[:2]) * 100)
        if b1:
            B1 = cut(C.crop_to_full(b1["x"], b1["y"]), z)
            r["pinch_vs_block_end"] = float(np.linalg.norm((hand_pl - B1)[:2]) * 100)
        if b0 and b1:
            r["block_moved"] = float(np.linalg.norm((B1 - B0)[:2]) * 100)
        noise.append(r)
        print("   ep{:2d} {:5s} total {:4.1f}  robot-block0 {}  pinch-block_end {}  block moved {}".format(
            e, HEIGHT_EPS.get(e, "table"), r["total"], *(f"{r[k]:4.1f}" if k in r else "  - " for k in ("robot_vs_block0", "pinch_vs_block_end", "block_moved"))))
    med = lambda k: float(np.median([r[k] for r in noise if k in r]))
    print(f"   medians: total {med('total'):.1f}, robot-block0 {med('robot_vs_block0'):.1f}, pinch-block_end {med('pinch_vs_block_end'):.1f}, "
          f"block moved {med('block_moved'):.1f}  (n = {[sum(k in r for r in noise) for k in ('robot_vs_block0', 'pinch_vs_block_end', 'block_moved')]})")

    # 2. depth estimators (camera-frame depth of the pinch point), one scale on the table pairs, leave-one-out
    est = {
        "WiLoR raw (20 frames)": lambda p: p["z_raw"],
        "WiLoR, longer still window median": lambda p: p["z_med_long"],
        "fixed hand size (bone sum), 20 frames": lambda p: p["z_size"],
        "fixed hand size, longer window": lambda p: p["z_size_long"],
        "1 / bbox size": lambda p: p["inv_bbox"],
        "1 / 2D keypoint extent": lambda p: p["inv_ext"],
        "mean of raw and fixed-size": lambda p: 0.5 * (p["z_raw"] + p["z_size"]),
    }
    print(f"\n2. depth estimators (hand size reference {L_ref * 100:.1f} cm bone sum; per-pair bone sums "
          f"{min(p['L'] for p in P) * 100:.1f}-{max(p['L'] for p in P) * 100:.1f} cm), leave-one-out")
    print("   estimator                                  3D median  3D max   |dz| median  dz cup6  can7  can13")
    res2 = {}
    for name, fn in est.items():
        errs, dzs = [], []
        for i, p in enumerate(P):
            tr = [q for q in P if q["ep"] not in HEIGHT_EPS and q["ep"] != p["ep"]]
            s = np.median([q["true_zc"] / fn(q) for q in tr])
            X = at_depth(p["uv_h"], s * fn(p))
            errs.append(np.linalg.norm(X - p["Xr"]) * 100)
            dzs.append((X[2] - p["Xr"][2]) * 100)
        errs, dzs = np.array(errs), np.array(dzs)
        hz = {p["ep"]: d for p, d in zip(P, dzs)}
        res2[name] = dict(median_cm=float(np.median(errs)), max_cm=float(errs.max()), dz_abs_median=float(np.median(np.abs(dzs))),
                          dz=dict(zip([p["ep"] for p in P], dzs.round(2).tolist())), err=errs.round(2).tolist())
        print(f"   {name:42s} {np.median(errs):6.1f}   {errs.max():6.1f}   {np.median(np.abs(dzs)):8.1f}    {hz[6]:+5.1f} {hz[7]:+5.1f} {hz[13]:+5.1f}")
    # oracle: the pinch ray cut at the true height (the anchored design at contact)
    pl = np.array([np.linalg.norm(cut(p["uv_h"], p["Xr"][2]) - p["Xr"]) * 100 for p in P])
    print(f"   {'anchored: ray cut at the true surface height':42s} {np.median(pl):6.1f}   {pl.max():6.1f}        0.0     +0.0  +0.0  +0.0")
    res2["anchored (oracle height)"] = dict(median_cm=float(np.median(pl)), max_cm=float(pl.max()))

    # 3. correlates of the signed height error (raw WiLoR)
    dz = np.array([res2["WiLoR raw (20 frames)"]["dz"][p["ep"]] for p in P])
    feats = dict(image_x=[p["uv_h"][0] for p in P], image_y=[p["uv_h"][1] for p in P], bbox_px=[p["bbox"] for p in P],
                 index_angle_from_down_deg=[p["vert"] for p in P], hand_bone_sum=[p["L"] for p in P],
                 edge_dist_px=[min(p["uv_h"][0], 1920 - p["uv_h"][0], p["uv_h"][1], 1080 - p["uv_h"][1]) for p in P],
                 true_height=[p["Xr"][2] for p in P])
    print("\n3. rank correlation with the signed height error (raw WiLoR, n = 15):")
    corr = {k: spearman(v, dz) for k, v in feats.items()}
    for k, v in corr.items():
        print(f"   {k:28s} {v:+.2f}")
    print("   per pair: " + ", ".join(f"ep{p['ep']} dz {d:+.1f} angle {p['vert']:.0f}" for p, d in zip(P, dz)))
    (ROOT / "outputs/benchmark/depth_study.json").write_text(json.dumps(dict(
        hand_size_ref_m=L_ref, noise=noise, estimators=res2, correlations=corr,
        pairs=[dict(ep=p["ep"], hand_frames=[int(p["w"][0]), int(p["w"][-1])], long_window=[int(p["wl"][0]), int(p["wl"][-1]), int(len(p["wl"]))],
                    index_angle_from_down_deg=p["vert"], bone_sum_m=p["L"]) for p in P]), indent=1))
    print("\nwrote outputs/benchmark/depth_study.json")


if __name__ == "__main__":
    main()
