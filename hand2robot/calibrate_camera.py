#!/usr/bin/env python3
"""Scene-camera pose in the robot base frame, with the lens fixed from checkerboard photos.

Intrinsics: outputs/camera_check/scene_intrinsics.json (17 iPad checkerboard photos, 2026-12-13, rms 0.54 px).
Pairs: the block's centre in the first scene frame (data/start_positions.py detector, full-frame pixels)
and the gripper's pose (forward kinematics) at the moment the gripper starts closing on that block.
Sources: bb3_tele (teleop, episode 26 excluded) and hh_pairs episodes 0-14. Detector mistakes (it
sometimes takes the coffee can's lid for the block) are removed by RANSAC.

Fits, for each shoulder_pan sign: camera pose (PnP RANSAC, then Levenberg-Marquardt with a Huber loss)
plus a 3D offset from gripper_frame_link to the seen block centre, in the gripper frame. Reports the
leave-one-out error of every inlier pair. Writes outputs/benchmark/camera_calib.json and an overlay
sheet outputs/benchmark/camera_calib_check.png (projected gripper path over frames).

Usage: .venv-0.7/bin/python hand2robot/calibrate_camera.py
"""

import csv
import glob
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import hand2robot.kinematics as K  # noqa: E402

CROP = (220, 0, 1300, 975)          # config.env SCENE_CROP_*: crop px -> full-frame px
OUT = ROOT / "outputs/benchmark"


def crop_to_full(x, y):
    return CROP[0] + x * CROP[2] / 640, CROP[1] + y * CROP[3] / 480


def load(name):
    d = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(ROOT / f"outputs/datasets/{name}/data/*/*.parquet")))])
    return {int(e): (np.stack(g.action.values), np.stack(g["observation.state"].values)) for e, g in d.groupby("episode_index")}


def close_start(A, St):
    hold = (A[:, 5] < 3) & (St[:, 5] > 3) & (St[:, 5] < 25)
    idx = np.nonzero(hold)[0]
    if len(idx) < 10:
        return None
    h0 = idx[0]
    return max([i for i in range(h0) if A[i, 5] > 15] or [h0])


def pairs():
    out = []
    for name, keep in (("bb3_tele", lambda e: e != 26), ("hh_pairs", lambda e: e <= 14)):
        det = {int(r["episode"]): r for r in csv.DictReader(open(OUT / f"{name}_start_positions.csv"))}
        for e, (A, St) in load(name).items():
            if not keep(e) or det.get(e, {}).get("x", "") == "":
                continue
            c0 = close_start(A, St)
            if c0 is None:
                continue
            out.append(dict(src=name, ep=e, frame=c0, q=St[c0, :5], uv=crop_to_full(float(det[e]["x"]), float(det[e]["y"]))))
    return out


INTR = ROOT / "outputs/camera_check/scene_intrinsics.json"


def project(x, rvec, tvec, Kmat, dist):
    return cv2.projectPoints(np.asarray(x, np.float64).reshape(-1, 3), rvec, tvec, Kmat, dist)[0].reshape(-1, 2)


def points(T, off):
    return T[:, :3, 3] + np.einsum("nij,j->ni", T[:, :3, :3], off)


def refine(T, uv, Kmat, dist, rvec, tvec, off, huber=15.0, iters=50):
    """LM over (rvec, tvec, off) with a Huber loss on the pixel residuals; numeric Jacobian."""
    x = np.concatenate([rvec.ravel(), tvec.ravel(), off])
    def res(x):
        return (project(points(T, x[6:]), x[:3], x[3:6], Kmat, dist) - uv).ravel()
    lam = 1e-3
    for _ in range(iters):
        r = res(x)
        a = np.abs(r); w = np.where(a < huber, 1.0, huber / a)
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            d = np.zeros(len(x)); d[k] = 1e-6
            J[:, k] = (res(x + d) - r) / 1e-6
        H = J.T @ (w[:, None] * J); g = J.T @ (w * r)
        step = np.linalg.solve(H + lam * np.diag(np.diag(H)), -g)
        c0 = np.sum(w * r ** 2)
        r1 = res(x + step); a1 = np.abs(r1); w1 = np.where(a1 < huber, 1.0, huber / a1)
        if np.sum(w1 * r1 ** 2) < c0:
            x = x + step; lam = max(lam / 3, 1e-7)
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam *= 5
    return x[:3].copy(), x[3:6].copy(), x[6:].copy()


def fit(P, arm, Kmat, dist, thr=40.0):
    T = np.array([arm.fk(p["q"]) for p in P])
    uv = np.array([p["uv"] for p in P], np.float64)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(T[:, :3, 3], uv, Kmat, dist, reprojectionError=thr,
                                             iterationsCount=5000, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < 8:
        return None
    R0, _ = cv2.Rodrigues(rvec)
    if (-R0.T @ tvec).ravel()[2] < 0.2:          # the camera hangs above the table: reject the mirror solution
        return None
    inl = inl.ravel()
    for _ in range(3):                            # refine on inliers, re-select inliers
        rvec, tvec, off = refine(T[inl], uv[inl], Kmat, dist, rvec, tvec, np.zeros(3) if _ == 0 else off)
        err = np.linalg.norm(project(points(T, off), rvec, tvec, Kmat, dist) - uv, axis=1)
        inl = np.nonzero(err < thr)[0]
    loo = np.full(len(P), np.nan)                 # leave-one-out error for each inlier
    for j in inl:
        k = inl[inl != j]
        rv, tv, of = refine(T[k], uv[k], Kmat, dist, rvec, tvec, off, iters=20)
        loo[j] = np.linalg.norm(project(points(T[j:j + 1], of), rv, tv, Kmat, dist) - uv[j])
    return dict(rvec=rvec, tvec=tvec, off=off, inl=inl, err=err, loo=loo, T=T, uv=uv)


def first_frame_at(name, e, i):
    D = ROOT / f"outputs/datasets/{name}"
    ep = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(D / "meta/episodes/*/*.parquet")))]).set_index("episode_index")
    k = "observation.images.scene"
    r = ep.loc[e]
    path = D / f"videos/{k}/chunk-{int(r[f'videos/{k}/chunk_index']):03d}/file-{int(r[f'videos/{k}/file_index']):03d}.mp4"
    t = float(r[f"videos/{k}/from_timestamp"]) + i / 30
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(max(t - 1, 0) / s.time_base), stream=s)
        for fr in c.decode(s):
            if float(fr.pts * s.time_base) >= t - 1e-3:
                return fr.to_ndarray(format="bgr24")


def main():
    P = pairs()
    print(f"{len(P)} candidate pairs ({sum(p['src'] == 'bb3_tele' for p in P)} teleop, {sum(p['src'] == 'hh_pairs' for p in P)} paired)")
    intr = json.loads(INTR.read_text())
    Kmat = np.array(intr["K"], np.float64); dist = np.array(intr["dist_k1_k2_p1_p2_k3"], np.float64)
    arm = K.SO101()
    fits = {}
    for pan in (1, -1):
        K.SIGN = np.array([pan, 1, 1, 1, 1], float)
        r = fits[pan] = fit(P, arm, Kmat, dist)
        if r is None:
            print(f"pan sign {pan:+d}: no solution with the camera above the table"); continue
        i = r["inl"]
        print(f"pan sign {pan:+d}: inliers {len(i)}/{len(P)}, error median {np.median(r['err'][i]):.1f} px, "
              f"p90 {np.percentile(r['err'][i], 90):.1f}; leave-one-out median {np.nanmedian(r['loo']):.1f} px, "
              f"p90 {np.nanpercentile(r['loo'], 90):.1f}; grasp offset (gripper frame, cm) {np.round(r['off'] * 100, 1)}")
    pan = max((p for p in fits if fits[p] is not None), key=lambda p: (len(fits[p]["inl"]), -np.nanmedian(fits[p]["loo"])))
    r = fits[pan]
    K.SIGN = np.array([pan, 1, 1, 1, 1], float)
    rvec, tvec, off, err, inl = r["rvec"], r["tvec"], r["off"], r["err"], r["inl"]
    R, _ = cv2.Rodrigues(rvec)
    cam_pos = (-R.T @ tvec).ravel()
    # pixel size of 1 cm at each inlier pair (to read the errors in cm)
    X = points(r["T"], off)
    cm = np.linalg.norm(project(X + [0.01, 0, 0], rvec, tvec, Kmat, dist) - project(X, rvec, tvec, Kmat, dist), axis=1)
    res = dict(pan_sign=int(pan), K=Kmat.tolist(), dist=dist.tolist(), rvec=rvec.ravel().tolist(), tvec=tvec.ravel().tolist(),
               grasp_offset_gripper_frame_m=off.tolist(), camera_position_in_base_m=cam_pos.tolist(),
               camera_distance_to_base_m=float(np.linalg.norm(cam_pos)), n_pairs=len(P), n_inliers=int(len(inl)),
               reproj_px_median_inliers=float(np.median(err[inl])), reproj_px_p90_inliers=float(np.percentile(err[inl], 90)),
               loo_px_median=float(np.nanmedian(r["loo"])), loo_px_p90=float(np.nanpercentile(r["loo"], 90)),
               px_per_cm_median=float(np.median(cm[inl])),
               outliers=[(P[i]["src"], P[i]["ep"], round(float(err[i]), 1)) for i in range(len(P)) if i not in set(inl)],
               intrinsics=str(INTR.relative_to(ROOT)))
    (OUT / "camera_calib.json").write_text(json.dumps(res, indent=1))
    print(f"chosen pan sign {pan:+d}; 1 cm = {res['px_per_cm_median']:.0f} px at the pairs; "
          f"leave-one-out median {res['loo_px_median'] / res['px_per_cm_median']:.2f} cm")
    print("camera position in base frame (m):", np.round(cam_pos, 3), f"distance {res['camera_distance_to_base_m']:.2f} m")
    print("outliers (src, ep, px):", res["outliers"])

    # overlay check: projected gripper path and current gripper point on frames of 6 teleop episodes
    data = load("bb3_tele")
    tiles = []
    for e in (4, 8, 12, 18, 29, 39):
        A, St = data[e]
        Tp = np.array([arm.fk(q) for q in St[::3, :5]])
        pts = project(points(Tp, off), rvec, tvec, Kmat, dist)
        for frac in (0.3, 0.6):
            i = int(frac * len(St))
            im = first_frame_at("bb3_tele", e, i)
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(im, tuple(np.int32(a)), tuple(np.int32(b)), (255, 200, 0), 2)
            p = project(points(arm.fk(St[i, :5])[None], off), rvec, tvec, Kmat, dist).reshape(2)
            cv2.circle(im, tuple(np.int32(p)), 14, (0, 0, 255), 3)
            tiles.append(cv2.putText(cv2.resize(im, (640, 360)), f"ep{e} {int(frac * 100)}%", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2))
    cv2.imwrite(str(OUT / "camera_calib_check.png"), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    print("wrote", OUT / "camera_calib.json", OUT / "camera_calib_check.png")


if __name__ == "__main__":
    main()
