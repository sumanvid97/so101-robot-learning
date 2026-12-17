#!/usr/bin/env python3
"""Timing parameters for Stage 3 retargeting, measured on recorded data (no arm, no camera).

1. Image lag behind the joint state (bb3_tele):
   a. scene, local: motion energy (frame difference) in a small box around the projected gripper point
      (camera_calib.json, grasp offset included) of state(t - lag), on fast-moving frames; the lag that
      puts the box on the moving gripper wins (parabolic sub-frame peak);
   b. scene, whole image: cross-correlation of whole-image motion with joint speed (the earlier method);
   c. wrist camera: cross-correlation of whole-image motion with joint speed (the camera moves with the
      gripper, so its image motion follows the arm directly).
2. Action lead: delta minimising |action(t) - state(t + delta)| per joint and episode (sub-frame).
3. Retiming: segment durations (reach / carry / return) and gripper-point speed, robot (FK on bb3_tele)
   vs hand (pinch point on hh3_pilot, image rays cut at block-centre height, so WiLoR's depth noise
   does not enter).

Writes outputs/benchmark/timing_study.json.
Usage: .venv-0.7/bin/python hand2robot/timing_study.py
"""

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
import hand2robot.calibrate_camera as C  # noqa: E402
import hand2robot.kinematics as K  # noqa: E402

DS = ROOT / "outputs/datasets/bb3_tele"
FPS = 30
DS_FACTOR = 4                       # decode at 480x270 for the motion maps
LAGS = np.arange(-6, 16)


def frames(key, e, ep, n, size):
    r = ep.loc[e]
    path = DS / f"videos/{key}/chunk-{int(r[f'videos/{key}/chunk_index']):03d}/file-{int(r[f'videos/{key}/file_index']):03d}.mp4"
    t0 = float(r[f"videos/{key}/from_timestamp"])
    out = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(max(t0 - 1, 0) / s.time_base), stream=s)
        for fr in c.decode(s):
            if float(fr.pts * s.time_base) < t0 - 1e-3:
                continue
            if len(out) >= n:
                break
            out.append(cv2.resize(fr.to_ndarray(format="gray"), size, interpolation=cv2.INTER_AREA).astype(np.float32))
    return np.array(out)


def subframe_peak(lags, score):
    k = int(np.argmax(score))
    if 0 < k < len(score) - 1:
        a, b, c = score[k - 1], score[k], score[k + 1]
        d = a - 2 * b + c
        if d < 0:
            return float(lags[k] + 0.5 * (a - c) / d)
    return float(lags[k])


def xcorr_lag(img_motion, speed):
    m = min(len(img_motion), len(speed))
    x = (img_motion[:m] - img_motion[:m].mean()) / (img_motion[:m].std() + 1e-9)
    y = (speed[:m] - speed[:m].mean()) / (speed[:m].std() + 1e-9)
    cc = np.array([np.mean(x[max(0, l):m + min(0, l)] * y[max(0, -l):m - max(0, l)]) for l in LAGS])
    return subframe_peak(LAGS, cc)                       # image(t + l) best matches speed(t): image lags by l


def main():
    cal = json.loads((ROOT / "outputs/benchmark/camera_calib.json").read_text())
    Km, dist = np.array(cal["K"]), np.array(cal["dist"])
    rvec, tvec = np.array(cal["rvec"]), np.array(cal["tvec"])
    goff = np.array(cal["grasp_offset_gripper_frame_m"])
    R, _ = cv2.Rodrigues(rvec)
    K.SIGN = np.array([cal["pan_sign"], 1, 1, 1, 1], float)
    arm = K.SO101()
    data = C.load("bb3_tele")
    ep = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(DS / "meta/episodes/*/*.parquet")))]).set_index("episode_index")
    eps = [e for e in sorted(data) if e != 26]
    grasp_pt = lambda T: T[:, :3, 3] + np.einsum("nij,j->ni", T[:, :3, :3], goff)
    out = {}

    # ---------- 1. image lag ----------
    lag_eps = eps[::3][:14]
    rows = []
    W, H = 1920 // DS_FACTOR, 1080 // DS_FACTOR
    box = 12                                                 # half-size in decoded px (= 48 px full frame, about 2 cm)
    for e in lag_eps:
        A, St = data[e]
        n = len(St)
        T = np.array([arm.fk(q) for q in St[:, :5]])
        uv = cv2.projectPoints(grasp_pt(T), rvec, tvec, Km, dist)[0].reshape(-1, 2) / DS_FACTOR
        jsp = np.r_[0, np.linalg.norm(np.diff(St[:, :5], axis=0), axis=1)]
        psp = np.r_[0, np.linalg.norm(np.diff(uv, axis=0), axis=1)]          # projected speed, decoded px / frame
        sc = frames("observation.images.scene", e, ep, n, (W, H))
        m = min(len(sc), n)
        D = np.abs(np.diff(sc[:m], axis=0))                                  # D[t-1] = |I(t) - I(t-1)|
        D = np.concatenate([np.zeros((1, H, W), np.float32), D])
        D = D - np.median(D, axis=(1, 2), keepdims=True)                    # remove global flicker
        fast = np.nonzero(psp[:m] > 3.0)[0]                                 # gripper moves > 12 px/frame full frame
        fast = fast[(fast > LAGS.max() + 1) & (fast < m - 1 - max(0, -LAGS.min()))]
        score = []
        for l in LAGS:
            s = []
            for t in fast:
                u, v = uv[t - l]
                x0, y0 = int(round(u)), int(round(v))
                if box <= x0 < W - box and box <= y0 < H - box:
                    s.append(D[t, y0 - box:y0 + box, x0 - box:x0 + box].mean())
            score.append(np.mean(s) if s else np.nan)
        score = np.array(score)
        local = subframe_peak(LAGS, np.nan_to_num(score, nan=-1e9))
        whole = xcorr_lag(np.r_[0, np.abs(np.diff(sc[:m], axis=0)).mean((1, 2))], jsp[:m])
        wr = frames("observation.images.wrist", e, ep, n, (W, H))
        mw = min(len(wr), n)
        wrist = xcorr_lag(np.r_[0, np.abs(np.diff(wr[:mw], axis=0)).mean((1, 2))], jsp[:mw])
        rows.append(dict(ep=e, frames=m, fast_frames=int(len(fast)), scene_local=local, scene_whole=whole, wrist_whole=wrist,
                         local_score=[None if np.isnan(x) else float(x) for x in score]))
        print(f"lag ep{e}: scene local {local:+.2f}  scene whole {whole:+.2f}  wrist {wrist:+.2f} frames  ({len(fast)} fast frames)", flush=True)
    summ = {}
    for k in ("scene_local", "scene_whole", "wrist_whole"):
        v = np.array([r[k] for r in rows])
        summ[k] = dict(median=float(np.median(v)), iqr=[float(np.percentile(v, 25)), float(np.percentile(v, 75))],
                       min=float(v.min()), max=float(v.max()))
        print(f"  {k}: median {np.median(v):+.2f} frames, IQR {np.percentile(v, 25):+.2f}..{np.percentile(v, 75):+.2f}, range {v.min():+.2f}..{v.max():+.2f}")
    out["image_lag_frames"] = dict(summary=summ, per_episode=rows, lags_tested=LAGS.tolist(),
                                   convention="image at frame t shows the arm at state(t - lag)")

    # ---------- 2. action lead ----------
    deltas = np.arange(0, 16)
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    per = {nm: [] for nm in names}
    for e in eps:
        A, St = data[e]
        n = len(St)
        for j, nm in enumerate(names):
            a, s = A[:, j], St[:, j]
            if nm == "gripper":
                # outside holds only: while squeezing the block the command sits far below the measured value
                ok = ~((A[:, 5] < St[:, 5] - 2.5) & (St[:, 5] > 3))
            else:
                ok = np.ones(n, bool)
            err = []
            for d in deltas:
                idx = np.arange(0, n - deltas.max())
                idx = idx[ok[idx] & ok[idx + d]]
                err.append(np.mean(np.abs(a[idx] - s[idx + d])))
            err = np.array(err)
            per[nm].append(subframe_peak(deltas, -err))
    lead = {}
    for nm in names:
        v = np.array(per[nm])
        lead[nm] = dict(median=float(np.median(v)), iqr=[float(np.percentile(v, 25)), float(np.percentile(v, 75))])
        print(f"action lead {nm}: median {np.median(v):.2f} frames, IQR {np.percentile(v, 25):.2f}..{np.percentile(v, 75):.2f}")
    arm_all = np.concatenate([per[nm] for nm in names[:5]])
    lead["arm_joints_pooled"] = dict(median=float(np.median(arm_all)), iqr=[float(np.percentile(arm_all, 25)), float(np.percentile(arm_all, 75))])
    print(f"action lead, 5 arm joints pooled: median {np.median(arm_all):.2f} frames")
    out["action_lead_frames"] = dict(summary=lead, per_episode={k: [float(x) for x in v] for k, v in per.items()}, episodes=eps,
                                     convention="action(t) best matches state(t + delta)")

    # ---------- 3. retiming ----------
    def smooth(x, k=5):
        return np.convolve(np.pad(x, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")

    def longest_run(mask):
        best, i = (0, 0), 0
        while i < len(mask):
            if mask[i]:
                j = i
                while j < len(mask) and mask[j]:
                    j += 1
                if j - i > best[1] - best[0]:
                    best = (i, j)
                i = j
            else:
                i += 1
        return best

    robot = []
    for e in eps:
        A, St = data[e]
        n = len(St)
        T = np.array([arm.fk(q) for q in St[:, :5]])
        P = grasp_pt(T)
        v = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)] * FPS
        dev = np.abs(St[:, :5] - St[0, :5]).max(1)
        moved = np.nonzero(dev > 3)[0]
        start = int(moved[0]) if len(moved) else 0
        h0, h1 = longest_run((A[:, 5] < St[:, 5] - 2.5) & (St[:, 5] > 3) & (St[:, 5] < 25))
        if h1 - h0 < 10:
            continue
        # end of motion: last frame faster than 1 cm/s
        mv = np.nonzero(smooth(v) > 0.01)[0]
        end = int(mv[-1]) if len(mv) else n - 1
        robot.append(dict(ep=e, reach=(h0 - start) / FPS, carry=(h1 - h0) / FPS, ret=(end - h1) / FPS, total=(end - start) / FPS,
                          reach_len=float(np.linalg.norm(np.diff(P[start:h0 + 1], axis=0), axis=1).sum()),
                          carry_len=float(np.linalg.norm(np.diff(P[h0:h1 + 1], axis=0), axis=1).sum()),
                          speed_p50_moving=float(np.median(smooth(v)[start:h1][smooth(v)[start:h1] > 0.01])),
                          speed_p90=float(np.percentile(smooth(v)[start:h1], 90))))
    hand = []
    zc = 0.02                                                   # block centre about 2 cm above the table (base z)
    cam_o = (-R.T @ tvec).ravel()
    for f in sorted((ROOT / "outputs/hand_pose/hh3_pilot").glob("ep*.npz")):
        Hh = np.load(f)
        fnd = Hh["found"]
        idx = np.nonzero(fnd)[0]
        if len(idx) < 20:
            continue
        pin = (Hh["kp2d"][:, 4] + Hh["kp2d"][:, 8]) / 2
        P = np.full((len(fnd), 3), np.nan)
        und = cv2.undistortPoints(pin[idx].reshape(-1, 1, 2).astype(np.float64), Km, dist).reshape(-1, 2)
        rays = np.c_[und, np.ones(len(idx))] @ R                # camera rays in the base frame (R^T x)
        lam = (zc - cam_o[2]) / rays[:, 2]
        P[idx] = cam_o + rays * lam[:, None]
        # fill short gaps for speeds, leave long gaps (hand out of view) as NaN
        Pi = pd.DataFrame(P).interpolate(limit=10, limit_area="inside").to_numpy()
        ap = np.linalg.norm(Hh["kp3d"][:, 4] - Hh["kp3d"][:, 8], axis=1)
        aps = pd.Series(ap).interpolate(limit=10, limit_area="inside").rolling(5, center=True, min_periods=1).median().to_numpy()
        h0, h1 = longest_run(aps < 0.03)                        # holding: thumb-index under 3 cm
        if h1 - h0 < 10:
            continue
        v = np.r_[0, np.linalg.norm(np.diff(Pi, axis=0), axis=1)] * FPS
        vs = pd.Series(v).rolling(5, center=True, min_periods=1).median().to_numpy()
        # reach starts when the hand enters the view (last entry before the hold)
        pre = idx[idx < h0]
        gaps = np.nonzero(np.diff(pre) > 10)[0]
        start = int(pre[gaps[-1] + 1]) if len(gaps) else int(pre[0]) if len(pre) else h0
        post = idx[idx >= h1]
        gp = np.nonzero(np.diff(post) > 10)[0]
        end = int(post[gp[0]]) if len(gp) else int(post[-1]) if len(post) else h1
        seg = vs[start:h1]
        hand.append(dict(ep=f.stem, reach=(h0 - start) / FPS, carry=(h1 - h0) / FPS, ret=(end - h1) / FPS, total=(end - start) / FPS,
                         reach_len=float(np.nansum(np.linalg.norm(np.diff(Pi[start:h0 + 1], axis=0), axis=1))),
                         carry_len=float(np.nansum(np.linalg.norm(np.diff(Pi[h0:h1 + 1], axis=0), axis=1))),
                         speed_p50_moving=float(np.nanmedian(seg[seg > 0.01])) if np.any(seg > 0.01) else np.nan,
                         speed_p90=float(np.nanpercentile(seg, 90))))
    def med(L, k):
        return float(np.nanmedian([x[k] for x in L]))
    print(f"\nretiming: robot n={len(robot)}, hand n={len(hand)}")
    ratios = {}
    for k in ("reach", "carry", "ret", "total", "reach_len", "carry_len", "speed_p50_moving", "speed_p90"):
        r, h = med(robot, k), med(hand, k)
        ratios[k] = dict(robot=r, hand=h, robot_over_hand=r / h if h else None)
        print(f"  {k:17s} robot {r:7.3f}  hand {h:7.3f}  robot/hand {r / h if h else float('nan'):.2f}")
    out["retiming"] = dict(medians=ratios, robot=robot, hand=hand,
                           notes="robot segments from the gripper-hold rule; hand hold = thumb-index < 3 cm (longest run); "
                                 "hand positions from image rays cut at z = 2 cm in the base frame; durations in s, lengths in m, speeds m/s")
    (ROOT / "outputs/benchmark/timing_study.json").write_text(json.dumps(out, indent=1))
    print("wrote outputs/benchmark/timing_study.json")


if __name__ == "__main__":
    main()
