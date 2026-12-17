#!/usr/bin/env python3
"""Stage 3 prototype: retarget bare-hand demos (WiLoR output) to SO-101 joint trajectories, with depth
anchored to the task instead of trusting WiLoR's per-frame depth.

Per episode (hand_pose.py npz):
1. Pinch point = midpoint of thumb tip (4) and index tip (8); its pixel is WiLoR's projection with this
   camera's intrinsics, so the camera ray through it is the direction of WiLoR's 3D pinch point.
   Gaps inside the tracked span are interpolated; the pixel path is smoothed (moving average).
2. Events from motion, not aperture (the hand pre-shapes to about 2-3 cm, so the thumb-index distance
   barely changes at contact): dwells = runs of >= DWELL_MIN frames with pinch speed < DWELL_PX px/frame.
   Grasp dwell = the dwell nearest the block's start pixel (start_positions CSV; first dwell if the block
   was not detected); release dwell = the first dwell after it that is > 150 px away (later dwells are the
   hand resting on its way home). Gripper closes at the
   middle of the grasp dwell and opens at the middle of the release dwell.
3. Anchored 3D: at the grasp dwell the ray is cut at the block's surface height, at the release dwell at
   the teleop release height. Heights are for the robot's grasp point (gripper_frame_link + the grasp offset
   of camera_calib.json; hh_pairs put the hand pinch on that point within 1 cm on average), from bb3_tele:
   table -3.2 cm, can 6.4, cup 7.4 (block on top), release 3.6 cm. Elsewhere the point is on the ray at
   WiLoR's distance times a scale interpolated in time between the two anchors' scales (held outside them).
   The height is raised along the ray to at least CARRY_FLOOR everywhere except 10-frame ramps into and
   out of the two dwells (approach and carry included).
4. IK on the grasp point (damped least squares over pan, lift, elbow, flex), wrist_roll held at the teleop
   median at grasp (-102.7 deg; the roll sign and offset are not verified, so the block yaw is not used),
   approach axis pulled weakly towards the teleop mean (gripper z down). Seeds per frame: the previous
   solution and the bb3_tele median grasp pose (the better is kept); clipped to the URDF joint limits.
   Points below the table are moved up along their ray to the table.
5. Gripper: open phases max(sweep map of aperture, OPEN_MIN); holding: action 0.3, state 8.5 (teleop).
6. Timing (timing_study.py): state(t) = pose seen in image t + IMAGE_LAG (2 frames); the tracked span is
   stretched TIME_SCALE = 2.9x (hand vs teleop carry time); action(t) = state(t + 3.5 frames), interpolated.
   Only 1.5 s before the grasp to 0.7 s after the release is retargeted (the hand enters from a home spot
   outside the frame); joint-space paths from and back to the rest pose are added with a cosine speed
   profile peaking at REST_PEAK_DEG_S.

Writes outputs/benchmark/retarget_pilot/ep<NNN>.npz and prints the checks; --sheet writes the overlay
outputs/benchmark/retarget_pilot_check.png from JPEG frames in --frames.

Usage: .venv-0.7/bin/python hand2robot/retarget.py [--episodes 0-19] [--sheet --frames DIR]
"""

import argparse
import csv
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

# parameters (heights in metres, robot grasp-point convention)
Z_SURF = {"table": -0.027, "can": 0.064, "cup": 0.074, "obstacle": 0.069}   # table raised 0.5 cm (2026-12-13): grasp-point TCP at the teleop median -0.7 cm, not -1.2
Z_RELEASE = 0.036
WILOR_SCALE = 1.026         # WiLoR distance / true distance on hh_pairs (Stage 2)
SURF_SPLIT = 0.03           # --surface auto: WiLoR height at the grasp above this = block on an obstacle (cup or can, mean height)
CARRY_FLOOR = 0.11          # teleop carry peak median 11.4 cm
DWELL_PX, DWELL_MIN = 6.0, 5
DWELL_LOOSE = ((10.0, 3), (12.0, 3))   # px/frame, frames: used in turn when fewer than 2 pauses are found
# timing from timing_study.py (2026-12-13): image lag 2 frames, action lead 3.5 frames, hand carries 2.9x faster
IMAGE_LAG, ACTION_LEAD, TIME_SCALE = 2, 3.5, 2.9
REST_PEAK_DEG_S = 40.0      # rest paths: cosine profile, peak joint speed (teleop p90 18-55 deg/s per joint)
OPEN_MIN = 24.5          # teleop opening in the 1 s before a grasp: median 24.5 (p10 19.5, p90 28.8, bb3_tele n=40); was 20
CROP_MARGIN = 20          # full-frame px
HOME_CLEAR_PX = 200       # full-frame px: retarget only while the hand is this far from its home spot
HOME_EDGE = 10           # tracked frames: a pause this close to the start or end of tracking is the home spot
ANCHOR_RAMP = 20         # image frames (hand speed; about 1.9 s on the robot after the 2.9x stretch)
ROLL = -102.7
GRASP_SEED = np.array([-44.4, 22.2, -19.2, 60.8, ROLL])   # bb3_tele median pose at grasp
APPROACH_FRAMES, DEPART_FRAMES = 45, 20   # retarget from 1.5 s before the grasp to 0.7 s after the release
REST = np.array([-61.4, -102.6, 96.8, 76.4, -79.3, 0.5])
TELE_MIN = np.array([-85.8, -102.9, -93.6, 4.4, -161.7, 0.4])
TELE_MAX = np.array([-0.1, 77.1, 97.1, 98.1, -10.6, 33.0])
URDF_MIN = np.array([-110.0, -104.0, -96.8, -95.0])   # URDF limits (lift lowered to the rest pose's -102.6)
URDF_MAX = np.array([110.0, 100.0, 96.8, 95.0])
APPROACH = np.array([0.16, 0.18, -0.94]) / np.linalg.norm([0.16, 0.18, -0.94])
SWEEP = (np.array([1.4, 3.8, 6.1, 8.9]), np.array([0.4, 16.0, 24.5, 30.9]))   # hand cm -> gripper (hh_pairs ep 15)
# block surface by eye from hh3_pilot_check.png (detector misses or mistakes on 13-16; 14 unseen, table assumed)
SURFACE = {13: "cup", 15: "cup", 16: "can"}

cal = json.loads((ROOT / "outputs/benchmark/camera_calib.json").read_text())
KM, RV, TV = np.array(cal["K"]), np.array(cal["rvec"]), np.array(cal["tvec"])
RC, _ = cv2.Rodrigues(RV)
GOFF = np.array(cal["grasp_offset_gripper_frame_m"])
CAM_O = -RC.T @ TV                                  # camera centre in the base frame
K.SIGN = np.array([cal["pan_sign"], 1, 1, 1, 1], float)
ARM = K.SO101()


def gpoint(q):
    T = ARM.fk(q)
    return T[:3, 3] + T[:3, :3] @ GOFF, T


def ik(target, q0, w_dir=0.03, iters=60, roll=ROLL):
    """Levenberg-Marquardt (damping relative to diag(J^T J): joints are in degrees, so J is ~5 mm/deg and a
    fixed damping would stall) on the grasp point, wrist_roll fixed, weak pull of the approach axis."""
    lo, hi = np.r_[URDF_MIN, -180.0], np.r_[URDF_MAX, 180.0]
    q = np.array(q0, float)[:5].copy()
    q[4] = roll
    free = [0, 1, 2, 3]

    def resid(qq):
        p, T = gpoint(qq)
        return np.concatenate([p - target, w_dir * (T[:3, 2] - APPROACH)])

    lam, r = 1e-2, resid(q)
    for _ in range(iters):
        J = np.zeros((len(r), 4))
        for k, i in enumerate(free):
            dq = q.copy(); dq[i] += 0.05
            J[:, k] = (resid(dq) - r) / 0.05
        H = J.T @ J
        step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -J.T @ r)
        qn = q.copy(); qn[free] = np.clip(q[free] + step, lo[free], hi[free])
        rn = resid(qn)
        if rn @ rn < r @ r:
            q, r, lam = qn, rn, max(lam / 3, 1e-6)
            if np.linalg.norm(step) < 1e-3:
                break
        else:
            lam *= 4
            if lam > 1e6:
                break
    return q, float(np.linalg.norm(r[:3]))


def ray_base(pin_cam):
    d = RC.T @ (pin_cam / np.linalg.norm(pin_cam))
    return d / np.linalg.norm(d)


def cut(d, z):
    return CAM_O + d * (z - CAM_O[2]) / d[2]


def smooth(x, k=5):
    pad = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(x.shape[1])], 1)


def interp_gaps(found, X):
    idx = np.nonzero(found)[0]
    t = np.arange(idx[0], idx[-1] + 1)
    return t, np.stack([np.interp(t, idx, X[idx, j]) for j in range(X.shape[1])], 1)


def dwells(pix, DWELL_PX=DWELL_PX, DWELL_MIN=DWELL_MIN):
    """Runs of >= DWELL_MIN frames with pinch speed < DWELL_PX px/frame; runs less than 7 frames and 60 px
    apart are merged."""
    v = np.r_[np.inf, np.linalg.norm(np.diff(pix, axis=0), axis=1)]
    out, i = [], 0
    while i < len(v):
        if v[i] < DWELL_PX:
            j = i
            while j < len(v) and v[j] < DWELL_PX:
                j += 1
            if j - i >= DWELL_MIN:
                if out and i - out[-1][1] < 7 and np.linalg.norm(pix[i] - pix[out[-1][1]]) < 60:
                    out[-1] = (out[-1][0], j - 1)
                else:
                    out.append((i, j - 1))
            i = j
        else:
            i += 1
    return out


def retarget(e, H, start, anchor=False, bowl=None, surf=None, bowl_surf="table"):
    t, P2 = interp_gaps(H["found"], (H["kp2d"][:, 4] + H["kp2d"][:, 8]) / 2)
    _, P3 = interp_gaps(H["found"], (H["kp3d"][:, 4] + H["kp3d"][:, 8]) / 2)
    _, AP = interp_gaps(H["found"], np.linalg.norm(H["kp3d"][:, 4] - H["kp3d"][:, 8], axis=1)[:, None] * 100)
    P2s, P3s = smooth(P2), smooth(P3)
    D = dwells(P2s)
    # pauses at the start or end of tracking are the hand resting at its home spot (hh3_main: the hand
    # waits in view by the robot before and after each demo), not the grasp or the release
    D = [d for d in D if d[0] > HOME_EDGE and d[1] < len(t) - 1 - HOME_EDGE]
    dwell_rule = f"{DWELL_PX}/{DWELL_MIN}"
    for px, mn in DWELL_LOOSE:                    # fast demos (hh3_main): the hand barely stops at the grasp or release
        if len(D) >= 2:
            break
        D = [d for d in dwells(P2s, px, mn) if d[0] > HOME_EDGE and d[1] < len(t) - 1 - HOME_EDGE]
        dwell_rule = f"{px}/{mn}"
    if not D:
        return None, "no dwell"
    if start is not None:
        g = min(D, key=lambda d: np.linalg.norm(P2s[d[0]:d[1] + 1].mean(0) - start))
        if np.linalg.norm(P2s[g[0]:g[1] + 1].mean(0) - start) > 200:
            g = D[0]
    else:
        g = D[0]
    after = [d for d in D if d[0] > g[1] and np.linalg.norm(P2s[d[0]:d[1] + 1].mean(0) - P2s[g[0]:g[1] + 1].mean(0)) > 150]
    if not after:
        return None, "no release dwell"
    r = after[0]                                  # first pause away from the block: over the bowl
    gm, rm = (g[0] + g[1]) // 2, (r[0] + r[1]) // 2
    dist = np.linalg.norm(P3s, axis=1)
    rays = np.array([ray_base(p) for p in P3s])
    z_hand = (CAM_O + rays[gm] * dist[gm] / WILOR_SCALE)[2]            # WiLoR's own height at the grasp
    if surf == "auto":
        surf = "table" if z_hand < SURF_SPLIT else "obstacle"
    elif surf is None:
        surf = SURFACE.get(e, "table")
    z_rel = Z_RELEASE + Z_SURF[bowl_surf] - Z_SURF["table"]          # bowl on an obstacle (hh3_main 65, 75, 97)
    ag, ar = cut(rays[gm], Z_SURF[surf]), cut(rays[rm], z_rel)
    sg, sr = np.linalg.norm(ag - CAM_O) / dist[gm], np.linalg.norm(ar - CAM_O) / dist[rm]
    s = np.interp(np.arange(len(t)), [gm, rm], [sg, sr])
    X = CAM_O + rays * (s * dist)[:, None]
    # height floor: CARRY_FLOOR everywhere except ramps into the grasp dwell and out of / into the release
    # dwell (the hand approaches from a home spot beside the robot at table level; teleop comes from above)
    n = len(t)
    zf = np.full(n, CARRY_FLOOR)
    for (d0, d1), zs in ((g, Z_SURF[surf]), (r, z_rel)):
        L = 10
        for i in range(n):
            dist_f = d0 - i if i < d0 else (i - d1 if i > d1 else 0)
            if dist_f < L:
                zf[i] = min(zf[i], zs + dist_f / L * (CARRY_FLOOR - zs))
    for i in range(n):
        if X[i, 2] < zf[i]:
            X[i] = cut(rays[i], zf[i])
    X[g[0]:g[1] + 1] = np.array([cut(rays[i], Z_SURF[surf]) for i in range(g[0], g[1] + 1)])     # dwells on their surfaces
    X[r[0]:r[1] + 1] = np.array([cut(rays[i], z_rel) for i in range(r[0], r[1] + 1)])
    X = np.array([x if x[2] >= Z_SURF["table"] else cut(d, Z_SURF["table"]) for x, d in zip(X, rays)])   # never below the table
    X = smooth(X, 5)
    if anchor and start is not None:
        # grasp anchored on the detected block (2026-12-14): the calibration maps the block's pixel to the grasp
        # point (leave-one-out 0.58 cm), the pinch lands 2-5 cm off (all 3 replays closed 1-3 cm beside the block).
        # The offset is ramped in over ANCHOR_RAMP frames before the grasp dwell and out over the carry.
        und = cv2.undistortPoints(np.array([[start]], np.float64), KM, np.array(cal["dist"])).reshape(2)
        B = cut(ray_base(np.r_[und, 1.0]), Z_SURF[surf])
        delta = B - X[g[0]:g[1] + 1].mean(0)
        w = np.zeros(n)
        w[g[0]:g[1] + 1] = 1
        w[max(0, g[0] - ANCHOR_RAMP):g[0]] = np.linspace(0, 1, g[0] - max(0, g[0] - ANCHOR_RAMP), endpoint=False)
        w[g[1] + 1:r[0]] = np.linspace(1, 0, r[0] - g[1] - 1)
        X = X + w[:, None] * delta
    if anchor and bowl is not None:
        # release anchored on the detected bowl (2026-12-14): the hand's release lands 1.7-3.3 cm off the bowl centre
        und = cv2.undistortPoints(np.array([[bowl]], np.float64), KM, np.array(cal["dist"])).reshape(2)
        Bw = cut(ray_base(np.r_[und, 1.0]), z_rel)
        delta = Bw - X[r[0]:r[1] + 1].mean(0)
        w = np.zeros(n)
        w[r[0]:r[1] + 1] = 1
        w[g[1] + 1:r[0]] = np.linspace(0, 1, r[0] - g[1] - 1, endpoint=False)
        w[r[1] + 1:r[1] + 1 + ANCHOR_RAMP] = np.linspace(1, 0, len(w[r[1] + 1:r[1] + 1 + ANCHOR_RAMP]))
        X = X + w[:, None] * delta
    # keep 1.5 s before the grasp to 0.7 s after the release (the hand enters and leaves from a home spot
    # outside the frame; teleop demos start and end at rest); rest paths are added around it
    k0, k1 = max(0, g[0] - APPROACH_FRAMES), min(len(t) - 1, r[1] + DEPART_FRAMES)
    # hh3_main: the hand starts and ends at a home spot beside the robot's base; retargeting the hand there
    # puts the gripper next to the base with pan at its limit (2026-12-14: pan below teleop's -85.8 deg in 62 of
    # 89 episodes, mostly in the approach and departure). Start once the hand is HOME_CLEAR_PX from where it
    # rested, and end before it gets back within HOME_CLEAR_PX; the rest paths cover the rest, as in teleop.
    D_all = dwells(P2s)
    if D_all and D_all[0][0] <= HOME_EDGE:
        h0 = P2s[D_all[0][0]:D_all[0][1] + 1].mean(0)
        far = np.where(np.linalg.norm(P2s - h0, axis=1) > HOME_CLEAR_PX)[0]
        far = far[(far > D_all[0][1]) & (far < g[0])]
        if len(far):
            k0 = max(k0, int(far[0]))
    if D_all and D_all[-1][1] >= len(t) - 1 - HOME_EDGE:
        h1 = P2s[D_all[-1][0]:D_all[-1][1] + 1].mean(0)
        far = np.where(np.linalg.norm(P2s - h1, axis=1) > HOME_CLEAR_PX)[0]
        far = far[(far > r[1]) & (far < D_all[-1][0])]
        if len(far):
            k1 = min(k1, int(far[-1]))
    # only frames where the pinch is tracked inside the training crop: at its home spot the hand rests at the
    # table edge, partly out of view, and WiLoR's keypoints there fall outside the image (hh3_main ep 5: y = -100 px)
    cx0, cy0, cw, ch = C.CROP
    inside = ((P2s[:, 0] > cx0 + CROP_MARGIN) & (P2s[:, 0] < cx0 + cw - CROP_MARGIN) & (P2s[:, 1] > cy0 + CROP_MARGIN)
              & (P2s[:, 1] < cy0 + ch - CROP_MARGIN) & H["found"][t])
    out_pre = np.where(~inside[:g[0]])[0]
    if len(out_pre):
        k0 = max(k0, int(out_pre[-1]) + 1)
    out_post = np.where(~inside[r[1] + 1:])[0]
    if len(out_post):
        k1 = min(k1, r[1] + int(out_post[0]))
    t, X, AP = t[k0:k1 + 1], X[k0:k1 + 1], AP[k0:k1 + 1]
    g, r, gm, rm = (g[0] - k0, g[1] - k0), (r[0] - k0, r[1] - k0), gm - k0, rm - k0
    # IK per image frame: seeds = previous frame and the teleop grasp pose; keep the better
    Q, res, q = [], [], GRASP_SEED.copy()
    for i in range(len(t)):
        cands = [ik(X[i], q), ik(X[i], GRASP_SEED)]
        q, rr = min(cands, key=lambda c: c[1] + 1e-4 * np.abs(c[0] - q).sum())   # ties go to the smaller joint change
        Q.append(q.copy()); res.append(rr)
    Q, res = np.array(Q), np.array(res)
    grip_open = np.maximum(np.interp(AP[:, 0], *SWEEP), OPEN_MIN)
    gs = grip_open.copy(); ga = grip_open.copy()
    gs[gm:rm + 1], ga[gm:rm + 1] = 8.5, 0.3
    for k in range(1, 6):                         # jaws close / open over 5 frames in the measured state
        if gm - 1 + k <= rm:
            gs[gm - 1 + k] = grip_open[gm - 1] + (8.5 - grip_open[gm - 1]) * k / 5
    img_q = np.c_[Q, gs]                          # pose seen in each image frame (for overlays)
    # timing: state(t) = pose(image t + lag); prepend rest path; action lead
    st = img_q[IMAGE_LAG:]
    ac_g = ga[IMAGE_LAG:]
    if TIME_SCALE != 1.0:
        n = int(round(len(st) * TIME_SCALE))
        u = np.linspace(0, len(st) - 1, n)
        st = np.stack([np.interp(u, np.arange(len(st)), st[:, j]) for j in range(6)], 1)
        ac_g = np.interp(u, np.arange(len(ac_g)), ac_g)
    pre = rest_path(REST, st[0])[:-1]
    post = rest_path(st[-1], REST)[1:]
    state = np.vstack([pre, st, post])
    ga_full = np.r_[pre[:, 5], ac_g, post[:, 5]]
    # action(t) = state(t + ACTION_LEAD), fractional lead by linear interpolation, held at the end
    u = np.minimum(np.arange(len(state)) + ACTION_LEAD, len(state) - 1)
    act = np.stack([np.interp(u, np.arange(len(state)), state[:, j]) for j in range(6)], 1)
    act[:, 5] = np.interp(u, np.arange(len(state)), ga_full)
    out = dict(state=state.astype(np.float32), action=act.astype(np.float32), image_frames=t, img_q=img_q.astype(np.float32),
               target=X.astype(np.float32), ik_resid=res.astype(np.float32), grasp_dwell=np.array(g), release_dwell=np.array(r),
               surface=surf, bowl_surface=bowl_surf, z_hand=z_hand, n_pre=len(pre), n_post=len(post), dwell_rule=dwell_rule, params=json.dumps(dict(IMAGE_LAG=IMAGE_LAG, ACTION_LEAD=ACTION_LEAD, TIME_SCALE=TIME_SCALE,
                                                     REST_PEAK_DEG_S=REST_PEAK_DEG_S, CARRY_FLOOR=CARRY_FLOOR, ROLL=ROLL,
                                                     anchor_block=bool(anchor and start is not None))))
    return out, "ok"


def rest_path(a, b):
    """Joint-space path a -> b (both endpoints included) with a cosine speed profile, peak REST_PEAK_DEG_S."""
    d = np.abs(b[:5] - a[:5]).max()
    n = max(int(np.ceil(np.pi / 2 * d / REST_PEAK_DEG_S * 30)), 2)
    w = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    return a + w[:, None] * (b - a)


def stats_traj(Q):
    P = np.array([gpoint(q)[0] for q in Q[:, :5]])
    v = np.linalg.norm(np.diff(P, axis=0), axis=1) * 30
    mv = v > 0.02
    return np.sum(v) / 30, float(np.median(v[mv])) if mv.any() else 0.0, mv.sum() / 30, P[:, 2].max()


def parse_keep(s):
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="0-19")
    ap.add_argument("--hand", default=str(ROOT / "outputs/hand_pose/hh3_pilot"))
    ap.add_argument("--out", default=str(ROOT / "outputs/benchmark/retarget_pilot"))
    ap.add_argument("--anchor-block", action="store_true", help="grasp point on the detected block, not the pinch")
    ap.add_argument("--positions", default=str(ROOT / "outputs/benchmark/hh3_pilot_start_positions.csv"),
                    help="CSV with episode, x, y (block) and bx, by (bowl) in 640x480 crop px")
    ap.add_argument("--surface", default="pilot", help="pilot: the hand-set SURFACE dict; auto: from WiLoR's grasp height")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--frames", default=None, help="folder with ep<NNN>/<frame>.jpg (decode_frames.py)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    starts, bowls, surfs, bsurfs = {}, {}, {}, {}
    for row in csv.DictReader(open(a.positions)):
        e = int(row["episode"])
        if row.get("keep") == "0":
            continue
        if row.get("surface"):                    # labels file (hh3_main_labels.csv): surfaces set by eye
            surfs[e], bsurfs[e] = row["surface"], row.get("bowl_surface") or "table"
        if row["x"] and (a.surface == "auto" or row.get("surface") or e not in SURFACE):
            starts[e] = np.array(C.crop_to_full(float(row["x"]), float(row["y"])))
        if row.get("bx"):
            bowls[e] = np.array(C.crop_to_full(float(row["bx"]), float(row["by"])))
    R = {}
    print(" ep  surf   frames  grasp   release  IK>1cm  max res  outside teleop range (frames, joints)   path m  speed m/s  moving s  peak z cm")
    for e in sorted(parse_keep(a.episodes)):
        H = np.load(Path(a.hand) / f"ep{e:03d}.npz")
        if surfs and e not in surfs:
            continue
        o, why = retarget(e, H, starts.get(e), a.anchor_block, bowls.get(e),
                          surfs.get(e, "auto" if a.surface == "auto" else None), bsurfs.get(e, "table"))
        if o is None:
            print(f" {e:2d}  failed: {why}"); continue
        np.savez_compressed(out / f"ep{e:03d}.npz", **o)
        R[e] = o
        st = o["state"]
        bad = (st < TELE_MIN) | (st > TELE_MAX)
        badj = [K.ARM[j] if j < 5 else "gripper" for j in range(6) if bad[:, j].any()]
        pl, sp, mvs, pz = stats_traj(o["img_q"])
        t0 = o["image_frames"][0]
        print(f" {e:2d}  {str(o['surface']):5s}  {len(st):5d}  {t0 + o['grasp_dwell'][0]:3d}-{t0 + o['grasp_dwell'][1]:<3d}  "
              f"{t0 + o['release_dwell'][0]:3d}-{t0 + o['release_dwell'][1]:<3d}  {np.mean(o['ik_resid'] > 0.01):5.1%}  "
              f"{o['ik_resid'].max() * 100:5.1f} cm  {bad.any(1).mean():5.1%} {badj}  {pl:6.2f}  {sp:7.3f}  {mvs:6.1f}  {pz * 100:6.1f}")
    allres = np.concatenate([o["ik_resid"] for o in R.values()])
    print(f"\nIK residual <= 1 cm on {np.mean(allres <= 0.01):.1%} of frames (pass if >= 95%); median {np.median(allres) * 1000:.1f} mm; "
          f"{len(R)}/{len(parse_keep(a.episodes))} episodes retargeted")
    S = np.array([stats_traj(o["img_q"]) for o in R.values()])
    print("hand (retargeted) path m, speed m/s, moving s, peak z cm: medians", np.round(np.median(S, 0) * [1, 1, 1, 100], 3))
    print("teleop bb3_tele (same measure):                                     [1.32 0.087 13.4 11.4 (carry peak)]")

    if a.sheet and a.frames:
        tiles = []
        for e in list(R)[::max(1, len(R) // 6)][:6]:
            o = R[e]; t = o["image_frames"]
            pts = np.array([gpoint(q)[0] for q in o["img_q"][:, :5]])
            uv = cv2.projectPoints(pts, RV, TV, KM, np.zeros(5))[0].reshape(-1, 2)
            H = np.load(Path(a.hand) / f"ep{e:03d}.npz")
            for k in ((o["grasp_dwell"][0] + o["grasp_dwell"][1]) // 2, (o["grasp_dwell"][1] + o["release_dwell"][0]) // 2):
                fr = int(t[k])
                im = cv2.imread(str(Path(a.frames) / f"ep{e:03d}" / f"{fr:05d}.jpg"))
                if im is None:
                    continue
                for p, q in zip(uv[:-1], uv[1:]):
                    cv2.line(im, tuple(np.int32(p)), tuple(np.int32(q)), (255, 200, 0), 2)
                # robot arm skeleton for the frame's pose
                F = ARM.fk(o["img_q"][k, :5], all_links=True)
                J = np.array([f[:3, 3] for f in F] + [gpoint(o["img_q"][k, :5])[0]])
                ju = cv2.projectPoints(J, RV, TV, KM, np.zeros(5))[0].reshape(-1, 2)
                for p, q in zip(ju[:-1], ju[1:]):
                    cv2.line(im, tuple(np.int32(p)), tuple(np.int32(q)), (0, 0, 255), 4)
                cv2.circle(im, tuple(np.int32(uv[k])), 14, (0, 0, 255), 3)
                if H["found"][fr]:
                    pin = (H["kp2d"][fr, 4] + H["kp2d"][fr, 8]) / 2
                    cv2.circle(im, tuple(np.int32(pin)), 8, (0, 255, 0), -1)
                lab = "grasp" if k <= o["grasp_dwell"][1] else "carry"
                z = gpoint(o["img_q"][k, :5])[0][2] * 100
                tiles.append(cv2.putText(cv2.resize(im, (640, 360)), f"ep{e} f{fr} {lab} z={z:.1f}cm", (8, 28), 0, 0.8, (0, 0, 255), 2))
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        p = ROOT / "outputs/benchmark/retarget_pilot_check.png"
        cv2.imwrite(str(p), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
        print("wrote", p)


if __name__ == "__main__":
    main()
