#!/usr/bin/env python3
"""Stage 4: retargeted hand demos -> a LeRobot training dataset with the teleop *_c640 copies' features.

Per episode of the hand recording (hh3_main) with a retarget.py output (state, action, image_frames, n_pre,
n_post):
- observation.state / action: the retargeted trajectory (30 fps, robot timing: rest path out, the tracked
  span stretched TIME_SCALE, rest path back).
- observation.images.scene: the hand recording's scene frame for each robot frame, with the MANO hand mesh
  rendered over the hand (EasyMimic, ICRA 2026: hand mesh rendered with random colours on human frames only;
  robot frames are left as they are). One random colour per episode, Lambert-shaded, from
  mano_vertices.py output. Then cropped and resized by tinker.cams.crop_resize with config.env's
  SCENE_CROP_*, as data/make_cropped_dataset.py and the live camera do. Image for robot frame i of the stretched
  span: tracked image round(u_i) (state(i) = pose seen in image i + IMAGE_LAG, so image i shows the scene
  IMAGE_LAG frames before the pose, as in teleop where the scene image trails the joints); the rest paths
  get the frames before / after the tracked span, spread evenly. Frames repeat where the span is stretched.
- observation.images.wrist: black (EasyMimic zero-pads the missing view).
Features, fps and robot type come from bb3_tele (as data/make_cropped_dataset.py would write them), so the
copy can be merged with or trained next to bb3_tele_c640.

Usage: .venv-0.7/bin/python hand2robot/make_hand_dataset.py --ret outputs/benchmark/retarget_main \
           [--src hh3_main] [--dst hh3_main_ret_c640] [--episodes 0-9] [--sheet]
"""

import argparse
import glob
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hand2robot"))
sys.path.insert(0, str(ROOT / "data"))
from make_cropped_dataset import SequentialVideo, load_config_env, parse_episodes  # noqa: E402
from tinker.cams import crop_resize  # noqa: E402

KEY = "observation.images.scene"
TASK = "Put the black block in the mini bowl"
LIGHT = np.array([0.3, -0.5, -0.8]) / np.linalg.norm([0.3, -0.5, -0.8])   # camera frame, from above-front


def episode_colour(e, seed):
    rng = np.random.default_rng([seed, e])
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(80, 256), rng.integers(90, 256)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(float)


def render(img, V, faces, K, dist, crop, colour):
    """Hand mesh V (778x3, camera frame, m) over img (crop-resized RGB), painter's algorithm, flat shading."""
    x, y, w, h, ow, oh = crop
    uv = cv2.projectPoints(V.astype(np.float64), np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
    uv = (uv - [x, y]) * [ow / w, oh / h]
    tri = V[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    shade = 0.35 + 0.65 * np.abs(nrm @ LIGHT)
    out = img.copy()
    for k in np.argsort(-tri[:, :, 2].mean(1)):          # far to near
        cv2.fillConvexPoly(out, np.round(uv[faces[k]] * 4).astype(np.int32),
                           tuple(float(c) for c in np.clip(colour * shade[k], 0, 255)), cv2.LINE_AA, shift=2)
    return out


def image_index(o, n_src):
    """Source frame per robot frame."""
    t = o["image_frames"].astype(int)
    n_pre, n_post = int(o["n_pre"]), int(o["n_post"])
    n_mid = len(o["state"]) - n_pre - n_post
    lag = json.loads(str(o["params"]))["IMAGE_LAG"]
    n_st = len(t) - lag                                   # tracked images that have a state (st = img_q[lag:])
    mid = t[np.round(np.linspace(0, n_st - 1, n_mid)).astype(int)]
    pre = np.round(np.linspace(0, t[0], n_pre + 1)[:-1]).astype(int)
    post = np.round(np.linspace(t[n_st - 1], n_src - 1, n_post + 1)[1:]).astype(int)
    return np.r_[pre, mid, post]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ret", required=True, help="retarget.py output folder")
    ap.add_argument("--src", default="hh3_main")
    ap.add_argument("--dst", default=None)
    ap.add_argument("--verts", default=None, help="mano_vertices.py output (default outputs/hand_pose_verts/<src>)")
    ap.add_argument("--episodes", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sheet", action="store_true", help="also write a check sheet of frames, no dataset")
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    env = load_config_env()
    g = lambda k: int(env[k])  # noqa: E731
    crop = (g("SCENE_CROP_X"), g("SCENE_CROP_Y"), g("SCENE_CROP_W"), g("SCENE_CROP_H"), g("SCENE_OUT_W"), g("SCENE_OUT_H"))
    wrist = np.zeros((g("WRIST_OUT_H"), g("WRIST_OUT_W"), 3), np.uint8)
    intr = json.loads((ROOT / "outputs/camera_check/scene_intrinsics.json").read_text())
    K, dist = np.array(intr["K"]), np.array(intr["dist_k1_k2_p1_p2_k3"], float).ravel()
    vdir = Path(a.verts or ROOT / "outputs/hand_pose_verts" / a.src)
    faces = np.load(vdir / "faces.npy")

    src = ROOT / "outputs/datasets" / a.src
    eps_meta = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(src / "meta/episodes/*/*.parquet")))])
    by_ep = {int(r["episode_index"]): r for _, r in eps_meta.iterrows()}
    have = sorted(int(Path(p).stem[2:]) for p in glob.glob(f"{a.ret}/ep*.npz"))
    eps = [e for e in have if a.episodes is None or e in set(parse_episodes(a.episodes))]
    dst_name = a.dst or f"{a.src}_ret_c640"
    dst = ROOT / "outputs/datasets" / dst_name

    if not a.sheet:
        if dst.exists():
            raise SystemExit(f"{dst} exists; not overwriting")
        info = json.loads((ROOT / "outputs/datasets/bb3_tele/meta/info.json").read_text())
        feats = {}
        for k in ("action", "observation.state", "observation.images.wrist", KEY):
            v = {kk: vv for kk, vv in info["features"][k].items() if kk != "info"}
            v["shape"] = tuple(v["shape"])
            if k == KEY:
                v["shape"] = (crop[5], crop[4], 3)
            if k == "observation.images.wrist":
                v["shape"] = wrist.shape
            feats[k] = v
        stage = Path.home() / "tmp/lerobot_staging" / dst_name
        if stage.exists():
            raise SystemExit(f"{stage} exists from an earlier failed run; remove it first")
        stage.parent.mkdir(parents=True, exist_ok=True)
        ds = LeRobotDataset.create(repo_id=f"{env.get('HF_USER', 'local')}/{dst_name}", fps=info["fps"], features=feats,
                                   robot_type=info.get("robot_type"), root=stage, use_videos=True,
                                   streaming_encoding=True, encoder_threads=2, encoder_queue_maxsize=2000)
    reader = SequentialVideo(src, KEY)
    emap, tiles, t0 = [], [], time.time()
    for e in eps:
        o = np.load(f"{a.ret}/ep{e:03d}.npz")
        r = by_ep[e]
        n_src = int(r["length"])
        frames = reader.episode(int(r[f"videos/{KEY}/chunk_index"]), int(r[f"videos/{KEY}/file_index"]),
                                float(r[f"videos/{KEY}/from_timestamp"]), n_src)
        V = np.load(vdir / f"ep{e:03d}.npz")["verts"].astype(np.float32)
        idx = image_index(o, n_src)
        assert len(idx) == len(o["state"]) and idx.min() >= 0 and idx.max() < n_src, (e, len(idx), len(o["state"]))
        colour = episode_colour(e, a.seed)
        cache = {}
        def image(i):
            if i not in cache:
                im = crop_resize(frames[i], *crop)
                if not np.isnan(V[i]).any():
                    im = render(im, V[i], faces, K, dist, crop, colour)
                cache[i] = im
            return cache[i]
        if a.sheet:
            gm = int(np.argmin(o["action"][:, 5] > 0.4) if (o["action"][:, 5] < 0.4).any() else len(idx) // 2)
            for j in (int(o["n_pre"]), gm, (gm + len(idx) - int(o["n_post"])) // 2):
                im = cv2.cvtColor(image(int(idx[j])), cv2.COLOR_RGB2BGR)
                import retarget as RT                     # robot gripper point for this frame's state (red ring)
                pnt = RT.gpoint(o["state"][j, :5])[0]
                u = cv2.projectPoints(pnt[None].astype(np.float64), RT.RV, RT.TV, RT.KM, dist)[0].reshape(2)
                u = (u - crop[:2]) * [crop[4] / crop[2], crop[5] / crop[3]]
                im = cv2.circle(im.copy(), (int(u[0]), int(u[1])), 12, (0, 0, 255), 3)
                tiles.append(cv2.putText(cv2.resize(im, (320, 240)), f"ep{e} f{j}->{idx[j]}", (6, 22), 0, 0.6, (0, 0, 255), 2))
            continue
        for s_, act, i in zip(o["state"], o["action"], idx):
            ds.add_frame({"observation.state": s_.astype(np.float32), "action": act.astype(np.float32),
                          KEY: image(int(i)), "observation.images.wrist": wrist, "task": TASK})
        ds.save_episode()
        emap.append(dict(episode=len(emap), source=a.src, source_episode=e, frames=len(idx),
                         source_frames=n_src, unique_images=len(cache), colour=colour.tolist()))
        print(f"ep {e:3d} -> {len(emap) - 1:3d}: {len(idx)} frames from {len(cache)} images; {time.time() - t0:.0f} s", flush=True)
    if a.sheet:
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        p = ROOT / f"outputs/benchmark/{dst_name}_check.png"
        cv2.imwrite(str(p), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
        print(f"wrote {p}")
        return
    ds.finalize()
    shutil.move(str(stage), str(dst))
    (ROOT / f"outputs/benchmark/{dst_name}_episode_map.json").write_text(json.dumps(emap, indent=1))
    chk = LeRobotDataset(f"local/{dst_name}", root=dst)
    print(f"wrote {dst}: {chk.num_episodes} episodes, {chk.num_frames} frames, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
