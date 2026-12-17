#!/usr/bin/env python3
"""WiLoR hand pose on decoded scene frames (Stage 2). Run on the pod with venv-hand, from the WiLoR folder.

Per frame: hand detector (WiLoR's YOLO) -> WiLoR on the best right-hand box (left-hand boxes ignored: the
user's left hand rests in view; frames without a right-hand box get found=False) -> 21 keypoints (OpenPose
hand order: 0 wrist, 4 thumb tip, 8 index tip) in 3D camera coordinates and 2D full-frame pixels, plus
MANO parameters. The crop-to-full camera conversion uses this webcam's real intrinsics
(outputs/camera_check/scene_intrinsics.json) instead of WiLoR's default 5000 px crop focal, so the
depth is metric up to WiLoR's assumed hand size; Stage 2 anchors it to the table afterwards.

Writes <out>/<dataset>/ep<NNN>.npz with arrays over frames: frame, found, det_conf, is_right, n_hands,
bbox (x0,y0,x1,y1), kp3d (21x3 m, camera frame), kp2d (21x2 px), cam_t (3), global_orient (3x3),
hand_pose (15x3x3), betas (10).

Usage (pod): cd $T/models/wilor/WiLoR && PYTHONPATH=. $T/env/venv-hand/bin/python $T/scripts/hand2robot/hand_pose.py \
    --frames $T/tmp/frames/hh3_pilot --intrinsics $T/scripts/scene_intrinsics.json --out $T/hand_pose [--episodes 0-2]
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from wilor.datasets.vitdet_dataset import ViTDetDataset
from wilor.models import load_wilor
from wilor.utils import recursive_to


def parse_keep(s):
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def cam_crop_to_full(cam_bbox, box_center, box_size, f, cx0, cy0):
    """WiLoR/HaMeR's crop camera (s, tx, ty) to a full-image translation, with a real principal point."""
    bs = box_size * cam_bbox[:, 0] + 1e-9
    tz = 2 * f / bs
    tx = 2 * (box_center[:, 0] - cx0) / bs + cam_bbox[:, 1]
    ty = 2 * (box_center[:, 1] - cy0) / bs + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="folder of ep<NNN>/ JPEG folders (decode_frames.py)")
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", default=None)
    ap.add_argument("--det-conf", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    intr = json.loads(Path(a.intrinsics).read_text())
    Kmat = np.array(intr["K"])
    f, cx0, cy0 = float(Kmat[0, 0]), float(Kmat[0, 2]), float(Kmat[1, 2])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_wilor(checkpoint_path="./pretrained_models/wilor_final.ckpt", cfg_path="./pretrained_models/model_config.yaml")
    model = model.to(dev).eval()
    det = YOLO("./pretrained_models/detector.pt")

    src = Path(a.frames)
    out = Path(a.out) / src.name
    out.mkdir(parents=True, exist_ok=True)
    keep = parse_keep(a.episodes) if a.episodes else None
    for ed in sorted(src.glob("ep*")):
        e = int(ed.name[2:])
        if keep is not None and e not in keep:
            continue
        of = out / f"{ed.name}.npz"
        if of.exists():
            continue
        files = sorted(ed.glob("*.jpg"))
        n = len(files)
        R = dict(frame=np.array([int(p.stem) for p in files]), found=np.zeros(n, bool), det_conf=np.zeros(n, np.float32),
                 is_right=np.zeros(n, bool), n_hands=np.zeros(n, np.int16), bbox=np.full((n, 4), np.nan, np.float32),
                 kp3d=np.full((n, 21, 3), np.nan, np.float32), kp2d=np.full((n, 21, 2), np.nan, np.float32),
                 cam_t=np.full((n, 3), np.nan, np.float32), global_orient=np.full((n, 3, 3), np.nan, np.float32),
                 hand_pose=np.full((n, 15, 3, 3), np.nan, np.float32), betas=np.full((n, 10), np.nan, np.float32))
        t0 = time.time()
        for b0 in range(0, n, a.batch):
            imgs = [cv2.imread(str(p)) for p in files[b0:b0 + a.batch]]
            dets = det(imgs, conf=a.det_conf, verbose=False)
            items, idx = [], []
            for k, (img, d) in enumerate(zip(imgs, dets)):
                i = b0 + k
                cls = d.boxes.cls.cpu().numpy()          # 1 = right hand
                R["n_hands"][i] = len(cls)
                cand = np.nonzero(cls > 0.5)[0]
                if len(cand) == 0:                       # right hand only: the user's left hand rests in view
                    continue
                conf = d.boxes.conf.cpu().numpy()
                j = cand[np.argmax(conf[cand])]
                box = d.boxes.xyxy.cpu().numpy()[j]
                R["det_conf"][i] = conf[j]
                R["bbox"][i] = box
                items.append(ViTDetDataset(cfg, img, box[None], np.array([1.0]), rescale_factor=2.0)[0])
                idx.append(i)
            if not items:
                continue
            batch = recursive_to(torch.utils.data.default_collate(items), dev)
            with torch.no_grad():
                o = model(batch)
            cam = o["pred_cam"].clone()                  # right hands only, so no x flip is needed
            t = cam_crop_to_full(cam, batch["box_center"].float(), batch["box_size"].float(), f, cx0, cy0).cpu().numpy()
            j3 = o["pred_keypoints_3d"].cpu().numpy()
            mp = o["pred_mano_params"]
            go = mp["global_orient"].reshape(len(idx), 3, 3).cpu().numpy()
            hp = mp["hand_pose"].reshape(len(idx), 15, 3, 3).cpu().numpy()
            be = mp["betas"].reshape(len(idx), 10).cpu().numpy()
            for m, i in enumerate(idx):
                X = j3[m] + t[m]
                R["found"][i] = True
                R["is_right"][i] = True
                R["kp3d"][i] = X
                R["kp2d"][i] = X[:, :2] / X[:, 2:3] * f + np.array([cx0, cy0])
                R["cam_t"][i] = t[m]
                R["global_orient"][i] = go[m]
                R["hand_pose"][i] = hp[m]
                R["betas"][i] = be[m]
        np.savez_compressed(of, **R)
        print(f"{src.name} {ed.name}: {n} frames, right hand found in {R['found'].mean():.1%}, "
              f"{n / (time.time() - t0):.1f} fps", flush=True)


if __name__ == "__main__":
    main()
