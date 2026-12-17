#!/usr/bin/env python3
"""MANO hand mesh vertices per frame from hand_pose.py output, for rendering the hand overlay (Stage 4).

Runs WiLoR's own MANO layer (the one its forward pass uses, pose2rot=False) on the saved global_orient,
hand_pose and betas, adds the saved full-image camera translation, and checks the joints against the saved
kp3d. Writes <out>/<dataset>/ep<NNN>.npz with verts (n, 778, 3) float16 in metres, camera frame (NaN where no
hand), and faces.npy once per dataset.

Usage (pod, venv-hand, from the WiLoR folder):
  cd $T/models/wilor/WiLoR && PYTHONPATH=. $T/env/venv-hand/bin/python $T/scripts/hand2robot/mano_vertices.py \
      --hand $T/hand_pose/hh3_main --out $T/hand_pose_verts
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from wilor.models import load_wilor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", required=True, help="hand_pose.py output folder of one dataset")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, _ = load_wilor(checkpoint_path="./pretrained_models/wilor_final.ckpt", cfg_path="./pretrained_models/model_config.yaml")
    mano = model.mano.eval()
    src = Path(a.hand)
    out = Path(a.out) / src.name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "faces.npy", np.asarray(mano.faces, np.int32))
    worst = 0.0
    for f in sorted(src.glob("ep*.npz")):
        H = np.load(f)
        n = len(H["found"])
        V = np.full((n, 778, 3), np.nan, np.float16)
        idx = np.where(H["found"])[0]
        for s in range(0, len(idx), 512):
            i = idx[s:s + 512]
            with torch.no_grad():
                o = mano(global_orient=torch.from_numpy(H["global_orient"][i]).float()[:, None],
                         hand_pose=torch.from_numpy(H["hand_pose"][i]).float(),
                         betas=torch.from_numpy(H["betas"][i]).float(), pose2rot=False)
            t = H["cam_t"][i][:, None]
            V[i] = (o.vertices.numpy() + t).astype(np.float16)
            worst = max(worst, float(np.abs(o.joints.numpy() + t - H["kp3d"][i]).max()))
        np.savez_compressed(out / f.name, verts=V)
        print(f"{f.name}: {len(idx)}/{n} frames; joints vs saved kp3d max diff so far {worst * 1000:.2f} mm", flush=True)


if __name__ == "__main__":
    main()
