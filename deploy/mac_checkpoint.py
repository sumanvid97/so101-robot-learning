#!/usr/bin/env python3
"""Make a CUDA-trained LeRobot checkpoint run on the Mac (MPS), and check it.

Usage: .venv-0.7/bin/python deploy/mac_checkpoint.py <src pretrained_model dir> <dst pretrained_model dir>

Copies the inference files (weights, config, pre/post-processor pipelines and their stats;
not train_config.json or optimizer state), rewrites every "device": "cuda..." setting to
"mps", then loads the copy with LeRobot and runs one prediction on a frame of the
training copy named in train_config.json (falls back to block_bowl_pilot_c640).
"""

import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # repo root
FILES = ["config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"]


def set_device(obj, device):
    """Recursively replace CUDA device strings; return how many were changed."""
    n = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "device" and isinstance(v, str) and v.startswith("cuda"):
                obj[k] = device
                n += 1
            else:
                n += set_device(v, device)
    elif isinstance(obj, list):
        for v in obj:
            n += set_device(v, device)
    return n


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if dst.exists():
        raise SystemExit(f"{dst} already exists")
    dst.mkdir(parents=True)
    for f in FILES + [p.name for p in src.glob("policy_*processor*.safetensors")]:
        shutil.copy2(src / f, dst / f)
    changed = 0
    for f in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
        cfg = json.loads((dst / f).read_text())
        changed += set_device(cfg, "mps")
        (dst / f).write_text(json.dumps(cfg, indent=4))
    print(f"copied to {dst}; device settings changed to mps: {changed}")

    # Check: load and predict one chunk on MPS, through LeRobot's own processors.
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    dataset = "block_bowl_pilot_c640"
    tc = src / "train_config.json"
    if tc.exists():
        dataset = Path(json.loads(tc.read_text())["dataset"]["root"]).name
    root = HERE / "outputs" / "datasets" / dataset
    if not root.exists():
        dataset, root = "block_bowl_pilot_c640", HERE / "outputs" / "datasets" / "block_bowl_pilot_c640"
    policy = ACTPolicy.from_pretrained(str(dst)).to("mps").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(dst))
    item = LeRobotDataset(f"local/{dataset}", root=root)[100]
    batch = {k: v for k, v in item.items() if k.startswith("observation.")}
    batch["task"] = item["task"]
    with torch.inference_mode():
        out = policy.predict_action_chunk(pre(batch))
        out = out["action"] if isinstance(out, dict) else out
        actions = post(out)
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            o = policy.predict_action_chunk(pre(batch))
        torch.mps.synchronize()
    ms = (time.perf_counter() - t0) / 10 * 1000
    print(f"check on {dataset}[100]: device {policy.config.device}, chunk {tuple(actions.shape)}, "
          f"first action {[round(float(x), 1) for x in actions.reshape(-1, actions.shape[-1])[0]]}, "
          f"recorded {[round(float(x), 1) for x in item['action']]}; {ms:.0f} ms per chunk (preprocess + model)")


if __name__ == "__main__":
    main()
