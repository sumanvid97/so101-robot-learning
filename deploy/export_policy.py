#!/usr/bin/env python3
"""Export an ACT checkpoint to one self-contained TorchScript file, and verify it.

Usage: .venv-0.7/bin/python deploy/export_policy.py <pretrained_model dir> <out_dir>

The exported module needs only `torch` to load (no LeRobot). It folds in the checkpoint's
normalization, so it takes and returns physical units:
    actions = model(state, wrist, scene)
      state  float32 [B, 6]            joint positions in degrees, gripper 0-100,
                                       order: shoulder_pan, shoulder_lift, elbow_flex,
                                       wrist_flex, wrist_roll, gripper
      wrist  float32 [B, 3, 360, 640]  RGB in [0, 1], wrist camera resized from 1920x1080
      scene  float32 [B, 3, 480, 640]  RGB in [0, 1], webcam cropped (SCENE_CROP_* in
                                       config.env) and resized, exactly as tinker.cams does
      actions float32 [B, 100, 6]      next 100 joint targets at 30 Hz, same units/order
Writes <out_dir>/act_policy.ts (CPU, fp32) and <out_dir>/act_policy.json (contract), then
checks the file against LeRobot's own pipeline on held-out frames, and loads it in a fresh
process that imports only torch.
"""

import json
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1]  # repo root


def find_stats(pipeline, kind: str) -> dict:
    for step in pipeline.steps:
        if hasattr(step, "_tensor_stats") and step._tensor_stats:
            return {k: {s: t.detach().float().cpu().clone() for s, t in v.items()} for k, v in step._tensor_stats.items()}, step.eps
    raise RuntimeError(f"no normalizer step found in the {kind} pipeline")


class ACTInference(nn.Module):
    def __init__(self, act_model: nn.Module, image_keys: list[str], pre_stats: dict, post_stats: dict, eps: float):
        super().__init__()
        self.act = act_model
        self.image_keys = image_keys  # order the model was trained with
        self.eps = eps
        self.register_buffer("state_mean", pre_stats["observation.state"]["mean"].reshape(1, -1))
        self.register_buffer("state_std", pre_stats["observation.state"]["std"].reshape(1, -1))
        for i, k in enumerate(image_keys):
            self.register_buffer(f"img{i}_mean", pre_stats[k]["mean"].reshape(1, 3, 1, 1))
            self.register_buffer(f"img{i}_std", pre_stats[k]["std"].reshape(1, 3, 1, 1))
        self.register_buffer("act_mean", post_stats["action"]["mean"].reshape(1, 1, -1))
        self.register_buffer("act_std", post_stats["action"]["std"].reshape(1, 1, -1))

    def forward(self, state: torch.Tensor, wrist: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        images = {"observation.images.wrist": wrist, "observation.images.scene": scene}
        normed = []
        for i, k in enumerate(self.image_keys):
            normed.append((images[k] - getattr(self, f"img{i}_mean")) / (getattr(self, f"img{i}_std") + self.eps))
        batch = {"observation.state": (state - self.state_mean) / (self.state_std + self.eps),
                 "observation.images": normed}
        actions = self.act(batch)[0]
        return actions * self.act_std + self.act_mean


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    policy = ACTPolicy.from_pretrained(str(src)).to("cpu").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(src),
                                         preprocessor_overrides={"device_processor": {"device": "cpu"}})
    pre_stats, eps = find_stats(pre, "pre")
    post_stats, _ = find_stats(post, "post")
    image_keys = list(policy.config.image_features)
    wrapper = ACTInference(policy.model, image_keys, pre_stats, post_stats, eps).eval()

    ds = LeRobotDataset("local/block_bowl_pilot_c640", root=HERE / "outputs" / "datasets" / "block_bowl_pilot_c640")
    items = [ds[i] for i in (0, 1500, 3000, 4500, 5800)]
    ex = (torch.stack([it["observation.state"] for it in items]),
          torch.stack([it["observation.images.wrist"] for it in items]),
          torch.stack([it["observation.images.scene"] for it in items]))
    def trace_to(device: str, path: Path) -> None:
        # Trace on the target device: a frozen graph moved between devices later fails on MPS
        # (it hits a float64 conversion), so each device gets its own file.
        w = wrapper.to(device)
        with torch.inference_mode():
            traced = torch.jit.trace(w, tuple(t.to(device) for t in ex), check_trace=False)
        torch.jit.freeze(traced.eval()).save(str(path))
        wrapper.to("cpu")

    ts_path = out / "act_policy.ts"  # CPU; also loads on CUDA with map_location="cuda"
    trace_to("cpu", ts_path)
    mps_path = out / "act_policy_mps.ts"
    if torch.backends.mps.is_available():
        trace_to("mps", mps_path)

    # Verify against LeRobot's own pipeline (pre -> predict_action_chunk -> post).
    with torch.inference_mode():
        ref = []
        for it in items:
            obs = {k: v for k, v in it.items() if k.startswith("observation.")}
            obs["task"] = it["task"]
            ref.append(post(policy.predict_action_chunk(pre(obs)))[0])
        ref = torch.stack(ref)
        got = torch.jit.load(str(ts_path))(*ex)
        mps_diff = None
        if mps_path.exists():
            got_mps = torch.jit.load(str(mps_path))(*(t.to("mps") for t in ex)).cpu()
            mps_diff = float((got_mps - ref).abs().max())
    diff = (got - ref).abs()
    contract = {
        "source_checkpoint": str(src),
        "inputs": {"state": [None, 6], "wrist": [None, 3, 360, 640], "scene": [None, 3, 480, 640]},
        "output": [None, int(policy.config.chunk_size), 6],
        "units": "degrees for joints, 0-100 for gripper; images RGB float in [0,1]",
        "joint_order": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
        "fps": 30, "image_keys_order": image_keys,
        "camera_preprocessing": "see tinker.cams.crop_resize and SCENE_CROP_*/WRIST_OUT_* in config.env",
        "files": {"act_policy.ts": "CPU (load with map_location='cuda' on a GPU server)",
                  "act_policy_mps.ts": "Apple GPU (MPS), traced on MPS"},
        "verification_vs_lerobot": {"frames": len(items), "cpu_max_abs_diff": float(diff.max()),
                                    "cpu_mean_abs_diff": float(diff.mean()), "mps_max_abs_diff": mps_diff},
    }
    (out / "act_policy.json").write_text(json.dumps(contract, indent=2))
    print(f"wrote {ts_path} ({ts_path.stat().st_size / 1e6:.0f} MB) and {mps_path.name}; vs LeRobot pipeline on "
          f"{len(items)} frames: CPU max abs diff {diff.max():.2e} (mean {diff.mean():.2e}), MPS max {mps_diff} (degrees)")

    # Load each file in a fresh process with torch only (no lerobot import) and time it.
    # TorchScript optimizes over the first few calls, so warm up before timing.
    code = "\n".join([
        "import sys, time, torch",
        "path, dev = sys.argv[1], sys.argv[2]",
        "m = torch.jit.load(path)",
        "x = [t.to(dev) for t in (torch.zeros(1, 6), torch.rand(1, 3, 360, 640), torch.rand(1, 3, 480, 640))]",
        "sync = torch.mps.synchronize if dev == 'mps' else (lambda: None)",
        "with torch.inference_mode():",
        "    for _ in range(5): y = m(*x)",
        "    sync(); t = time.perf_counter()",
        "    for _ in range(20): m(*x)",
        "    sync()",
        "print(f'{dev}: torch-only load ok, out {tuple(y.shape)}, lerobot imported: {\"lerobot\" in sys.modules}, '",
        "      f'{(time.perf_counter() - t) / 20 * 1000:.1f} ms per chunk (after 5 warm-up calls)')",
    ])
    for path, dev in ((ts_path, "cpu"), (mps_path, "mps")):
        if path.exists():
            r = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", code, str(path), dev],
                               capture_output=True, text=True)
            print(r.stdout.strip() or r.stderr.strip()[-1500:])


if __name__ == "__main__":
    main()
