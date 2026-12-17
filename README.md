# so101-robot-learning

Robot learning on a low-cost SO-101 arm: teleoperated demonstrations, how policy quality scales with the
number of demos, imitation-learning policies (ACT, pi0.5, FLUX 3 action models), and real-arm evaluation, built on
[Hugging Face LeRobot](https://github.com/huggingface/lerobot) 0.7.

**Task:** "Put the black block in the mini bowl", at three difficulty levels (fixed block, varied
block and bowl positions, obstacles on the table).

## Rig
- Leader and follower SO-101 arms (Feetech STS3215 servos), driven through LeRobot.
- Two cameras: a wrist camera on the follower's gripper and a fixed scene webcam, recorded at 1920x1080
  and cropped and resized to 640x480 / 640x360 for training (`tinker/cams.py`, the same crop live and offline).
- Inference for ACT on a MacBook (MPS); training and the larger policies on a remote H100 machine,
  reached through `lerobot-policy-server`.

## What's here
| Area | Files |
|---|---|
| Data collection | `record/teleoperate.sh`, `record/record_dataset.sh`, `record/replay_episode.sh`, shared settings in `config.env` |
| Training copies | `data/make_cropped_dataset.py` (crop, resize, idle trimming, concatenation; episode keep lists build the data-scaling subsets) |
| Training and serving | `cluster/` (training script for any LeRobot policy, early stopping on validation loss, policy-server configs), `cluster/serving/` (FLUX 3 serving, latency and real-time-chunking checks) |
| Evaluation | `eval/eval_policy.sh`, `eval/run_l3_eval.sh` (fixed test setups, one row per trial in `evals.csv`), `eval/eval_offline.py` (action error by horizon on recorded episodes), `data/start_positions.py`, `eval/l3h_setups.py`, `eval/capture_setup.py` |
| Smoother motion | `tinker/smooth.py` (one-euro filter and rate limit on commands), `tinker/chunk.py` (Gaussian smoothing within ACT chunks and a crossfade between them), `eval/smoothness.py` (metrics) |
| Rig checks | `rig/align_camera.py`, `rig/align_wrist.py`, `rig/arm_positions.py`, `rig/calibrate_wrist_roll.py`, `rig/camera_fps.py`, `rig/probe_camera.py`, `rig/setup_help.py` |

## Setup
```bash
python3.13 -m venv .venv-0.7
.venv-0.7/bin/pip install "lerobot[feetech,training,core-scripts]==0.7.0"
cp remote.env.example remote.env   # only needed for remote training and serving
```
Ports, calibration ids, cameras and the crop live in `config.env`.

Run everything from the repo root, for example:
```bash
./record/teleoperate.sh
NUM_EPISODES=20 ./record/record_dataset.sh
.venv-0.7/bin/python data/make_cropped_dataset.py <dataset>
./eval/eval_policy.sh outputs/train/<run>/checkpoints/<step>/pretrained_model <run_name> 18
```
`cluster/` is copied as is to the training machine's `scripts/` folder (`rsync -rlt cluster/ <host>:<root>/scripts/`).

Not in the repo: datasets and checkpoints (`outputs/`).

## Credits
Built on LeRobot.

## License
MIT, see `LICENSE`.
