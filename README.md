# so101-robot-learning

Robot learning on a low-cost SO-101 arm: teleoperated demonstrations, how policy quality scales with the
number of demos, bare-hand demonstrations retargeted to the robot, imitation-learning policies (ACT, pi0.5,
FLUX 3 action models), and real-arm evaluation, built on
[Hugging Face LeRobot](https://github.com/huggingface/lerobot) 0.7.

**Task:** "Put the black block in the mini bowl", at three difficulty levels (fixed block, varied
block and bowl positions, obstacles on the table).

## Rig
- Leader and follower SO-101 arms (Feetech STS3215 servos), driven through LeRobot.
- Two cameras: a wrist camera on the follower's gripper and a fixed scene webcam, recorded at 1920x1080
  and cropped and resized to 640x480 / 640x360 for training (`tinker_cams/`, the same crop live and offline).
- Inference for ACT on a MacBook (MPS); training and the larger policies on a remote H100 machine,
  reached through `lerobot-policy-server`.

## What's here
| Area | Files |
|---|---|
| Data collection | `teleoperate.sh`, `record_dataset.sh`, `replay_episode.sh`, `record_human.py` (bare-hand demos, scene camera only), shared settings in `config.env` |
| Training copies | `make_cropped_dataset.py` (crop, resize, idle trimming, concatenation; episode keep lists build the data-scaling subsets) |
| Training and serving | `cluster/` (training script for any LeRobot policy, early stopping on validation loss, policy-server configs), `tinker_serving/` (FLUX 3 serving, latency and real-time-chunking checks) |
| Evaluation | `eval_policy.sh`, `run_l3_eval.sh` (fixed test setups, one row per trial in `evals.csv`), `eval_offline.py` (action error by horizon on recorded episodes), `start_positions.py`, `l3h_setups.py`, `capture_setup.py` |
| Smoother motion | `tinker_smooth.py` (one-euro filter and rate limit on commands), `tinker_chunk.py` (Gaussian smoothing within ACT chunks and a crossfade between them), `smoothness.py` (metrics) |
| Hand demos to robot demos | `hand2robot/`: SO-101 forward and inverse kinematics from the URDF, scene-camera calibration in the robot frame, WiLoR hand pose, retargeting hand trajectories to joint trajectories, building hand-only and mixed hand + teleop training sets |
| Rig checks | `align_camera.py`, `align_wrist.py`, `arm_positions.py`, `calibrate_wrist_roll.py`, `camera_fps.py`, `probe_camera.py`, `setup_help.py` |

## Setup
```bash
python3.13 -m venv .venv-0.7
.venv-0.7/bin/pip install "lerobot[feetech,training,core-scripts]==0.7.0"
cp remote.env.example remote.env   # only needed for remote training and serving
```
Ports, calibration ids, cameras and the crop live in `config.env`.

Not in the repo: datasets and checkpoints (`outputs/`), and the MANO hand model, which its license
does not allow redistributing (register at https://mano.is.tue.mpg.de to get it).

## Credits
SO-101 robot model from TheRobotStudio's SO-ARM100 (Apache 2.0), see `models/so101/NOTICE.md`.
Built on LeRobot; hand pose from WiLoR; hand model MANO.

## License
MIT for the code in this repo (see `LICENSE`). The SO-101 model files keep their Apache 2.0 license.
