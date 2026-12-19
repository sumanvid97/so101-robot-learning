#!/usr/bin/env bash
# Run a trained policy on the follower and record every trial as an eval dataset.
# No leader arm is used. Hardware and task come from config.env.
#
# Usage: ./eval/eval_policy.sh <policy_path> <run_name> [num_trials] [extra lerobot args...]
#   extra args go to lerobot-rollout/record as is, e.g. --policy.n_action_steps=25
#   policy_path  e.g. outputs/train/act_pilot/checkpoints/last/pretrained_model
#   run_name     names the dataset: outputs/datasets/eval_<run_name>
#   num_trials   defaults to 18
#
# Block start spot and bowl spot are fixed (taped). During each reset, put the
# block back on its taped spot and park the arm in its rest pose. Log one row
# per trial in evals.csv, in order, so row k matches episode k of the eval dataset.
#
# Keyboard: right arrow ends a trial early, left arrow redoes it, esc stops, space bar = safety stop (holds the arm).
set -euo pipefail

cd "$(dirname "$0")/.."  # repo root
# shellcheck source=config.env
source ./config.env

POLICY_PATH="${1:?usage: ./eval/eval_policy.sh <policy_path> <run_name> [num_trials]}"
RUN_NAME="${2:?usage: ./eval/eval_policy.sh <policy_path> <run_name> [num_trials]}"
NUM_TRIALS="${3:-18}"
if [ $# -ge 3 ]; then shift 3; else shift $#; fi   # what is left in "$@" is passed through
EVAL_NAME="eval_${RUN_NAME}"
EVAL_ROOT="$PWD/outputs/datasets/${EVAL_NAME}"
: "${EVAL_RESET_TIME_S:=5}"   # after the arm's 1 s return to its start pose (5 s since 2026-11-25; was 20)
: "${POLICY_DEVICE:=mps}"
# RESUME=true adds num_trials more trials to an existing eval_<run_name> (e.g. after a stopped run).
: "${RESUME:=false}"
# Rerun viewer off by default: when it falls behind, logging blocks the control loop and the arm
# stops mid-trial (seen 2026-11-25). DISPLAY_DATA=true to watch live.
: "${DISPLAY_DATA:=false}"

if [ -e "${EVAL_ROOT}" ] && [ "${RESUME}" != true ]; then
    echo "${EVAL_ROOT} already exists. Pick another run_name, or RESUME=true to add trials to it." >&2
    exit 1
fi
if [ "${RESUME}" = true ] && [ ! -e "${EVAL_ROOT}" ]; then
    echo "RESUME=true but ${EVAL_ROOT} does not exist." >&2
    exit 1
fi

echo "Evaluating ${POLICY_PATH} on ${POLICY_DEVICE} (INFERENCE=${INFERENCE:-local})"
echo "  follower:  ${FOLLOWER_PORT} (id=${FOLLOWER_ID})"
echo "  cameras:   wrist=${CAM_WRIST_INDEX} -> ${WRIST_OUT_W}x${WRIST_OUT_H}, scene=${CAM_SCENE_INDEX} -> crop ${SCENE_CROP_W}x${SCENE_CROP_H}+${SCENE_CROP_X}+${SCENE_CROP_Y} -> ${SCENE_OUT_W}x${SCENE_OUT_H}"
echo "             (same crop/resize as data/make_cropped_dataset.py; the policy must be trained on a *_c640 copy)"
echo "  trials:    ${NUM_TRIALS} x ${EPISODE_TIME_S}s (+${EVAL_RESET_TIME_S}s reset)"
echo "  task:      ${TASK}"
echo "  saving to: ${EVAL_ROOT}"
echo

# lerobot 0.5 runs policies through lerobot-record; 0.7+ only through lerobot-rollout
# (episodic strategy: one recorded episode per trial, arm returns to its start pose between
# trials). tinker/run.py registers the opencv_crop camera type, then runs that CLI.
LEROBOT_MINOR=$("${LEROBOT_VENV}/bin/python" -c "import importlib.metadata as m; v=m.version('lerobot').split('.'); print(int(v[0])*100+int(v[1]))")
# INFERENCE=remote: the policy runs in lerobot-policy-server on the pod (see cluster/server_act.yaml),
# reached through `ssh -N -L 7447:127.0.0.1:7447 "$TINKER_REMOTE_HOST"` (host set in remote.env);
# policy_path is then only a label, the server's --model.repo_or_path decides the model. LeRobot rejects
# --policy.path/--device here. DEPLOYMENT picks the server deployment: tinker-act (cluster/server_act.yaml),
# tinker-pi05 (cluster/server_pi05.yaml, needs the --rename_map below), tinker-flux3 (cluster/serve_flux3.sh).
# Safety layer (tinker/safety.py): on unless SAFETY=off; one JSON line per trial in outputs/safety/eval_<run>.jsonl.
: "${SAFETY:=on}"
: "${SAFETY_LOG:=$PWD/outputs/safety/${EVAL_NAME}.jsonl}"
export SAFETY SAFETY_LOG
# LOCAL_ENGINE=async (lerobot 0.7, local policies): LeRobot's background-thread engine in plain chunk mode
# (--inference.type=rtc with RTC off), so the next chunk is computed while the old one plays (no stall at the switch).
# QUEUE_THRESHOLD = steps left when it asks for the next chunk. Use with QUEUE_SMOOTH="sigma=2,fade=20".
: "${LOCAL_ENGINE:=sync}"
: "${QUEUE_THRESHOLD:=25}"
: "${INFERENCE:=local}"
: "${DEPLOYMENT:=tinker-act}"
REPO_NAME="${EVAL_NAME}"
# lerobot-rollout (0.7+) only creates datasets whose name starts with rollout_; the folder stays eval_<run>.
[ "${INFERENCE}" = remote ] || [ "${LEROBOT_MINOR}" -ge 7 ] && REPO_NAME="rollout_${EVAL_NAME}"
if [ "${INFERENCE}" = remote ]; then
    RUNNER=(rollout --strategy.type=episodic --inference.type=remote --inference.deployment="${DEPLOYMENT}"
            --inference.semantics=so101-degrees-gripper-percent-v1 --inference.encoding=jpeg)
    POLICY_ARGS=()
elif [ "${LEROBOT_MINOR}" -ge 7 ]; then
    RUNNER=(rollout --strategy.type=episodic --device="${POLICY_DEVICE}")   # explicit: CUDA-trained checkpoints say cuda
    [ "${LOCAL_ENGINE}" = async ] && RUNNER+=(--inference.type=rtc --inference.rtc.enabled=false
                                              --inference.queue_threshold="${QUEUE_THRESHOLD}")
    POLICY_ARGS=(--policy.path="${POLICY_PATH}")
else
    RUNNER=(record --policy.device="${POLICY_DEVICE}")
    POLICY_ARGS=(--policy.path="${POLICY_PATH}")
fi
echo "  lerobot:   ${LEROBOT_VENV} -> ${RUNNER[*]}"
echo "  safety:    SAFETY=${SAFETY}, log ${SAFETY_LOG} (space bar = stop and hold)"
echo "  smoothing: QUEUE_SMOOTH=${QUEUE_SMOOTH:-off} CHUNK_SMOOTH=${CHUNK_SMOOTH:-off} SMOOTH=${SMOOTH:-off}"
exec "${LEROBOT_VENV}/bin/python" -m tinker.run "${RUNNER[@]}" \
    --robot.type=so101_follower \
    --robot.port="${FOLLOWER_PORT}" \
    --robot.id="${FOLLOWER_ID}" \
    --robot.cameras="${EVAL_CAMERAS_JSON}" \
    ${POLICY_ARGS[@]+"${POLICY_ARGS[@]}"} \
    --dataset.repo_id="${HF_USER}/${REPO_NAME}" \
    --dataset.root="${EVAL_ROOT}" \
    --dataset.single_task="${TASK}" \
    --dataset.num_episodes="${NUM_TRIALS}" \
    --dataset.episode_time_s="${EPISODE_TIME_S}" \
    --dataset.reset_time_s="${EVAL_RESET_TIME_S}" \
    --dataset.fps="${CAM_FPS}" \
    --dataset.push_to_hub=false \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2 \
    --resume="${RESUME}" \
    --display_data="${DISPLAY_DATA}" \
    --display_compressed_images=true \
    ${@+"$@"}
