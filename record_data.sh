#!/usr/bin/env bash
# SO-101 leader-follower data recording.
#
# Prereqs:
#   1. ./teleoperate.sh works end-to-end (calibration done, both cameras live).
#   2. If PUSH_TO_HUB=true: run `hf auth login` first. Never paste your token
#      into this file or into git.
#
# Keyboard during recording:
#   right arrow  -> end episode early, go to reset phase
#   left arrow   -> re-record current episode (discards buffer)
#   esc          -> stop session and finalize dataset
set -euo pipefail

cd "$(dirname "$0")"

# ---- Hardware (verified) -----------------------------------------------------
LEADER_PORT=/dev/tty.usbmodem5B141157671
FOLLOWER_PORT=/dev/tty.usbmodem5B141106511
LEADER_ID=leader_trump
FOLLOWER_ID=follower_maga

# ---- Dataset (override via env vars) -----------------------------------------
HF_USER="${HF_USER:-$(NO_COLOR=1 hf auth whoami 2>/dev/null | awk -F': *' 'NR==1 {print $2}' | tr -d '[:cntrl:]' || true)}"  # || true: a failed lookup (offline, SSL error) must not abort under set -e
HF_USER="${HF_USER:-anonymous}"
DATASET_NAME="${DATASET_NAME:-so101recordtest_3}"
TASK="${TASK:-Grab the black cube}"
NUM_EPISODES="${NUM_EPISODES:-10}"
EPISODE_TIME_S="${EPISODE_TIME_S:-60}"
RESET_TIME_S="${RESET_TIME_S:-10}"
FPS="${FPS:-30}"
PUSH_TO_HUB="${PUSH_TO_HUB:-false}"
DATASET_ROOT="${DATASET_ROOT:-$PWD/outputs/datasets/${DATASET_NAME}}"

CAMERAS='{"cam0": {"type": "opencv", "index_or_path": 0, "fps": 30, "width": 1920, "height": 1080}, "cam1": {"type": "opencv", "index_or_path": 1, "fps": 30, "width": 1920, "height": 1080}}'

echo "Recording '${HF_USER}/${DATASET_NAME}' -> ${DATASET_ROOT}"
echo "  leader:    ${LEADER_PORT}  (id=${LEADER_ID})"
echo "  follower:  ${FOLLOWER_PORT} (id=${FOLLOWER_ID})"
echo "  cameras:   cam0=0, cam1=1 @ 1920x1080@${FPS}"
echo "  episodes:  ${NUM_EPISODES} x ${EPISODE_TIME_S}s record (+${RESET_TIME_S}s reset)"
echo "  task:      ${TASK}"
echo "  push:      ${PUSH_TO_HUB}"
echo

exec .venv/bin/lerobot-record \
    --robot.type=so101_follower \
    --robot.port="${FOLLOWER_PORT}" \
    --robot.id="${FOLLOWER_ID}" \
    --robot.cameras="${CAMERAS}" \
    --teleop.type=so101_leader \
    --teleop.port="${LEADER_PORT}" \
    --teleop.id="${LEADER_ID}" \
    --dataset.repo_id="${HF_USER}/${DATASET_NAME}" \
    --dataset.root="${DATASET_ROOT}" \
    --dataset.single_task="${TASK}" \
    --dataset.num_episodes="${NUM_EPISODES}" \
    --dataset.episode_time_s="${EPISODE_TIME_S}" \
    --dataset.reset_time_s="${RESET_TIME_S}" \
    --dataset.fps="${FPS}" \
    --dataset.push_to_hub="${PUSH_TO_HUB}" \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2 \
    --display_data=true \
    --display_compressed_images=true