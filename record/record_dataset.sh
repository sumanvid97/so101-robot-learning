#!/usr/bin/env bash
# SO-101 leader-follower teleop data collection (mirrors the lerobot il_robots
# guide: https://huggingface.co/docs/lerobot/en/il_robots).
#
# Recommended order:
#   1. Run rig/setup_help.py to find ports + camera indices, edit config.env.
#   2. Run ./record/teleoperate.sh — verifies hardware end-to-end. This also triggers
#      calibration on the first run if no calibration file exists for the id.
#   3. Run this script to record episodes.
#   4. Run ./record/replay_episode.sh 0 to sanity-check what was captured.
#
# Keyboard controls during recording (the script grabs key events globally):
#   right arrow  -> end current episode early, move to reset phase
#   left arrow   -> re-record the current episode (discards buffer)
#   esc          -> stop the whole session and finalize the dataset
#
# Set PUSH_TO_HUB=true (and `hf auth login` first) to upload after recording.
set -euo pipefail

cd "$(dirname "$0")/.."  # repo root
# shellcheck source=config.env
source ./config.env
# RESUME=true adds NUM_EPISODES more episodes to an existing dataset (e.g. after a crash,
# or to record a large dataset in batches).
: "${RESUME:=false}"
# Rerun viewer off by default: on 2026-11-27 the viewer fell behind at 1080p, its send queue filled
# ("Sender has been blocked") and the control loop froze, so the right arrow did nothing.
# DISPLAY_DATA=true to watch live (same switch as eval/eval_policy.sh).
: "${DISPLAY_DATA:=false}"

echo "Recording '${HF_USER}/${DATASET_NAME}' -> ${DATASET_ROOT}"
echo "  leader:    ${LEADER_PORT}  (id=${LEADER_ID})"
echo "  follower:  ${FOLLOWER_PORT} (id=${FOLLOWER_ID})"
echo "  cameras:   wrist=${CAM_WRIST_INDEX}, scene=${CAM_SCENE_INDEX} @ ${CAM_WIDTH}x${CAM_HEIGHT}@${CAM_FPS}"
echo "  episodes:  ${NUM_EPISODES} x ${EPISODE_TIME_S}s record (+${RESET_TIME_S}s reset)"
echo "  push:      ${PUSH_TO_HUB}"
echo "  resume:    ${RESUME}   rerun viewer: ${DISPLAY_DATA}"
echo

exec "${LEROBOT_VENV}/bin/lerobot-record" \
    --robot.type=so101_follower \
    --robot.port="${FOLLOWER_PORT}" \
    --robot.id="${FOLLOWER_ID}" \
    --robot.cameras="${CAMERAS_JSON}" \
    --teleop.type=so101_leader \
    --teleop.port="${LEADER_PORT}" \
    --teleop.id="${LEADER_ID}" \
    --dataset.repo_id="${HF_USER}/${DATASET_NAME}" \
    --dataset.root="${DATASET_ROOT}" \
    --dataset.single_task="${TASK}" \
    --dataset.num_episodes="${NUM_EPISODES}" \
    --dataset.episode_time_s="${EPISODE_TIME_S}" \
    --dataset.reset_time_s="${RESET_TIME_S}" \
    --dataset.fps="${CAM_FPS}" \
    --dataset.push_to_hub="${PUSH_TO_HUB}" \
    --resume="${RESUME}" \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2 \
    --display_data="${DISPLAY_DATA}" \
    --display_compressed_images=true
