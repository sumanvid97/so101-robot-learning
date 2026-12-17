#!/usr/bin/env bash
# Record bare-hand demos with the scene webcam only (see record/record_human.py). Arm powered off and
# parked at rest; no leader needed. Same keys as record/record_dataset.sh: right arrow ends the episode
# (or the reset), left arrow redoes it, Esc stops.
#
# Usage: DATASET_NAME=hh3_pilot NUM_EPISODES=20 ./record_human.sh
#   EPISODE_TIME_S (default 20), RESET_TIME_S (default 8), RESUME=true adds NUM_EPISODES more.
set -euo pipefail

cd "$(dirname "$0")/.."  # repo root
# shellcheck source=config.env
source ./config.env
: "${EPISODE_TIME_S:=20}"
: "${RESET_TIME_S:=8}"
: "${RESUME:=false}"
RESUME_ARG=()
[ "${RESUME}" = true ] && RESUME_ARG=(--resume)

echo "Recording bare-hand demos '${HF_USER}/${DATASET_NAME}' -> ${DATASET_ROOT}"
echo "  camera:    scene=${CAM_SCENE_INDEX} @ ${CAM_WIDTH}x${CAM_HEIGHT}@${CAM_FPS} (no wrist, no arm)"
echo "  episodes:  ${NUM_EPISODES} x ${EPISODE_TIME_S}s (+${RESET_TIME_S}s reset)   resume: ${RESUME}"
echo

exec "${LEROBOT_VENV}/bin/python" record/record_human.py \
    --root "${DATASET_ROOT}" \
    --repo-id "${HF_USER}/${DATASET_NAME}" \
    --num-episodes "${NUM_EPISODES}" \
    --episode-time-s "${EPISODE_TIME_S}" \
    --reset-time-s "${RESET_TIME_S}" \
    --task "${TASK}" \
    --camera-index "${CAM_SCENE_INDEX}" \
    --width "${CAM_WIDTH}" --height "${CAM_HEIGHT}" --fps "${CAM_FPS}" \
    ${RESUME_ARG[@]+"${RESUME_ARG[@]}"}
