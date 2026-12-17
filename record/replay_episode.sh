#!/usr/bin/env bash
# Replay one recorded episode on the follower arm. The follower will mirror the
# joint trajectory that was captured — useful for sanity-checking a freshly
# recorded dataset.
#
# Usage: ./record/replay_episode.sh [episode_index]   # defaults to 0
set -euo pipefail

cd "$(dirname "$0")/.."  # repo root
# shellcheck source=config.env
source ./config.env

EPISODE="${1:-0}"

echo "Replaying episode ${EPISODE} from ${DATASET_ROOT} on follower ${FOLLOWER_PORT} (id=${FOLLOWER_ID})"
echo

exec "${LEROBOT_VENV}/bin/lerobot-replay" \
    --robot.type=so101_follower \
    --robot.port="${FOLLOWER_PORT}" \
    --robot.id="${FOLLOWER_ID}" \
    --dataset.repo_id="${HF_USER}/${DATASET_NAME}" \
    --dataset.root="${DATASET_ROOT}" \
    --dataset.episode="${EPISODE}"
