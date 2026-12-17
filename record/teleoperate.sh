#!/usr/bin/env bash
# Pre-flight check: drive the SO-101 follower with the leader, with both cameras
# visualized in Rerun. Run this before record/record_dataset.sh to confirm:
#   - both USB ports are correct
#   - calibration files exist (lerobot triggers calibration if missing)
#   - both cameras stream and joint positions track the leader
#
# Press Ctrl+C in the terminal to exit. No data is saved.
# The Rerun viewer is off by default (it stalled the control loop at 1080p on 2026-11-27); DISPLAY_DATA=true turns it on.
set -euo pipefail

cd "$(dirname "$0")/.."  # repo root
# shellcheck source=config.env
source ./config.env
: "${DISPLAY_DATA:=false}"

echo "Teleop check:"
echo "  leader:    ${LEADER_PORT}  (id=${LEADER_ID})"
echo "  follower:  ${FOLLOWER_PORT} (id=${FOLLOWER_ID})"
echo "  cameras:   wrist=${CAM_WRIST_INDEX}, scene=${CAM_SCENE_INDEX} @ ${CAM_WIDTH}x${CAM_HEIGHT}@${CAM_FPS}"
echo

exec "${LEROBOT_VENV}/bin/lerobot-teleoperate" \
    --robot.type=so101_follower \
    --robot.port="${FOLLOWER_PORT}" \
    --robot.id="${FOLLOWER_ID}" \
    --robot.cameras="${CAMERAS_JSON}" \
    --teleop.type=so101_leader \
    --teleop.port="${LEADER_PORT}" \
    --teleop.id="${LEADER_ID}" \
    --display_data="${DISPLAY_DATA}" \
    --display_compressed_images=true
