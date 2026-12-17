#!/bin/bash
# Start lerobot-policy-server for a pi0.5 checkpoint on the pod (deployment tinker-pi05, 127.0.0.1:7447).
# Source of truth: tinker/cluster/serve_pi05.sh on the Mac; synced to $T/scripts/ with server_pi05.yaml.
# Usage (pod): serve_pi05.sh <.../checkpoints/<step>/pretrained_model>      GPU: CUDA_VISIBLE_DEVICES (default 0)
# Mac, in two terminals:
#   ssh -N -L 7447:127.0.0.1:7447 "$TINKER_REMOTE_HOST"
#   INFERENCE=remote DEPLOYMENT=tinker-pi05 ./eval/eval_policy.sh pi05_bb_all_s<step> pi05-bb-all 18 \
#       --rename_map='{"observation.images.scene":"observation.images.base_0_rgb","observation.images.wrist":"observation.images.left_wrist_0_rgb"}'
# (eval/eval_policy.sh needs the DEPLOYMENT variable; see the diff in the 2026-11-29 serving report.)
# SERVER_CONFIG picks the deployment file in $T/scripts/ (default server_pi05.yaml, plain chunks).
# SERVER_CONFIG=server_pi05_rtc.yaml serves real-time chunking too; the client then adds --inference.mode=rtc_guided.
set -euo pipefail
T="${TINKER_CLUSTER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"  # cluster project root; these scripts live in $T/scripts/
CKPT="${1:?usage: serve_pi05.sh <pretrained_model dir>}"
SERVER_CONFIG="${SERVER_CONFIG:-server_pi05.yaml}"
export HF_HOME="$T/cache/hf" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if python3 -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1',7447))==0 else 1)"; then
    echo "port 7447 is already in use (another policy server?); stop it first" >&2; exit 1
fi
exec "$T/env/venv-0.7/bin/lerobot-policy-server" --config_path="$T/scripts/$SERVER_CONFIG" --model.repo_or_path="$CKPT"
