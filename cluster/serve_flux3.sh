#!/bin/bash
# Start the FLUX 3 policy server on the pod (deployment tinker-flux3, 127.0.0.1:7447).
# Source of truth: tinker/cluster/serve_flux3.sh + tinker/tinker_serving/serve_flux3.py + cluster/server_flux3.yaml
# on the Mac; synced to $T/scripts/ and $T/scripts/tinker_serving/ (see tinker_serving/README in serve_flux3.py).
# Usage (pod): serve_flux3.sh <.../checkpoints/<step>/pretrained_model>
#   GPU: CUDA_VISIBLE_DEVICES (default 0); FLUX3_MEM_GB caps this process's GPU memory (default 30, ~26 GB are needed).
# Mac: ssh -N -L 7447:127.0.0.1:7447 "$TINKER_REMOTE_HOST"
#      INFERENCE=remote DEPLOYMENT=tinker-flux3 ./eval_policy.sh flux3_bb_all_s<step> flux3-bb-all 18
# The checkpoint is a LoRA adapter on black-forest-labs/flux-3-action-so101 (cached in $HF_HOME); first start
# hashes the 14 GB base (about a minute) before it reports ready.
# SERVER_CONFIG picks the deployment file in $T/scripts/tinker_serving/ (default server_flux3.yaml: stationary
# history, stock client). SERVER_CONFIG=server_flux3_hist.yaml takes the true 30 Hz history from a client
# started with FLUX3_HISTORY=1 (tinker_serving/flux3_history.py); the stock client is then refused at admission.
# FLUX3_SET="guidance_scale=1.0 num_inference_steps=2" overrides sampler settings (faster chunks; see serve_flux3.py).
# RTC (2026-12-14): SERVER_CONFIG=server_flux3_hist42_rtc.yaml FLUX3_RAMP=8 [FLUX3_RTC_GUIDE=0 for ramp only];
#   the Mac client then needs --inference.mode=rtc_guided.
set -euo pipefail
T="${TINKER_CLUSTER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"  # cluster project root; these scripts live in $T/scripts/
CKPT="${1:?usage: serve_flux3.sh <pretrained_model dir>}"
SERVER_CONFIG="${SERVER_CONFIG:-server_flux3.yaml}"
export HF_HOME="$T/cache/hf" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" FLUX3_MEM_GB="${FLUX3_MEM_GB:-30}"
if python3 -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1',7447))==0 else 1)"; then
    echo "port 7447 is already in use (another policy server?); stop it first" >&2; exit 1
fi
cd "$T/scripts/tinker_serving"
exec "$T/env/venv-0.7-flux3/bin/python" serve_flux3.py --config_path="$T/scripts/tinker_serving/$SERVER_CONFIG" --model.repo_or_path="$CKPT"
