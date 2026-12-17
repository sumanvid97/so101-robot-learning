#!/bin/bash
# ACT training on a cluster instance (job pod or a workspace instance).
# Source of truth: tinker/cluster/train_act.sh on the Mac; synced to $T/scripts/ on the cluster.
# Everything it reads or writes is under $T (project rule: nothing elsewhere on the cluster).
#
# Usage: train_act.sh <dataset_name> <run_name> <steps> [extra lerobot-train args...]
#   dataset  $T/datasets/<dataset_name>   (a *_c640 cropped copy synced from the Mac)
#   output   $T/train/<run_name>          (checkpoints every SAVE_FREQ steps)
# Other policies (2026-11-29): the same script trains any LeRobot policy.
#   POLICY_ARGS  replaces the default "--policy.type=act", e.g. "--policy.type=pi05
#                --policy.pretrained_path=lerobot/pi05_base" or
#                "--policy.path=black-forest-labs/flux-3-action-so101"
#   VENV         environment folder (default $T/env/venv-0.7; FLUX 3 needs $T/env/venv-0.7-flux3)
#   BATCH_SIZE, NUM_WORKERS, SAVE_FREQ as before; HF_HUB_OFFLINE=0 to allow Hub downloads
#   (default 1: weights must already be in $HF_HOME). Pin a GPU with CUDA_VISIBLE_DEVICES.
# Restart-safe: if <run_name> already has a checkpoint, it resumes from the last one,
# so a preempted or restarted job continues instead of failing on an existing folder.
set -euo pipefail
T="${TINKER_CLUSTER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"  # cluster project root; these scripts live in $T/scripts/
DATASET="${1:?usage: train_act.sh <dataset_name> <run_name> <steps> [extra args]}"
RUN="${2:?run_name missing}"
STEPS="${3:?steps missing}"
shift 3
: "${SAVE_FREQ:=5000}"
: "${NUM_WORKERS:=16}"   # smoke test 2026-11-23 (H100 half slice): 8 workers 0.107 s/step (data-bound), 16 workers 0.054-0.070 s/step
: "${BATCH_SIZE:=8}"
: "${POLICY_ARGS:=--policy.type=act}"

# Interpreter, caches and weights all on the cluster: a job pod has no container-disk state.
export UV_PYTHON_INSTALL_DIR="$T/python" TORCH_HOME="$T/cache/torch" HF_HOME="$T/cache/hf"
: "${HF_HUB_OFFLINE:=1}"   # local dataset and cached weights only; no Hub calls
export HF_HUB_OFFLINE
BIN="${VENV:-$T/env/venv-0.7}/bin"
OUT="$T/train/$RUN"
LAST="$OUT/checkpoints/last/pretrained_model/train_config.json"

echo "train_act.sh $(date -u +%FT%TZ) host=$(hostname) dataset=$DATASET run=$RUN steps=$STEPS"
"$BIN/python" -c "import importlib.metadata as m, torch; print('lerobot', m.version('lerobot'), 'torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

if [ -f "$LAST" ]; then
    echo "resuming from $LAST"
    exec "$BIN/lerobot-train" --config_path="$LAST" --resume=true
fi

exec "$BIN/lerobot-train" \
    --dataset.repo_id="videsh-suman2/$DATASET" \
    --dataset.root="$T/datasets/$DATASET" \
    $POLICY_ARGS \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --output_dir="$OUT" \
    --job_name="$RUN" \
    --steps="$STEPS" \
    --batch_size="$BATCH_SIZE" \
    --num_workers="$NUM_WORKERS" \
    --save_freq="$SAVE_FREQ" \
    --log_freq=100 \
    --trackio.enable=false \
    "$@"
