#!/usr/bin/env bash
# One-time setup on the pod for hand-pose extraction (WiLoR). Source of truth; synced to $T/scripts/.
# Run in tmux:  tmux new-session -d -s hand-setup "bash $T/scripts/setup_hand_env.sh > $T/logs/hand_setup.log 2>&1"
# Writes only under $T: models/wilor/WiLoR (code + weights), env/venv-hand (Python 3.10).
# MANO_RIGHT.pkl must already be in $T/models/mano/ (licensed; never redistributed).
set -euxo pipefail
T="${TINKER_CLUSTER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"  # cluster project root; these scripts live in $T/scripts/
export UV_PYTHON_INSTALL_DIR=$T/python UV_CACHE_DIR=$T/cache/uv HF_HOME=$T/cache/hf
UV=/root/.local/bin/uv

# code
mkdir -p $T/models/wilor
[ -d $T/models/wilor/WiLoR/.git ] || git clone --depth 1 https://github.com/rolpotamias/WiLoR.git $T/models/wilor/WiLoR
cd $T/models/wilor/WiLoR
git log -1 --format='WiLoR commit %H %cd'

# weights (Hugging Face rolpotamias/WiLoR): wilor_final.ckpt 2.56 GB, detector.pt 54 MB
mkdir -p pretrained_models mano_data
for f in wilor_final.ckpt detector.pt; do
  [ -s pretrained_models/$f ] || curl -fL --retry 3 -o pretrained_models/$f "https://huggingface.co/rolpotamias/WiLoR/resolve/main/$f"
done
ls -la pretrained_models
cp -n $T/models/mano/MANO_RIGHT.pkl mano_data/MANO_RIGHT.pkl
sha256sum mano_data/MANO_RIGHT.pkl

# env: Python 3.10 (chumpy and smplx 0.1.28 predate 3.11+), CUDA torch, WiLoR's requirements without the demo-only gradio
[ -x $T/env/venv-hand/bin/python ] || $UV venv --python 3.10 $T/env/venv-hand
VP=$T/env/venv-hand/bin/python
$UV pip install --python $VP torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
# chumpy's setup.py imports pip without declaring it: give the env pip/setuptools and build it without isolation
$UV pip install --python $VP pip setuptools wheel "numpy<2"
$UV pip install --python $VP --no-build-isolation "chumpy @ git+https://github.com/mattloper/chumpy"
grep -vE '^(gradio|hydra-submitit-launcher|chumpy)' requirements.txt > /tmp/wilor_req.txt
$UV pip install --python $VP -r /tmp/wilor_req.txt "numpy<2" dill   # dill: ultralytics needs it to unpickle detector.pt
$UV pip freeze --python $VP > $T/env/venv-hand.freeze.txt

# smoke test: imports, CUDA, model load
$VP - <<'EOF'
import torch, sys
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
sys.path.insert(0, ".")
from wilor.models import load_wilor
model, cfg = load_wilor(checkpoint_path="./pretrained_models/wilor_final.ckpt", cfg_path="./pretrained_models/model_config.yaml")
print("WiLoR loaded:", type(model).__name__, sum(p.numel() for p in model.parameters()) / 1e6, "M params")
from ultralytics import YOLO
det = YOLO("./pretrained_models/detector.pt"); print("detector loaded")
EOF
echo SETUP_DONE
