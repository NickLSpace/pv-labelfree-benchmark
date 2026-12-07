#!/usr/bin/env bash
# One-time setup of the server (Ubuntu 22.04/24.04 with NVIDIA driver, e.g. Immers.cloud 4x RTX 3090).
#   bash server/setup_server.sh            # from the project folder
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}

echo "== GPUs"; nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv || { echo "nvidia-smi not found"; exit 1; }
echo "== CPU/RAM"; nproc; free -g | head -2

if [ ! -d .venv ]; then
  $PY -m venv .venv || { sudo apt-get update && sudo apt-get install -y python3-venv && $PY -m venv .venv; }
fi
source .venv/bin/activate
pip install -U pip wheel
# PyTorch with CUDA (cu121 wheels work with drivers >= 525); change the index for other CUDA versions
pip install torch --index-url ${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}
pip install -r requirements.txt jupyter nbconvert ipykernel tabulate
python -m ipykernel install --user --name pv64 --display-name "pv64 (.venv)"

python - <<'P'
import torch
print("torch", torch.__version__, "CUDA", torch.cuda.is_available(), "GPUs", torch.cuda.device_count())
assert torch.cuda.is_available(), "CUDA is not available in torch"
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
P

python tools/build_server_notebooks.py
python server/pv_server_run.py --root runs/h64 --gpus 4 --procs-per-gpu 4 --dry-run | tail -15
echo "Setup done. Next: bash server/run_all.sh"
