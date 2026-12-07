#!/usr/bin/env bash
# Full run on 4x RTX 3090, hidden = 64, 5 seeds, 3 placements, SPS + Kalman.
#   DATA=/data/hkust bash server/run_all.sh          # DATA = folder that contains Dataset/
# Runs in the background (survives an SSH disconnect); log: runs/h64/orchestrator.log.
# Re-running the same command resumes (finished tasks are skipped).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
ROOT=${ROOT:-runs/h64}
DATA=${DATA:-data/hkust}
GPUS=${GPUS:-4}
PPG=${PPG:-4}                 # processes per GPU (4 x 4 = 16 slots; 3 if CPU/RAM is short)
EXTRA=${EXTRA:-}              # e.g. EXTRA=--retry-failed
[ -d "$DATA/Dataset" ] || { echo "Not found: $DATA/Dataset (set DATA=...)"; exit 1; }
mkdir -p "$ROOT"
nohup python server/pv_server_run.py --root "$ROOT" --data-root "$DATA" --gpus "$GPUS" --procs-per-gpu "$PPG" \
      --hidden 64 --epochs 15 --train-stride 1 --seeds 0,1,42,77,4700 --placements 0,1,2 --kernel pv64 $EXTRA \
      >> "$ROOT/orchestrator.log" 2>&1 &
echo "started, PID $!; progress: tail -f $ROOT/orchestrator.log  |  python server/pv_server_run.py --root $ROOT --status"
