#!/usr/bin/env bash
set -euo pipefail

TASK="${TASK:-Tron1WheelFoot}"
NUM_ENVS="${NUM_ENVS:-1024}"
GPU="${GPU:-0}"
MAX_ITERATIONS="${MAX_ITERATIONS:-}"
RESUME="${RESUME:-0}"

cd "$(dirname "$0")/.."

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found; NVIDIA driver is not available." >&2
  exit 1
fi

if ! nvidia-smi -i "$GPU" >/dev/null; then
  echo "nvidia-smi cannot communicate with GPU $GPU; reboot or fix the NVIDIA driver before training." >&2
  exit 1
fi

python - <<'PY'
import isaacgym  # Isaac Gym must be imported before torch.
import torch

if not torch.cuda.is_available():
    raise SystemExit("torch.cuda.is_available() is False; stop before starting Isaac Gym.")

print(f"torch={torch.__version__} cuda={torch.version.cuda} device={torch.cuda.get_device_name(0)}")
PY

args=(
  scripts/train.py
  "--task=${TASK}"
  "--num_envs=${NUM_ENVS}"
  --headless
  --sim_device cuda:0
  --rl_device cuda:0
)

if [[ -n "$MAX_ITERATIONS" ]]; then
  args+=("--max_iterations=${MAX_ITERATIONS}")
fi

if [[ "$RESUME" == "1" ]]; then
  args+=(--resume)
fi

export CUDA_VISIBLE_DEVICES="$GPU"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

exec python "${args[@]}"
