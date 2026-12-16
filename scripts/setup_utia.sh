#!/usr/bin/env bash
set -euo pipefail

# Environment setup script for UTIA GPU servers (panda, kajman, tulen, lachtan)
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v uv >/dev/null 2>&1; then
    pip install --user uv
fi

uv venv --python "${PYTHON_BIN}" .venv
source .venv/bin/activate

uv pip install -r requirements.txt
uv pip install -e ".[dev]"

pytest -v
python -c "import torch, ale_py, gymnasium as gym; gym.register_envs(ale_py); print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
