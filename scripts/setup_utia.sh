#!/usr/bin/env bash
set -euo pipefail

# Environment setup script for UTIA GPU servers (panda, kajman, tulen, lachtan)
# Works without root and avoids system Python if it lacks the ssl module.

if ! command -v uv >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    elif [ -x "$HOME/.cargo/bin/uv" ]; then
        export PATH="$HOME/.cargo/bin:$PATH"
    else
        echo "Installing standalone uv binary..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    fi
fi

# Check if a user-specified PYTHON_BIN has working ssl; otherwise let uv install/use Python 3.12
if [ -n "${PYTHON_BIN:-}" ] && "$PYTHON_BIN" -c "import ssl" >/dev/null 2>&1; then
    uv venv --python "$PYTHON_BIN" .venv
else
    uv python install 3.12
    uv venv --python 3.12 .venv
fi

source .venv/bin/activate

uv pip install -r requirements.txt
uv pip install -e ".[dev]"

pytest -v
python -c "import torch, ale_py, gymnasium as gym; gym.register_envs(ale_py); print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
