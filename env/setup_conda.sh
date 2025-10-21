#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="llmulator"
PYTHON_VER="3.10"

echo "[env] Creating/Updating conda env: ${ENV_NAME}"
conda env list | grep -q "^${ENV_NAME}\s" || conda create -y -n ${ENV_NAME} python=${PYTHON_VER}

echo "[env] Installing runtime deps (PyTorch/Triton/Rich)..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ${ENV_NAME}

# NOTE: 用户可根据 CUDA 版本选择合适的 PyTorch 安装命令；这里留空示意
echo "[env] Please install PyTorch matching your CUDA toolkit (manual step)."
pip install --upgrade pip
pip install rich pyyaml numpy scipy requests

echo "[env] Done. Activate via: conda activate ${ENV_NAME}"
