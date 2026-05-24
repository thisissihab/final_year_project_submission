#!/bin/bash
# Jetson Nano — venv setup
# Run once from the deploy/ directory on the Jetson:
#   bash venv/setup_jetson.sh
#
# PyTorch for Jetson is pre-built by NVIDIA for JetPack 4.6 (CUDA 10.2).
# It cannot be installed via pip from PyPI — the wheel must come from NVIDIA.
#
# JetPack 4.6 wheel URLs (Python 3.8, CUDA 10.2):
#   https://developer.download.nvidia.com/compute/redist/jp/v46/pytorch/
#
# TensorRT is pre-installed system-wide with JetPack — do NOT install via pip.

set -e
DEPLOY_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "╔══════════════════════════════════════════╗"
echo "║   venv setup — Jetson Nano               ║"
echo "╚══════════════════════════════════════════╝"

cd "$DEPLOY_DIR"

python3 -m venv venv/venv
source venv/venv/bin/activate

pip install --upgrade pip

# Core packages (no torch yet — installed separately below)
pip install \
    paho-mqtt==1.6.1 \
    "numpy<2.0" \
    joblib \
    "scikit-learn>=1.3,<1.5" \
    "onnxruntime==1.16.3" \
    psutil

# ── jetson-stats (jtop) — GPU / power rail monitoring ─────────────────────────
# Must be installed system-wide first so the jtop daemon is registered.
# Then install the Python package into the venv so hw_monitor.py can import it.
echo ""
echo "Installing jetson-stats (jtop) — requires sudo for system daemon..."
sudo pip3 install jetson-stats
pip install jetson-stats

# ── PyTorch (NVIDIA JetPack wheel — CUDA-enabled) ──────────────────────────
# Download the correct wheel for your JetPack version from:
#   https://developer.download.nvidia.com/compute/redist/jp/v46/pytorch/
#
# Example for JetPack 4.6 / Python 3.8:
TORCH_WHEEL="torch-1.12.0a0+2c916ef.nv22.3-cp38-cp38-linux_aarch64.whl"
TORCH_URL="https://developer.download.nvidia.com/compute/redist/jp/v46/pytorch/$TORCH_WHEEL"

echo ""
echo "Downloading NVIDIA PyTorch wheel (CUDA 10.2, JetPack 4.6)..."
if [ ! -f "/tmp/$TORCH_WHEEL" ]; then
    wget -q --show-progress -O "/tmp/$TORCH_WHEEL" "$TORCH_URL"
fi
pip install "/tmp/$TORCH_WHEEL"

echo ""
echo "PyTorch installed with CUDA support."
python3 -c "import torch; print('  CUDA available:', torch.cuda.is_available())"

echo ""
echo "Setup complete. Run inference with:"
echo "  bash venv/run.sh --broker <LAPTOP_IP>"
echo ""
echo "Note: TensorRT is system-wide (/usr/bin/python3) — not in this venv."
echo "      convert_to_trt.py and evaluate_models.py handle this automatically."
