#!/bin/bash
# Raspberry Pi 5 — venv setup
# Run once from the deploy/ directory on the Pi:
#   bash venv/setup_pi.sh

set -e
DEPLOY_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "╔══════════════════════════════════════════╗"
echo "║   venv setup — Raspberry Pi 5            ║"
echo "╚══════════════════════════════════════════╝"

cd "$DEPLOY_DIR"

python3 -m venv venv/venv
source venv/venv/bin/activate

pip install --upgrade pip

# Core packages (CPU-only PyTorch for ARM Cortex-A76)
pip install \
    paho-mqtt==1.6.1 \
    numpy \
    joblib \
    scikit-learn \
    onnxruntime

# PyTorch CPU wheel for Raspberry Pi (ARM64)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install psutil

echo ""
echo "Setup complete. Run inference with:"
echo "  bash venv/run.sh --broker <LAPTOP_IP>"
