#!/bin/bash
# Unified run script — Raspberry Pi 5 and Jetson Nano
# Activates the venv and launches main.py (auto-detects device).
#
# Run from the deploy/ directory:
#   bash venv/run.sh --broker <LAPTOP_IP>
#
# Options:
#   --broker <ip>          MQTT broker IP              (default: 10.130.40.26)
#   --port   <port>        MQTT broker port            (default: 1883)
#   --format <fmt>         onnx | pt                   (default: auto)
#   --horizons <h...>      30min 1hour 2hour | all     (default: all)
#   --benchmark            enable latency logging to results/
#   --benchmark-interval   stats flush interval in sec (default: 30)
#
# Examples:
#   bash venv/run.sh --broker 10.130.40.26
#   bash venv/run.sh --broker 10.130.40.26 --horizons all --benchmark
#   bash venv/run.sh --broker 10.130.40.26 --format pt

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DEPLOY_DIR="$SCRIPT_DIR/.."
VENV_PYTHON="$SCRIPT_DIR/venv/bin/python"
MAIN_SCRIPT="$DEPLOY_DIR/main.py"

if [ ! -f "$VENV_PYTHON" ]; then
    echo "ERROR: venv not found."
    echo "  Raspberry Pi : bash venv/setup_pi.sh"
    echo "  Jetson Nano  : bash venv/setup_jetson.sh"
    exit 1
fi

BROKER_IP="${BROKER_IP:-10.130.40.26}"
BROKER_PORT="${BROKER_PORT:-1883}"

echo "╔══════════════════════════════════════════╗"
echo "║   Mine Gas Hazard — Edge Inference       ║"
echo "╚══════════════════════════════════════════╝"
echo "  Broker : ${BROKER_IP}:${BROKER_PORT}"
echo "  Script : main.py (device auto-detected)"
echo ""

exec "$VENV_PYTHON" -u "$MAIN_SCRIPT" \
    --broker "$BROKER_IP"   \
    --port   "$BROKER_PORT" \
    "$@"
