#!/bin/bash
# System Information Summary — Jetson Nano
# Run: bash sysinfo.sh

LINE="════════════════════════════════════════════════════"

echo "$LINE"
echo "   SYSTEM INFORMATION REPORT — JETSON NANO"
echo "   $(date)"
echo "$LINE"

# ── Device ────────────────────────────────────────────────────────────────────
echo ""
echo "▶ DEVICE"
echo "  Model   : $(cat /proc/device-tree/model 2>/dev/null | tr -d '\0' || echo 'N/A')"
echo "  Hostname: $(hostname)"

# ── OS / JetPack ──────────────────────────────────────────────────────────────
echo ""
echo "▶ OPERATING SYSTEM"
if [ -f /etc/os-release ]; then
    . /etc/os-release
    echo "  OS      : $NAME $VERSION"
fi
echo "  Kernel  : $(uname -r)"
echo "  Arch    : $(uname -m)"

# JetPack version from nv_tegra_release
if [ -f /etc/nv_tegra_release ]; then
    JP=$(head -1 /etc/nv_tegra_release)
    echo "  JetPack : $JP"
fi

# ── CPU ───────────────────────────────────────────────────────────────────────
echo ""
echo "▶ CPU"
echo "  Model   : $(lscpu | grep 'Model name' | sed 's/Model name:\s*//')"
echo "  Cores   : $(nproc --all) ($(lscpu | grep '^CPU(s):' | awk '{print $2}') logical)"
echo "  Threads : $(lscpu | grep 'Thread(s) per core' | awk '{print $NF}') per core"
echo "  Max MHz : $(lscpu | grep 'CPU max MHz' | awk '{printf "%.0f", $NF}' 2>/dev/null || echo 'N/A')"
echo "  Min MHz : $(lscpu | grep 'CPU min MHz' | awk '{printf "%.0f", $NF}' 2>/dev/null || echo 'N/A')"

# Current clock via tegrastats snapshot
if command -v tegrastats &>/dev/null; then
    TSTAT=$(timeout 1 tegrastats 2>/dev/null | head -1)
    CPU_CLK=$(echo "$TSTAT" | grep -oP 'CPU \[\K[^\]]+' | head -1)
    [ -n "$CPU_CLK" ] && echo "  CPU Clk : $CPU_CLK (current, from tegrastats)"
fi

# ── Memory ────────────────────────────────────────────────────────────────────
echo ""
echo "▶ MEMORY"
free -h | awk '
    /^Mem:/  { printf "  RAM     : %s total  |  %s used  |  %s free\n", $2, $3, $4 }
    /^Swap:/ { printf "  Swap    : %s total  |  %s used  |  %s free\n", $2, $3, $4 }
'

# Shared GPU memory from tegrastats
if command -v tegrastats &>/dev/null; then
    TSTAT=$(timeout 1 tegrastats 2>/dev/null | head -1)
    RAM_SHARED=$(echo "$TSTAT" | grep -oP 'RAM \K[^ ]+')
    [ -n "$RAM_SHARED" ] && echo "  RAM(GPU): $RAM_SHARED (shared with GPU, from tegrastats)"
fi

# ── Storage ───────────────────────────────────────────────────────────────────
echo ""
echo "▶ STORAGE"
df -h / | awk 'NR==2 { printf "  Root    : %s total  |  %s used  |  %s free  (%s)\n", $2, $3, $4, $5 }'

# ── GPU ───────────────────────────────────────────────────────────────────────
echo ""
echo "▶ GPU"
# Tegrastats one-shot read
if command -v tegrastats &>/dev/null; then
    TSTAT=$(timeout 1 tegrastats 2>/dev/null | head -1)
    GR3D=$(echo "$TSTAT" | grep -oP 'GR3D_FREQ \K\d+%')
    EMC=$(echo "$TSTAT"  | grep -oP 'EMC_FREQ \K\d+%')
    [ -n "$GR3D" ] && echo "  GPU Use : $GR3D  (GR3D utilisation)"
    [ -n "$EMC"  ] && echo "  EMC Use : $EMC   (memory controller)"
    echo "  Raw     : $TSTAT"
else
    echo "  tegrastats not found — install nvidia-tegrastats"
fi

# ── CUDA ──────────────────────────────────────────────────────────────────────
echo ""
echo "▶ CUDA"
if [ -f /usr/local/cuda/version.txt ]; then
    echo "  Version : $(cat /usr/local/cuda/version.txt)"
elif command -v nvcc &>/dev/null; then
    echo "  Version : $(nvcc --version | grep 'release' | awk '{print $5}' | tr -d ',')"
else
    echo "  Version : N/A (nvcc not in PATH)"
fi
echo "  CUDA dir: $(ls /usr/local/ | grep cuda | tr '\n' '  ')"

# cuDNN
CUDNN_H="/usr/include/cudnn_version.h"
if [ -f "$CUDNN_H" ]; then
    MAJOR=$(grep '#define CUDNN_MAJOR' "$CUDNN_H" | awk '{print $3}')
    MINOR=$(grep '#define CUDNN_MINOR' "$CUDNN_H" | awk '{print $3}')
    PATCH=$(grep '#define CUDNN_PATCHLEVEL' "$CUDNN_H" | awk '{print $3}')
    echo "  cuDNN   : ${MAJOR}.${MINOR}.${PATCH}"
else
    echo "  cuDNN   : header not found"
fi

# ── TensorRT ──────────────────────────────────────────────────────────────────
echo ""
echo "▶ TENSORRT"
TRT_VER=$(/usr/bin/python3 -c "import tensorrt as trt; print(trt.__version__)" 2>/dev/null)
if [ -n "$TRT_VER" ]; then
    echo "  Version : $TRT_VER"
else
    echo "  Version : not found via system python3"
fi

if command -v trtexec &>/dev/null; then
    echo "  trtexec : $(which trtexec)"
else
    TRTEXEC=$(find /usr -name trtexec 2>/dev/null | head -1)
    [ -n "$TRTEXEC" ] && echo "  trtexec : $TRTEXEC" || echo "  trtexec : not found"
fi

# ── Temperature ───────────────────────────────────────────────────────────────
echo ""
echo "▶ TEMPERATURE"
if command -v tegrastats &>/dev/null; then
    TSTAT=$(timeout 1 tegrastats 2>/dev/null | head -1)
    TEMPS=$(echo "$TSTAT" | grep -oP '\w+@\d+C' | tr '\n' '  ')
    [ -n "$TEMPS" ] && echo "  Sensors : $TEMPS" || echo "  Sensors : N/A"
else
    # Fallback: read thermal zones directly
    for zone in /sys/class/thermal/thermal_zone*; do
        TEMP=$(cat "$zone/temp" 2>/dev/null)
        TYPE=$(cat "$zone/type" 2>/dev/null || basename "$zone")
        [ -n "$TEMP" ] && printf "  %-12s: %.1f°C\n" "$TYPE" "$(echo "scale=1; $TEMP/1000" | bc)"
    done
fi

# ── Power Mode ────────────────────────────────────────────────────────────────
echo ""
echo "▶ POWER"
if command -v nvpmodel &>/dev/null; then
    echo "  Mode    : $(nvpmodel -q 2>/dev/null | head -2 | tr '\n' '  ')"
else
    echo "  nvpmodel: not found"
fi

# Board power from INA3221 (if available)
for rail in /sys/bus/i2c/drivers/ina3221x/*/iio_device/in_power*_input; do
    [ -f "$rail" ] && printf "  Rail %-6s: %s mW\n" "$(basename $rail)" "$(cat $rail 2>/dev/null)"
done 2>/dev/null

# ── Network ───────────────────────────────────────────────────────────────────
echo ""
echo "▶ NETWORK"
ip -4 addr show | awk '
    /^[0-9]+:/ { iface = $2 }
    /inet / && !/127\.0\.0\.1/ { printf "  %-8s: %s\n", iface, $2 }
'

# ── Python ────────────────────────────────────────────────────────────────────
echo ""
echo "▶ PYTHON"
echo "  python3 : $(python3 --version 2>/dev/null || echo 'not found')"
if [ -f "jetson-venv/venv/bin/python" ]; then
    echo "  venv    : $(jetson-venv/venv/bin/python --version 2>/dev/null)"
    echo "  torch   : $(jetson-venv/venv/bin/python -c 'import torch; print(torch.__version__, "| CUDA:", torch.cuda.is_available())' 2>/dev/null || echo 'not installed')"
    echo "  onnxrt  : $(jetson-venv/venv/bin/python -c 'import onnxruntime; print(onnxruntime.__version__)' 2>/dev/null || echo 'not installed')"
    echo "  joblib  : $(jetson-venv/venv/bin/python -c 'import joblib; print(joblib.__version__)' 2>/dev/null || echo 'not installed')"
fi
echo "  tensorrt: $(/usr/bin/python3 -c 'import tensorrt as trt; print(trt.__version__)' 2>/dev/null || echo 'not installed')"
echo "  pycuda  : $(/usr/bin/python3 -c 'import pycuda; print(pycuda.VERSION_TEXT)' 2>/dev/null || echo 'not installed')"

echo ""
echo "$LINE"
