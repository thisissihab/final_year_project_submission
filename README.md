# Edge-AI Mine Gas Hazard Prediction

LSTM-based methane (CH4) forecasting system for underground mines, deployed on edge hardware. Three forecast horizons — 30 min, 1 hour, 2 hours — run simultaneously on the edge device, receiving live sensor windows via MQTT and publishing CH4 predictions back to a laptop dashboard.

## How Real-Time Inference Works

```
[Laptop]
  sensor_simulator.py  →  publishes 24-step sensor windows over MQTT
  dashboard/app.py     →  Flask UI receives predictions, displays live CH4 chart

[Edge Device — Raspberry Pi 5 or Jetson Nano]
  main.py              →  auto-detects device, loads model, subscribes to MQTT
                          runs 30min + 1hour + 2hour workers in parallel
                          publishes CH4 prediction + hazard level per window
```

On startup, `main.py` reads `/proc/device-tree/model` to identify the device and selects the fastest available model format — ONNX Runtime on Raspberry Pi (CPU), PyTorch with CUDA on Jetson Nano. All three horizon workers run as independent subprocesses with automatic restart on crash.

---

## 1 — Train the Model

Run on laptop (requires PyTorch, scikit-learn, pywavelets):

```bash
cd training/
python training.py
```

Outputs per horizon to `models/30min/`, `models/1hour/`, `models/2hour/`:
- `lstm_methane_model_<horizon>.pt` — PyTorch checkpoint
- `X_test_<horizon>.npy`, `y_test_real_<horizon>.npy` — test data
- Loss curves and prediction plots

Scalers saved to `scalers/feature_scaler.pkl` and `scalers/target_scaler.pkl`.

---

## 2 — Export ONNX for Edge Deployment

Re-exports `.pt` → TensorRT-compatible `.onnx` (opset 11, static shape, no sidecar):

```bash
python training/export_onnx_trt.py --horizon all
```

Outputs `lstm_methane_model_<horizon>_trt.onnx` into each `models/<horizon>/` folder.

---

## 3 — Deploy to Edge Device

Copy the `deploy/` folder to the device (same command for both Pi and Jetson):

```bash
# Raspberry Pi
scp -r deploy/  fyp@10.130.64.101:~/Desktop/fyp/fyi_edge/

# Jetson Nano
scp -r deploy/  cmpe6012@10.130.113.130:~/Desktop/fyp/fyi_edge/
```

---

## 4 — Setup Virtual Environment

Run once on the device after copying:

```bash
cd ~/Desktop/fyp/fyi_edge/

bash venv/setup_pi.sh        # Raspberry Pi
bash venv/setup_jetson.sh    # Jetson Nano
```

---

## 5 — Run Inference

```bash
bash venv/run.sh --broker <LAPTOP_IP>
```

Device and model format are auto-detected. Optional flags:

```bash
--format onnx                        # force ONNX Runtime
--format pt                          # force PyTorch
--horizons 30min 1hour               # run specific horizons only
--benchmark                          # log latency stats to results/
```

---

## 6 — Run Dashboard (Laptop)

```bash
brew services start mosquitto        # start MQTT broker (macOS)
cd dashboard/
pip install -r requirements.txt
python app.py                        # open http://localhost:5000
```

Import `mine_sensor_flow.json` into Node-RED for topology control (star / mesh / ring).

---

## Utilities (on edge device)

```bash
python test_sample.py --horizon 30min     # interactive single-sample inference
python evaluate_models.py                 # benchmark PT vs ONNX vs TRT latency + metrics
python hw_monitor.py                      # log CPU/RAM/GPU/temp every second
bash sysinfo.sh                           # print full system info report

# Jetson only — build TensorRT engines
python convert_to_trt.py --horizon all
python convert_to_trt.py --horizon all --fp32
```

---

## Project Structure

```
fyp_final/
│
├── dataset/
│   └── methane_data.csv              # raw mine sensor dataset
│
├── training/
│   ├── training.py                   # final multi-horizon LSTM trainer
│   ├── export_onnx_trt.py            # re-exports .pt to TRT-compatible .onnx
│   └── lstm_trainer_main.py          # initial config trainer (reference only)
│
├── models/                           # training outputs (laptop-side)
│   ├── 30min/  (.pt, _trt.onnx, test data, plots)
│   ├── 1hour/
│   └── 2hour/
│
├── scalers/
│   ├── feature_scaler.pkl            # StandardScaler on input features
│   └── target_scaler.pkl             # StandardScaler on CH4 target
│
├── dashboard/                        # simulation + visualisation (laptop only)
│   ├── app.py                        # Flask + SocketIO server, launches simulator
│   ├── sensor_simulator.py           # replays X_test windows over MQTT
│   ├── mine_sensor_flow.json         # Node-RED flow (star/mesh/ring topology)
│   ├── requirements.txt
│   └── templates/index.html          # live CH4 chart + hazard alerts UI
│
├── deploy/                           # identical folder deployed to Pi AND Jetson
│   ├── main.py                       # unified entry point, auto-detects device + format
│   ├── evaluate_models.py            # benchmarks PT/ONNX/TRT latency + ML metrics
│   ├── test_sample.py                # interactive single-sample inference
│   ├── hw_monitor.py                 # logs CPU/RAM/GPU/temp to CSV
│   ├── convert_to_trt.py             # builds TensorRT .engine on Jetson
│   ├── _trt_helper.py                # subprocess helper for TRT inference
│   ├── sysinfo.sh                    # prints full system info report
│   ├── models/  (30min/ 1hour/ 2hour/)
│   ├── scalers/
│   ├── data/
│   ├── results/
│   └── venv/
│       ├── setup_pi.sh               # venv + CPU PyTorch (Raspberry Pi)
│       ├── setup_jetson.sh           # venv + CUDA PyTorch (Jetson Nano)
│       ├── run.sh                    # launches main.py on either device
│       └── requirements.txt
│
├── forecast_summary_metrics.csv      # MAE/RMSE/R2 across all 3 horizons
├── clustermap.png                    # feature correlation heatmap
└── README.md
```
