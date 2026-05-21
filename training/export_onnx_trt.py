"""
Re-export LSTM models from .pt → ONNX with TensorRT-compatible settings.
=========================================================================
The original ONNX export likely used dynamic axes or a high opset version
that TensorRT 8.5 (on Jetson) cannot parse for LSTM nodes.

This script re-exports with:
  - opset 11          (best TRT 8.x LSTM compatibility)
  - static input shape (no dynamic_axes)
  - single external file disabled (all weights inline — no .onnx.data sidecar)

Run on the LAPTOP:
    conda activate pytorch-env
    python export_onnx_trt.py                   # 30min only
    python export_onnx_trt.py --horizon all     # all three

Output files go to:  models/<horizon>/lstm_methane_model_<horizon>_trt.onnx
Then copy those to the Jetson models/ directory and re-run trtexec.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn

BASE       = Path(__file__).parent
MODELS_DIR = BASE.parent / "models"

HORIZON_CONFIG = {
    "30min": {
        "pt":   MODELS_DIR / "30min/lstm_methane_model_30min.pt",
        "onnx": MODELS_DIR / "30min/lstm_methane_model_30min_trt.onnx",
    },
    "1hour": {
        "pt":   MODELS_DIR / "1hour/lstm_methane_model_1hour.pt",
        "onnx": MODELS_DIR / "1hour/lstm_methane_model_1hour_trt.onnx",
    },
    "2hour": {
        "pt":   MODELS_DIR / "2hour/lstm_methane_model_2hour.pt",
        "onnx": MODELS_DIR / "2hour/lstm_methane_model_2hour_trt.onnx",
    },
}

INPUT_SHAPE = (1, 24, 4)   # batch=1, seq_len=24, n_features=4
N_FEATURES  = 4


class LSTMRegressor(nn.Module):
    def __init__(self, input_size=4, hidden_size=16, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            batch_first=True)
        self.fc1  = nn.Linear(hidden_size, 8)
        self.relu = nn.ReLU()
        self.fc2  = nn.Linear(8, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        x = self.fc1(out[:, -1, :])
        x = self.relu(x)
        return self.fc2(x)


def export(horizon: str):
    cfg = HORIZON_CONFIG[horizon]
    pt_path   = cfg["pt"]
    onnx_path = cfg["onnx"]

    print(f"\n── {horizon} ──────────────────────────────────────────")
    print(f"  Loading : {pt_path}")

    ck = torch.load(str(pt_path), map_location="cpu")
    model = LSTMRegressor(
        input_size=ck.get("input_size",  N_FEATURES),
        hidden_size=ck.get("hidden_size", 16),
        output_size=ck.get("output_size", 1),
    )
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    dummy = torch.zeros(*INPUT_SHAPE)

    print(f"  Exporting ONNX (opset 11, static shape {INPUT_SHAPE}) ...")
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        opset_version=11,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,          # static — required for TensorRT
        do_constant_folding=True,
        export_params=True,
    )

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"  Saved   : {onnx_path}  ({size_mb:.2f} MB)")
    print(f"  No .onnx.data sidecar — all weights are inline.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--horizon",
        choices=["30min", "1hour", "2hour", "all"],
        default="30min",
    )
    args = parser.parse_args()

    horizons = list(HORIZON_CONFIG.keys()) if args.horizon == "all" else [args.horizon]
    for h in horizons:
        export(h)

    print("\nDone. Copy the *_trt.onnx files to the Jetson:")
    for h in horizons:
        src = HORIZON_CONFIG[h]["onnx"]
        print(f"  scp {src}  cmpe6012@10.130.113.130:~/Desktop/fyp/fyi_edge/models/{h}/")


if __name__ == "__main__":
    main()
