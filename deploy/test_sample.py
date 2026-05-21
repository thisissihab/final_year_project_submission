"""
Interactive Sample Inference — Jetson Nano
==========================================
Loads model once, then loops prompting for a sample index.
Each horizon has its own X_test file (different lengths due to horizon offset).

Expected layout (same on Pi and Jetson):
    fyi_edge/
    ├── test_sample.py
    ├── scalers/target_scaler.pkl
    ├── models/30min/  1hour/  2hour/   (.pt files)
    └── data/X_test_30min.npy  X_test_1hour.npy  X_test_2hour.npy

Usage:
    source jetson-venv/venv/bin/activate
    python test_sample.py                  # 30min default
    python test_sample.py --horizon 1hour
    python test_sample.py --horizon 2hour
"""

import argparse
import sys
from pathlib import Path

# ── numpy._core shim (Jetson numpy 1.x vs model saved on numpy 2.x) ──────────
import numpy as np
if not hasattr(np, '_core'):
    import numpy.core
    sys.modules.setdefault('numpy._core', numpy.core)
    sys.modules.setdefault('numpy._core.multiarray', numpy.core.multiarray)
    sys.modules.setdefault('numpy._core.numeric', numpy.core.numeric)
    sys.modules.setdefault('numpy._core.umath', numpy.core.umath)
import joblib
import torch
import torch.nn as nn

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent

HORIZON_CONFIG = {
    "30min": {
        "output_index": 0,
        "model":  BASE / "models/30min/lstm_methane_model_30min.pt",
        "x_test": BASE / "data/X_test_30min.npy",
    },
    "1hour": {
        "output_index": 0,
        "model":  BASE / "models/1hour/lstm_methane_model_1hour.pt",
        "x_test": BASE / "data/X_test_1hour.npy",
    },
    "2hour": {
        "output_index": 0,
        "model":  BASE / "models/2hour/lstm_methane_model_2hour.pt",
        "x_test": BASE / "data/X_test_2hour.npy",
    },
}

TARGET_SCALER_PATH = BASE / "scalers/target_scaler.pkl"

# Feature order must match training
FEATURES    = ["MM211_mlag1", "MM256_mlag1", "MM256_mdiff", "MM256_mroll6"]
N_FEATURES  = len(FEATURES)
MM256_IDX   = 1   # column index of MM256_mlag1 (proxy for current CH4)


# ── Model architecture (must match training) ──────────────────────────────────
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


def load_model(path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(str(path), map_location=device, weights_only=False)
    model = LSTMRegressor(
        input_size=ck.get("input_size",  N_FEATURES),
        hidden_size=ck.get("hidden_size", 16),
        output_size=ck.get("output_size", 1),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", choices=["30min", "1hour", "2hour"],
                        default="30min")
    args = parser.parse_args()

    cfg = HORIZON_CONFIG[args.horizon]

    print(f"Loading model ({args.horizon})...")
    model, device = load_model(cfg["model"])
    target_scaler = joblib.load(TARGET_SCALER_PATH)
    X_test        = np.load(cfg["x_test"])
    n             = X_test.shape[0]
    dev_str       = "CUDA" if device.type == "cuda" else "CPU"
    print(f"Device : {dev_str}")
    print(f"Ready  : X_test has {n} samples (0 – {n-1}). Type 'q' to quit.\n")

    while True:
        try:
            raw = input(f"Sample index [0-{n-1}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if raw.lower() == "q":
            break

        try:
            idx = int(raw)
        except ValueError:
            print("  Enter an integer.\n")
            continue

        if not (0 <= idx < n):
            print(f"  Out of range. Valid: 0 – {n-1}.\n")
            continue

        window = X_test[idx].astype(np.float32)   # (24, 4) — pre-scaled

        # Actual: last timestep of MM256_mlag1, inverse-transformed
        actual_scaled = float(window[23][MM256_IDX])
        actual = float(target_scaler.inverse_transform([[actual_scaled]])[0, 0])

        # Predicted
        x_t = torch.tensor(window[np.newaxis], dtype=torch.float32).to(device)
        with torch.no_grad():
            y_scaled = float(
                model(x_t).cpu().numpy().flatten()[cfg["output_index"]]
            )
        predicted = float(target_scaler.inverse_transform([[y_scaled]])[0, 0])

        print(f"  Actual    (MM256_mlag1 @ t=23) : {actual:.5f} % vol")
        print(f"  Predicted ({args.horizon} ahead)       : {predicted:.5f} % vol\n")


if __name__ == "__main__":
    main()
