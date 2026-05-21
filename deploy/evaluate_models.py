"""
Model Format Evaluator — Jetson Nano
=====================================
Benchmarks all four model formats on X_test_30min.npy:
    1. PyTorch  (.pt)
    2. ONNX Runtime (.onnx)
    3. TensorRT FP32 (.engine)
    4. TensorRT FP16 (.engine)

Metrics reported per format:
    Latency   : mean, p50, p95, p99, min, max  (ms)
    Speed     : samples/sec, ms/sample
    Throughput: windows/sec
    ML        : MSE, MAE, MAPE, RMSE, R²

Run on Jetson or Raspberry Pi:
    source venv/venv/bin/activate
    python evaluate_models.py

Results saved to: results/eval_<timestamp>.csv
"""

import csv
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

# ── numpy._core shim (Jetson numpy 1.x vs model saved on numpy 2.x) ──────────
import numpy as np
if not hasattr(np, '_core'):
    import numpy.core
    sys.modules.setdefault('numpy._core', numpy.core)
    sys.modules.setdefault('numpy._core.multiarray', numpy.core.multiarray)
    sys.modules.setdefault('numpy._core.numeric',    numpy.core.numeric)
    sys.modules.setdefault('numpy._core.umath',      numpy.core.umath)

import joblib
import torch
import torch.nn as nn

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent

MODELS = {
    "ONNX Runtime":  BASE / "models/30min/lstm_methane_model_30min_trt.onnx",
    "PyTorch (.pt)": BASE / "models/30min/lstm_methane_model_30min.pt",
    "TensorRT FP32": BASE / "models/30min/lstm_methane_model_30min.engine",
    "TensorRT FP16": BASE / "models/30min/lstm_methane_model_30min_fp16.engine",
}

X_TEST_PATH      = BASE / "data/X_test_30min.npy"
Y_TEST_REAL_PATH = BASE / "data/y_test_real_30min.npy"
TARGET_SCALER    = BASE / "scalers/target_scaler.pkl"
RESULTS_DIR      = BASE / "results"

INPUT_SHAPE  = (1, 24, 4)
N_FEATURES   = 4
WARMUP_RUNS  = 10     # discarded from latency stats


# ── Model architecture ────────────────────────────────────────────────────────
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
        return self.fc2(self.relu(self.fc1(out[:, -1, :])))


# ── ML metrics ────────────────────────────────────────────────────────────────
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    n    = len(y_true)
    err  = y_true - y_pred
    mse  = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae  = float(np.mean(np.abs(err)))

    # MAPE — skip samples where actual is ~0 to avoid division by zero
    mask = np.abs(y_true) > 1e-8
    mape = float(np.mean(np.abs(err[mask] / y_true[mask])) * 100) if mask.any() else float('nan')

    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2     = float(1 - ss_res / ss_tot) if ss_tot > 0 else float('nan')

    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE_%": mape, "R2": r2}


# ── Latency stats ─────────────────────────────────────────────────────────────
def latency_stats(times_ms: list) -> dict:
    s = sorted(times_ms)
    n = len(s)
    mean = statistics.mean(s)
    return {
        "mean_ms":          mean,
        "p50_ms":           s[int(n * 0.50)],
        "p95_ms":           s[int(n * 0.95)],
        "p99_ms":           s[int(n * 0.99)],
        "min_ms":           s[0],
        "max_ms":           s[-1],
        "throughput_per_sec": 1000.0 / mean,   # batch=1 → throughput == 1/latency
    }


# ── Runner: PyTorch ───────────────────────────────────────────────────────────
def run_pytorch(path: Path, X: np.ndarray, scaler) -> tuple:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck     = torch.load(str(path), map_location=device, weights_only=False)
    model  = LSTMRegressor(
        input_size=ck.get("input_size",  N_FEATURES),
        hidden_size=ck.get("hidden_size", 16),
        output_size=ck.get("output_size", 1),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    preds, times = [], []
    for i, window in enumerate(X):
        x_t = torch.tensor(window[np.newaxis], dtype=torch.float32).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            y_s = float(model(x_t).cpu().numpy().flatten()[0])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        if i >= WARMUP_RUNS:
            times.append((t1 - t0) * 1000)
        preds.append(float(scaler.inverse_transform([[y_s]])[0, 0]))

    return np.array(preds), times


# ── Runner: ONNX Runtime ──────────────────────────────────────────────────────
def run_onnx(path: Path, X: np.ndarray, scaler) -> tuple:
    try:
        import onnxruntime as ort
    except ImportError:
        raise RuntimeError("onnxruntime not installed — pip install onnxruntime")

    # Suppress GPU device-detection warnings on CPU-only devices (e.g. Raspberry Pi)
    so = ort.SessionOptions()
    so.log_severity_level = 3   # ERROR only (suppresses WARNING)
    sess = ort.InferenceSession(str(path), sess_options=so,
                                providers=["CPUExecutionProvider"])
    inp  = sess.get_inputs()[0].name

    preds, times = [], []
    for i, window in enumerate(X):
        x = window[np.newaxis].astype(np.float32)
        t0 = time.perf_counter()
        y_s = float(sess.run(None, {inp: x})[0].flatten()[0])
        t1 = time.perf_counter()

        if i >= WARMUP_RUNS:
            times.append((t1 - t0) * 1000)
        preds.append(float(scaler.inverse_transform([[y_s]])[0, 0]))

    return np.array(preds), times


# ── Runner: TensorRT (delegates to system python3 via subprocess) ─────────────
def run_tensorrt(path: Path, X: np.ndarray, scaler) -> tuple:
    import subprocess
    import tempfile

    helper = BASE / "_trt_helper.py"
    if not helper.exists():
        raise RuntimeError(f"Helper script not found: {helper}")

    # Save X_test to a temp file so the helper can load it
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as xf:
        x_tmp = xf.name
        np.save(x_tmp, X)

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as of:
        out_tmp = of.name

    try:
        result = subprocess.run(
            ["/usr/bin/python3", str(helper), str(path), x_tmp, out_tmp, str(WARMUP_RUNS)],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"TRT helper failed (exit {result.returncode}):\n"
                f"{result.stderr.strip()}"
            )

        data     = np.load(out_tmp)
        preds_s  = data["preds"]           # scaled predictions
        times_ms = data["times_ms"].tolist()
    finally:
        Path(x_tmp).unlink(missing_ok=True)
        Path(out_tmp).unlink(missing_ok=True)

    preds = np.array([
        float(scaler.inverse_transform([[y]])[0, 0]) for y in preds_s
    ])
    return preds, times_ms


# ── Pretty print ──────────────────────────────────────────────────────────────
def print_results(name: str, lat: dict, ml: dict):
    print(f"\n{'─'*60}")
    print(f"  {name}")
    print(f"{'─'*60}")
    print(f"  Latency  mean={lat['mean_ms']:.3f}ms  "
          f"p50={lat['p50_ms']:.3f}ms  "
          f"p95={lat['p95_ms']:.3f}ms  "
          f"p99={lat['p99_ms']:.3f}ms")
    print(f"           min={lat['min_ms']:.3f}ms  "
          f"max={lat['max_ms']:.3f}ms")
    print(f"  Throughput  {lat['throughput_per_sec']:.1f} samples/sec  "
          f"({lat['mean_ms']:.3f} ms/sample)  [batch=1, throughput = 1/latency]")
    print(f"  ML       MSE={ml['MSE']:.6f}  RMSE={ml['RMSE']:.6f}  "
          f"MAE={ml['MAE']:.6f}")
    print(f"           MAPE={ml['MAPE_%']:.2f}%  R²={ml['R2']:.6f}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Mine Gas Hazard — Model Format Evaluator")
    print("=" * 60)

    # Load data
    print(f"\nLoading data ...")
    X_test   = np.load(X_TEST_PATH)
    y_true   = np.load(Y_TEST_REAL_PATH)          # real CH4 % vol
    scaler   = joblib.load(TARGET_SCALER)
    n        = X_test.shape[0]
    print(f"  X_test : {X_test.shape}")
    print(f"  y_true : {y_true.shape}   range [{y_true.min():.4f}, {y_true.max():.4f}]")
    print(f"  Warmup : first {WARMUP_RUNS} samples discarded from latency stats")

    RUNNERS = {
        "ONNX Runtime":  (run_onnx,     MODELS["ONNX Runtime"]),   # default — fastest on CPU
        "PyTorch (.pt)": (run_pytorch,  MODELS["PyTorch (.pt)"]),
        "TensorRT FP32": (run_tensorrt, MODELS["TensorRT FP32"]),   # Jetson only
        "TensorRT FP16": (run_tensorrt, MODELS["TensorRT FP16"]),   # Jetson only
    }

    all_results = []

    for name, (runner, model_path) in RUNNERS.items():
        if not model_path.exists():
            print(f"\n[SKIP] {name} — file not found: {model_path}")
            continue

        print(f"\n[RUN] {name} ...")
        try:
            preds, times = runner(model_path, X_test, scaler)
        except Exception as e:
            print(f"  ERROR: {e}")
            continue

        # Align ground truth length (y_true may be shorter due to horizon offset)
        y_t = y_true[:len(preds)]
        p_t = preds[:len(y_t)]

        lat = latency_stats(times)
        ml  = compute_metrics(y_t, p_t)
        print_results(name, lat, ml)

        all_results.append({
            "format":          name,
            "n_samples":       len(times),
            **{k: round(v, 6) for k, v in lat.items()},
            **{k: round(v, 6) for k, v in ml.items()},
        })

    # ── Save CSV ─────────────────────────────────────────────────────────────
    if not all_results:
        print("\nNo results to save.")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS_DIR / f"eval_{ts}.csv"

    fieldnames = list(all_results[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_results)

    print(f"\n{'='*60}")
    print(f"  Results saved → {csv_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
