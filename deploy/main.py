"""
main.py — Unified Edge Inference Entry Point
=============================================
Single entry point for Raspberry Pi 5 and Jetson Nano.
Auto-detects the device and selects the optimal model format.

Device → default format:
    Raspberry Pi  →  ONNX Runtime  (CPU, fastest for hidden=16 on Cortex-A76)
    Jetson Nano   →  PyTorch       (CUDA GPU via torch.cuda)
    Unknown       →  ONNX Runtime  (safest CPU fallback)

All three forecast horizons run in parallel as independent subprocess workers,
each subscribing to MQTT and publishing CH4 predictions.

Usage:
    python main.py --broker <BROKER_IP>                    # auto-detect device
    python main.py --broker 192.168.1.10 --format onnx    # force ONNX
    python main.py --broker 192.168.1.10 --format pt      # force PyTorch
    python main.py --broker 192.168.1.10 --horizons 30min 1hour
    python main.py --broker 192.168.1.10 --horizons all --benchmark

Expected layout (same on both devices):
    fyi_edge/
    ├── main.py
    ├── models/
    │   ├── 30min/   lstm_methane_model_30min.pt  +  lstm_methane_model_30min_trt.onnx
    │   ├── 1hour/
    │   └── 2hour/
    ├── scalers/
    │   ├── feature_scaler.pkl
    │   └── target_scaler.pkl
    └── results/
"""

import argparse
import collections
import csv
import json
import logging
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ── numpy._core shim (Jetson numpy 1.x vs scaler saved on numpy 2.x) ──────────
if not hasattr(np, "_core"):
    import numpy.core as _npc
    sys.modules.setdefault("numpy._core",            _npc)
    sys.modules.setdefault("numpy._core.multiarray", _npc.multiarray)
    sys.modules.setdefault("numpy._core.numeric",    _npc.numeric)
    sys.modules.setdefault("numpy._core.umath",      _npc.umath)

import joblib
import paho.mqtt.client as mqtt
import torch
import torch.nn as nn

try:
    import onnxruntime as ort
    _ORT = True
except ImportError:
    _ORT = False

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("main")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent

# ── Constants ─────────────────────────────────────────────────────────────────
FEATURES   = ["MM211_mlag1", "MM256_mlag1", "MM256_mdiff", "MM256_mroll6"]
N_FEATURES = len(FEATURES)
SEQ_LEN    = 24

TOPIC_SENSORS    = "mine/+/sensors"
TOPIC_PREDICTION = "mine/pi_gateway/prediction"
TOPIC_STATUS     = "mine/pi/status"

CH4_WARNING = 0.65
CH4_DANGER  = 0.85

HORIZON_CONFIG = {
    "30min": {"output_index": 0},
    "1hour": {"output_index": 0},
    "2hour": {"output_index": 0},
}


# ── Device detection ──────────────────────────────────────────────────────────
def detect_device() -> str:
    """Returns 'pi', 'jetson', or 'unknown'."""
    model_file = Path("/proc/device-tree/model")
    if model_file.exists():
        try:
            txt = model_file.read_bytes().decode("utf-8", errors="ignore").lower()
            if "jetson" in txt or "tegra" in txt:
                return "jetson"
            if "raspberry" in txt:
                return "pi"
        except Exception:
            pass
    # Fallback: infer from CUDA availability
    if torch.cuda.is_available():
        return "jetson"
    return "unknown"


def default_format(device: str) -> str:
    """Pick the fastest inference format for the device."""
    if device == "jetson":
        return "pt"    # CUDA GPU via PyTorch
    return "onnx"      # ONNX Runtime on CPU (Pi + unknown)


def model_path(horizon: str, fmt: str) -> Path:
    """Resolve the model file path from the unified models/ layout."""
    stem = f"lstm_methane_model_{horizon}"
    if fmt == "onnx":
        return BASE / f"models/{horizon}/{stem}_trt.onnx"
    if fmt == "pt":
        return BASE / f"models/{horizon}/{stem}.pt"
    raise ValueError(f"Unsupported format '{fmt}'. Use: onnx  pt")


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
        return self.fc2(self.relu(self.fc1(out[:, -1, :])))


# ── Model loader ──────────────────────────────────────────────────────────────
def load_model(path: Path, fmt: str):
    """
    Returns (model, kind, device).
    kind: 'onnx' | 'pt'
    """
    if fmt == "onnx":
        if not _ORT:
            raise RuntimeError("onnxruntime not installed — pip install onnxruntime")
        so = ort.SessionOptions()
        so.log_severity_level = 3   # suppress GPU detection warnings on CPU-only devices
        providers = ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(path), sess_options=so, providers=providers)
        log.info("Loaded ONNX  %s  [%s]", path.name, session.get_providers())
        return session, "onnx", None

    if fmt == "pt":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(str(path), map_location=device, weights_only=False)
        mdl = LSTMRegressor(
            input_size=ck.get("input_size",  N_FEATURES),
            hidden_size=ck.get("hidden_size", 16),
            output_size=ck.get("output_size", 1),
        ).to(device)
        mdl.load_state_dict(ck["model_state_dict"])
        mdl.eval()
        log.info("Loaded PyTorch  %s  [%s]", path.name, device)
        return mdl, "pt", device

    raise ValueError(f"Unsupported format '{fmt}'. Use: onnx  pt")


# ── Inference ─────────────────────────────────────────────────────────────────
def infer(model, kind: str, device, window_np: np.ndarray,
          output_index: int = 0) -> float:
    """window_np: (24, 4) float32 pre-scaled. Returns scaled scalar."""
    if kind == "pt":
        x = torch.tensor(window_np[np.newaxis], dtype=torch.float32).to(device)
        with torch.no_grad():
            return float(model(x).cpu().numpy().flatten()[output_index])
    inp = model.get_inputs()[0].name
    return float(
        model.run(None, {inp: window_np[np.newaxis].astype(np.float32)}
                  )[0].flatten()[output_index]
    )


# ── Inference handler ─────────────────────────────────────────────────────────
class InferenceHandler:
    def __init__(self, model, kind, device, scaler, client,
                 horizon: str, output_index: int,
                 benchmark: bool, benchmark_interval: int):
        self.model     = model
        self.kind      = kind
        self.device    = device
        self.scaler    = scaler
        self.client    = client
        self.horizon   = horizon
        self.out_idx   = output_index
        self.count     = 0

        self._latencies     = collections.deque(maxlen=2000)
        self._pred_vals     = collections.deque(maxlen=2000)
        self._hazard_counts = {"normal": 0, "WARNING": 0, "DANGER": 0}
        self._t_start       = time.monotonic()

        if benchmark:
            self._open_csv(benchmark_interval)

    def _open_csv(self, interval: int):
        results_dir = BASE / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = results_dir / f"inference_{self.horizon}_{ts}.csv"
        self._csv_f = open(path, "w", newline="", buffering=1)
        self._csv_w = csv.writer(self._csv_f)
        self._csv_w.writerow([
            "elapsed_s", "sample_count",
            "mean_ms", "p50_ms", "p95_ms", "p99_ms", "min_ms", "max_ms",
            "throughput_per_min",
            "pred_ch4_mean", "pred_ch4_std", "pred_ch4_min", "pred_ch4_max",
            "hazard_normal", "hazard_warning", "hazard_danger",
        ])
        log.info("[%s] Benchmark CSV → %s", self.horizon, path)
        import threading
        threading.Thread(target=self._bench_loop, args=(interval,), daemon=True).start()

    def _bench_loop(self, interval: int):
        while True:
            time.sleep(interval)
            self._write_csv_row()

    def _write_csv_row(self):
        lats = sorted(self._latencies)
        if not lats:
            return
        n       = len(lats)
        elapsed = time.monotonic() - self._t_start
        mean_ms = statistics.mean(lats)
        tput    = (self.count / elapsed * 60) if elapsed > 0 else 0
        preds   = list(self._pred_vals)
        hc      = self._hazard_counts
        self._csv_w.writerow([
            round(elapsed, 1), self.count,
            round(mean_ms, 3),
            round(lats[int(n * 0.50)], 3),
            round(lats[min(int(n * 0.95), n-1)], 3),
            round(lats[min(int(n * 0.99), n-1)], 3),
            round(lats[0], 3), round(lats[-1], 3),
            round(tput, 2),
            round(statistics.mean(preds), 5) if preds else "",
            round(statistics.stdev(preds), 5) if len(preds) > 1 else "",
            round(min(preds), 5) if preds else "",
            round(max(preds), 5) if preds else "",
            hc["normal"], hc["WARNING"], hc["DANGER"],
        ])

    def flush_and_close(self):
        self._write_csv_row()
        if hasattr(self, "_csv_f"):
            self._csv_f.flush()
            self._csv_f.close()

    def on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode())
        except Exception:
            return

        zone_id    = payload.get("zone_id",   "unknown")
        sample_idx = payload.get("sample_idx", -1)
        timestamp  = payload.get("timestamp",  datetime.now(timezone.utc).isoformat())
        window_raw = payload.get("data") or payload.get("window_raw")
        if window_raw is None:
            return

        window_np = np.array(window_raw, dtype=np.float32)
        if window_np.shape != (SEQ_LEN, N_FEATURES):
            log.warning("[%s] Bad window shape %s — expected (%d,%d), skip.",
                        self.horizon, window_np.shape, SEQ_LEN, N_FEATURES)
            return

        t0         = time.perf_counter()
        y_scaled   = infer(self.model, self.kind, self.device, window_np, self.out_idx)
        latency_ms = (time.perf_counter() - t0) * 1000

        y_real = float(self.scaler.inverse_transform([[y_scaled]])[0, 0])
        hazard = ("DANGER"  if y_real > CH4_DANGER
                  else "WARNING" if y_real > CH4_WARNING
                  else "normal")

        self.count += 1
        self._latencies.append(latency_ms)
        self._pred_vals.append(y_real)
        self._hazard_counts[hazard] += 1

        window_ch4_real = (
            self.scaler.inverse_transform(window_np[:, 1].reshape(-1, 1))
            .flatten().round(5).tolist()
        )

        self.client.publish(TOPIC_PREDICTION, json.dumps({
            "zone_id":              zone_id,
            "sample_idx":           sample_idx,
            "timestamp":            timestamp,
            "forecast_horizon":     self.horizon,
            "predicted_ch4_scaled": round(y_scaled, 6),
            "predicted_ch4_real":   round(y_real,   5),
            "hazard_status":        hazard,
            "inference_latency_ms": round(latency_ms, 2),
            "inference_count":      self.count,
            "window_ch4_real":      window_ch4_real,
        }), qos=1)

        sym = {"normal": "✓", "WARNING": "!", "DANGER": "⚠"}[hazard]
        log.info("%s [%s] sample=%03d  zone=%-6s  CH4=%.4f%%  [%s]  %.2fms",
                 sym, self.horizon, sample_idx, zone_id, y_real, hazard, latency_ms)


# ── Worker (one per horizon — runs as subprocess) ─────────────────────────────
def run_worker(args):
    log.info("[%s] Worker starting  device=%s  format=%s",
             args.horizon, args.device, args.format)
    signal.signal(signal.SIGTERM, lambda s, f: (_ for _ in ()).throw(SystemExit(0)))

    path            = Path(args.model)
    model, kind, dev = load_model(path, args.format)
    scaler          = joblib.load(args.y_scaler)
    cfg             = HORIZON_CONFIG[args.horizon]

    client  = mqtt.Client(client_id=f"infer_{args.horizon}", protocol=mqtt.MQTTv5)
    handler = InferenceHandler(
        model, kind, dev, scaler, client,
        horizon=args.horizon,
        output_index=cfg["output_index"],
        benchmark=args.benchmark,
        benchmark_interval=args.benchmark_interval,
    )

    def on_connect(c, userdata, flags, rc, props=None):
        if rc == 0:
            log.info("[%s] Connected → %s:%d", args.horizon, args.broker, args.port)
            c.subscribe(TOPIC_SENSORS, qos=1)
            c.publish(TOPIC_STATUS, json.dumps({
                "status": "online", "horizon": args.horizon,
                "device": args.device, "format": args.format,
            }), qos=1)
        else:
            log.error("[%s] Connection failed rc=%d", args.horizon, rc)

    def on_disconnect(c, userdata, rc, props=None):
        log.warning("[%s] Disconnected (rc=%d) — reconnecting in 5s…", args.horizon, rc)
        time.sleep(5)
        try:
            c.reconnect()
        except Exception as e:
            log.error("[%s] Reconnect failed: %s", args.horizon, e)

    client.on_connect    = on_connect
    client.on_disconnect = on_disconnect
    client.on_message    = handler.on_message
    client.will_set(TOPIC_STATUS,
                    json.dumps({"status": "offline", "horizon": args.horizon}),
                    qos=1, retain=True)

    client.connect(args.broker, args.port, keepalive=120)
    log.info("[%s] Listening on '%s' …", args.horizon, TOPIC_SENSORS)

    try:
        client.loop_forever()
    except (KeyboardInterrupt, SystemExit):
        log.info("[%s] Worker stopping.", args.horizon)
    finally:
        if args.benchmark:
            handler.flush_and_close()
        client.publish(TOPIC_STATUS,
                       json.dumps({"status": "offline", "horizon": args.horizon}), qos=1)
        client.disconnect()
        log.info("[%s] Worker stopped.", args.horizon)


# ── Orchestrator ──────────────────────────────────────────────────────────────
def run_orchestrator(args, horizons: list):
    script = str(Path(__file__).resolve())

    def spawn(horizon: str) -> subprocess.Popen:
        m_path = args.model_override.get(horizon) or str(model_path(horizon, args.format))
        cmd = [
            sys.executable, "-u", script,
            "--worker",
            "--horizon",            horizon,
            "--model",              m_path,
            "--format",             args.format,
            "--device",             args.device,
            "--y-scaler",           args.y_scaler,
            "--broker",             args.broker,
            "--port",               str(args.port),
            "--benchmark-interval", str(args.benchmark_interval),
        ]
        if args.benchmark:
            cmd.append("--benchmark")
        log.info("Spawning [%s]  model=%s", horizon, m_path)
        return subprocess.Popen(cmd)

    procs = {h: spawn(h) for h in horizons}
    log.info("Running %d horizon(s): %s  |  device=%s  format=%s",
             len(horizons), horizons, args.device, args.format)
    log.info("Press Ctrl+C to stop.")

    def shutdown(signum=None, frame=None):
        log.info("Shutting down %d worker(s)…", len(procs))
        for h, p in procs.items():
            p.terminate()
            log.info("  [%s] terminated", h)
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    while True:
        for h, p in list(procs.items()):
            if p.poll() is not None:
                log.warning("[%s] Worker crashed (rc=%d) — restarting in 5s…",
                            h, p.returncode)
                time.sleep(5)
                procs[h] = spawn(h)
        time.sleep(5)


# ── CLI ───────────────────────────────────────────────────────────────────────
def build_parser():
    p = argparse.ArgumentParser(
        description="Edge inference — mine gas hazard prediction (Pi + Jetson)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --broker 10.130.40.26                         # auto-detect
  python main.py --broker 10.130.40.26 --format onnx          # force ONNX
  python main.py --broker 10.130.40.26 --format pt            # force PyTorch
  python main.py --broker 10.130.40.26 --horizons 30min 1hour
  python main.py --broker 10.130.40.26 --horizons all --benchmark
        """,
    )

    # Device / format
    p.add_argument("--device", default=None,
                   choices=["pi", "jetson", "unknown"],
                   help="Override device detection (default: auto-detect)")
    p.add_argument("--format", default=None,
                   choices=["onnx", "pt"],
                   help="Model format (default: onnx for Pi, pt for Jetson)")

    # Horizons
    p.add_argument("--horizons", nargs="+", default=["all"],
                   help="Horizons to run: 30min 1hour 2hour  or  all (default: all)")

    # Optional per-horizon model overrides
    p.add_argument("--model-30min", default=None,
                   help="Override 30min model path")
    p.add_argument("--model-1hour", default=None,
                   help="Override 1hour model path")
    p.add_argument("--model-2hour", default=None,
                   help="Override 2hour model path")

    # Shared
    p.add_argument("--y-scaler", default=str(BASE / "scalers/target_scaler.pkl"),
                   help="Path to target scaler .pkl")
    p.add_argument("--broker",   default="192.168.1.100",
                   help="MQTT broker IP")
    p.add_argument("--port",     type=int, default=1883)
    p.add_argument("--benchmark", action="store_true",
                   help="Write per-horizon latency stats to results/ CSV")
    p.add_argument("--benchmark-interval", type=int, default=30, metavar="SECS",
                   help="Seconds between benchmark rows (default: 30)")

    # Internal worker args (hidden)
    p.add_argument("--worker",  action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--horizon", default="30min",     help=argparse.SUPPRESS)
    p.add_argument("--model",   default=None,        help=argparse.SUPPRESS)

    return p


def main():
    args = build_parser().parse_args()

    # ── Resolve device and format ─────────────────────────────────────────────
    if args.device is None:
        args.device = detect_device()
    if args.format is None:
        args.format = default_format(args.device)

    # ── Worker mode (spawned by orchestrator) ─────────────────────────────────
    if args.worker:
        run_worker(args)
        return

    # ── Orchestrator mode ─────────────────────────────────────────────────────
    log.info("Device detected : %s", args.device)
    log.info("Model format    : %s", args.format)

    if "all" in args.horizons:
        horizons = list(HORIZON_CONFIG.keys())
    else:
        horizons = []
        for h in args.horizons:
            if h not in HORIZON_CONFIG:
                sys.exit(f"Unknown horizon '{h}'. Choose: 30min  1hour  2hour  all")
            horizons.append(h)

    # Validate model files exist before spawning
    args.model_override = {
        "30min": args.model_30min,
        "1hour": args.model_1hour,
        "2hour": args.model_2hour,
    }
    for h in horizons:
        m = args.model_override.get(h) or str(model_path(h, args.format))
        if not Path(m).exists():
            sys.exit(
                f"Model not found for horizon '{h}': {m}\n"
                f"Check models/{h}/ or specify --model-{h} <path>"
            )

    run_orchestrator(args, horizons)


if __name__ == "__main__":
    main()
