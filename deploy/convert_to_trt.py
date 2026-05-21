"""
ONNX → TensorRT Engine Converter — Jetson Nano
================================================
Converts LSTM methane forecast models from ONNX to TensorRT .engine format.
Must be run ON THE JETSON where TensorRT is installed (comes with JetPack).

The ONNX models use external data files (.onnx.data) — the script handles
this automatically by resolving paths relative to the ONNX file location.

Input shape : (1, 24, 4)  — batch=1, seq_len=24, n_features=4
Precision   : FP16 (uses Jetson GPU tensor cores for faster inference)
              Falls back to FP32 if FP16 is not supported.

Expected layout:
    fyp_final/
    ├── jetson/convert_to_trt.py
    └── models/
        ├── 30min/lstm_methane_model_30min_trt.onnx   ← input
        │         lstm_methane_model_30min.engine      ← output
        ├── 1hour/lstm_methane_model_1hour_trt.onnx
        └── 2hour/lstm_methane_model_2hour_trt.onnx

Usage:
    source jetson-venv/venv/bin/activate
    python convert_to_trt.py                    # convert 30min only
    python convert_to_trt.py --horizon 1hour
    python convert_to_trt.py --horizon 2hour
    python convert_to_trt.py --horizon all      # convert all three
    python convert_to_trt.py --fp32             # force FP32 precision
"""

import argparse
import os
import sys
import time
from pathlib import Path


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
ROOT       = BASE.parent               # fyp_final/
MODELS_DIR = ROOT / "models"

HORIZON_CONFIG = {
    "30min": "lstm_methane_model_30min",
    "1hour": "lstm_methane_model_1hour",
    "2hour": "lstm_methane_model_2hour",
}

# Fixed input shape: batch=1, seq_len=24, n_features=4
INPUT_SHAPE = (1, 24, 4)


def build_engine(onnx_path: Path, engine_path: Path, use_fp16: bool) -> bool:
    """Parse ONNX and build a TensorRT engine. Returns True on success."""
    # Locate TensorRT via system python3, inject only for this import
    import subprocess as _sp
    _script = (
        "import tensorrt, os; "
        "print(os.path.dirname(os.path.dirname(tensorrt.__file__)))"
    )
    try:
        _trt_base = _sp.check_output(["python3", "-c", _script],
                                     stderr=_sp.DEVNULL, text=True).strip()
    except Exception:
        _trt_base = ""

    _added = []
    if _trt_base and _trt_base not in sys.path:
        sys.path.insert(0, _trt_base)
        _added.append(_trt_base)

    try:
        import tensorrt as trt
    except ImportError:
        print("ERROR: tensorrt not found. It is pre-installed with JetPack.")
        print("       Try: python3 convert_to_trt.py")
        return False
    finally:
        for _p in _added:
            if _p in sys.path:
                sys.path.remove(_p)

    TRT_LOGGER = trt.Logger(trt.Logger.INFO)
    print(f"\n{'='*60}")
    print(f"  ONNX  : {onnx_path}")
    print(f"  Engine: {engine_path}")
    print(f"  Shape : {INPUT_SHAPE}  (batch, seq_len, features)")
    print(f"  Mode  : {'FP16' if use_fp16 else 'FP32'}")
    print(f"{'='*60}\n")

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # parse_from_file resolves external .onnx.data relative to the onnx path
    print("Parsing ONNX model...")
    if not parser.parse_from_file(str(onnx_path)):
        print("ERROR: ONNX parsing failed:")
        for i in range(parser.num_errors):
            print(f"  [{i}] {parser.get_error(i)}")
        return False

    # ── Builder config ────────────────────────────────────────────────────────
    config = builder.create_builder_config()
    config.max_workspace_size = 1 << 28   # 256 MB

    if use_fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("FP16 enabled.")
        else:
            print("WARNING: FP16 not supported on this platform — using FP32.")

    # ── Optimisation profile (fixed batch=1) ──────────────────────────────────
    profile = builder.create_optimization_profile()
    inp     = network.get_input(0)
    profile.set_shape(
        inp.name,
        min=INPUT_SHAPE,
        opt=INPUT_SHAPE,
        max=INPUT_SHAPE,
    )
    config.add_optimization_profile(profile)

    # ── Build ─────────────────────────────────────────────────────────────────
    print("Building TensorRT engine (this may take a few minutes)...")
    t0 = time.time()

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        print("ERROR: Engine build failed.")
        return False

    elapsed = time.time() - t0
    print(f"Build complete in {elapsed:.1f}s.")

    # ── Save ─────────────────────────────────────────────────────────────────
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized)

    size_mb = engine_path.stat().st_size / (1024 * 1024)
    print(f"Engine saved → {engine_path}  ({size_mb:.1f} MB)")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Convert ONNX LSTM models to TensorRT engines on Jetson"
    )
    parser.add_argument(
        "--horizon",
        choices=["30min", "1hour", "2hour", "all"],
        default="30min",
        help="Which horizon model to convert (default: 30min)",
    )
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Force FP32 precision (default: FP16)",
    )
    args = parser.parse_args()

    use_fp16 = not args.fp32
    horizons = list(HORIZON_CONFIG.keys()) if args.horizon == "all" else [args.horizon]

    results = {}
    for h in horizons:
        stem        = HORIZON_CONFIG[h]
        onnx_path   = MODELS_DIR / h / f"{stem}_trt.onnx"
        engine_path = MODELS_DIR / h / f"{stem}.engine"

        if not onnx_path.exists():
            print(f"\nERROR: ONNX file not found: {onnx_path}")
            print(f"       Run training/export_onnx_trt.py --horizon {h} first.")
            results[h] = False
            continue

        results[h] = build_engine(onnx_path, engine_path, use_fp16)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Conversion summary")
    print(f"{'='*60}")
    for h, ok in results.items():
        status = "OK " if ok else "FAILED"
        print(f"  {h:6s}  {status}")
    print()

    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
