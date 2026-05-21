"""
TensorRT inference helper — called by evaluate_models.py via system python3.
NOT meant to be run directly.

Usage (internal):
    python3 _trt_helper.py <engine_path> <x_npy_path> <out_npy_path> <warmup_runs>

Writes a .npz to out_npy_path containing:
    preds     : float32 array of raw (scaled) predictions
    times_ms  : float64 array of per-sample latencies (warmup excluded)
"""

import ctypes
import sys
import time

import numpy as np
import tensorrt as trt

engine_path  = sys.argv[1]
x_npy_path   = sys.argv[2]
out_npy_path = sys.argv[3]
warmup_runs  = int(sys.argv[4])

# ── Load CUDA runtime via ctypes ──────────────────────────────────────────────
def _load_cudart():
    for name in ("libcudart.so", "libcudart.so.11.0", "libcudart.so.11"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
    raise RuntimeError("libcudart.so not found")

cudart = _load_cudart()
cudart.cudaMalloc.restype    = ctypes.c_int
cudart.cudaMemcpy.restype    = ctypes.c_int
cudart.cudaDeviceSynchronize.restype = ctypes.c_int

H2D = 1
D2H = 2

def cuda_malloc(nbytes):
    ptr = ctypes.c_void_p()
    cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes))
    return ptr

def h2d(dev_ptr, host_np):
    cudart.cudaMemcpy(dev_ptr, host_np.ctypes.data_as(ctypes.c_void_p),
                      ctypes.c_size_t(host_np.nbytes), H2D)

def d2h(host_np, dev_ptr):
    cudart.cudaMemcpy(host_np.ctypes.data_as(ctypes.c_void_p), dev_ptr,
                      ctypes.c_size_t(host_np.nbytes), D2H)

def sync():
    cudart.cudaDeviceSynchronize()

# ── Load engine ───────────────────────────────────────────────────────────────
TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
with open(engine_path, "rb") as f:
    engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(f.read())

context = engine.create_execution_context()

try:
    in_idx  = engine.get_binding_index("input")
    out_idx = engine.get_binding_index("output")
except Exception:
    in_idx, out_idx = 0, 1

INPUT_SHAPE = (1, 24, 4)
x_np = np.zeros(INPUT_SHAPE, dtype=np.float32)
y_np = np.zeros((1, 1),       dtype=np.float32)

x_dev = cuda_malloc(x_np.nbytes)
y_dev = cuda_malloc(y_np.nbytes)

bindings = [None, None]
bindings[in_idx]  = x_dev.value
bindings[out_idx] = y_dev.value

# ── Run inference ─────────────────────────────────────────────────────────────
X        = np.load(x_npy_path)
preds    = []
times_ms = []

for i, window in enumerate(X):
    np.copyto(x_np, window[np.newaxis].astype(np.float32))
    h2d(x_dev, x_np)
    sync()

    t0 = time.perf_counter()
    context.execute_v2(bindings)
    sync()
    t1 = time.perf_counter()

    d2h(y_np, y_dev)
    preds.append(float(y_np.flatten()[0]))
    if i >= warmup_runs:
        times_ms.append((t1 - t0) * 1000)

cudart.cudaFree(x_dev)
cudart.cudaFree(y_dev)

np.savez(out_npy_path,
         preds=np.array(preds, dtype=np.float32),
         times_ms=np.array(times_ms, dtype=np.float64))
