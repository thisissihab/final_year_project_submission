"""
Hardware Stats Monitor — Jetson Nano / Raspberry Pi
=====================================================
Captures system hardware metrics every second and saves them to CSV.
Run in a separate terminal alongside pi_inference.py.

Works on both Jetson (GPU/power via jtop) and Raspberry Pi (CPU/RAM/temp only).

Metrics captured:
    CPU   : per-core utilisation (%), overall %, frequency (MHz)
    Memory: used/total RAM (MB), swap used (MB)
    GPU   : utilisation (%), memory used (MB), frequency (MHz)  [Jetson only — via jtop]
    Power : total board power (mW), CPU power, GPU power        [Jetson only — via jtop]
    Temp  : CPU, GPU, thermal zone temperatures (°C)

Usage:
    # Jetson
    source jetson-venv/venv/bin/activate
    python hw_monitor.py

    # Raspberry Pi
    source pi-venv/venv/bin/activate
    python hw_monitor.py

    python hw_monitor.py --interval 2           # sample every 2 seconds
    python hw_monitor.py --out my_run.csv       # custom output file
    python hw_monitor.py --duration 300         # stop after 5 minutes

Press Ctrl+C to stop and finalise the CSV.
"""

import argparse
import csv
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import psutil
    _PSUTIL = True
except ImportError:
    _PSUTIL = False
    print("[WARN] psutil not found — CPU/RAM stats unavailable.  pip install psutil")

# jtop is Jetson-only — silently skip on Raspberry Pi
try:
    from jtop import jtop
    _JTOP = True
except ImportError:
    _JTOP = False

# Detect platform
import platform as _platform
_IS_JETSON = _JTOP or "tegra" in open("/proc/device-tree/model").read().lower() \
    if __import__("pathlib").Path("/proc/device-tree/model").exists() else False
_IS_PI     = "raspberry" in (
    open("/proc/device-tree/model").read().lower()
    if __import__("pathlib").Path("/proc/device-tree/model").exists() else ""
)

_DEVICE = "Jetson" if _IS_JETSON else ("Raspberry Pi" if _IS_PI else "Unknown")


# ── Temperature readers ───────────────────────────────────────────────────────
def _read_thermal_zones() -> dict:
    """Read all /sys/class/thermal/thermal_zone* entries."""
    temps = {}
    base = Path("/sys/class/thermal")
    for zone in sorted(base.glob("thermal_zone*")):
        try:
            temp = int((zone / "temp").read_text().strip()) / 1000.0
            try:
                name = (zone / "type").read_text().strip()
            except Exception:
                name = zone.name
            temps[name] = temp
        except Exception:
            pass
    return temps


# ── CPU stats (psutil) ────────────────────────────────────────────────────────
def _cpu_stats() -> dict:
    if not _PSUTIL:
        return {}
    stats = {}

    # Per-core utilisation
    per_core = psutil.cpu_percent(percpu=True)
    for i, pct in enumerate(per_core):
        stats[f"cpu{i}_pct"] = pct

    stats["cpu_total_pct"] = psutil.cpu_percent()

    # CPU frequency
    try:
        freq = psutil.cpu_freq()
        if freq:
            stats["cpu_freq_mhz"] = round(freq.current, 1)
    except Exception:
        pass

    # RAM
    mem = psutil.virtual_memory()
    stats["ram_used_mb"]  = round(mem.used  / 1e6, 1)
    stats["ram_total_mb"] = round(mem.total / 1e6, 1)
    stats["ram_pct"]      = mem.percent

    # Swap
    swap = psutil.swap_memory()
    stats["swap_used_mb"]  = round(swap.used  / 1e6, 1)
    stats["swap_total_mb"] = round(swap.total / 1e6, 1)

    return stats


# ── GPU / Power stats (jtop) ──────────────────────────────────────────────────
def _jetson_stats(jetson) -> dict:
    if jetson is None:
        return {}
    stats = {}
    try:
        s = jetson.stats

        # GPU
        stats["gpu_pct"]      = s.get("GPU", "")
        stats["gpu_freq_mhz"] = s.get("GR3D_FREQ", "")

        # Memory (jtop reports in MB)
        stats["gpu_ram_used_mb"]  = s.get("RAM", "")

        # Power (mW)
        stats["power_total_mw"] = s.get("Power TOT", "")
        stats["power_cpu_mw"]   = s.get("Power CPU", "")
        stats["power_gpu_mw"]   = s.get("Power GPU", "")

        # Temperatures
        stats["temp_cpu_c"] = s.get("Temp CPU", "")
        stats["temp_gpu_c"] = s.get("Temp GPU", "")
        stats["temp_ao_c"]  = s.get("Temp AO",  "")

    except Exception:
        pass
    return stats


# ── CSV field names ───────────────────────────────────────────────────────────
def _build_fieldnames(n_cpu_cores: int, thermal_names: list) -> list:
    fields = ["timestamp", "elapsed_s"]

    # CPU per-core
    for i in range(n_cpu_cores):
        fields.append(f"cpu{i}_pct")
    fields += ["cpu_total_pct", "cpu_freq_mhz",
               "ram_used_mb", "ram_total_mb", "ram_pct",
               "swap_used_mb", "swap_total_mb"]

    # GPU / power (jtop)
    fields += ["gpu_pct", "gpu_freq_mhz", "gpu_ram_used_mb",
               "power_total_mw", "power_cpu_mw", "power_gpu_mw",
               "temp_cpu_c", "temp_gpu_c", "temp_ao_c"]

    # Thermal zones
    for name in thermal_names:
        fields.append(f"thermal_{name}_c")

    return fields


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Jetson hardware stats monitor — samples every N seconds"
    )
    parser.add_argument("--interval", type=float, default=1.0,
                        help="Sampling interval in seconds (default: 1)")
    parser.add_argument("--out",      default=None,
                        help="Output CSV path (default: hw_stats_<timestamp>.csv)")
    parser.add_argument("--duration", type=int, default=0,
                        help="Stop after N seconds (default: 0 = run until Ctrl+C)")
    args = parser.parse_args()

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else Path(f"hw_stats_{ts}.csv")

    # ── Discover hardware layout ──────────────────────────────────────────────
    n_cores      = psutil.cpu_count(logical=True) if _PSUTIL else 4
    thermal_init = _read_thermal_zones()
    thermal_names = list(thermal_init.keys())
    fieldnames   = _build_fieldnames(n_cores, thermal_names)

    # ── Detect and announce device ────────────────────────────────────────────
    print(f"[hw_monitor] Device   : {_DEVICE}")
    print(f"[hw_monitor] psutil   : {'yes' if _PSUTIL else 'NO — pip install psutil'}")
    print(f"[hw_monitor] jtop/GPU : {'yes (Jetson)' if _JTOP else 'no (Raspberry Pi or not installed)'}")

    # ── Start jtop (Jetson only) ──────────────────────────────────────────────
    jetson = None
    if _JTOP:
        try:
            jetson = jtop()
            jetson.start()
            time.sleep(0.5)   # let jtop initialise
            print("[jtop] GPU/power monitoring active.")
        except Exception as e:
            print(f"[WARN] jtop failed to start: {e}")
            jetson = None
    else:
        print("[hw_monitor] Running in CPU-only mode (no GPU/power stats).")

    # ── Open CSV ──────────────────────────────────────────────────────────────
    f   = open(out, "w", newline="", buffering=1)
    w   = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    w.writeheader()

    t_start  = time.monotonic()
    sample_n = 0
    running  = True

    def _stop(sig, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT,  _stop)
    signal.signal(signal.SIGTERM, _stop)

    print(f"[hw_monitor] Sampling every {args.interval}s → {out}")
    print("[hw_monitor] Press Ctrl+C to stop.\n")

    # Print header to console
    hdr = f"{'Time':>8}  {'CPU%':>5}  {'RAM MB':>7}  {'GPU%':>5}  {'Power W':>8}  {'CPU°C':>6}  {'GPU°C':>6}"
    print(hdr)
    print("─" * len(hdr))

    while running:
        loop_start = time.monotonic()
        elapsed    = loop_start - t_start

        if args.duration > 0 and elapsed >= args.duration:
            break

        # ── Collect ───────────────────────────────────────────────────────────
        row = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "elapsed_s": round(elapsed, 1),
        }
        row.update(_cpu_stats())
        row.update(_jetson_stats(jetson))

        # Read thermal zones and store as named columns
        thermal_zones = _read_thermal_zones()
        for name, temp in thermal_zones.items():
            row[f"thermal_{name}_c"] = temp

        # ── Fallback temperatures for Pi (no jtop) ────────────────────────────
        # On Raspberry Pi, thermal_zone0 = CPU temperature
        if "temp_cpu_c" not in row or row["temp_cpu_c"] == "":
            # Try psutil sensors first (most reliable)
            try:
                sensors = psutil.sensors_temperatures()
                for chip in ("cpu_thermal", "cpu-thermal", "bcm2835_thermal",
                             "coretemp", "k10temp"):
                    if chip in sensors and sensors[chip]:
                        row["temp_cpu_c"] = round(sensors[chip][0].current, 1)
                        break
            except Exception:
                pass

            # Fall back to thermal zone 0 directly
            if "temp_cpu_c" not in row or row["temp_cpu_c"] == "":
                first_temp = next(iter(thermal_zones.values()), None)
                if first_temp is not None:
                    row["temp_cpu_c"] = round(first_temp, 1)

        w.writerow(row)
        sample_n += 1

        # ── Console display ───────────────────────────────────────────────────
        cpu_pct   = row.get("cpu_total_pct",  "—")
        ram_used  = row.get("ram_used_mb",    "—")
        gpu_pct   = row.get("gpu_pct",        "—")
        power_mw  = row.get("power_total_mw", "—")
        temp_cpu  = row.get("temp_cpu_c",     "—")
        temp_gpu  = row.get("temp_gpu_c",     "—")

        power_w = f"{power_mw/1000:.2f}" if isinstance(power_mw, (int, float)) else "—"
        temp_cpu_s = f"{temp_cpu:.1f}" if isinstance(temp_cpu, float) else str(temp_cpu)
        temp_gpu_s = f"{temp_gpu:.1f}" if isinstance(temp_gpu, float) else str(temp_gpu)

        print(f"{row['timestamp']:>8}  "
              f"{str(cpu_pct):>5}  "
              f"{str(ram_used):>7}  "
              f"{str(gpu_pct):>5}  "
              f"{power_w:>8}  "
              f"{temp_cpu_s:>6}  "
              f"{temp_gpu_s:>6}")

        # ── Sleep remainder of interval ───────────────────────────────────────
        spent = time.monotonic() - loop_start
        wait  = args.interval - spent
        if wait > 0:
            time.sleep(wait)

    # ── Cleanup ───────────────────────────────────────────────────────────────
    f.flush()
    f.close()
    if jetson is not None:
        try:
            jetson.stop()
        except Exception:
            pass

    print(f"\n[hw_monitor] Stopped. {sample_n} samples saved → {out}")


if __name__ == "__main__":
    main()
