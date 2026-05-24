"""
Mine Gas Hazard — Simulation Dashboard
=======================================
Flask + SocketIO backend.

Run:
    pip install flask flask-socketio paho-mqtt>=2.0.0 simple-websocket
    python app.py
Then open: http://localhost:5000
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import paho.mqtt.client as mqtt
from flask import Flask, jsonify, render_template
from flask_socketio import SocketIO

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent          # fyp_final/
SIMULATOR   = str(BASE_DIR / "dashboard/sensor_simulator.py")
MOSQUITTO   = "/usr/local/sbin/mosquitto"

# ── Y-scaler (inverse-transforms scaled MM256_mean → real CH4 % vol) ──────────
try:
    _y_scaler = joblib.load(BASE_DIR / "scalers/target_scaler.pkl")
except Exception:
    _y_scaler = None

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = "mine-dashboard-2024"
socketio = SocketIO(app, async_mode="threading", cors_allowed_origins="*")

# ── Shared state ──────────────────────────────────────────────────────────────
_lock = threading.Lock()

_procs = {
    "mosquitto":  None,   # subprocess.Popen | None
    "simulator":  None,
}
_sim_paused = False
_last_sim_config = {"topology": "star", "interval": 5}

ZONES = ["zone_A", "zone_B", "zone_C", "zone_D"]
MAX_PRED_HISTORY = 100

_zones = {
    z: {"sample_idx": None, "ch4_scaled": None, "last_seen": None, "active": False}
    for z in ZONES
}

HORIZONS = ["30min", "1hour", "2hour"]
# ring-buffer of Pi prediction records per zone per forecast horizon
_predictions = {z: {h: [] for h in HORIZONS} for z in ZONES}

_monitor_client = None   # paho client that watches MQTT topics


# ── Subprocess helpers ────────────────────────────────────────────────────────

def _is_running(key):
    p = _procs.get(key)
    if p is True:      # external process sentinel
        return True
    return p is not None and p.poll() is None


def _stream(proc, tag):
    """Read proc stdout line-by-line and emit to all clients (background thread)."""
    try:
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                socketio.emit("log", {"tag": tag, "line": line})
    except Exception:
        pass
    socketio.emit("log", {"tag": tag, "line": f"[{tag} process ended]"})
    socketio.emit("status_update", _build_status())


def _build_status():
    with _lock:
        return {
            "mosquitto":    _is_running("mosquitto"),
            "simulator":    _is_running("simulator"),
            "sim_paused":   _sim_paused,
            "zones":        {z: dict(v) for z, v in _zones.items()},
        }


# ── MQTT monitor (tracks zone activity) ──────────────────────────────────────

def _start_monitor():
    global _monitor_client
    try:
        client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id="dashboard_monitor",
        )

        def on_connect(c, userdata, flags, reason_code, props):
            if not reason_code.is_failure:
                c.subscribe([("mine/+/sensors", 0), ("mine/pi_gateway/prediction", 0)])
                socketio.emit("log", {"tag": "broker", "line": "[monitor] subscribed to mine/+/sensors and mine/pi_gateway/prediction"})

        def on_message(c, userdata, msg):
            if msg.topic == "mine/pi_gateway/prediction":
                _handle_prediction(msg)
            else:
                _handle_sensor(msg)

        def _handle_sensor(msg):
            parts = msg.topic.split("/")
            if len(parts) != 3:
                return
            zone_id = parts[1]
            if zone_id not in _zones:
                return
            try:
                payload    = json.loads(msg.payload.decode())
                sample_idx = payload.get("sample_idx", 0)
                data       = payload.get("data")          # list[list[float]], 24×4
                ch4_scaled = round(data[-1][1], 4) if data else None   # col 1 = MM256_mlag1

                # Inverse-transform MM256_mlag1 (col 1) → real CH4 % vol for chart
                window_ch4_real = None
                if _y_scaler is not None and data:
                    mm256_scaled = np.array([[row[1]] for row in data], dtype=np.float32)
                    window_ch4_real = (
                        _y_scaler.inverse_transform(mm256_scaled)
                        .flatten()
                        .round(5)
                        .tolist()
                    )

                now = datetime.now(timezone.utc).isoformat()
                with _lock:
                    _zones[zone_id].update({
                        "sample_idx": sample_idx,
                        "ch4_scaled": ch4_scaled,
                        "last_seen":  now,
                        "active":     True,
                    })
                socketio.emit("zone_update", {
                    "zone_id":         zone_id,
                    "sample_idx":      sample_idx,
                    "ch4_scaled":      ch4_scaled,
                    "window_ch4_real": window_ch4_real,
                    "last_seen":       now,
                })
            except Exception:
                pass

        def _handle_prediction(msg):
            try:
                payload  = json.loads(msg.payload.decode())
                zone_id  = payload.get("zone_id")
                horizon  = payload.get("forecast_horizon", "1h")
                if zone_id not in _predictions or horizon not in HORIZONS:
                    return
                record = {
                    "sample_idx":      payload.get("sample_idx"),
                    "ch4_real":        payload.get("predicted_ch4_real"),
                    "hazard":          payload.get("hazard_status"),
                    "latency_ms":      payload.get("inference_latency_ms"),
                    "ts":              payload.get("timestamp"),
                    "window_ch4_real": payload.get("window_ch4_real"),
                }
                with _lock:
                    bucket = _predictions[zone_id][horizon]
                    bucket.append(record)
                    if len(bucket) > MAX_PRED_HISTORY:
                        bucket.pop(0)
                socketio.emit("prediction_update",
                              {"zone_id": zone_id, "horizon": horizon, **record})
            except Exception:
                pass

        client.on_connect = on_connect
        client.on_message = on_message
        client.connect("localhost", 1883, keepalive=60)
        client.loop_start()
        _monitor_client = client
    except Exception as e:
        socketio.emit("log", {"tag": "broker", "line": f"[monitor] connect error: {e}"})


def _stop_monitor():
    global _monitor_client
    if _monitor_client:
        try:
            _monitor_client.loop_stop()
            _monitor_client.disconnect()
        except Exception:
            pass
        _monitor_client = None


# ── Zone staleness watchdog ───────────────────────────────────────────────────

def _staleness_watchdog():
    """Background task: mark zones inactive if no message for >15 s."""
    while True:
        time.sleep(5)
        now = datetime.now(timezone.utc)
        updated = []
        with _lock:
            for z, info in _zones.items():
                if info["active"] and info["last_seen"]:
                    try:
                        last = datetime.fromisoformat(info["last_seen"])
                        if (now - last).total_seconds() > 15:
                            info["active"] = False
                            updated.append(z)
                    except Exception:
                        pass
        for z in updated:
            socketio.emit("zone_inactive", {"zone_id": z})


socketio.start_background_task(_staleness_watchdog)


# ── SocketIO event handlers ───────────────────────────────────────────────────

def _port_in_use(port=1883):
    import socket as _socket
    with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as s:
        return s.connect_ex(("localhost", port)) == 0


@socketio.on("start_mosquitto")
def handle_start_mosquitto():
    if _is_running("mosquitto"):
        socketio.emit("log", {"tag": "broker", "line": "Broker already running."})
        socketio.emit("status_update", _build_status())
        return

    # Port already bound by an external mosquitto process
    if _port_in_use(1883):
        socketio.emit("log", {"tag": "broker", "line": "Port 1883 already in use — attaching to existing broker."})
        with _lock:
            _procs["mosquitto"] = True   # sentinel: externally managed
        socketio.emit("status_update", _build_status())
        _start_monitor()
        return

    try:
        proc = subprocess.Popen(
            [MOSQUITTO, "-v"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        with _lock:
            _procs["mosquitto"] = proc
        socketio.start_background_task(_stream, proc, "broker")
        socketio.emit("log", {"tag": "broker", "line": "MQTT broker started."})
        socketio.emit("status_update", _build_status())
        time.sleep(0.8)
        _start_monitor()
    except Exception as e:
        socketio.emit("log", {"tag": "broker", "line": f"Failed to start broker: {e}"})


@socketio.on("stop_mosquitto")
def handle_stop_mosquitto():
    _stop_monitor()
    p = _procs.get("mosquitto")
    if p and p is not True:
        p.terminate()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
    with _lock:
        _procs["mosquitto"] = None
    socketio.emit("log", {"tag": "broker", "line": "MQTT broker stopped."})
    socketio.emit("status_update", _build_status())


@socketio.on("start_simulator")
def handle_start_simulator(data):
    if _is_running("simulator"):
        socketio.emit("log", {"tag": "sim", "line": "Simulator already running."})
        socketio.emit("status_update", _build_status())
        return
    if not _is_running("mosquitto"):
        socketio.emit("log", {"tag": "sim", "line": "Start the MQTT broker first."})
        return

    topology = data.get("topology", "star")
    interval = int(data.get("interval", 5))
    with _lock:
        _last_sim_config.update({"topology": topology, "interval": interval})

    try:
        proc = subprocess.Popen(
            [sys.executable, "-u", SIMULATOR,
             "--topology", topology,
             "--interval", str(interval),
             "--broker", "localhost"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            cwd=str(BASE_DIR),
        )
        with _lock:
            _procs["simulator"] = proc
        socketio.start_background_task(_stream, proc, "sim")
        socketio.emit("log", {
            "tag": "sim",
            "line": f"Simulator started — topology={topology}  interval={interval}s",
        })
        socketio.emit("status_update", _build_status())
    except Exception as e:
        socketio.emit("log", {"tag": "sim", "line": f"Failed to start simulator: {e}"})


@socketio.on("stop_simulator")
def handle_stop_simulator():
    global _sim_paused
    p = _procs.get("simulator")
    if p:
        if _sim_paused:
            p.send_signal(signal.SIGCONT)  # resume so terminate() is received
        p.terminate()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
        with _lock:
            _procs["simulator"] = None
            _sim_paused = False
    # Clear zone active flags
    with _lock:
        for z in _zones:
            _zones[z]["active"] = False
    socketio.emit("log", {"tag": "sim", "line": "Simulator stopped."})
    socketio.emit("status_update", _build_status())
    for z in ZONES:
        socketio.emit("zone_inactive", {"zone_id": z})


@socketio.on("pause_simulator")
def handle_pause_simulator():
    global _sim_paused
    p = _procs.get("simulator")
    if p and not _sim_paused:
        p.send_signal(signal.SIGSTOP)
        with _lock:
            _sim_paused = True
        socketio.emit("log", {"tag": "sim", "line": "Simulator paused."})
        socketio.emit("status_update", _build_status())


@socketio.on("resume_simulator")
def handle_resume_simulator():
    global _sim_paused
    p = _procs.get("simulator")
    if p and _sim_paused:
        p.send_signal(signal.SIGCONT)
        with _lock:
            _sim_paused = False
        socketio.emit("log", {"tag": "sim", "line": "Simulator resumed."})
        socketio.emit("status_update", _build_status())


@socketio.on("reset")
def handle_reset():
    global _sim_paused
    # Stop simulator if running
    p = _procs.get("simulator")
    if p:
        if _sim_paused:
            p.send_signal(signal.SIGCONT)
        p.terminate()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
        with _lock:
            _procs["simulator"] = None
            _sim_paused = False

    # Clear all server-side prediction and zone data
    with _lock:
        for z in ZONES:
            _zones[z] = {"sample_idx": None, "ch4_scaled": None, "last_seen": None, "active": False}
        for z in _predictions:
            for h in HORIZONS:
                _predictions[z][h].clear()

    socketio.emit("reset_ack")
    socketio.emit("log", {"tag": "sys", "line": "─── Reset ─── chart cleared, restarting simulator…"})
    socketio.emit("status_update", _build_status())

    # Restart simulator if broker is up
    if not _is_running("mosquitto"):
        return
    with _lock:
        cfg = dict(_last_sim_config)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-u", SIMULATOR,
             "--topology", cfg["topology"],
             "--interval", str(cfg["interval"]),
             "--broker", "localhost"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            cwd=str(BASE_DIR),
        )
        with _lock:
            _procs["simulator"] = proc
        socketio.start_background_task(_stream, proc, "sim")
        socketio.emit("log", {
            "tag": "sim",
            "line": f"Simulator restarted — topology={cfg['topology']}  interval={cfg['interval']}s",
        })
        socketio.emit("status_update", _build_status())
    except Exception as e:
        socketio.emit("log", {"tag": "sim", "line": f"Failed to restart simulator: {e}"})


# ── REST status snapshot (used on page load) ──────────────────────────────────

@app.route("/api/status")
def api_status():
    return jsonify(_build_status())


@app.route("/api/predictions")
def api_predictions():
    with _lock:
        return jsonify({
            z: {h: list(records) for h, records in horizons.items()}
            for z, horizons in _predictions.items()
        })


# ── Serve dashboard ───────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Dashboard running at http://localhost:5001")
    socketio.run(app, host="0.0.0.0", port=5001, debug=False, use_reloader=False)
