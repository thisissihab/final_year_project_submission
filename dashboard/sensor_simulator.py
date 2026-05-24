"""
Edge-AI Mine Gas Hazard Prediction — Sensor Network Simulator
=============================================================
Reads X_test.npy (shape: 361, 24, 4) and replays each 24-timestep
window to an MQTT broker, simulating 4 sensor zones in a mine.
One window is broadcast per minute (configurable), matching the
real deployment where the Raspberry Pi receives data every minute.

Architecture:
  [This PC]  sensor_simulator.py
                  │
                  │  MQTT  (one topic per zone)
                  ▼
         Mosquitto broker (localhost:1883)
                  │
                  │  TCP/LAN
                  ▼
         Raspberry Pi  ──► LSTM inference ──► hazard alert

Usage:
    pip install paho-mqtt numpy scikit-learn joblib
    python sensor_simulator.py [--topology star|mesh|ring]
                               [--interval 60]
                               [--broker localhost]
                               [--port 1883]
"""

import argparse
import json
import logging
import time
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("simulator")

# ── Constants ─────────────────────────────────────────────────────────────────
FEATURE_NAMES = ["MM211_mlag1", "MM256_mlag1", "MM256_mdiff", "MM256_mroll6"]
ZONE_IDS      = ["zone_A", "zone_B", "zone_C", "zone_D"]

# Hazard thresholds for the simulator's own logging (not used for prediction)
CH4_WARNING_PPM  = 0.65   # ~1% LEL equivalent in scaled units
CH4_DANGER_PPM   = 0.85

# ── Topology helpers ──────────────────────────────────────────────────────────
def build_topology(name: str):
    """
    Returns a dict: zone_id -> list[zone_id it forwards data to].
    In star topology every node sends directly to the Pi gateway.
    In mesh each node also forwards to its neighbours.
    In ring each node forwards to the next.
    """
    if name == "star":
        # All zones publish independently — no relay
        return {z: [] for z in ZONE_IDS}

    if name == "mesh":
        # Each zone also copies readings to its two neighbours
        n = len(ZONE_IDS)
        return {
            ZONE_IDS[i]: [ZONE_IDS[(i - 1) % n], ZONE_IDS[(i + 1) % n]]
            for i in range(n)
        }

    if name == "ring":
        n = len(ZONE_IDS)
        return {ZONE_IDS[i]: [ZONE_IDS[(i + 1) % n]] for i in range(n)}

    raise ValueError(f"Unknown topology '{name}'. Choose: star | mesh | ring")


# ── MQTT helpers ─────────────────────────────────────────────────────────────
def make_client(broker: str, port: int) -> mqtt.Client:
    client = mqtt.Client(client_id="mine_simulator", protocol=mqtt.MQTTv5)

    def on_connect(c, userdata, flags, rc, props=None):
        if rc == 0:
            log.info("Connected to MQTT broker at %s:%d", broker, port)
        else:
            log.error("MQTT connection failed, rc=%d", rc)

    def on_disconnect(c, userdata, rc, props=None):
        log.warning("Disconnected from MQTT broker (rc=%d)", rc)

    client.on_connect    = on_connect
    client.on_disconnect = on_disconnect
    client.connect(broker, port, keepalive=120)
    client.loop_start()
    return client


def publish_window(client: mqtt.Client,
                   zone_id: str,
                   window: np.ndarray,   # shape (24, 4) — scaled values
                   sample_idx: int,
                   topology_relays: list,
                   qos: int = 1):
    """
    Publish a full 24-timestep sensor window for one zone.
    Topic: mine/<zone_id>/sensors
    Payload: JSON with metadata + timestep array
    """
    topic   = f"mine/{zone_id}/sensors"
    payload = {
        "zone_id":    zone_id,
        "sample_idx": sample_idx,
        "timestamp":  datetime.utcnow().isoformat() + "Z",
        "sequence_length": int(window.shape[0]),
        "features":   FEATURE_NAMES,
        "data":       window.tolist(),            # list[list[float]], shape 24×4
        "relay_path": [zone_id] + topology_relays,
    }
    result = client.publish(topic, json.dumps(payload), qos=qos)
    if result.rc != mqtt.MQTT_ERR_SUCCESS:
        log.warning("Publish to %s failed (rc=%d)", topic, result.rc)
    else:
        ch4_last = window[-1, 1]   # last timestep, col 1 = MM256_mlag1 (target sensor)
        level    = ("DANGER ⚠" if ch4_last > CH4_DANGER_PPM
                    else "WARNING !" if ch4_last > CH4_WARNING_PPM
                    else "normal")
        log.info("→ %s  sample=%03d  CH4_scaled=%.4f  [%s]",
                 topic, sample_idx, ch4_last, level)

    # Relay for mesh/ring topologies
    for relay_zone in topology_relays:
        relay_topic = f"mine/{relay_zone}/relay"
        relay_payload = {**payload, "relayed_from": zone_id, "relay_zone": relay_zone}
        client.publish(relay_topic, json.dumps(relay_payload), qos=qos)
        log.debug("  relayed → %s", relay_topic)


# ── Main simulation loop ──────────────────────────────────────────────────────
def run(args):
    log.info("Loading test data from %s", args.data_path)
    X_test = np.load(args.data_path)               # (361, 24, 4)
    n_samples = X_test.shape[0]
    log.info("Loaded X_test  shape=%s  dtype=%s", X_test.shape, X_test.dtype)

    topology = build_topology(args.topology)
    log.info("Topology: %s  → %s", args.topology, topology)

    client = make_client(args.broker, args.port)
    time.sleep(1)   # wait for MQTT handshake

    # Publish topology metadata once so the Pi can log it
    client.publish(
        "mine/meta/topology",
        json.dumps({
            "topology":   args.topology,
            "zones":      ZONE_IDS,
            "n_samples":  n_samples,
            "interval_s": args.interval,
            "features":   FEATURE_NAMES,
        }),
        qos=1, retain=True,
    )

    log.info("Starting simulation: %d samples, interval=%ds", n_samples, args.interval)
    log.info("Press Ctrl+C to stop.\n")

    for idx in range(n_samples):
        window = X_test[idx]   # (24, 4) — already scaled

        # Each zone receives the same sensor window (MM256_mlag1, MM256_mdiff,
        # MM256_mroll6, MM211_mlag1); identical windows are broadcast to all zones.
        threads = []
        for zone_id in ZONE_IDS:
            relays = topology[zone_id]
            t = threading.Thread(
                target=publish_window,
                args=(client, zone_id, window, idx, relays),
                daemon=True,
            )
            threads.append(t)

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Publish a combined "gateway" aggregated message (all 4 zones)
        client.publish(
            "mine/gateway/aggregated",
            json.dumps({
                "sample_idx": idx,
                "timestamp":  datetime.utcnow().isoformat() + "Z",
                "zones":      ZONE_IDS,
                "data":       window.tolist(),
                "features":   FEATURE_NAMES,
            }),
            qos=1,
        )

        remaining = n_samples - idx - 1
        log.info("Sample %d/%d published. Next in %ds  (%d remaining).\n",
                 idx + 1, n_samples, args.interval, remaining)

        if remaining > 0:
            time.sleep(args.interval)

    log.info("All %d samples published. Simulation complete.", n_samples)
    client.publish("mine/meta/status", json.dumps({"status": "complete"}), qos=1)
    time.sleep(1)
    client.loop_stop()
    client.disconnect()


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mine sensor network simulator for Edge-AI gas hazard prediction"
    )
    parser.add_argument(
        "--data-path",
        default=str(Path(__file__).parent.parent / "models/30min/X_test_30min.npy"),
        help="Path to X_test .npy file (shape: N x 24 x 4)"
    )
    parser.add_argument(
        "--topology", choices=["star", "mesh", "ring"], default="star",
        help="Sensor network topology. Default: star"
    )
    parser.add_argument(
        "--interval", type=int, default=60,
        help="Seconds between samples (default 60 = 1 per minute)"
    )
    parser.add_argument("--broker", default="localhost",
                        help="MQTT broker hostname/IP. Default: localhost")
    parser.add_argument("--port",   type=int, default=1883,
                        help="MQTT broker port. Default: 1883")
    args = parser.parse_args()
    run(args)
