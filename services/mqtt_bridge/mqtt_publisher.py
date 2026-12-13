"""
C-MAPSS MQTT IoT Sensor Publisher.

Simulates factory turbofan edge devices publishing telemetry over MQTT
(``sensors/turbofan/<equipment_id>``) to Eclipse Mosquitto.
"""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Dict, List

import paho.mqtt.client as mqtt
import pandas as pd

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("cmapss-mqtt-publisher")

COLS = ["unit_id", "time_cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + [
    f"sensor_{i}" for i in range(1, 22)
]


def build_mqtt_message(row: pd.Series, dataset_id: str) -> Dict:
    """Convert one C-MAPSS DataFrame row into the standard telemetry JSON payload."""
    msg: Dict = {
        "equipment_id": f"ENGINE_{int(row['unit_id']):04d}",
        "unit_id": int(row["unit_id"]),
        "equipment_type": "turbofan_engine",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "time_cycle": int(row["time_cycle"]),
        "dataset": dataset_id,
        "data_source": "cmapss",
        "operating_settings": {
            "op_setting_1": float(row["op_setting_1"]),
            "op_setting_2": float(row["op_setting_2"]),
            "op_setting_3": float(row["op_setting_3"]),
        },
        "sensors": {f"sensor_{i}": float(row[f"sensor_{i}"]) for i in range(1, 22)},
    }
    if "rul" in row and pd.notna(row["rul"]):
        msg["rul"] = float(row["rul"])
    return msg


def load_cmapss_rows(data_dir: str, dataset: str, engine_ids: List[int]) -> pd.DataFrame:
    """Load C-MAPSS training data filtered to selected engine IDs."""
    path = Path(data_dir) / f"train_{dataset}.txt"
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS)
    if engine_ids:
        df = df[df["unit_id"].isin(engine_ids)].copy()
    max_cycle = df.groupby("unit_id")["time_cycle"].transform("max")
    df["rul"] = max_cycle - df["time_cycle"]
    return df.sort_values(["time_cycle", "unit_id"]).reset_index(drop=True)


def publish_stream(
    mqtt_host: str,
    mqtt_port: int,
    data_dir: str,
    dataset: str,
    engine_ids: List[int],
    rate_hz: float,
    loop: bool,
) -> None:
    """Connect to Mosquitto and publish C-MAPSS rows cycle by cycle."""
    df = load_cmapss_rows(data_dir, dataset, engine_ids)
    logger.info(
        "Loaded %d rows (%d engines) from %s/train_%s.txt",
        len(df),
        df["unit_id"].nunique(),
        data_dir,
        dataset,
    )

    client = mqtt.Client(client_id="pm-cmapss-publisher")
    while True:
        try:
            client.connect(mqtt_host, mqtt_port, keepalive=60)
            client.loop_start()
            break
        except Exception as exc:
            logger.warning("Waiting for MQTT broker %s:%d: %s", mqtt_host, mqtt_port, exc)
            time.sleep(3)

    interval = 1.0 / max(rate_hz, 0.1)
    sent = 0
    try:
        while True:
            for _, row in df.iterrows():
                msg = build_mqtt_message(row, dataset)
                topic = f"sensors/turbofan/{msg['equipment_id']}"
                client.publish(topic, json.dumps(msg), qos=1)
                sent += 1
                if sent % 50 == 0:
                    logger.info("Published %d MQTT readings (latest %s cycle %d)", sent, msg["equipment_id"], msg["time_cycle"])
                time.sleep(interval)
            if not loop:
                break
            logger.info("Completed full C-MAPSS pass; restarting stream...")
    finally:
        client.loop_stop()
        client.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish C-MAPSS telemetry to MQTT")
    parser.add_argument("--mqtt-host", default=os.environ.get("MQTT_HOST", "mosquitto"))
    parser.add_argument("--mqtt-port", type=int, default=int(os.environ.get("MQTT_PORT", "1883")))
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "/app/data/cmapss"))
    parser.add_argument("--dataset", default=os.environ.get("DATASET_ID", "FD001"))
    parser.add_argument("--engines", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--rate", type=float, default=float(os.environ.get("MQTT_RATE_HZ", "5.0")))
    parser.add_argument("--no-loop", action="store_true")
    args = parser.parse_args()

    publish_stream(
        mqtt_host=args.mqtt_host,
        mqtt_port=args.mqtt_port,
        data_dir=args.data_dir,
        dataset=args.dataset,
        engine_ids=args.engines,
        rate_hz=args.rate,
        loop=not args.no_loop,
    )


if __name__ == "__main__":
    main()
