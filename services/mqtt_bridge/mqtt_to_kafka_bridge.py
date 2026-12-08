"""
MQTT-to-Kafka Bridge Service.

Subscribes to IoT sensor messages over Eclipse Mosquitto (``sensors/#``)
and forwards each validated reading to the Kafka ``raw_sensor_data`` topic.
"""

import json
import logging
import os
import signal
import sys
import time
from typing import Any, Dict, Optional, Tuple

from kafka import KafkaProducer
from kafka.errors import KafkaError
import paho.mqtt.client as mqtt

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("mqtt-kafka-bridge")


def parse_mqtt_payload(raw_payload: bytes, topic: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Parse and validate an incoming MQTT sensor payload into (kafka_key, message_dict)."""
    try:
        data = json.loads(raw_payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Dropping malformed JSON on topic %s: %s", topic, exc)
        return None

    if not isinstance(data, dict) or not data.get("equipment_id"):
        logger.warning("Dropping MQTT payload missing equipment_id on topic %s", topic)
        return None

    data.setdefault("mqtt_topic", topic)
    data.setdefault("ingest_protocol", "mqtt")
    return str(data["equipment_id"]), data


class MQTTToKafkaBridge:
    """Forwards MQTT telemetry messages into Apache Kafka."""

    def __init__(
        self,
        mqtt_host: str,
        mqtt_port: int,
        mqtt_topic: str,
        kafka_bootstrap: str,
        kafka_topic: str,
    ) -> None:
        self.mqtt_host = mqtt_host
        self.mqtt_port = mqtt_port
        self.mqtt_topic = mqtt_topic
        self.kafka_bootstrap = [s.strip() for s in kafka_bootstrap.split(",") if s.strip()]
        self.kafka_topic = kafka_topic
        self.producer: Optional[KafkaProducer] = None
        self.client: Optional[mqtt.Client] = None
        self.forwarded_count = 0
        self.error_count = 0

    def _connect_kafka(self) -> None:
        while True:
            try:
                self.producer = KafkaProducer(
                    bootstrap_servers=self.kafka_bootstrap,
                    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                    key_serializer=lambda k: k.encode("utf-8") if k else None,
                    acks=1,
                    retries=3,
                )
                logger.info("Connected to Kafka at %s", self.kafka_bootstrap)
                return
            except KafkaError as exc:
                logger.warning("Waiting for Kafka (%s): %s", self.kafka_bootstrap, exc)
                time.sleep(3)

    def _on_connect(self, client: mqtt.Client, userdata: Any, flags: Any, rc: int) -> None:
        if rc == 0:
            logger.info("Connected to MQTT broker %s:%d, subscribing to %s", self.mqtt_host, self.mqtt_port, self.mqtt_topic)
            client.subscribe(self.mqtt_topic, qos=1)
        else:
            logger.error("MQTT connection failed with code %s", rc)

    def _on_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        parsed = parse_mqtt_payload(msg.payload, msg.topic)
        if parsed is None or self.producer is None:
            self.error_count += 1
            return

        key, payload = parsed
        try:
            self.producer.send(self.kafka_topic, key=key, value=payload)
            self.forwarded_count += 1
            if self.forwarded_count % 50 == 0:
                logger.info("Forwarded %d MQTT messages to Kafka topic '%s'", self.forwarded_count, self.kafka_topic)
        except KafkaError as exc:
            self.error_count += 1
            logger.error("Kafka publish failed for %s: %s", key, exc)

    def run(self) -> None:
        self._connect_kafka()
        self.client = mqtt.Client(client_id="pm-mqtt-kafka-bridge")
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message

        while True:
            try:
                self.client.connect(self.mqtt_host, self.mqtt_port, keepalive=60)
                break
            except Exception as exc:
                logger.warning("Waiting for MQTT broker %s:%d: %s", self.mqtt_host, self.mqtt_port, exc)
                time.sleep(3)

        def _shutdown(signum: int, frame: Any) -> None:
            logger.info("Shutting down bridge (forwarded=%d, errors=%d)", self.forwarded_count, self.error_count)
            if self.client:
                self.client.disconnect()
            if self.producer:
                self.producer.flush()
                self.producer.close()
            sys.exit(0)

        signal.signal(signal.SIGTERM, _shutdown)
        signal.signal(signal.SIGINT, _shutdown)
        self.client.loop_forever()


def main() -> None:
    bridge = MQTTToKafkaBridge(
        mqtt_host=os.environ.get("MQTT_HOST", "mosquitto"),
        mqtt_port=int(os.environ.get("MQTT_PORT", "1883")),
        mqtt_topic=os.environ.get("MQTT_TOPIC", "sensors/#"),
        kafka_bootstrap=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092"),
        kafka_topic=os.environ.get("KAFKA_TOPIC", "raw_sensor_data"),
    )
    bridge.run()


if __name__ == "__main__":
    main()
