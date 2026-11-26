"""MQTT adapter: mTLS, QoS 1, subscriptions restored on every reconnect."""

import logging
from pathlib import Path
import queue
import ssl
import threading
import paho.mqtt.client as mqtt
from .protocol import MAX_BYTES

LOG = logging.getLogger(__name__)


class MQTTTransport:
    def __init__(self, identity, host, port, certs, subscriptions, metrics):
        self.host, self.port, self.metrics = host, port, metrics
        self.inbox = queue.Queue(maxsize=256)
        self.ready = threading.Event()
        self.subscriptions = subscriptions
        self.publish_results = {}
        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2, client_id=identity, protocol=mqtt.MQTTv5
        )
        context = ssl.create_default_context(cafile=str(Path(certs) / "ca.crt"))
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(
            str(Path(certs) / f"{identity}.crt"), str(Path(certs) / f"{identity}.key")
        )
        self.client.tls_set_context(context)
        self.client.on_connect = self._connect
        self.client.on_subscribe = self._subscribe
        self.client.on_disconnect = self._disconnect
        self.client.on_message = self._message
        self.client.on_publish = self._published
        self.client.reconnect_delay_set(min_delay=1, max_delay=4)
        self.client.max_queued_messages_set(256)

    def _connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            LOG.error("broker rejected connection: %s", reason_code)
            return
        client.subscribe([(topic, 1) for topic in self.subscriptions])
        self.metrics.connected.set(1)

    def _subscribe(self, client, userdata, mid, reason_codes, properties):
        if any(code.is_failure for code in reason_codes):
            LOG.error("subscription denied")
            return
        self.ready.set()

    def _disconnect(self, client, userdata, flags, reason_code, properties):
        self.ready.clear()
        self.metrics.connected.set(0)
        LOG.info("broker disconnected: %s", reason_code)

    def _published(self, client, userdata, mid, reason_code, properties):
        self.publish_results[mid] = reason_code.is_failure
        # Bound late callbacks after a publication timeout.
        if len(self.publish_results) > 256:
            self.publish_results.pop(next(iter(self.publish_results)))

    def _message(self, client, userdata, message):
        self.metrics.bytes.labels("received").inc(len(message.payload))
        if message.retain or len(message.payload) > MAX_BYTES:
            self.metrics.messages.labels("invalid").inc()
            return
        try:
            self.inbox.put_nowait((message.topic, message.payload))
        except queue.Full:
            self.metrics.messages.labels("invalid").inc()
            LOG.error("inbound queue full; command redelivery is bounded by round deadline")

    def start(self, timeout=30):
        self.client.connect_async(self.host, self.port, keepalive=15)
        self.client.loop_start()
        if not self.ready.wait(timeout):
            self.close()
            raise TimeoutError("broker connection/subscription did not become ready")

    def publish(self, topic, payload):
        if len(payload) > MAX_BYTES:
            raise ValueError("message too large")
        result = self.client.publish(topic, payload, qos=1, retain=False)
        if result.rc != mqtt.MQTT_ERR_SUCCESS:
            raise ConnectionError(f"publish failed: {result.rc}")
        self.metrics.bytes.labels("sent").inc(len(payload))
        result.wait_for_publish(timeout=5)
        if not result.is_published():
            raise TimeoutError("MQTT publication not acknowledged")
        if self.publish_results.pop(result.mid, False):
            raise PermissionError("broker rejected publication")

    def receive(self, timeout=0.2):
        try:
            return self.inbox.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self.client.disconnect()
        self.client.loop_stop()
