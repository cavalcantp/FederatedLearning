"""Live broker tests: RUN_MQTT_TESTS=1 pytest -m integration (broker/certs required)."""

import os
from pathlib import Path
import socket
import ssl
import subprocess
import threading
import time
import uuid
import pytest
import paho.mqtt.client as mqtt
from fedtoy.observability import Metrics
from fedtoy.transport import MQTTTransport

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("RUN_MQTT_TESTS") != "1", reason="requires local mTLS broker"),
]
ROOT = Path(__file__).resolve().parents[1]


def context(identity=None, cert=None, key=None):
    ctx = ssl.create_default_context(cafile=str(ROOT / "certs/coordinator/ca.crt"))
    if identity:
        ctx.load_cert_chain(
            str(ROOT / f"certs/{identity}/{identity}.crt"),
            str(ROOT / f"certs/{identity}/{identity}.key"),
        )
    elif cert:
        ctx.load_cert_chain(str(cert), str(key))
    return ctx


def rejected(ctx, hostname="localhost"):
    with socket.create_connection(("localhost", 8883), timeout=3) as raw:
        try:
            with ctx.wrap_socket(raw, server_hostname=hostname) as tls:
                # TLS 1.3 may report peer rejection only on the next read.
                tls.sendall(b"\x10\x0c\x00\x04MQTT\x04\x02\x00\x05\x00\x00")
                return tls.recv(4) == b""
        except (ssl.SSLError, ConnectionResetError):
            return True


def test_missing_certificate_rejected():
    assert rejected(context())


def test_wrong_hostname_rejected():
    with socket.create_connection(("localhost", 8883), timeout=3) as raw:
        with pytest.raises(ssl.SSLCertVerificationError):
            context("hospital1").wrap_socket(raw, server_hostname="not-the-broker.invalid")


def test_untrusted_certificate_rejected(tmp_path):
    cert, key = tmp_path / "rogue.crt", tmp_path / "rogue.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-subj",
            "/CN=hospital1",
        ],
        check=True,
        capture_output=True,
    )
    assert rejected(context(cert=cert, key=key))


def test_acl_denies_impersonation_and_cross_site_updates():
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2, client_id=f"acl-{uuid.uuid4()}", protocol=mqtt.MQTTv5
    )
    client.tls_set_context(context("hospital1"))
    connected, subscribed, published = threading.Event(), threading.Event(), threading.Event()
    received, publish_codes = [], []
    client.on_connect = lambda *args: connected.set()
    client.on_subscribe = lambda *args: subscribed.set()
    client.on_publish = lambda c, u, mid, reason, props: (
        publish_codes.append(reason),
        published.set(),
    )
    client.on_message = lambda c, u, message: received.append(message.payload)
    client.connect("localhost", 8883)
    client.loop_start()
    other = MQTTTransport(
        "hospital2",
        "localhost",
        8883,
        ROOT / "certs/hospital2",
        ["experiments/security/clients/hospital2/commands"],
        Metrics(),
    )
    coordinator = MQTTTransport(
        "coordinator",
        "localhost",
        8883,
        ROOT / "certs/coordinator",
        ["experiments/security/clients/hospital2/updates"],
        Metrics(),
    )
    try:
        assert connected.wait(5)
        client.subscribe("experiments/security/clients/hospital2/updates", qos=1)
        assert subscribed.wait(5)
        other.start()
        coordinator.start()
        other.publish("experiments/security/clients/hospital2/updates", b"allowed-control")
        assert coordinator.receive(timeout=5)[1] == b"allowed-control"
        time.sleep(0.5)
        assert received == []  # Mosquitto may accept SUBSCRIBE but filter unauthorized deliveries.
        client.publish("experiments/security/clients/hospital2/updates", b"impersonation", qos=1)
        assert published.wait(5)
        assert publish_codes[-1].is_failure
        assert coordinator.receive(timeout=0.5) is None
        assert received == []
    finally:
        client.disconnect()
        client.loop_stop()
        other.close()
        coordinator.close()
