"""Exercise adapter failure semantics without replacing the domain state machine."""

from types import SimpleNamespace
from unittest.mock import Mock
import queue
import threading
import pytest
from fedtoy.transport import MQTTTransport
from fedtoy.observability import Metrics
from fedtoy.protocol import MAX_BYTES


@pytest.fixture
def adapter():
    transport = MQTTTransport.__new__(MQTTTransport)
    transport.metrics = Metrics()
    transport.inbox = queue.Queue(maxsize=1)
    transport.ready = threading.Event()
    transport.subscriptions = ["commands"]
    transport.host, transport.port = "localhost", 8883
    transport.publish_results = {}
    transport.client = Mock()
    return transport


def test_reconnect_restores_subscription_and_disconnect_clears_ready(adapter):
    success = SimpleNamespace(is_failure=False)
    adapter._connect(adapter.client, None, None, success, None)
    adapter.client.subscribe.assert_called_once_with([("commands", 1)])
    adapter._subscribe(None, None, 1, [success], None)
    assert adapter.ready.is_set()
    adapter._disconnect(None, None, None, "lost", None)
    assert not adapter.ready.is_set()
    adapter._subscribe(None, None, 1, [SimpleNamespace(is_failure=True)], None)
    assert not adapter.ready.is_set()
    adapter._connect(adapter.client, None, None, SimpleNamespace(is_failure=True), None)
    assert adapter.client.subscribe.call_count == 1


def test_retained_oversized_and_queue_overflow_messages_rejected(adapter):
    def message(payload, retain=False):
        return SimpleNamespace(topic="updates", payload=payload, retain=retain)

    adapter._message(None, None, message(b"retained", retain=True))
    adapter._message(None, None, message(b"x" * (MAX_BYTES + 1)))
    assert adapter.inbox.empty()
    adapter._message(None, None, message(b"accepted"))
    adapter._message(None, None, message(b"overflow"))
    assert adapter.receive(timeout=0) == ("updates", b"accepted")
    assert adapter.receive(timeout=0) is None


def test_publish_requires_ack_and_checks_broker_denial(adapter):
    result = Mock(rc=0, mid=1)
    result.is_published.return_value = True
    adapter.client.publish.return_value = result
    adapter.publish("updates", b"ok")
    adapter.client.publish.assert_called_with("updates", b"ok", qos=1, retain=False)
    adapter._published(None, None, 1, SimpleNamespace(is_failure=True), None)
    with pytest.raises(PermissionError, match="broker rejected"):
        adapter.publish("updates", b"bad")
    result.is_published.return_value = False
    with pytest.raises(TimeoutError):
        adapter.publish("updates", b"late")
    result.rc = 4
    with pytest.raises(ConnectionError):
        adapter.publish("updates", b"disconnected")
    with pytest.raises(ValueError):
        adapter.publish("updates", b"x" * (MAX_BYTES + 1))


def test_start_has_bounded_wait_and_closes_on_timeout(adapter):
    with pytest.raises(TimeoutError):
        adapter.start(timeout=0)
    adapter.client.disconnect.assert_called_once()
    adapter.ready.set()
    adapter.start(timeout=0)
    assert adapter.client.loop_start.call_count == 2
