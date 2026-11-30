"""Long-running application orchestration; coordinator never loads site data."""

import json
import logging
from pathlib import Path
import time
from .config import SITES
from .learning import STRATEGIES
from .observability import Metrics, Tracker
from .protocol import decode, topic
from .state import RoundStore
from .transport import MQTTTransport

LOG = logging.getLogger(__name__)


def coordinator(config, args):
    metrics = Metrics(args.metrics_port)
    store = RoundStore(args.state, config, STRATEGIES[config.algorithm])
    tracker = Tracker(config, args.tracking_uri, Path(args.state).parent)
    transport = MQTTTransport(
        "coordinator",
        args.host,
        args.port,
        args.certs,
        [topic(config, s, channel) for s in SITES for channel in ("updates", "metrics")],
        metrics,
    )
    recovered = store.latest() is not None
    if recovered:
        metrics.recoveries.inc()
        store.event("recovery")
        LOG.info("recovered round=%s phase=%s", store.latest()["id"], store.latest()["phase"])
    transport.start()
    try:
        while True:
            row = store.latest()
            if row is None or (row["phase"] == "COMPLETED" and row["id"] < config.rounds):
                store.start()
                row = store.latest()
            if row["phase"] == "FAILED":
                tracker.finish(False)
                raise RuntimeError(
                    "round failed: minimum participation was not met; no automatic retry"
                )
            if row["phase"] in {"CREATED", "DISPATCHED"}:
                store.dispatch()
            if store.latest()["phase"] == "COLLECTING":
                next_send = 0
                while store.latest()["phase"] == "COLLECTING":
                    now = time.time()
                    if now >= next_send and now < store.latest()["deadline"]:
                        for site, command in store.commands().items():
                            try:
                                transport.publish(topic(config, site, "commands"), command)
                            except (ConnectionError, TimeoutError):
                                LOG.warning(
                                    "command publish interrupted; retry within original deadline"
                                )
                        next_send = time.time() + 2
                    incoming = transport.receive()
                    if incoming:
                        received_topic, raw = incoming
                        outcome = store.accept(raw, received_topic)
                        metrics.messages.labels(outcome).inc()
                        LOG.info("round=%s message=%s", store.latest()["id"], outcome)
                    store.aggregate()
                row = store.latest()
                count = store.count(row["id"])
                metrics.participants.set(count)
                metrics.missing.set(3 - count)
                if count < 3:
                    metrics.timed_out.inc(3 - count)
                metrics.round_duration.observe(time.time() - row["started"])
                metrics.rounds.labels("failed" if row["phase"] == "FAILED" else "completed").inc()
                if row["phase"] == "FAILED":
                    continue
            row = store.latest()
            if row["phase"] == "AGGREGATED":
                summaries = {}
                for client, raw in store.db.execute(
                    "SELECT client,body FROM updates WHERE round_id=?", (row["id"],)
                ):
                    summaries[client] = decode(raw)["payload"]["validation"]
                tracker.checkpoint(row["id"], json.loads(row["output"]), summaries)
                store.complete()
                LOG.info("round=%s committed participants=%s", row["id"], store.count(row["id"]))
            if row["id"] >= config.rounds:
                break
        # Final global checkpoint is evaluated locally, not the pre-training round model.
        deadline, next_send = time.time() + config.timeout_seconds, 0
        while time.time() < deadline:
            if time.time() >= next_send:
                for site, command in store.commands().items():
                    transport.publish(topic(config, site, "commands"), command)
                next_send = time.time() + 2
            incoming = transport.receive()
            if incoming:
                received_topic, raw = incoming
                outcome = (
                    store.accept_evaluation(raw, received_topic)
                    if received_topic.endswith("/metrics")
                    else store.accept(raw, received_topic)
                )
                metrics.messages.labels(outcome).inc()
            count = store.db.execute(
                "SELECT COUNT(*) FROM evaluations WHERE round_id=?", (config.rounds,)
            ).fetchone()[0]
            if count == 3:
                break
        summaries = {
            site: decode(raw)["payload"]
            for site, raw in store.db.execute(
                "SELECT client,body FROM evaluations WHERE round_id=?", (config.rounds,)
            )
        }
        tracker.checkpoint(
            config.rounds,
            json.loads(store.latest()["output"]),
            {f"test_{site}": values for site, values in summaries.items()},
        )
        result = {
            "config": config.to_dict(),
            "application_payload_bytes": {
                direction: metrics.registry.get_sample_value(
                    "fedtoy_payload_bytes_total", {"direction": direction}
                )
                or 0
                for direction in ("sent", "received")
            },
            "test_metrics": summaries,
            "missing_evaluation_sites": sorted(set(SITES) - summaries.keys()),
            "rounds": [
                dict(r) for r in store.db.execute("SELECT id,phase,deadline,started FROM rounds")
            ],
            "events": dict(store.db.execute("SELECT kind,COUNT(*) FROM events GROUP BY kind")),
        }
        (Path(args.state).parent / "result.json").write_text(json.dumps(result, indent=2))
        tracker.finish()
        LOG.info("experiment complete; final evaluation sites=%s", list(summaries))
        if args.serve:
            while True:
                time.sleep(1)
    finally:
        transport.close()
        store.close()


def vault(config, args):
    from .data import load_site
    from .vault import DataVault

    worker = DataVault(
        args.site, config, load_site(args.data, config), STRATEGIES[config.algorithm]
    )
    metrics = Metrics(args.metrics_port)
    transport = MQTTTransport(
        args.site, args.host, args.port, args.certs, [topic(config, args.site, "commands")], metrics
    )
    transport.start()
    fault_applied = False
    previous = None
    try:
        while True:
            incoming = transport.receive()
            if incoming is None:
                continue
            received_topic, raw = incoming
            try:
                message = decode(raw)
                first_round = message["round_id"] == 1 and message["payload_type"] == "train"
                if first_round and not fault_applied:
                    fault_applied = True
                    if args.fault in {"slow", "disconnect"}:
                        LOG.info("injecting fault=%s", args.fault)
                        if args.fault == "disconnect":
                            transport.close()
                        time.sleep(config.timeout_seconds + 2)
                        if args.fault == "disconnect":
                            transport.start()
                response = worker.handle(raw, received_topic)
                response_message = decode(response)
                channel = "updates" if response_message["payload_type"] == "update" else "metrics"
                if channel == "updates":
                    metrics.training.observe(response_message["payload"]["train_seconds"])
                transport.publish(topic(config, args.site, channel), response)
                if args.fault == "duplicate" and first_round:
                    transport.publish(topic(config, args.site, channel), response)
                if args.fault == "stale" and message["round_id"] > 1 and previous:
                    transport.publish(topic(config, args.site, "updates"), previous)
                    previous = None
                if args.fault == "stale" and first_round:
                    previous = response
                LOG.info("round=%s sent=%s", message["round_id"], channel)
            except (ValueError, KeyError, TypeError) as exc:
                metrics.messages.labels("invalid").inc()
                LOG.warning("invalid command: %s", exc)
            except (ConnectionError, TimeoutError):
                LOG.warning(
                    "update delivery interrupted; cached response will be resent on repeated command"
                )
    finally:
        transport.close()
