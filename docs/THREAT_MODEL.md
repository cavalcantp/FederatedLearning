# Threat model

This laboratory uses synthetic records only. It is neither clinical software nor a
production privacy system.

## Trust and protections

The development CA, host administrator, broker, coordinator and data vault training
code are trusted. Each data vault authenticates with a different CA-signed certificate;
Mosquitto uses its CN as the authorization identity. Supplied MQTT usernames cannot
replace that identity. ACLs allow each data vault to read only its own commands and
publish only its own updates, status and metrics. Data Vaults cannot read each other's
updates. The coordinator can write commands and read updates/metrics/status, but
cannot publish data vault updates. Experiments share the three configured site identities;
ACLs isolate data vaults, not tenants or independent experiment owners.

Clients validate the broker CA and hostname. TLS protects in-transit contents and
integrity. Non-retained QoS-1 messages and durable per-round checks reject cross-round
replay, duplicates, wrong-model updates, malformed tensors and topic impersonation.
A 128 KiB envelope limit and bounded inbound queues restrict accidental resource use.
Data Vault containers expose no host ports. Tracking and Prometheus are bound only to
host loopback; operational metrics on data vaults stay on the private Compose network.

## Remaining leakage and attacks

The coordinator and broker see plaintext updates. Gradients, model changes and final
models can reveal membership or training information; transport encryption does not
prevent model inversion or inference. No differential privacy, secure aggregation,
homomorphic encryption, Byzantine robustness or poisoning defense is implemented.
A credentialed malicious data vault can send arbitrary finite, correctly shaped tensors
and lie about metrics. Sample counts are checked against the registered synthetic
configuration, not cryptographically proven. The host can read all local mounts.

Aggregate site metrics, participation, message size, timing and checkpoints disclose
metadata. MLflow and Prometheus have no application authentication here and must not
be exposed remotely. SQLite state and artifacts are plaintext at rest. A compromised
CA can impersonate any participant. Development certificates expire after 30 days;
there is no online revocation or automated renewal. Bounded quorum waits handle an
unavailable data vault but do not protect against broker/host denial of service.

## Development PKI

Run `scripts/generate_certs.sh`, then restart services. It regenerates the dedicated
`certs/` tree; all old client and server certificates become invalid together. Keys
are mode 600 under an ignored directory; the CA key directory is mode 700. Each service
mounts only its own certificate directory. The broker copies its key into container
tmpfs and drops to the Mosquitto user. Never commit, share, or reuse these keys outside
the demo. Production would require managed identities, revocation, rotation, audited
access, authenticated tracking and a separately specified privacy threat model.

## Security evidence

`RUN_MQTT_TESTS=1 uv run pytest -m integration` exercises missing certificates,
untrusted certificates, wrong hostnames, cross-site publish denial and cross-site read
filtering. An authorized publish/read control proves that a negative read result is
not merely a disconnected test. Unit tests independently cover identity/context binding,
size/shape/dtype/finite validation and immutable committed results.
