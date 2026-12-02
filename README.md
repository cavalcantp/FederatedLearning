# Federated learning toy platform

Three **Data Vaults** (`vault1`, `vault2`, and `vault3`) keep synthetic data locally
and train a small CPU PyTorch classifier through an mTLS-protected
Mosquitto broker. FedSGD, FedAvg and FedProx share independently tested learning logic;
SQLite makes coordinator recovery durable. MLflow records checkpoints and site summaries,
and Prometheus exposes operational metrics. This is educational software using synthetic
data, not a reproduction of CERN CAFEIN or a system for clinical use.

## Acknowledgment

Fedtoy is an independent educational implementation inspired by the TRUSTroke
federated-learning architecture. It demonstrates local training and model aggregation
over MQTT in a simplified deployment. The architecture is described by Diogo Reis
Santos et al. in [*A Secure and Trustworthy Federated Learning Platform as a Service Model for Stroke Management in European Clinical Centers*](https://doi.org/10.1109/ACCESS.2025.3641035)
(IEEE Access, 2025).

## Quick start: simulator

Prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/),
OpenSSL, and Docker Compose v2 for the network demo. No GPU or paid service is required.
Linux Docker builds use the CPU-only PyTorch index. The lock contains all transitive
versions and hashes; `pyproject.toml` pins direct dependencies.

```sh
uv sync --frozen --extra dev
uv run fedtoy generate --config configs/smoke.json --data data
uv run fedtoy simulate --config configs/smoke.json --output reports/simulate
uv run pytest -m 'not integration' --cov=fedtoy --cov-report=term-missing
```

The simulator finishes without Docker. Its JSON checkpoint uses safe tensor serialization.
Generated data, certificates, databases and runtime logs are ignored by Git. If this
macOS workspace skips hidden editable-install `.pth` files, prefix local commands with
`PYTHONPATH=src`; see the validation record for details.

## Upgrading an earlier demo to Data Vaults

The participant IDs, CLI command (`fedtoy vault`), certificate names, MQTT topics,
Compose services and fault variable (`VAULT3_FAULT`) now use the vault names. Start
with fresh generated data, certificates and coordinator state; old checkpoints contain
the previous participant identities. Preserve previous generated files before regenerating:

```sh
# Stop the earlier stack using its original Compose file/directory first.
# If you used the staged demo, run docker compose down from that staging directory.
mv data "data-before-vaults-$(date +%s)"
mv certs "certs-before-vaults-$(date +%s)"
mv runtime/coordinator "runtime/coordinator-before-vaults-$(date +%s)"
scripts/generate_certs.sh
uv run fedtoy generate --config configs/smoke.json --data data
mkdir -p runtime/coordinator
```

Only run the `mv` commands for directories that exist. The archive directories remain
ignored by Git. For a staged deployment, create a new staging directory with
`scripts/stage_demo.py` after regeneration. Historical live-test evidence is preserved
under `reports/archive/pre-vault/`; it has not been relabeled as a new deployment.

## Run the complete federation

Start Docker Desktop/the Docker daemon first. Allow roughly 4 GB of available memory
for the full stack and space for the initial Python images. Runtime learning uses one
CPU thread per process. Start from this repository directory:

```sh
scripts/generate_certs.sh
uv run fedtoy generate --config configs/smoke.json --data data
mkdir -p runtime/coordinator
export HOST_UID="$(id -u)" HOST_GID="$(id -g)"
docker compose up --build -d
docker compose logs -f coordinator
```

Wait for `experiment complete`. From the checkout, run
`uv run python scripts/verify_stack.py` to verify tracking artifacts and metrics targets. The coordinator then remains alive for metrics scrapes;
training does not repeat. Inspect `runtime/coordinator/result.json` for final test
summaries and missing evaluation sites. Its SQLite database stores all accepted updates,
round phases and JSON checkpoints together. No coordinator volume contains site data.

- MLflow: <http://localhost:5000> — experiment `fedtoy`, run `demo`.
- Prometheus: <http://localhost:9090> — query `fedtoy_rounds_total`,
  `fedtoy_messages_total`, `fedtoy_payload_bytes_total`, `fedtoy_missing_clients`. Counters reset on process
  restart; `result.json` byte counters describe the final coordinator process lifetime.
- Broker: localhost:8883, client certificate required; no plaintext listener.
- Data Vault metrics are reachable only within the Compose network.

The default is five rounds, five local SGD steps, batch size 32, three data vaults,
and a minimum of two participants after a 15-second timeout. Fewer participants fail
the experiment explicitly. Commands are resent every two seconds within the original
round deadline; there are no automatic failed-round retries.

To rerun from scratch without deleting prior evidence:

```sh
docker compose down
mv runtime/coordinator "runtime/coordinator-$(date +%s)"
mkdir -p runtime/coordinator
docker compose up -d
```

A restart with the same state resumes the current experiment; it does not start a new
one. A changed configuration requires a fresh state directory. Set `EXPERIMENT_CONFIG`
to a different JSON path before Compose starts, and regenerate datasets from that same
configuration. Each data vault checks its local generation manifest against the config.

### macOS Documents access

If Docker cannot mount this repository under Documents, either grant Docker that access,
or stage just the generated demo files in a new temporary directory:

```sh
uv run python scripts/stage_demo.py --output /tmp/fedtoy-demo
cd /tmp/fedtoy-demo
docker compose up --build -d
```

Staging copies source/configuration, synthetic data and each service's own certificates;
it excludes the CA private key, Git history, virtual environment and existing runtime state.
The script refuses to overwrite an existing directory. Results then live under the staged
`runtime/coordinator/`. Run the tests and fault harness from the original checkout, using
the staged broker's localhost port. Stop the staged stack before deleting the directory.

## Tests and fault demonstrations

```sh
# Real TLS broker tests; stop the federation first to avoid duplicate MQTT client IDs.
docker compose down
docker compose up -d broker
RUN_MQTT_TESTS=1 uv run pytest -m integration -v

# Launch local Python data vault/coordinator processes against that broker.
uv run python scripts/fault_demo.py --output reports/faults
```

The fault harness verifies a healthy control, duplicate submissions, stale replies,
a slow data vault, a disconnect/reconnect and an abrupt coordinator kill while collecting.
It asserts three committed rounds, recovery of participation and identical final model
hashes for healthy/duplicate/stale runs. Every scenario uses fresh state. Logs and databases
stay under a timestamped `runtime/faults-*` directory; portable evidence is written to
`reports/faults/results.json`. Live tests are opt-in and reported as skipped otherwise.

For a manual Compose fault run, begin with fresh coordinator state as above, then:

```sh
VAULT3_FAULT=slow docker compose up -d
# Other values: disconnect, duplicate, stale. Default: none.
# During a collecting round, simulate coordinator restart:
docker compose restart coordinator
```

`restart` is graceful; the automated harness also verifies an abrupt process kill.
Slow/disconnect faults affect vault3's first round and delay it beyond the deadline.
The other two sites can commit that round; the reconnected data vault can join later work.

## Benchmarks and report

```sh
uv run fedtoy benchmark --config configs/smoke.json --seeds 7 --output reports/smoke
uv run fedtoy benchmark --config configs/benchmark.json --seeds 7,17,27 --output reports/benchmark
```

See [the measured report](reports/benchmark/REPORT.md), [raw results](reports/benchmark/results.json),
and its comparison/convergence plots. The benchmark covers all three distributions,
local-only and centralized baselines, the three algorithms, an equal-compute local-step
comparison and an unavailable-site utility comparison. All site metrics are retained.
Reported AUCs are site averages, not pooled AUC. Brier score is calibration-sensitive;
undefined single-class AUCs are null. Application payload bytes exclude MQTT/TLS overhead.
Equal rounds are explicitly distinguished from equal optimizer-step budgets.

The three-seed run found no FedProx advantage with the tested μ. Five local steps used
five times fewer rounds than the one-step equal-compute comparison, with small AUC
differences. Site benefits varied by distribution; see the report rather than treating
this small synthetic experiment as a general result.

## Stop, rotate certificates, and clean up

```sh
docker compose down                 # stop services; preserve tracking volume and files
scripts/generate_certs.sh            # replace development CA and all certificates
# Restart all services together after regeneration.
```

For deliberate removal of generated state, stop services first. `docker compose down -v`
removes the MLflow tracking volume. You can separately remove the ignored `data/`,
`certs/`, `runtime/` and `mlruns/` directories when their contents are no longer needed.
Do not remove `reports/` if you want to preserve measured benchmark evidence.

## Design and limitations

- [Architecture and message lifecycle](docs/ARCHITECTURE.md)
- [Threat model and development PKI](docs/THREAT_MODEL.md)
- [Implementation checklist and decisions](docs/IMPLEMENTATION_CHECKLIST.md)
- [Dependency and algorithm references](docs/REFERENCES.md)
- [Validation status](docs/VALIDATION.md)

TLS protects transport; the coordinator still sees plaintext updates. The core includes
no differential privacy, secure aggregation, homomorphic encryption or SCAFFOLD. It assumes
one coordinator writer and trusted data vault training code. It does not defend against
poisoning, inference attacks, a compromised host/CA or hostile tracking users. Private
keys are not committed. Production deployment and clinical applicability are out of scope.
