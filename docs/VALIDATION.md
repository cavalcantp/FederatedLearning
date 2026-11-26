# Validation record

Validated on 2026-11-25–26 using macOS ARM64 / Python 3.12.7 locally and Linux ARM64 /
Python 3.12.12 in Docker. Direct and transitive dependencies are locked; Linux uses
PyTorch 2.9.1+cpu. Images are pinned by digest. No GPU was used.

## Data Vault naming migration

Participants now use `vault1`, `vault2`, and `vault3`. Live Compose and fault evidence
from before the rename is preserved unchanged under `reports/archive/pre-vault/`;
it records the original participant identities, not a new live validation. Current
unit/application test and benchmark outputs are regenerated under the new names.
The rename passed **53 tests with 93.52% statement coverage**; four live-broker tests
were excluded because the existing running demo still uses the old identities.
Current evidence: [`tests.xml`](../reports/tests.xml), [`coverage.json`](../reports/coverage.json).

## Evidence

Original pre-rename combined suite: **57 passed, 95.27% statement coverage**. Original test results: [`tests.xml`](../reports/archive/pre-vault/tests.xml).

- Local unit/application tests: mathematical equivalence, nonzero proximal behavior,
  repeatability, split disjointness, aggregation and protocol validation, topic/context
  binding, SQLite rollback, timeout, replay, resume, adapter failures, metrics,
  MLflow storage, CLI and report generation. A 90% coverage gate is configured.
- Real Mosquitto tests: missing certificate, untrusted certificate, hostname mismatch,
  cross-site publish rejection and cross-site read filtering, with an authorized
  publish/read control. These are opt-in outside the full validation run.
- Six real MQTT process scenarios passed: healthy baseline, duplicate, stale, slow,
  disconnect/reconnect and abrupt coordinator kill during collection. See
  [`reports/faults/results.json`](../reports/archive/pre-vault/faults/results.json).
- The healthy/duplicate/stale checkpoint hashes are identical. Slow/disconnect/restart
  scenarios accepted [2, 3, 3] participants and also produced identical final hashes.
  The restart scenario recorded one recovery and exactly three committed rounds.
- Compose recovery run completed five rounds and local final test evaluations at all
  three sites. MLflow's run finished with five checkpoint artifacts. Prometheus reported
  all four application targets up. See [`compose-recovery`](../reports/archive/pre-vault/compose-recovery/verification.json).
- Final Compose smoke evidence is in [`compose`](../reports/archive/pre-vault/compose/verification.json).
- Full benchmark: 63 runs (three seeds × three distributions × seven methods).
  Smoke benchmark: 21 runs (one seed). Raw JSON, plots and reports are included.
- Ruff lint/format checks and `git diff --check` were run.

## Reproduce

From a checkout with the environment installed, certificates/data generated, and only
the broker running:

```sh
RUN_MQTT_TESTS=1 uv run pytest -q --cov=fedtoy --cov-report=term-missing
uv run python scripts/fault_demo.py --output reports/faults
```

After starting the complete stack:

```sh
uv run python scripts/verify_stack.py --state-dir runtime/coordinator --output reports/compose
```

`verify_stack.py` checks final results, MLflow status/artifact count and live Prometheus
targets, and writes portable evidence. For a staged demo, use its absolute state path.

## Environment-specific findings and fixes

Docker's credential helper initially stalled public pulls; the original authorized
pulls later completed with the existing credentials. The proposed anonymous configuration
was not used. macOS denied Docker access to the repository under Documents, so, with
explicit user approval, only demo files were copied to `/private/tmp/fedtoy-demo-20261125`.
The CA private key, repository history and virtual environment were excluded. No macOS
privacy or Docker credential settings were changed.

Python in this workspace skipped editable-install `.pth` files carrying macOS hidden
flags. Local validation used `PYTHONPATH=src`; the normal installed console entry point
was separately exercised in Docker. If the same local issue occurs, prefix commands with
`PYTHONPATH=src` from the repository root (or recreate the environment without hidden flags).

Integration testing found and fixed SQLAlchemy 2.1 incompatibility with MLflow 3.6,
missing Git in the slim image, missing process tracking URI for artifact resolution,
and host port publishing on an internal-only network. Data Vault services remain attached
only to the internal network; broker/monitoring services have a second interface network
and publish only on host loopback. The artifact failure also verified recovery from an
already committed AGGREGATED state without a second aggregation.

## Limits

This validates one laptop/architecture and a small synthetic workload, not production
security or performance. Live metrics reset on process restart; final coordinator byte
counters cover that process lifetime. Offline benchmark byte totals count serialized
command/update envelopes, excluding final evaluation, retransmits and MQTT/TLS overhead.
MLflow writes can repeat after recovery; model aggregation cannot. Advanced privacy,
poisoning resistance, active-active coordinators, managed PKI and GPU execution are not
implemented. Wall-clock results are measured single-run timings, not performance guarantees.
