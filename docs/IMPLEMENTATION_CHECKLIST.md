# Implementation checklist

- [x] M1: deterministic data, algorithm strategies, evaluation, simulator and mathematical tests.
- [x] M2: bounded JSON protocol, identity binding, SQLite round transactions and MQTT adapters.
- [x] M3: development PKI, least-privilege ACLs, isolated Compose mounts and security tests.
- [x] M4: MLflow configuration/checkpoints/summaries and bounded Prometheus metrics.
- [x] M5: deterministic failure controls and restart/duplicate/timeout integration tests.
- [x] M6: baseline comparisons, smoke/full configurations, plots and measured report.
- [x] Documentation and fresh-start verification.

## Decisions

Python 3.12, CPU float32, one Torch thread, a 6→12→1 MLP, plain SGD without
momentum. No optimizer state crosses rounds. Fixed clipping/scaling uses no fitted
statistics. JSON tensor envelopes are deliberately simple and size limited. SQLite
transactions commit the checkpoint and round state together. Two of three sites
are sufficient after a timeout by default; a failed round terminates the experiment
(zero automatic round retries). Commands are periodically resent within the original
deadline, with stable IDs. Three benchmark seeds by default.

The simulator may pool synthetic data; the coordinator has no dataset dependency.
Protocol/transport and tracking are adapters around independently testable domain logic.
No advanced privacy extensions are part of this release.

## Completed validation

57 unit/application/live-broker tests pass with 95.27% statement coverage (90% gate).
All six real MQTT fault scenarios passed; healthy, duplicate and stale runs have
identical committed model hashes. The complete Compose federation, MLflow artifacts
and all four Prometheus targets were verified. A 63-run three-seed benchmark and
21-run smoke benchmark include raw outputs, plots and measured reports.

See `VALIDATION.md` for commands, evidence, environment-specific staging and limits.
Optional privacy algorithms, SCAFFOLD and production deployment remain follow-up work.

## Data Vault naming revision

Participant IDs and services now use `vault1`–`vault3`; the client is `DataVault`
and the command is `fedtoy vault`. After the rename, 53 local tests passed at
93.52% statement coverage. Earlier live validation evidence is archived unchanged
under `reports/archive/pre-vault/`. Fresh certificates, data and coordinator state
are required for the renamed deployment; see README migration commands.
