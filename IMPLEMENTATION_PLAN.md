# Federated Learning Toy Platform — Implementation Plan

Implement a small federated learning platform inspired by CERN CAFEIN’s published architecture. This is an educational portfolio project, not a reproduction of CAFEIN or a system for real patient data.

Work through the milestones below sequentially. Make reasonable implementation decisions autonomously, document them, and finish the core project before attempting optional extensions.

## Objective

Simulate three data vaults collaboratively training a binary classification model while keeping their training data local. Use MQTT for coordination, mutual TLS for participant authentication, and topic ACLs for authorization.

Compare FedSGD, FedAvg and FedProx under different data distributions. Demonstrate failure recovery, reproducible experiments and useful observability.

The final result must run locally through documented commands and produce an experiment report.

## Scope and technology

Use:

- Python and PyTorch for training.
- Eclipse Mosquitto and a maintained Python MQTT client.
- Docker Compose for the broker, coordinator and three data vault clients.
- MLflow for experiment tracking.
- Prometheus for operational metrics.
- Synthetic data only.
- Pinned dependencies and reproducible random seeds.

Verify current official documentation and library compatibility before implementation.

Keep CPU and memory requirements suitable for a developer laptop. Do not require GPUs, Kubernetes, cloud services or paid accounts.

Do not implement differential privacy, secure aggregation or homomorphic encryption in the core release. Design clear extension points for them and explain the baseline’s privacy limitations.

## Milestone 1 — Reproducible local learning simulator

Implement the learning logic independently of MQTT so that mathematical correctness can be tested quickly.

### Dataset

Generate synthetic tabular binary-classification data representing patient-like measurements, without implying clinical validity.

Support three configurable partitions:

1. IID: random allocation across sites.
2. Label skew: different outcome frequencies across sites.
3. Feature skew: different feature distributions across sites.

Document the generation process and distinguish feature-distribution changes from changes in the relationship between features and labels.

Each site has disjoint training, validation and test splits. Fit preprocessing only on allowed training data. For the initial version, use a fixed, documented preprocessing scheme to avoid accidentally requiring pooled private statistics.

Store site datasets in separate directories. Data Vault containers must mount only their own datasets.

The synthetic-data generator and centralized benchmark may access all data offline. The federated coordinator must not mount or read site datasets.

### Model and algorithms

Use a small neural network with identical architecture across sites. Avoid batch normalization initially to simplify aggregation.

Implement:

- FedSGD: clients compute gradients at the current global weights; the coordinator performs one global SGD update.
- FedAvg: clients start from the global weights, run configurable local SGD steps, then return weights or model deltas for weighted aggregation.
- FedProx: FedAvg-style training with an additional local proximal penalty:
  μ/2 × ||w − w_global_start||².

Use plain SGD initially and define optimizer-state reset behaviour explicitly.

Weight contributions by participating sites’ training sample counts. Normalize weights over accepted participants.

Make local-step counts, batch size, learning rate, round count and FedProx μ configurable.

### Meaningful correctness checks

Verify:

- One local SGD step followed by weighted model averaging matches weighted gradient aggregation, given matching learning rates, batches and initialization.
- FedProx with μ = 0 matches FedAvg under otherwise identical conditions.
- Aggregation weights and parameter shapes are validated.
- Identical seeds reproduce results within documented numerical tolerances.
- No data split overlaps occur.

Deliver a working simulator before adding networking.

## Milestone 2 — MQTT coordination

Separate the implementation into:

- Coordinator: owns global models, experiment configuration and durable round state.
- Data Vault client: owns local data, training and evaluation.
- Broker: routes authorized messages.

Suggested topic structure:

```text
experiments/{experiment_id}/clients/{client_id}/commands
experiments/{experiment_id}/clients/{client_id}/updates
experiments/{experiment_id}/clients/{client_id}/status
experiments/{experiment_id}/clients/{client_id}/metrics
```

Every training command and response must include:

- Protocol/schema version.
- Experiment ID.
- Round ID.
- Client ID.
- Message ID.
- Algorithm/configuration identifier.
- Input global-model version or hash.
- Payload type and declared size.

Use a safe serialization format. Do not deserialize arbitrary pickle payloads from the network. Validate tensor names, shapes, dtypes, finite values and message sizes.

For this small model, transmit updates through MQTT. Measure transmitted bytes and document that large models may require a separate artifact-transfer mechanism.

### Delivery semantics

Use MQTT QoS 1 and application-level deduplication. Do not claim exactly-once processing from MQTT delivery guarantees.

Do not retain training commands or model updates. Retained status messages are acceptable if their timestamps and semantics are explicit.

Bind accepted client identities to authorized topics. Do not trust a client_id field alone.

### Round state machine

Implement explicit states such as:

```text
CREATED → DISPATCHED → COLLECTING → AGGREGATED → COMPLETED
```

Include timeout/failure states as needed.

Require a configurable minimum number of accepted clients. If the timeout expires:

- Aggregate only if the configured minimum is met.
- Otherwise fail or retry according to a documented bounded policy.

Reject updates for the wrong model version, experiment, round or client. Count each client at most once per round.

Persist enough coordinator state to recover without applying an update twice. Persist the global checkpoint and committed round transition consistently.

## Milestone 3 — Mutual TLS and authorization

Provide scripts that generate a local development certificate authority and distinct certificates for:

- MQTT broker.
- Coordinator.
- Each data vault client.

Configure the broker to:

- Require TLS and valid client certificates.
- Reject anonymous clients.
- Map certificate identities to authorization rules.
- Restrict each data vault to its own command, update, metrics and status topics.
- Give the coordinator only the permissions it needs.

Clients must validate the broker certificate and hostname. Do not disable verification.

Keep private keys outside version control. Include a documented certificate-regeneration process and clearly identify this as development PKI.

Data Vault clients initiate outbound broker connections and expose no public inbound application port. If metrics endpoints are used, keep them on the private Compose network.

Demonstrate rejection of:

- A client without a certificate.
- A certificate signed by an untrusted CA.
- A data vault attempting to publish under another data vault’s identity.
- A data vault attempting to read another data vault’s updates.
- A client connecting with incorrect server hostname verification.

Explain that TLS protects transport, while the coordinator still sees plaintext updates in this baseline.

## Milestone 4 — Tracking and observability

Record experiment configuration, seeds, algorithm settings, dataset-generation settings, code revision when available, and global checkpoints in MLflow.

Record local evaluation summaries through the coordinator. Do not centrally log raw examples, predictions tied to individual records, or per-example gradients.

Expose Prometheus metrics for:

- Round duration and outcome.
- Participating, missing and timed-out clients.
- Local training duration.
- Accepted, duplicate, stale and invalid messages.
- Payload bytes sent and received.
- Client connection status.
- Coordinator recovery events.

Avoid unbounded metric labels.

Provide a basic Prometheus configuration. Grafana is optional; a reproducible report is required.

## Milestone 5 — Failure and recovery demonstration

Provide deterministic fault-injection controls for:

- A slow data vault.
- A data vault disconnecting during a round.
- Duplicate application-level update submission.
- A stale update arriving after the round closes.
- Coordinator restart while collecting updates.

Verify that:

- Progress follows the configured participation/timeout policy.
- Invalid or duplicate updates cannot alter the committed result.
- Recovery does not repeat a committed aggregation.
- Reconnected clients receive valid subsequent work.
- Failures and recovery are visible in logs and metrics.

Keep retries bounded. Make failure outcomes explicit rather than silently skipping errors.

## Milestone 6 — Benchmark and report

Compare:

- Local-only training at each data vault.
- Centralized training on the pooled synthetic training data.
- FedSGD.
- FedAvg.
- FedProx.

Run across IID, label-skew and feature-skew settings. Provide a small smoke configuration and a fuller benchmark configuration, using multiple seeds for the latter.

Report:

- Per-site ROC-AUC, PR-AUC, log loss and a calibration measure.
- A clearly defined cross-site summary.
- Communication rounds.
- Local optimizer steps or examples processed.
- Total application payload bytes.
- Wall-clock time.
- Behaviour under the fault scenarios.

Do not average site AUC values and label the result “pooled AUC.” Label site averages explicitly and handle single-class evaluation sets correctly.

Distinguish application payload bytes from actual network traffic, which includes protocol and TLS overhead.

Compare algorithms under clearly stated budgets. Do not treat an equal number of communication rounds as an equal compute budget.

Create plots and a concise report addressing:

- How distribution differences affect performance.
- Whether additional local steps reduce communication at a cost to convergence.
- Whether FedProx helps under the tested conditions.
- Which sites benefit or lose relative to local-only training.
- What happens when one data vault is unavailable.

Report observed results honestly. Do not assume FedProx must outperform FedAvg.

## Deliverables

Produce:

1. Source code with clear separation between learning, transport, security configuration and orchestration.
2. Docker Compose setup.
3. Development certificate-generation scripts.
4. Example experiment configurations.
5. Meaningful unit and integration tests.
6. A quick-start README with exact commands.
7. An architecture document with a component diagram and message lifecycle.
8. A short threat model explaining trust assumptions and remaining leakage.
9. Reproducible benchmark outputs and plots.
10. A final summary of what was implemented, tested and left out.

Document commands for:

- Generating certificates and synthetic data.
- Running the simulator.
- Starting the complete federation.
- Running a smoke experiment.
- Running benchmarks and fault scenarios.
- Opening tracking/metrics interfaces.
- Stopping and cleaning up the environment.

The core release is complete when a fresh checkout can run a three-data vault experiment, demonstrate TLS/ACL enforcement and recovery, and generate the comparison report.

## Optional extensions — separate follow-up work

Do not let these delay the core release.

### A. SCAFFOLD

Add client/server control variates. Test state persistence and partial-participation behaviour against the original formulation. Measure additional payload and state overhead.

### B. Record-level differential privacy

Use a maintained DP library with a privacy accountant. Define adjacency, clipping, noise, sampling and composition explicitly.

Specify whose observations the privacy guarantee covers. Repeated participation and successive released updates must be accounted for.

Use synthetic patient records with a clearly defined protected unit. Report ε, δ and utility. Do not describe clipping alone as DP.

### C. Secure aggregation

Integrate an established protocol or clearly label a custom masking demo as educational.

Specify participant thresholds, dropout handling, collusion assumptions and what the coordinator learns. Account for aggregation weights and metadata.

Do not claim that hiding individual updates protects against all inference attacks or malicious model updates.

### D. Homomorphic encryption

Implement a small encrypted-vector aggregation benchmark using a maintained library.

Define who holds decryption keys and who can decrypt which values. A coordinator that can decrypt every individual update does not provide update confidentiality from that coordinator.

Measure computation, ciphertext size and numerical error. Keep this separate from full training until the aggregation experiment is correct.

## Working approach

Start by inspecting the workspace and relevant repository instructions. Then create a short implementation checklist and begin Milestone 1.

Complete and validate each milestone before broadening scope. Use official documentation and original papers for algorithm and security decisions.

Prefer a small, correct, reproducible system over implementing many advanced features superficially. Record material limitations and do not claim production readiness or clinical applicability.
