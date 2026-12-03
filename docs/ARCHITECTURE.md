# Architecture

```mermaid
flowchart LR
  G[Offline synthetic generator] --> D1[(Data Vault 1 data)]
  G --> D2[(Data Vault 2 data)]
  G --> D3[(Data Vault 3 data)]
  D1 --> H1[Data Vault 1]
  D2 --> H2[Data Vault 2]
  D3 --> H3[Data Vault 3]
  H1 <-->|mTLS / QoS 1| B[Mosquitto + certificate ACLs]
  H2 <-->|mTLS / QoS 1| B
  H3 <-->|mTLS / QoS 1| B
  B <--> C[Coordinator]
  C --> S[(SQLite rounds + checkpoints)]
  C --> M[MLflow]
  P[Prometheus] --> C
  P --> H1
  P --> H2
  P --> H3
```

The simulator is an offline adapter; it may read all synthetic data. The network
coordinator never imports the data loader and mounts only configuration, its own
certificate and state. Data Vault containers mount only their own data and key.
The broker mounts only its own key. The CA private key stays outside all containers.

## Components and patterns

- `learning.py`: Strategy interface and FedSGD/FedAvg/FedProx implementations.
  FedAvg and FedProx share a local SGD function. All three use sample-weighted
  averaging. FedSGD applies the averaged gradient to the global weights.
- `data.py`, `evaluation.py`: offline generation, local loading and aggregate evaluation.
- `vault.py`: local application service; deterministic training and bounded response cache.
- `protocol.py`: bounded JSON envelope, tensors, context and topic validation.
- `state.py`: SQLite repository and round state machine; no broker dependency.
- `transport.py`: MQTT adapter; background callback only enqueues bounded messages.
- `runtime.py`: single-writer application orchestration, periodic command delivery,
  timeout policy, fault injection and local evaluation requests.
- `observability.py`: Prometheus and MLflow adapters; no raw records are logged.
- `simulator.py`, `benchmark.py`: reproducible offline experiments and reporting.

Interfaces are introduced at the algorithm and transport boundaries. Each runtime
selects the configured strategy at startup and passes it to the vault or round store.
The simulation CLI and benchmark pass the chosen strategy to the simulator.

## Message lifecycle

1. Coordinator persists CREATED with the current global model and absolute deadline.
2. DISPATCHED → COLLECTING is durable before publishing commands. Recovery resends
   the same deterministic command IDs every two seconds until the original deadline.
3. Data Vault validates topic, experiment/config hash, model hash and tensor schema.
   It trains from that checkpoint with a deterministic round/site seed, resetting
   plain SGD each round. Repeated commands return a cached response; a restarted
   data vault deterministically recomputes it.
4. Coordinator checks topic identity against the envelope (the broker binds that
   topic to the certificate CN), round, deadline, config, input model, sample count,
   tensor schema, finite values and aggregate metrics. The fixed synthetic manifest
   provides the expected sample count without exposing records.
5. `(round_id, client)` and unique message IDs enforce application deduplication.
   Each accepted response is committed independently before a model can be aggregated.
6. All three replies trigger early aggregation. At the deadline, two replies suffice
   by default; fewer mark the round FAILED and terminate the experiment. No round
   retries occur automatically. This avoids changing participation silently.
7. Sorted participant order and normalized training counts define aggregation.
   A single SQLite transaction stores output model and AGGREGATED. A restart can
   never reapply a committed aggregation. MLflow logging follows that transaction;
   then the state becomes COMPLETED and the next round starts.
8. At the final round, evaluate commands distribute the final model. Data Vaults
   return test summaries only. Missing evaluation sites are explicit in `result.json`.

Training/update messages are never retained. QoS 1 is at-least-once delivery, not
exactly-once computation. Broker sessions are not durable; command redelivery and
SQLite state supply recovery. Data Vault computations may repeat but cannot apply twice.
Reconnected data vaults resubscribe and receive subsequent resent work. Clock deadlines
use wall time to survive process restarts; major host clock adjustments are unsupported.

## Protocol and limits

UTF-8 JSON, schema version 1, maximum 128 KiB per application message. The envelope
includes experiment/round/client/message IDs, algorithm configuration hash, input
model hash, payload type and canonical payload byte length. Tensor maps carry exact
names, float32 dtype, exact dimensions, and finite flat numeric arrays. Duplicate
JSON keys, nonfinite values and unexpected envelope fields are rejected. No network
pickle or `torch.load` is used. An oversized packet is additionally bounded at Mosquitto.

The six-feature MLP has 97 trainable parameters. JSON is intentionally easy to inspect;
large models would need authenticated artifact transfer and integrity checking. The
metrics distinguish application bytes from protocol/TLS traffic. Validation metrics
accompany the input model for each round; final test metrics use the final global model.

Configuration, dataset manifests, and MQTT envelopes/payloads use strict Pydantic
models: unknown fields, numeric strings, booleans in numeric fields, and nonfinite
numbers are rejected. `Config` is immutable; use `config.with_updates(...)` to create
validated variants. Internal tensor containers remain dataclasses and database records
remain SQLModel models.

The JSON decoder still rejects duplicate keys before model validation. Canonical
sorted-key encoding remains explicit so wire bytes, payload sizes, and existing
configuration hashes stay compatible (including integer versus float spelling).
Tensor shape/dtype checks and round/topic/config binding remain application logic.

## Reproducibility and datasets

All sites draw from a single seeded generator with unique record IDs and independently
permuted 60/20/20 train/validation/test splits. IID means independently sampled from
the same population. Label skew uses rejection sampling with outcome-dependent
acceptance probabilities (0.15, 0.50, 0.85 for positive outcomes, complementary for
negative outcomes), so it changes the sampled conditional as well as prevalence.
Feature skew shifts the first three Gaussian feature means by -1.2, 0, +1.2 while
keeping the same nonlinear logistic label-generating rule. Fixed clipping to [-5,5]
and division by five use no estimated statistics. Extremely rare clipping can discard
information about the latent features. None of these measurements has clinical validity.

CPU float32, one Torch thread, deterministic operations, fixed initialization and
minibatch seeds. Minibatches sample without replacement within a step and independently
across steps. FedSGD computes one minibatch gradient per site per round and performs
one server step. FedAvg/FedProx execute the configured local steps with no momentum
or weight decay. FedProx anchors the entire local trajectory to its starting global
weights. Exact repeatability is tested on one platform; cross-platform comparisons
use atol=1e-7, rtol=1e-6 for one-step equivalence, not a guarantee of identical long runs.

## Extension seams and limits

Update transformation and aggregation strategies are extension seams, not privacy
guarantees. Secure aggregation needs a different multi-message protocol and dropout
policy; DP needs a maintained accountant, clipping/noise mechanism and protection-unit
definition. Neither is achieved by adding a placeholder callback. Single coordinator
writer and trusted local filesystem are assumed. MLflow is not in the checkpoint
transaction: a crash may duplicate a tracking metric, but cannot duplicate a model
update. No active-active coordinator or production certificate lifecycle is provided.
