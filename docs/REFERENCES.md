# References and compatibility decisions

Official documentation and original papers consulted during implementation:

- [PyTorch SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html):
  plain SGD, zero momentum and no optimizer state carried between rounds.
- [PyTorch package metadata](https://pypi.org/project/torch/2.9.1/): pinned 2.9.1,
  Python 3.12, CPU wheels for Linux; macOS CPU execution. `uv.lock` resolves platforms.
- [Paho Python documentation](https://eclipse.dev/paho/files/paho.mqtt.python/html/):
  pinned 2.1.0, CallbackAPIVersion.VERSION2, MQTT v5 and QoS 1. Reconnect subscriptions
  are installed in `on_connect`; application persistence is independent of Paho sessions.
- [Mosquitto configuration reference](https://mosquitto.org/man/mosquitto-conf-5.html):
  `require_certificate`, `use_identity_as_username`, certificate CN ACLs, packet limits.
- [MLflow tracking](https://mlflow.org/docs/latest/ml/tracking/): pinned 3.6.0,
  explicit client logging, SQLite backend and artifact-serving server. Integration
  testing exposed an incompatibility with SQLAlchemy 2.1; 2.0.44 is explicitly pinned.
- [Prometheus Python client](https://prometheus.github.io/client_python/): counters,
  gauges, histograms and a private per-process registry, with bounded labels.
- [McMahan et al., 2017](https://proceedings.mlr.press/v54/mcmahan17a.html): weighted
  model averaging, with local-step rather than local-epoch configuration in this toy.
- [Li et al., FedProx](https://arxiv.org/abs/1812.06127): proximal penalty anchored to
  the global model at the start of local training; zero-μ equivalence is tested.

Pins intentionally identify a tested compatible set, not a claim to use the latest
release of every library. Direct and transitive upgrades should rerun mathematical,
tracking, TLS/ACL, fault and Compose checks. Container base and service images are pinned to both patch tags and registry digests
observed during validation; updating them requires an explicit pin change.
