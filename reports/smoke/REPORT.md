# Synthetic federation benchmark

Generated from `results.json`; no clinical interpretation.

Seeds: [7]. Samples per site: 300.

## Budgets and metric definitions

AUC is the unweighted mean of defined site ROC-AUCs, never pooled AUC. PR-AUC uses average precision. Single-class site AUCs are null and excluded, with defined-site counts retained. Brier score is the mean squared probability error (a calibration-sensitive proper score, not pure calibration error). All test evaluation is on held-out site records. Validation curves do not tune test results.

FedSGD uses one minibatch per client per round. FedAvg/FedProx use the configured local steps. The one-step FedAvg variant multiplies rounds to match total local steps/examples with regular FedAvg. Centralized training uses the same steps as one vault trajectory; local-only uses that many at each site. Thus equal-round comparisons have different compute budgets. Wall time is sequential CPU simulator time.

Payload counts are actual lengths of the simulator's serialized command/update JSON, including envelopes. They exclude final evaluation, resends, MQTT and TLS overhead. Runtime counters measure sent/received application bytes including resends. No bytes are transmitted by this offline benchmark.

## Results

| Partition | Method | Site-mean ROC-AUC ± seed SD | PR-AUC | Log loss | Brier | Steps | Rounds | Payload bytes | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iid | local_only | 0.788 ± 0.000 | 0.832 | 0.675 | 0.241 | 75 | 0 | 0 | 0.73 |
| iid | centralized | 0.784 ± 0.000 | 0.835 | 0.670 | 0.239 | 25 | 0 | 0 | 0.01 |
| iid | fedsgd | 0.737 ± 0.000 | 0.799 | 0.679 | 0.243 | 15 | 5 | 80776 | 0.08 |
| iid | fedavg | 0.784 ± 0.000 | 0.833 | 0.669 | 0.238 | 75 | 5 | 78492 | 0.09 |
| iid | fedprox | 0.784 ± 0.000 | 0.834 | 0.669 | 0.238 | 75 | 5 | 78486 | 0.09 |
| iid | fedavg_one_step_equal_compute | 0.785 ± 0.000 | 0.834 | 0.669 | 0.238 | 75 | 25 | 392529 | 0.39 |
| iid | fedavg_two_sites | 0.783 ± 0.000 | 0.833 | 0.670 | 0.238 | 50 | 5 | 52388 | 0.07 |
| label_skew | local_only | 0.701 ± 0.000 | 0.642 | 0.561 | 0.188 | 75 | 0 | 0 | 0.02 |
| label_skew | centralized | 0.776 ± 0.000 | 0.693 | 0.674 | 0.241 | 25 | 0 | 0 | 0.01 |
| label_skew | fedsgd | 0.711 ± 0.000 | 0.647 | 0.678 | 0.242 | 15 | 5 | 80621 | 0.08 |
| label_skew | fedavg | 0.774 ± 0.000 | 0.692 | 0.673 | 0.240 | 75 | 5 | 78453 | 0.09 |
| label_skew | fedprox | 0.774 ± 0.000 | 0.692 | 0.673 | 0.240 | 75 | 5 | 78506 | 0.10 |
| label_skew | fedavg_one_step_equal_compute | 0.772 ± 0.000 | 0.689 | 0.673 | 0.240 | 75 | 25 | 392378 | 0.38 |
| label_skew | fedavg_two_sites | 0.723 ± 0.000 | 0.651 | 0.688 | 0.248 | 50 | 5 | 52292 | 0.07 |
| feature_skew | local_only | 0.760 ± 0.000 | 0.735 | 0.628 | 0.219 | 75 | 0 | 0 | 0.02 |
| feature_skew | centralized | 0.761 ± 0.000 | 0.741 | 0.662 | 0.235 | 25 | 0 | 0 | 0.01 |
| feature_skew | fedsgd | 0.713 ± 0.000 | 0.719 | 0.678 | 0.242 | 15 | 5 | 80535 | 0.08 |
| feature_skew | fedavg | 0.762 ± 0.000 | 0.742 | 0.662 | 0.235 | 75 | 5 | 78548 | 0.09 |
| feature_skew | fedprox | 0.761 ± 0.000 | 0.741 | 0.662 | 0.235 | 75 | 5 | 78432 | 0.09 |
| feature_skew | fedavg_one_step_equal_compute | 0.761 ± 0.000 | 0.741 | 0.661 | 0.234 | 75 | 25 | 392507 | 0.38 |
| feature_skew | fedavg_two_sites | 0.744 ± 0.000 | 0.733 | 0.676 | 0.242 | 50 | 5 | 52403 | 0.08 |

![Comparison](comparison.png)

![Convergence](convergence.png)

## Observations

- **iid:** FedProx minus FedAvg site-mean AUC = +0.0008; removing vault3 from training = -0.0007; one-step equal-compute FedAvg minus multi-step FedAvg = +0.0015. Multi-step training uses 5× fewer communication rounds in that comparison.
- **label_skew:** FedProx minus FedAvg site-mean AUC = -0.0004; removing vault3 from training = -0.0514; one-step equal-compute FedAvg minus multi-step FedAvg = -0.0018. Multi-step training uses 5× fewer communication rounds in that comparison.
- **feature_skew:** FedProx minus FedAvg site-mean AUC = -0.0015; removing vault3 from training = -0.0183; one-step equal-compute FedAvg minus multi-step FedAvg = -0.0015. Multi-step training uses 5× fewer communication rounds in that comparison.

### Site-level benefit relative to local-only training

| Partition | Site | FedAvg minus local-only ROC-AUC (seed mean) |
|---|---|---:|
| iid | vault1 | -0.0048 |
| iid | vault2 | +0.0045 |
| iid | vault3 | -0.0133 |
| label_skew | vault1 | +0.2486 |
| label_skew | vault2 | +0.0011 |
| label_skew | vault3 | -0.0311 |
| feature_skew | vault1 | +0.0305 |
| feature_skew | vault2 | +0.0112 |
| feature_skew | vault3 | -0.0342 |

## Interpretation and limitations

These small seeded experiments support only the observed settings. Feature skew keeps P(y|x) fixed before fixed clipping; label-dependent sampling changes prevalence and the sampled conditional. Differences across distributions also reflect evaluation difficulty and prevalence, especially PR-AUC. The proximal term is not guaranteed to improve utility. Three seeds describe variability, not statistical significance.

The two-site variant measures utility when vault3 is absent throughout training, while still evaluating on its offline test set. Broker fault/recovery evidence is separate in `../faults/results.json` when generated by the integration harness. A quorum failure terminates training; duplicates/stale replies cannot change a committed checkpoint.
