# Synthetic federation benchmark

Generated from `results.json`; no clinical interpretation.

Seeds: [7, 17, 27]. Samples per site: 900.

## Budgets and metric definitions

AUC is the unweighted mean of defined site ROC-AUCs, never pooled AUC. PR-AUC uses average precision. Single-class site AUCs are null and excluded, with defined-site counts retained. Brier score is the mean squared probability error (a calibration-sensitive proper score, not pure calibration error). All test evaluation is on held-out site records. Validation curves do not tune test results.

FedSGD uses one minibatch per client per round. FedAvg/FedProx use the configured local steps. The one-step FedAvg variant multiplies rounds to match total local steps/examples with regular FedAvg. Centralized training uses the same steps as one vault trajectory; local-only uses that many at each site. Thus equal-round comparisons have different compute budgets. Wall time is sequential CPU simulator time.

Payload counts are actual lengths of the simulator's serialized command/update JSON, including envelopes. They exclude final evaluation, resends, MQTT and TLS overhead. Runtime counters measure sent/received application bytes including resends. No bytes are transmitted by this offline benchmark.

## Results

| Partition | Method | Site-mean ROC-AUC ± seed SD | PR-AUC | Log loss | Brier | Steps | Rounds | Payload bytes | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| iid | local_only | 0.858 ± 0.016 | 0.862 | 0.577 | 0.194 | 450 | 0 | 0 | 0.32 |
| iid | centralized | 0.859 ± 0.014 | 0.862 | 0.578 | 0.194 | 150 | 0 | 0 | 0.03 |
| iid | fedsgd | 0.795 ± 0.046 | 0.799 | 0.674 | 0.240 | 90 | 30 | 488179 | 0.45 |
| iid | fedavg | 0.858 ± 0.014 | 0.862 | 0.576 | 0.194 | 450 | 30 | 473777 | 0.50 |
| iid | fedprox | 0.858 ± 0.014 | 0.862 | 0.581 | 0.196 | 450 | 30 | 473943 | 0.55 |
| iid | fedavg_one_step_equal_compute | 0.858 ± 0.014 | 0.861 | 0.576 | 0.194 | 450 | 150 | 2369769 | 2.25 |
| iid | fedavg_two_sites | 0.858 ± 0.015 | 0.861 | 0.573 | 0.193 | 300 | 30 | 315743 | 0.38 |
| label_skew | local_only | 0.863 ± 0.013 | 0.806 | 0.447 | 0.141 | 450 | 0 | 0 | 0.06 |
| label_skew | centralized | 0.881 ± 0.007 | 0.836 | 0.564 | 0.188 | 150 | 0 | 0 | 0.02 |
| label_skew | fedsgd | 0.816 ± 0.028 | 0.768 | 0.672 | 0.240 | 90 | 30 | 487217 | 0.43 |
| label_skew | fedavg | 0.880 ± 0.009 | 0.835 | 0.561 | 0.186 | 450 | 30 | 473637 | 0.51 |
| label_skew | fedprox | 0.879 ± 0.009 | 0.834 | 0.566 | 0.189 | 450 | 30 | 473782 | 0.55 |
| label_skew | fedavg_one_step_equal_compute | 0.881 ± 0.008 | 0.836 | 0.566 | 0.189 | 450 | 150 | 2369933 | 2.19 |
| label_skew | fedavg_two_sites | 0.868 ± 0.006 | 0.821 | 0.631 | 0.222 | 300 | 30 | 315971 | 0.38 |
| feature_skew | local_only | 0.857 ± 0.025 | 0.859 | 0.533 | 0.177 | 450 | 0 | 0 | 0.06 |
| feature_skew | centralized | 0.839 ± 0.022 | 0.844 | 0.507 | 0.165 | 150 | 0 | 0 | 0.03 |
| feature_skew | fedsgd | 0.795 ± 0.037 | 0.802 | 0.657 | 0.232 | 90 | 30 | 486552 | 0.45 |
| feature_skew | fedavg | 0.838 ± 0.023 | 0.844 | 0.510 | 0.166 | 450 | 30 | 473552 | 0.49 |
| feature_skew | fedprox | 0.837 ± 0.023 | 0.843 | 0.514 | 0.168 | 450 | 30 | 473481 | 0.54 |
| feature_skew | fedavg_one_step_equal_compute | 0.837 ± 0.023 | 0.842 | 0.509 | 0.167 | 450 | 150 | 2368025 | 2.28 |
| feature_skew | fedavg_two_sites | 0.855 ± 0.018 | 0.858 | 0.534 | 0.176 | 300 | 30 | 315885 | 0.40 |

![Comparison](comparison.png)

![Convergence](convergence.png)

## Observations

- **iid:** FedProx minus FedAvg site-mean AUC = -0.0006; removing vault3 from training = -0.0004; one-step equal-compute FedAvg minus multi-step FedAvg = -0.0001. Multi-step training uses 5× fewer communication rounds in that comparison.
- **label_skew:** FedProx minus FedAvg site-mean AUC = -0.0006; removing vault3 from training = -0.0121; one-step equal-compute FedAvg minus multi-step FedAvg = +0.0012. Multi-step training uses 5× fewer communication rounds in that comparison.
- **feature_skew:** FedProx minus FedAvg site-mean AUC = -0.0011; removing vault3 from training = +0.0165; one-step equal-compute FedAvg minus multi-step FedAvg = -0.0016. Multi-step training uses 5× fewer communication rounds in that comparison.

### Site-level benefit relative to local-only training

| Partition | Site | FedAvg minus local-only ROC-AUC (seed mean) |
|---|---|---:|
| iid | vault1 | -0.0024 |
| iid | vault2 | +0.0022 |
| iid | vault3 | +0.0002 |
| label_skew | vault1 | +0.0460 |
| label_skew | vault2 | +0.0049 |
| label_skew | vault3 | -0.0021 |
| feature_skew | vault1 | -0.0098 |
| feature_skew | vault2 | -0.0246 |
| feature_skew | vault3 | -0.0223 |

## Interpretation and limitations

These small seeded experiments support only the observed settings. Feature skew keeps P(y|x) fixed before fixed clipping; label-dependent sampling changes prevalence and the sampled conditional. Differences across distributions also reflect evaluation difficulty and prevalence, especially PR-AUC. The proximal term is not guaranteed to improve utility. Three seeds describe variability, not statistical significance.

The two-site variant measures utility when vault3 is absent throughout training, while still evaluating on its offline test set. Broker fault/recovery evidence is separate in `../faults/results.json` when generated by the integration harness. A quorum failure terminates training; duplicates/stale replies cannot change a committed checkpoint.
