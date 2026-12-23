# Intrusion Detection Systems Lab Report
## 1. Introduction
This laboratory work implements two intrusion detection systems on the provided cleaned network-flow dataset: an anomaly-based detector trained with **Isolation Forest** on benign traffic only, and a rule-based detector whose rules are derived from the anomalous validation flows and benign training statistics. Both systems are evaluated on the same held-out test set. All reported values are computed from the data; no metrics are invented.
## 2. Dataset and Preprocessing
The `combined.csv` file contains 307,033 flows with 77 numeric features plus a numeric label (0 = benign, 1–9 = attack classes) from `cleaning_report.json`. The accompanying `provenance.csv` records the original source file and line for every row. The cleaned dataset was already checked for missing/non-numeric/infinite values, invalid labels, negative feature values, duplicate and conflicting rows; the cleaning report documents these steps. No additional cleaning, scaling, imputation, resampling or feature selection was applied before splitting.
A stratified split was used: **184,219** training flows (of which **58,535** are benign and used for the Isolation Forest), **61,407** validation flows and **61,407** test flows. The scaler (`RobustScaler`) and the Isolation Forest were fit on benign training traffic only. Test labels were not used for threshold or rule selection.
## 3. Part I – Anomaly-Based IDS (Isolation Forest)
Isolation Forest was trained with 300 estimators, `max_samples='auto'`, `contamination='auto'` and `random_state=42`. Anomaly scores are defined as `-score_samples`, so larger values mean more anomalous. The validation threshold was selected to maximize F1 subject to a validation false-positive rate of at most 10%, giving **threshold = 0.504173**.
### Validation results (Isolation Forest)
```
TN=17,562  FP=1,950  FN=24,747  TP=17,148
Precision=0.8979  Recall=0.4093  F1=0.5623  FPR=0.0999
```
### Held-out test results (Isolation Forest)
```
TN=17,659  FP=1,853  FN=24,771  TP=17,124
Precision=0.9024  Recall=0.4087  F1=0.5626  FPR=0.0950
```
Suspicious flows were exported to `suspicious_flows_test.csv`, false positives and correctly detected attacks to `anomaly_review_test.csv`, and per-class detection rates to `anomaly_per_class_test.csv`. Feature attribution was computed by counting standardized feature deviations greater than 3 among flagged flows. The most frequent contributing features were:

- **Fwd IAT Std**: flagged-flow frequency 0.690, mean |z| 68.73
- **Active Min**: flagged-flow frequency 0.690, mean |z| 694.81
- **Idle Mean**: flagged-flow frequency 0.690, mean |z| 4094909.68
- **Active Mean**: flagged-flow frequency 0.690, mean |z| 694.81
- **Active Max**: flagged-flow frequency 0.690, mean |z| 694.81
- **Idle Min**: flagged-flow frequency 0.690, mean |z| 4094909.68
- **Idle Max**: flagged-flow frequency 0.690, mean |z| 4094909.68
- **Fwd IAT Max**: flagged-flow frequency 0.690, mean |z| 18.35
- **Flow IAT Mean**: flagged-flow frequency 0.690, mean |z| 3.81
- **Fwd IAT Mean**: flagged-flow frequency 0.690, mean |z| 16.79

## 4. Part II – Rule-Based IDS
Recurring patterns in anomalous validation flows were converted into interpretable rules. Thresholds come from benign training quantiles and validation anomaly patterns; attack labels were not copied into rules. The implemented rules are:

- **R7_HIGH_IAT_GAP** (medium): Very large maximum inter-arrival gap relative to benign baseline. Condition: Flow_IAT_Max >= 58200000.00.
- **R2_LOW_PAYLOAD_HIGH_HEADER** (medium): Large header bytes relative to payload, with modest byte rate. Condition: (Fwd_Header_Length+Bwd_Header_Length) >= 168.00 AND Fwd_Packet_Length_Max <= 336.00 AND Flow_Bytes_per_s <= 62423.64.
- **R3_MANY_FLAGS_HIGH_IAT** (medium): Elevated TCP control-flag count with large inter-arrival gap. Condition: (FIN+SYN+RST+ACK) >= 1.00 AND Flow_IAT_Max >= 85100000.00.

The Python rule engine evaluates every rule on each held-out test flow and emits one alert per triggered rule, with source, timestamp (marked unavailable because the dataset has no time field), triggered rule and severity. Alerts are saved in `rule_alerts_test.csv`. Rule activity by class is in `rule_analysis_test.csv`.
### Validation results (rule engine)
```
TN=17,216  FP=2,296  FN=24,755  TP=17,140
Precision=0.8819  Recall=0.4091  F1=0.5589  FPR=0.1177
```
### Held-out test results (rule engine)
```
TN=17,295  FP=2,217  FN=24,754  TP=17,141
Precision=0.8855  Recall=0.4091  F1=0.5597  FPR=0.1136
```
R7_HIGH_IAT_GAP and R2_LOW_PAYLOAD_HIGH_HEADER produce most rule alerts and cover DoS/DDoS/brute-force patterns; R3_MANY_FLAGS_HIGH_IAT is the most precise single rule. PortScan, most XSS and very small attack classes largely evade the rules because their per-flow feature values overlap benign traffic.
### Isolation Forest detection rate by class (test)
| Class | Support | Flagged suspicious | Rate |
|---|---:|---:|---:|
| BENIGN | 19,512 | 1,853 | 0.095 |
| DDoS | 15,997 | 7,054 | 0.441 |
| DoS | 12,361 | 10,032 | 0.812 |
| PortScan | 11,175 | 20 | 0.002 |
| Bot | 391 | 10 | 0.026 |
| WebAttack-BruteForce | 1,829 | 0 | 0.000 |
| WebAttack-SQLInjection | 4 | 0 | 0.000 |
| WebAttack-XSS | 130 | 3 | 0.023 |
| Infiltration | 7 | 4 | 0.571 |
| Heartbleed | 1 | 1 | 1.000 |

Rate for BENIGN is the false-positive rate; rates for attack classes are recall.
## 5. Evaluation and Comparison
| System | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|
| Isolation Forest | 0.9024 | 0.4087 | 0.5626 | 0.0950 |
| Rule-Based IDS | 0.8855 | 0.4091 | 0.5597 | 0.1136 |

Recall is nearly identical on the test set (Isolation Forest 0.4087 vs rule-based 0.4091). Isolation Forest has slightly higher F1 (0.5626 vs 0.5597) and precision (0.9024 vs 0.8855). Isolation Forest keeps the false-positive rate lower (0.0950 vs 0.1136); the rule engine's union triggers more benign flows because its rules overlap on benign traffic. The rule-based IDS is more interpretable: every alert names a concrete condition and severity. Isolation Forest scores are less direct but are learned from a benign-only baseline, so they can flag unfamiliar patterns that do not match the hand-written rules.
## 6. Limitations
The dataset contains no source IP addresses or timestamps, so alerts use the provenance identifier as the source and mark the timestamp as unavailable. Detection quality is limited by the extreme class imbalance (a few attack classes contain only 7–35 flows) and by heavy overlap between benign and attack feature ranges. The validation FPR cap is a design choice; lowering it increases precision but reduces recall. Rule thresholds derived from small validation samples may not transfer to other traffic captures.
## 7. Conclusion
An Isolation Forest trained only on benign traffic produced a high-precision detector with a controlled false-positive rate and slightly higher F1 than the rule engine on the held-out test set. The transparent rule engine achieved nearly identical recall but generated more false alarms. Using both approaches together is preferable: the rule engine gives explainable alerts for known recurring patterns, while Isolation Forest can flag unfamiliar deviations from the benign baseline.

## Deliverables index
- `run_ids_lab.py` – complete Python source code.
- `models/isolation_forest.joblib`, `models/scaler.joblib`, `models/threshold.json` – trained detector and threshold.
- `outputs/rules.json` – derived detection rules.
- `outputs/rule_alerts_test.csv`, `outputs/suspicious_flows_test.csv` – generated alerts and suspicious flows.
- `outputs/results.json`, `outputs/confusion_matrices_test.png` – evaluation results and charts.
