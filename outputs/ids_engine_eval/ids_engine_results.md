# IDS Engine - Evaluation on Held-out Test Set

The trained Isolation Forest, RobustScaler, validation threshold and derived rules were loaded from disk (`models/`, `outputs/rules.json`) - no retraining was performed.

## Metrics

| System | TN | FP | FN | TP | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Anomaly-based (Isolation Forest) | 17,659 | 1,853 | 24,771 | 17,124 | 0.9024 | 0.4087 | 0.5626 | 0.0950 |
| Rule-based engine | 17,295 | 2,217 | 24,754 | 17,141 | 0.8855 | 0.4091 | 0.5597 | 0.1136 |
| Hybrid (anomaly OR rule) | 16,430 | 3,082 | 21,757 | 20,138 | 0.8673 | 0.4807 | 0.6185 | 0.1580 |

Anomaly threshold: `0.504173`. Rows: 61,407 (19,512 benign, 41,895 attack).

## Hybrid overlap

- Anomaly only: 3,862
- Rule only: 4,243
- Both layers agree (suspicious): 15,115

## Rule activity on test set

| Rule | Severity | Triggered | True attacks | False positives | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| R7_HIGH_IAT_GAP | medium | 12,764 | 11,815 | 949 | 0.9257 | 0.2820 |
| R2_LOW_PAYLOAD_HIGH_HEADER | medium | 12,721 | 11,265 | 1,456 | 0.8855 | 0.2689 |
| R3_MANY_FLAGS_HIGH_IAT | medium | 7,581 | 7,455 | 126 | 0.9834 | 0.1779 |

## Consistency with saved lab results

- Anomaly test matches `results.json`: True
- Rule test matches `results.json`: True
- All saved metrics reproduced exactly: True

## Outputs

- `ids_alerts_test.csv` - alerts from both layers and hybrid (one row per flow/trigger).
- `ids_flow_decisions_test.csv` - per-flow decisions with scores, flags, evidence and severity.
- `ids_engine_confusion_matrices_test.png`, `ids_engine_metrics_test.png` - charts.
- `ids_engine_results.json` - full metrics and per-class breakdown.
