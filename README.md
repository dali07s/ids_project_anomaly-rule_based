# Anomaly-Based and Rule-Based IDS Project

This project implements the lab **"Anomaly-Based and Rule-Based IDS"** on the
CICIDS-style network-flow dataset in `../cleaned_datasets/`.

It has two parts:

1. `run_ids_lab.py` - the **training pipeline** (split, benign-only scaling,
   Isolation Forest training, threshold selection, rule derivation, evaluation,
   report).
2. `ids_engine.py` - the **IDS engine** that loads the already-trained
   artifacts and detects intrusions on flow CSVs with three layers:
   - **Anomaly-based IDS** - Isolation Forest score vs. validation threshold.
   - **Rule-based IDS** - the interpretable rules from `outputs/rules.json`
     evaluated by a Python rule engine.
   - **Hybrid IDS** - union of both layers (default mode).

No retraining happens in `ids_engine.py`; it only consumes the trained model.

## Trained artifacts used by the IDS engine

| Artifact | Role |
|---|---|
| `models/scaler.joblib` | `RobustScaler` fitted on benign training traffic |
| `models/isolation_forest.joblib` | `IsolationForest` (300 estimators) fitted on benign traffic |
| `models/threshold.json` | anomaly threshold selected on validation data (`0.504173`) |
| `models/features.json` | ordered list of the 77 model features |
| `outputs/rules.json` | rules derived from validation anomaly patterns |

## Quick start

```powershell
cd "C:\Users\MERZOUG ABDELLAH\Desktop\abdellah_merzoug\merzoug_abdellah_ids_project"

# Show loaded model, threshold and rules
python ids_engine.py info

# List rules with validation metrics
python ids_engine.py rules

# Score a CSV of flows (77 features; Label optional) -> alerts + decisions + summary
python ids_engine.py scan --input flows.csv --output-dir outputs/ids_scan

# Anomaly-based only, or rule-based only
python ids_engine.py scan --input flows.csv --output-dir outputs/ids_scan_anomaly --mode anomaly
python ids_engine.py scan --input flows.csv --output-dir outputs/ids_scan_rule --mode rule

# Evaluate both layers + hybrid on the held-out test set and verify against results.json
python ids_engine.py evaluate --output-dir outputs/ids_engine_eval

# Demo already generated from 12 test flows with synthetic src_ip/timestamp columns
python ids_engine.py scan --input outputs/ids_scan_demo_input.csv `
  --output-dir outputs/ids_scan_demo --source-column src_ip --timestamp-column flow_ts
```

Useful `scan` options:

- `--provenance <csv>` - row-aligned provenance file with `source_file` and
  `source_line`; flow IDs become `<source_file>:<source_line>`.
- `--source-column <name>` - use an input column (e.g. `src_ip`) as alert source
  when no provenance file exists.
- `--timestamp-column <name>` - attach a timestamp to alerts; otherwise alerts
  record `unavailable in dataset`.
- `--mode hybrid|anomaly|rule` - which layer(s) decide the verdict (default `hybrid`).

## Desktop GUI

```powershell
cd "C:\Users\MERZOUG ABDELLAH\Desktop\abdellah_merzoug\merzoug_abdellah_ids_project"
python ids_gui.py
# or double-click start_gui.bat
```

`ids_gui.py` (tkinter/ttk, uses Pillow for charts) wraps `ids_engine.IDS` and has
five pages:

- **Scan & Detect** - choose an input CSV (Browse or "Load demo"), optional
  provenance CSV, alert source/timestamp columns, detection mode
  (Hybrid / Anomaly-based / Rule-based) and output folder; run the scan in a
  background thread and see summary cards (flows, suspicious, anomaly flagged,
  rule flagged, high severity, alerts) plus the top suspicious flows.
- **Alerts & Decisions** - two tables (Alerts / Flow decisions) with filters
  (severity, detected-by, rule, verdict, free-text search), colour-coded rows,
  double-click detail window with Copy, and "Export filtered..." to CSV.
- **Detection Rules** - the 3 rules with conditions, validation metrics and a
  full detail panel.
- **Evaluation** - run the held-out test evaluation from the GUI and view the
  comparison table, embedded metrics chart, confusion matrices, per-class
  detection rates and rule activity; shows whether saved results were reproduced.
- **Model Info** - loaded artifacts (IsolationForest, RobustScaler, threshold,
  rule count), artifact file sizes and the ordered 77-feature list.

The GUI auto-loads the previous scan from `outputs/gui_scan/` and the existing
evaluation from `outputs/ids_engine_eval/` at startup. Scanning takes a few
seconds; evaluation takes about 10 seconds on the full test set.

## Detection logic

- **Anomaly score**: `-IsolationForest.score_samples(RobustScaler.transform(X))`;
  higher = more anomalous. A flow is flagged when `score >= threshold`.
- **Rules**: conditions in `outputs/rules.json` are compiled by a small safe
  parser (supports `AND`, `OR`, comparisons, `+ - * /`, parentheses; no `eval`).
  Short names such as `Fwd_Header_Length` or `Flow_Bytes_per_s` are resolved to
  the real dataset columns (`Fwd Header Length`, `Flow Bytes/s`, ...).
- **Hybrid**: suspicious if anomaly **or** rule fires.
- **Severity**: `high` when anomaly and at least one rule agree; otherwise the
  rule severity (`medium`) or `medium` for anomaly-only flows; `none` when clean.

## Outputs of `scan`

Written to `--output-dir`:

- `alerts.csv` - one row per (flow, trigger) with `alert_id`, `flow_id`,
  `source`, `timestamp`, `detected_by`, `triggered_rule`, `description`,
  `severity`, `anomaly_score`, `anomaly_threshold`, corroboration flags and
  `true_label` when a `Label` column is present.
- `flow_decisions.csv` - one row per flow with anomaly score/flag, rule flag,
  triggered rules, evidence, severity, verdict and optional true label.
- `summary.json` - counts (anomaly/rule/hybrid/overlap), alerts by trigger,
  severity counts and the top suspicious flows.

Input validation: the CSV must contain the 77 feature columns; missing columns,
non-numeric values or NaN/infinite values produce a clear error instead of a
silent wrong score.

## Evaluation on the held-out test set

Generated by `python ids_engine.py evaluate` into `outputs/ids_engine_eval/`:

| System | TN | FP | FN | TP | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Anomaly-based (Isolation Forest) | 17,659 | 1,853 | 24,771 | 17,124 | 0.9024 | 0.4087 | 0.5626 | 0.0950 |
| Rule-based engine | 17,295 | 2,217 | 24,754 | 17,141 | 0.8855 | 0.4091 | 0.5597 | 0.1136 |
| Hybrid (anomaly OR rule) | 16,430 | 3,082 | 21,757 | 20,138 | 0.8673 | 0.4807 | 0.6185 | 0.1580 |

The engine reproduces the saved anomaly and rule test metrics from
`outputs/results.json` **exactly** (`max_abs_diff = 0.0`), confirming it applies
the trained artifacts the same way as the lab pipeline. The hybrid layer raises
recall from ~0.41 to 0.48 (F1 `0.6185`) at the cost of a higher false-positive
rate (`0.1580`).

Evaluation files:

- `ids_alerts_test.csv` - 52,043 alerts from both layers (anomaly + rules).
- `ids_flow_decisions_test.csv` - per-flow decisions on all 61,407 test flows.
- `ids_engine_results.json` - metrics, rule activity, per-class rates, consistency check.
- `ids_engine_results.md` - readable summary.
- `ids_engine_confusion_matrices_test.png`, `ids_engine_metrics_test.png` - charts.

## Generated demo scan

`outputs/ids_scan_demo/` contains a 12-flow demo (6 benign, 6 attack) with
synthetic `src_ip`/`flow_ts` columns showing alert source, timestamp, triggered
rule and severity for anomaly, rule and hybrid detections.

## Provenance alignment for evaluation

`cleaned_datasets/provenance.csv` covers all 307,033 rows of `combined.csv`, so
`outputs/processed_test_provenance.csv` and
`outputs/processed_validation_provenance.csv` were derived by reproducing the
deterministic split (seed 42) from `run_ids_lab.py` and verified to align with
the labels of `processed_test.csv` / `processed_validation.csv`. The default
`evaluate --provenance` points to `processed_test_provenance.csv`.

## Rules (from `outputs/rules.json`)

- **R7_HIGH_IAT_GAP** (medium): `Flow_IAT_Max >= 58200000.00`
- **R2_LOW_PAYLOAD_HIGH_HEADER** (medium): `(Fwd_Header_Length+Bwd_Header_Length) >= 168.00 AND Fwd_Packet_Length_Max <= 336.00 AND Flow_Bytes_per_s <= 62423.64`
- **R3_MANY_FLAGS_HIGH_IAT** (medium): `(FIN+SYN+RST+ACK) >= 1.00 AND Flow_IAT_Max >= 85100000.00`

## Reproduce training and report (optional)

```powershell
python run_ids_lab.py
python ..\make_report_pdf.py
```

## Files added for the IDS engine

| Path | Description |
|---|---|
| `ids_engine.py` | IDS engine + CLI (`info`, `rules`, `scan`, `evaluate`) |
| `ids_gui.py` | desktop GUI (Scan, Alerts & Decisions, Rules, Evaluation, Model Info) |
| `start_gui.bat` | Windows launcher for `ids_gui.py` |
| `outputs/gui_scan/` | output folder of scans run from the GUI |
| `models/features.json` | ordered 77-feature manifest inferred from `processed_train_benign.csv` |
| `outputs/processed_test_provenance.csv` | provenance rows aligned with the held-out test split |
| `outputs/processed_validation_provenance.csv` | provenance rows aligned with the validation split |
| `outputs/ids_engine_eval/` | evaluation results, alerts, decisions and charts |
| `outputs/ids_scan_demo/` | demo scan outputs; input in `outputs/ids_scan_demo_input.csv` |
| `README.md` | this file |
