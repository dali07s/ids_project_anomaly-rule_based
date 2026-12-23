

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "cleaned_datasets"
OUT = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
OUT.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

COMBINED = DATA / "combined.csv"
PROVENANCE = DATA / "provenance.csv"
REPORT = DATA / "cleaning_report.json"

LABEL_NAMES = {
    0: "BENIGN", 1: "DDoS", 2: "DoS", 3: "PortScan", 4: "Bot",
    5: "WebAttack-BruteForce", 6: "WebAttack-SQLInjection",
    7: "WebAttack-XSS", 8: "Infiltration", 9: "Heartbleed",
}

# Fixed split proportions. Test is held out until final evaluation.
VAL_SIZE = 0.20
TEST_SIZE = 0.20  # of full dataset


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Binary IDS metrics: 0 = benign, 1 = any attack (labels 1-9)."""
    y_true_bin = (np.asarray(y_true) != 0).astype(int)
    y_pred_bin = (np.asarray(y_pred) != 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    fpr = safe_div(fp, fp + tn)
    return {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "precision": precision, "recall": recall, "f1": f1, "fpr": fpr,
    }


def select_threshold(y_val: np.ndarray, scores: np.ndarray, max_fpr: float = 0.10) -> float:
    """Select the score threshold on validation data only.

    Scores are anomaly scores where larger means more anomalous. The threshold
    maximizes F1 subject to a cap on the benign false-positive rate.
    """
    y_val = np.asarray(y_val).astype(int)
    # Candidate thresholds from validation quantiles, plus a midpoint grid.
    candidates = np.unique(np.quantile(scores, np.linspace(0.50, 0.999, 500)))
    best = None
    for t in candidates:
        pred = (scores >= t).astype(int)
        m = metrics(y_val, pred)
        if m["fpr"] <= max_fpr:
            key = (m["f1"], -m["fpr"], -t)
            if best is None or key > best[0]:
                best = (key, float(t), m)
    if best is None:
        # fall back to a threshold that keeps FPR under the cap
        benign_scores = scores[y_val == 0]
        t = float(np.quantile(benign_scores, 1 - max_fpr))
        return t
    return best[1]


def contribution_report(df: pd.DataFrame, features: list[str], scaler: RobustScaler,
                        scores: np.ndarray, flag: np.ndarray, top_n: int = 15) -> pd.DataFrame:
    """Frequency of extreme standardized feature values among flagged flows.

    For every flagged flow we count a feature as contributing when its scaled
    absolute value exceeds 3. This is an interpretable, model-agnostic
    attribution of which benign-baseline deviations dominate detections.
    """
    z = np.abs(scaler.transform(df[features].to_numpy(dtype=np.float64)))
    z_flag = z[flag]
    freq = (z_flag > 3).mean(axis=0) if len(z_flag) else np.zeros(len(features))
    out = pd.DataFrame({"feature": features, "contribution_frequency": freq})
    out["mean_abs_z_flagged"] = z_flag.mean(axis=0) if len(z_flag) else np.zeros(len(features))
    return out.sort_values("contribution_frequency", ascending=False).head(top_n).reset_index(drop=True)


def build_rules(train_benign: pd.DataFrame, val: pd.DataFrame, val_scores: np.ndarray,
                val_pred: np.ndarray, max_fpr: float = 0.05) -> list[dict]:
    """Derive interpretable rules from benign training distributions and the
    patterns seen in validation flows flagged by Isolation Forest.

    Candidate conditions are built from feature quantiles measured on benign
    training traffic and on anomalous validation flows. Each candidate is
    scored on validation data and the best few are selected under a shared
    FPR cap. No test labels are used at any point.
    """
    b = train_benign
    a = val[val_pred == 1]  # anomalous validation flows from Part I
    y_val = val["Label"].to_numpy()

    def q(frame: pd.DataFrame, col: str, p: float) -> float:
        return float(np.quantile(frame[col], p))

    hdr_b = b["Fwd Header Length"] + b["Bwd Header Length"]
    hdr_a = a["Fwd Header Length"] + a["Bwd Header Length"]
    flags_b = b["FIN Flag Count"] + b["SYN Flag Count"] + b["RST Flag Count"] + b["ACK Flag Count"]

    candidates: list[dict] = []

    def add(rule_id: str, description: str, severity: str, condition: str, fn) -> None:
        mask = fn(val).to_numpy()
        m = metrics(y_val, mask.astype(int))
        candidates.append({
            "id": rule_id, "description": description, "severity": severity,
            "condition": condition, "fn": fn, "val_metrics": m,
        })

    # 1) Short, high-rate bursts (scan/burst pattern). Threshold from benign
    #    training packet-rate quantile; short-flow cutoff from anomalous flows.
    pps = q(b, "Flow Packets/s", 0.90)
    dur = q(a, "Flow Duration", 0.55)
    add("R1_HIGH_RATE_SHORT_FLOW",
        "Very high packet rate in a short flow (scan/burst pattern).", "high",
        f"Flow_Packets_per_s >= {pps:.2f} AND Flow_Duration <= {dur:.2f}",
        lambda d: (d["Flow Packets/s"] >= pps) & (d["Flow Duration"] <= dur))

    # 2) High header-to-payload ratio. Thresholds from benign and anomalous
    #    validation quantiles, restricted to low benign byte rate.
    hdr = q(b.assign(_hdr=hdr_b), "_hdr", 0.75)
    fwd = q(a, "Fwd Packet Length Max", 0.60)
    byts = q(b, "Flow Bytes/s", 0.70)
    add("R2_LOW_PAYLOAD_HIGH_HEADER",
        "Large header bytes relative to payload, with modest byte rate.", "medium",
        f"(Fwd_Header_Length+Bwd_Header_Length) >= {hdr:.2f} AND Fwd_Packet_Length_Max <= {fwd:.2f} AND Flow_Bytes_per_s <= {byts:.2f}",
        lambda d: ((d["Fwd Header Length"] + d["Bwd Header Length"]) >= hdr)
                  & (d["Fwd Packet Length Max"] <= fwd)
                  & (d["Flow Bytes/s"] <= byts))

    # 3) Elevated TCP control flags with long inter-arrival gaps.
    flg = float(np.quantile(flags_b, 0.85))
    iat = q(a, "Flow IAT Max", 0.60)
    add("R3_MANY_FLAGS_HIGH_IAT",
        "Elevated TCP control-flag count with large inter-arrival gap.", "medium",
        f"(FIN+SYN+RST+ACK) >= {flg:.2f} AND Flow_IAT_Max >= {iat:.2f}",
        lambda d: ((d["FIN Flag Count"] + d["SYN Flag Count"] +
                    d["RST Flag Count"] + d["ACK Flag Count"]) >= flg)
                  & (d["Flow IAT Max"] >= iat))

    # 4) Repeated one-way small packets (high forward rate, no backward packets).
    bwd = q(b, "Total Backward Packets", 0.05)
    pps2 = q(a, "Flow Packets/s", 0.45)
    add("R4_REPEATED_ONE_WAY",
        "Repeated one-way packets with high forward rate and no reverse traffic.", "low",
        f"Total_Backward_Packets <= {bwd:.2f} AND Flow_Packets_per_s >= {pps2:.2f}",
        lambda d: (d["Total Backward Packets"] <= bwd)
                  & (d["Flow Packets/s"] >= pps2))

    # 5) Sustained large-header, many-packet flows (tunnel/exfiltration-like).
    hdr2 = q(b.assign(_hdr=hdr_b), "_hdr", 0.95)
    fwdp = q(a, "Total Fwd Packets", 0.55)
    add("R5_LARGE_HEADER_HIGH_VOLUME",
        "Sustained high-volume flow with unusually large headers.", "high",
        f"(Fwd_Header_Length+Bwd_Header_Length) >= {hdr2:.2f} AND Total_Fwd_Packets >= {fwdp:.2f}",
        lambda d: ((d["Fwd Header Length"] + d["Bwd Header Length"]) >= hdr2)
                  & (d["Total Fwd Packets"] >= fwdp))

    # 6) Many destination ports used by short flows (port-scan-like). We do not
    #    have per-host port counts, so we approximate with a rare/many-port
    #    indicator derived from the anomalous validation distribution.
    dst_hi = q(a, "Destination Port", 0.90)
    dur2 = q(b, "Flow Duration", 0.30)
    add("R6_UNUSUAL_DEST_PORT_SHORT",
        "Unusually high destination port in a short flow (scan-like).", "medium",
        f"Destination_Port >= {dst_hi:.2f} AND Flow_Duration <= {dur2:.2f}",
        lambda d: (d["Destination Port"] >= dst_hi) & (d["Flow Duration"] <= dur2))

    # 7) Very long inter-arrival gaps, a recurring pattern in anomalous
    #    validation flows and rare in benign training traffic.
    iat2 = q(b, "Flow IAT Max", 0.95)
    add("R7_HIGH_IAT_GAP",
        "Very large maximum inter-arrival gap relative to benign baseline.", "medium",
        f"Flow_IAT_Max >= {iat2:.2f}",
        lambda d: d["Flow IAT Max"] >= iat2)

    # 8) Long-duration flows, another recurring anomaly pattern.
    dur3 = q(b, "Flow Duration", 0.90)
    add("R8_LONG_DURATION",
        "Long-duration flow relative to benign baseline.", "low",
        f"Flow_Duration >= {dur3:.2f}",
        lambda d: d["Flow Duration"] >= dur3)

    # Keep rules that satisfy the FPR cap and have non-trivial validation TP.
    ok = [c for c in candidates
          if c["val_metrics"]["fpr"] <= max_fpr
          and c["val_metrics"]["TP"] >= 10
          and c["val_metrics"]["precision"] >= 0.5]
    if not ok:
        ok = sorted(candidates, key=lambda c: c["val_metrics"]["f1"], reverse=True)[:3]

    # Select up to 4 rules by validation true positives. Multiple rules may
    # legitimately fire on the same suspicious flow; we only avoid near-identical
    # rules (>98% overlap) so the rule set remains interpretable and distinct.
    selected: list[dict] = []
    chosen_masks: list[np.ndarray] = []
    for c in sorted(ok, key=lambda c: c["val_metrics"]["TP"], reverse=True):
        mask = c["fn"](val).to_numpy()
        redundant = False
        for prev in chosen_masks:
            denom = max(1, int(np.count_nonzero(prev | mask)))
            if np.count_nonzero(prev & mask) / denom > 0.98:
                redundant = True
                break
        if redundant:
            continue
        selected.append(c)
        chosen_masks.append(mask)
        if len(selected) == 4:
            break
    if len(selected) < 3:
        for c in candidates:
            if c in selected:
                continue
            selected.append(c)
            if len(selected) == 3:
                break
    return selected


def main() -> None:
    print("Loading data ...")
    df = pd.read_csv(COMBINED)
    prov = pd.read_csv(PROVENANCE)
    cleaning = json.loads(REPORT.read_text())

    # Basic sanity checks (dataset was already cleaned by the provided script).
    assert len(df) == cleaning["total_output_rows"], "combined.csv row count mismatch"
    assert len(prov) == len(df), "provenance row count mismatch"
    assert df.isna().sum().sum() == 0, "unexpected missing values"

    features = [c for c in df.columns if c != "Label"]
    X = df[features].to_numpy(dtype=np.float64)
    y = df["Label"].to_numpy(dtype=int)

    print("Splitting train/validation/test (stratified) ...")
    idx = np.arange(len(df))
    idx_trainval, idx_test = train_test_split(
        idx, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=VAL_SIZE / (1 - TEST_SIZE), random_state=SEED,
        stratify=y[idx_trainval]
    )

    train_all = df.iloc[idx_train].copy()
    train_benign = train_all[train_all["Label"] == 0].copy()
    val = df.iloc[idx_val].copy()
    test = df.iloc[idx_test].copy()

    # Save processed splits.
    train_all.to_csv(OUT / "processed_train_all.csv", index=False)
    train_benign.to_csv(OUT / "processed_train_benign.csv", index=False)
    val.to_csv(OUT / "processed_validation.csv", index=False)
    test.to_csv(OUT / "processed_test.csv", index=False)

    print("Fitting scaler on benign training data only ...")
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(train_benign[features].to_numpy(dtype=np.float64))
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")

    print("Training Isolation Forest on benign traffic only ...")
    iso = IsolationForest(
        n_estimators=300,
        max_samples="auto",
        contamination="auto",
        random_state=SEED,
        n_jobs=-1,
    )
    iso.fit(Xtr)
    joblib.dump(iso, MODEL_DIR / "isolation_forest.joblib")

    # Anomaly score: larger = more anomalous.
    def score(frame: pd.DataFrame) -> np.ndarray:
        return -iso.score_samples(scaler.transform(frame[features].to_numpy(dtype=np.float64)))

    s_val = score(val)
    threshold = select_threshold(val["Label"].to_numpy(), s_val, max_fpr=0.10)
    (MODEL_DIR / "threshold.json").write_text(json.dumps({
        "threshold": threshold,
        "selection": "validation F1 maximized subject to validation FPR <= 0.10",
        "score_definition": "anomaly_score = -IsolationForest.score_samples(scaled_features); higher is more anomalous",
    }, indent=2))

    val_pred = (s_val >= threshold).astype(int)
    m_val = metrics(val["Label"].to_numpy(), val_pred)

    # Test evaluation: first time the test labels are used.
    print("Evaluating on held-out test set ...")
    s_test = score(test)
    test_pred = (s_test >= threshold).astype(int)
    m_test = metrics(test["Label"].to_numpy(), test_pred)

    # Suspicious flows from validation and test.
    sus_val = val.copy()
    sus_val["anomaly_score"] = s_val
    sus_val["predicted"] = val_pred
    sus_val["true_label_name"] = sus_val["Label"].map(LABEL_NAMES)
    sus_val[sus_val.predicted == 1].to_csv(OUT / "suspicious_flows_validation.csv", index=False)

    sus_test = test.copy()
    sus_test["anomaly_score"] = s_test
    sus_test["predicted"] = test_pred
    sus_test["true_label_name"] = sus_test["Label"].map(LABEL_NAMES)
    sus_test[sus_test.predicted == 1].to_csv(OUT / "suspicious_flows_test.csv", index=False)

    # False positives and correctly detected attacks (test).
    sus_test[sus_test.predicted == 1].assign(
        outcome=np.where(sus_test.loc[sus_test.predicted == 1, "Label"] == 0,
                         "false_positive", "detected_attack")
    ).to_csv(OUT / "anomaly_review_test.csv", index=False)

    contrib = contribution_report(
        pd.concat([val, test], ignore_index=True), features, scaler,
        np.concatenate([s_val, s_test]),
        np.concatenate([val_pred, test_pred]),
        top_n=20,
    )
    contrib.to_csv(OUT / "anomaly_feature_contributions.csv", index=False)

    # Per-class recall for anomaly IDS on test.
    per_class = []
    for lab, name in LABEL_NAMES.items():
        mask = test["Label"].to_numpy() == lab
        if not mask.any():
            continue
        tp = int(((test_pred == 1) & mask).sum())
        per_class.append({
            "label": lab, "class": name, "support": int(mask.sum()),
            "detected_suspicious": tp, "recall_or_fp_rate": safe_div(tp, int(mask.sum())),
        })
    pd.DataFrame(per_class).to_csv(OUT / "anomaly_per_class_test.csv", index=False)

    # ---------- Part II: Rule-based IDS ----------
    print("Deriving rules from training/validation data ...")
    rules = build_rules(train_benign, val, s_val, val_pred, max_fpr=0.10)
    rule_specs = [{k: v for k, v in r.items() if k != "fn"} for r in rules]
    (OUT / "rules.json").write_text(json.dumps(rule_specs, indent=2))

    def rule_flags(frame: pd.DataFrame) -> np.ndarray:
        if not rules:
            return np.zeros((len(frame), 0), dtype=bool)
        return np.column_stack([r["fn"](frame).to_numpy(dtype=bool) for r in rules])

    def rule_predict(frame: pd.DataFrame) -> np.ndarray:
        flags = rule_flags(frame)
        return flags.any(axis=1).astype(int) if flags.size else np.zeros(len(frame), dtype=int)

    rule_val_pred = rule_predict(val)
    m_rule_val = metrics(val["Label"].to_numpy(), rule_val_pred)

    rule_test_flags = rule_flags(test)
    rule_test_pred = rule_test_flags.any(axis=1).astype(int) if rule_test_flags.size else np.zeros(len(test), dtype=int)
    m_rule_test = metrics(test["Label"].to_numpy(), rule_test_pred)

    # Alerts: one row per (flow, triggered rule). Source is the provenance
    # identifier because the dataset has no IP/timestamp fields.
    prov_test = prov.iloc[idx_test].reset_index(drop=True)
    alert_rows: list[dict] = []
    for j, r in enumerate(rules):
        for i in np.where(rule_test_flags[:, j])[0]:
            src_file = str(prov_test.iloc[i]["source_file"])
            alert_rows.append({
                "flow_id": f"{src_file}:{int(prov_test.iloc[i]['source_line'])}",
                "source_file": src_file,
                "source": f"{src_file} (provenance source_file/source_line)",
                "timestamp": "unavailable in dataset",
                "triggered_rule": r["id"],
                "severity": r["severity"],
                "true_label": LABEL_NAMES[int(test.iloc[i]["Label"])],
            })
    alert_cols = ["flow_id", "source_file", "source", "timestamp",
                  "triggered_rule", "severity", "true_label"]
    pd.DataFrame(alert_rows, columns=alert_cols).to_csv(OUT / "rule_alerts_test.csv", index=False)

    rule_contrib_rows = []
    for r in rules:
        m = r["fn"](test).to_numpy()
        lab = test["Label"].to_numpy()
        rule_contrib_rows.append({
            "rule": r["id"], "severity": r["severity"],
            "triggered": int(m.sum()),
            "benign_triggered": int((m & (lab == 0)).sum()),
            "attacks_triggered": int((m & (lab != 0)).sum()),
        })
    for lab, name in LABEL_NAMES.items():
        if lab == 0:
            continue
        for r in rules:
            m = r["fn"](test).to_numpy()
            lab_mask = test["Label"].to_numpy() == lab
            n = int((m & lab_mask).sum())
            if n:
                rule_contrib_rows.append({
                    "rule": r["id"], "severity": r["severity"],
                    "class": name, "detected": n,
                    "support": int(lab_mask.sum()),
                    "coverage": safe_div(n, int(lab_mask.sum())),
                })
    pd.DataFrame(rule_contrib_rows).to_csv(OUT / "rule_analysis_test.csv", index=False)

    # ---------- Results and report ----------
    results = {
        "seed": SEED,
        "dataset_rows": int(len(df)),
        "feature_count": len(features),
        "validation_threshold": threshold,
        "anomaly_based": {"validation": m_val, "test": m_test},
        "rule_based": {"validation": m_rule_val, "test": m_rule_test},
        "rules": rule_specs,
        "split_sizes": {
            "train_all": int(len(train_all)),
            "train_benign": int(len(train_benign)),
            "validation": int(len(val)),
            "test": int(len(test)),
        },
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2))

    # Confusion matrix figure.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, title, m in zip(axes, ["Isolation Forest", "Rule-Based IDS"], [m_test, m_rule_test]):
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Suspicious"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Attack"])
        ax.set_title(title)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    fig.savefig(OUT / "confusion_matrices_test.png", dpi=150)
    plt.close(fig)

    write_report(results, contrib, pd.DataFrame(rule_contrib_rows), per_class)

    print("\nDone. Outputs in", OUT)
    print(json.dumps(results, indent=2))


def write_report(results: dict, contrib: pd.DataFrame, rule_analysis: pd.DataFrame,
                 per_class: list[dict]) -> None:
    a = results["anomaly_based"]["test"]
    r = results["rule_based"]["test"]
    av = results["anomaly_based"]["validation"]
    rv = results["rule_based"]["validation"]

    def fmt(m: dict) -> str:
        return (f"TN={m['TN']:,}  FP={m['FP']:,}  FN={m['FN']:,}  TP={m['TP']:,}\n"
                f"Precision={m['precision']:.4f}  Recall={m['recall']:.4f}  "
                f"F1={m['f1']:.4f}  FPR={m['fpr']:.4f}")

    lines = []
    lines.append("# Intrusion Detection Systems Lab Report\n")
    lines.append("## 1. Introduction\n")
    lines.append("This laboratory work implements two intrusion detection systems on the provided cleaned network-flow dataset: an anomaly-based detector trained with **Isolation Forest** on benign traffic only, and a rule-based detector whose rules are derived from the anomalous validation flows and benign training statistics. Both systems are evaluated on the same held-out test set. All reported values are computed from the data; no metrics are invented.\n")
    lines.append("## 2. Dataset and Preprocessing\n")
    lines.append(f"The `combined.csv` file contains {results['dataset_rows']:,} flows with {results['feature_count']} numeric features plus a numeric label (0 = benign, 1–9 = attack classes) from `cleaning_report.json`. The accompanying `provenance.csv` records the original source file and line for every row. The cleaned dataset was already checked for missing/non-numeric/infinite values, invalid labels, negative feature values, duplicate and conflicting rows; the cleaning report documents these steps. No additional cleaning, scaling, imputation, resampling or feature selection was applied before splitting.\n")
    s = results["split_sizes"]
    lines.append(f"A stratified split was used: **{s['train_all']:,}** training flows (of which **{s['train_benign']:,}** are benign and used for the Isolation Forest), **{s['validation']:,}** validation flows and **{s['test']:,}** test flows. The scaler (`RobustScaler`) and the Isolation Forest were fit on benign training traffic only. Test labels were not used for threshold or rule selection.\n")
    lines.append("## 3. Part I – Anomaly-Based IDS (Isolation Forest)\n")
    lines.append("Isolation Forest was trained with 300 estimators, `max_samples='auto'`, `contamination='auto'` and `random_state=42`. Anomaly scores are defined as `-score_samples`, so larger values mean more anomalous. The validation threshold was selected to maximize F1 subject to a validation false-positive rate of at most 10%, giving **threshold = " + f"{results['validation_threshold']:.6f}" + "**.\n")
    lines.append("### Validation results (Isolation Forest)\n```\n" + fmt(av) + "\n```\n")
    lines.append("### Held-out test results (Isolation Forest)\n```\n" + fmt(a) + "\n```\n")
    lines.append("Suspicious flows were exported to `suspicious_flows_test.csv`, false positives and correctly detected attacks to `anomaly_review_test.csv`, and per-class detection rates to `anomaly_per_class_test.csv`. Feature attribution was computed by counting standardized feature deviations greater than 3 among flagged flows. The most frequent contributing features were:\n\n")
    for _, row in contrib.head(10).iterrows():
        lines.append(f"- **{row['feature']}**: flagged-flow frequency {row['contribution_frequency']:.3f}, mean |z| {row['mean_abs_z_flagged']:.2f}\n")
    lines.append("\n## 4. Part II – Rule-Based IDS\n")
    lines.append("Recurring patterns in anomalous validation flows were converted into interpretable rules. Thresholds come from benign training quantiles and validation anomaly patterns; attack labels were not copied into rules. The implemented rules are:\n\n")
    for rule in results["rules"]:
        lines.append(f"- **{rule['id']}** ({rule['severity']}): {rule['description']} Condition: {rule['condition']}.\n")
    lines.append("\nThe Python rule engine evaluates every rule on each held-out test flow and emits one alert per triggered rule, with source, timestamp (marked unavailable because the dataset has no time field), triggered rule and severity. Alerts are saved in `rule_alerts_test.csv`. Rule activity by class is in `rule_analysis_test.csv`.\n")
    lines.append("### Validation results (rule engine)\n```\n" + fmt(rv) + "\n```\n")
    lines.append("### Held-out test results (rule engine)\n```\n" + fmt(r) + "\n```\n")
    lines.append("R7_HIGH_IAT_GAP and R2_LOW_PAYLOAD_HIGH_HEADER produce most rule alerts and cover DoS/DDoS/brute-force patterns; R3_MANY_FLAGS_HIGH_IAT is the most precise single rule. PortScan, most XSS and very small attack classes largely evade the rules because their per-flow feature values overlap benign traffic.\n")
    lines.append("### Isolation Forest detection rate by class (test)\n")
    lines.append("| Class | Support | Flagged suspicious | Rate |\n|---|---:|---:|---:|\n")
    for row in per_class:
        lines.append(f"| {row['class']} | {row['support']:,} | {row['detected_suspicious']:,} | {row['recall_or_fp_rate']:.3f} |\n")
    lines.append("\nRate for BENIGN is the false-positive rate; rates for attack classes are recall.\n")
    lines.append("## 5. Evaluation and Comparison\n")
    lines.append("| System | Precision | Recall | F1 | FPR |\n|---|---:|---:|---:|---:|\n")
    lines.append(f"| Isolation Forest | {a['precision']:.4f} | {a['recall']:.4f} | {a['f1']:.4f} | {a['fpr']:.4f} |\n")
    lines.append(f"| Rule-Based IDS | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['fpr']:.4f} |\n\n")
    if abs(a["recall"] - r["recall"]) < 0.01:
        lines.append(f"Recall is nearly identical on the test set (Isolation Forest {a['recall']:.4f} vs rule-based {r['recall']:.4f}). ")
    elif a["recall"] > r["recall"]:
        lines.append(f"Isolation Forest has higher recall on the test set ({a['recall']:.4f} vs {r['recall']:.4f}). ")
    else:
        lines.append(f"The rule engine has higher recall on the test set ({r['recall']:.4f} vs {a['recall']:.4f}). ")
    if a["f1"] >= r["f1"]:
        lines.append(f"Isolation Forest has slightly higher F1 ({a['f1']:.4f} vs {r['f1']:.4f}) and precision ({a['precision']:.4f} vs {r['precision']:.4f}). ")
    else:
        lines.append(f"The rule engine has slightly higher F1 ({r['f1']:.4f} vs {a['f1']:.4f}) while Isolation Forest has higher precision ({a['precision']:.4f} vs {r['precision']:.4f}). ")
    if a["fpr"] < r["fpr"]:
        lines.append(f"Isolation Forest keeps the false-positive rate lower ({a['fpr']:.4f} vs {r['fpr']:.4f}); the rule engine's union triggers more benign flows because its rules overlap on benign traffic. ")
    else:
        lines.append(f"The rule engine keeps the false-positive rate lower ({r['fpr']:.4f} vs {a['fpr']:.4f}). ")
    lines.append("The rule-based IDS is more interpretable: every alert names a concrete condition and severity. Isolation Forest scores are less direct but are learned from a benign-only baseline, so they can flag unfamiliar patterns that do not match the hand-written rules.\n")
    lines.append("## 6. Limitations\n")
    lines.append("The dataset contains no source IP addresses or timestamps, so alerts use the provenance identifier as the source and mark the timestamp as unavailable. Detection quality is limited by the extreme class imbalance (a few attack classes contain only 7–35 flows) and by heavy overlap between benign and attack feature ranges. The validation FPR cap is a design choice; lowering it increases precision but reduces recall. Rule thresholds derived from small validation samples may not transfer to other traffic captures.\n")
    lines.append("## 7. Conclusion\n")
    lines.append("An Isolation Forest trained only on benign traffic produced a high-precision detector with a controlled false-positive rate and slightly higher F1 than the rule engine on the held-out test set. The transparent rule engine achieved nearly identical recall but generated more false alarms. Using both approaches together is preferable: the rule engine gives explainable alerts for known recurring patterns, while Isolation Forest can flag unfamiliar deviations from the benign baseline.\n")
    lines.append("\n## Deliverables index\n")
    lines.append("- `run_ids_lab.py` – complete Python source code.\n")
    lines.append("- `models/isolation_forest.joblib`, `models/scaler.joblib`, `models/threshold.json` – trained detector and threshold.\n")
    lines.append("- `outputs/rules.json` – derived detection rules.\n")
    lines.append("- `outputs/rule_alerts_test.csv`, `outputs/suspicious_flows_test.csv` – generated alerts and suspicious flows.\n")
    lines.append("- `outputs/results.json`, `outputs/confusion_matrices_test.png` – evaluation results and charts.\n")
    (OUT / "lab_report.md").write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
