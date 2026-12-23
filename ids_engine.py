#!/usr/bin/env python3
"""Anomaly-based + rule-based Intrusion Detection System (IDS) engine.

This module *uses the trained artifacts* produced by ``run_ids_lab.py``:

* ``models/scaler.joblib``            - RobustScaler fitted on benign traffic
* ``models/isolation_forest.joblib``   - Isolation Forest trained on benign traffic
* ``models/threshold.json``            - anomaly threshold selected on validation data
* ``outputs/rules.json``               - interpretable rules derived in Part II
* ``models/features.json``             - ordered list of the 77 model features

It provides three detection layers on the same flow records:

1. Anomaly-based IDS  : Isolation Forest anomaly score >= threshold.
2. Rule-based IDS     : the conditions in ``rules.json`` evaluated by a Python
                        rule engine (AND/OR of simple feature comparisons).
3. Hybrid IDS         : union of both layers, with alerts that record which
                        layer(s) fired and a combined severity.

Commands
--------
    python ids_engine.py info
    python ids_engine.py rules
    python ids_engine.py scan --input flows.csv --output-dir outputs/ids_scan
    python ids_engine.py evaluate --output-dir outputs/ids_engine_eval
    python ids_engine.py scan --input flows.csv --mode anomaly
    python ids_engine.py scan --input flows.csv --mode rule

Run ``python ids_engine.py <command> --help`` for all options.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "models"
DEFAULT_RULES = ROOT / "outputs" / "rules.json"
DEFAULT_EVAL_INPUT = ROOT / "outputs" / "processed_test.csv"
DEFAULT_PROVENANCE = ROOT / "outputs" / "processed_test_provenance.csv"
DEFAULT_RESULTS = ROOT / "outputs" / "results.json"
DEFAULT_EVAL_OUT = ROOT / "outputs" / "ids_engine_eval"
DEFAULT_SCAN_OUT = ROOT / "outputs" / "ids_scan"

LABEL_NAMES = {
    0: "BENIGN", 1: "DDoS", 2: "DoS", 3: "PortScan", 4: "Bot",
    5: "WebAttack-BruteForce", 6: "WebAttack-SQLInjection",
    7: "WebAttack-XSS", 8: "Infiltration", 9: "Heartbleed",
}

ANOMALY_RULE_ID = "ANOMALY_ISOLATION_FOREST"
SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}

# Short names used inside human-written rules -> actual dataset columns.
TOKEN_ALIASES = {
    "FIN": "FIN Flag Count",
    "SYN": "SYN Flag Count",
    "RST": "RST Flag Count",
    "ACK": "ACK Flag Count",
    "PSH": "PSH Flag Count",
    "URG": "URG Flag Count",
    "ECE": "ECE Flag Count",
    "CWE": "CWE Flag Count",
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Binary IDS metrics: 0 = benign, 1 = any attack (labels 1-9)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_true_bin = (y_true != 0).astype(int)
    y_pred_bin = (y_pred != 0).astype(int)
    tp = int(((y_true_bin == 1) & (y_pred_bin == 1)).sum())
    tn = int(((y_true_bin == 0) & (y_pred_bin == 0)).sum())
    fp = int(((y_true_bin == 0) & (y_pred_bin == 1)).sum())
    fn = int(((y_true_bin == 1) & (y_pred_bin == 0)).sum())
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    fpr = safe_div(fp, fp + tn)
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "precision": precision, "recall": recall, "f1": f1, "fpr": fpr,
    }


# ---------------------------------------------------------------------------
# Rule condition compiler
# ---------------------------------------------------------------------------
_NORM_RE = re.compile(r"[^a-z0-9]+")
_TOKEN_RE = re.compile(r"\s*(\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_]*|[()+\-*/])")
_COMPARISON_RE = re.compile(r"^(.*?)\s*(>=|<=|==|!=|>|<)\s*(.*?)$")
_OPS = {
    ">=": np.greater_equal,
    "<=": np.less_equal,
    "==": np.equal,
    "!=": np.not_equal,
    ">": np.greater,
    "<": np.less,
}


def _normalize(name: str) -> str:
    return _NORM_RE.sub("_", name.lower()).strip("_")


def make_column_resolver(columns: list[str]) -> Callable[[str], str]:
    """Return a resolver mapping rule tokens to real DataFrame column names.

    Supports exact column names, the abbreviated aliases used by the lab's
    rule generator (e.g. ``Fwd_Header_Length``) and tolerant matching for
    names like ``Flow_Bytes_per_s`` -> ``Flow Bytes/s``.
    """
    columns = list(columns)
    norm_cols = {_normalize(c): c for c in columns}
    aliases = {k: v for k, v in TOKEN_ALIASES.items() if v in columns}

    def resolve(token: str) -> str:
        if token in aliases:
            return aliases[token]
        if token in columns:
            return token
        nt = _normalize(token)
        if nt in norm_cols:
            return norm_cols[nt]
        nt2 = nt.replace("_per_", "_")
        if nt2 in norm_cols:
            return norm_cols[nt2]
        for nc, col in norm_cols.items():
            if nc.replace("_per_", "_") == nt2:
                return col
        raise KeyError(
            f"Rule references feature '{token}' which is not available in the "
            f"input data (expected column like '{TOKEN_ALIASES.get(token, token)}')."
        )

    return resolve


def _split_top_level(expr: str, keyword: str) -> list[str]:
    """Split on a logical keyword (AND/OR) only at parenthesis depth 0."""
    kw = keyword.upper()
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and expr[i:i + len(kw)].upper() == kw:
            before_ok = i == 0 or not (expr[i - 1].isalnum() or expr[i - 1] == "_")
            after = i + len(kw)
            after_ok = after >= n or not (expr[after].isalnum() or expr[after] == "_")
            if before_ok and after_ok:
                parts.append(expr[start:i].strip())
                start = after
                i = after
                continue
        i += 1
    parts.append(expr[start:].strip())
    return parts


def _strip_outer_parens(expr: str) -> str:
    expr = expr.strip()
    while expr.startswith("(") and expr.endswith(")"):
        depth = 0
        wraps_all = True
        for i, ch in enumerate(expr):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(expr) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            expr = expr[1:-1].strip()
        else:
            break
    return expr


def _compile_operand(text: str, df: pd.DataFrame,
                     resolve: Callable[[str], str]):
    """Evaluate a small arithmetic expression (+, -, *, /, parentheses).

    Returns either a float (constant) or a float ndarray aligned with ``df``.
    Only numbers, feature identifiers and arithmetic operators are allowed.
    """
    text = text.strip()
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise ValueError(f"Unsupported token in rule operand near: {text[pos:pos + 25]!r}")
        tokens.append(m.group(1))
        pos = m.end()
    if not tokens:
        raise ValueError("Empty rule operand")
    idx = 0

    def peek() -> str | None:
        return tokens[idx] if idx < len(tokens) else None

    def take() -> str:
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def parse_expr():
        val = parse_term()
        while peek() in ("+", "-"):
            op = take()
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term():
        val = parse_factor()
        while peek() in ("*", "/"):
            op = take()
            rhs = parse_factor()
            if op == "*":
                val = val * rhs
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    val = val / rhs
        return val

    def parse_factor():
        tok = peek()
        if tok is None:
            raise ValueError("Unexpected end of rule operand")
        if tok == "(":
            take()
            val = parse_expr()
            if peek() != ")":
                raise ValueError("Unbalanced parentheses in rule operand")
            take()
            return val
        if tok == "-":
            take()
            return -parse_factor()
        if tok == "+":
            take()
            return parse_factor()
        take()
        if re.fullmatch(r"\d+(?:\.\d+)?", tok):
            return float(tok)
        col = resolve(tok)
        return df[col].to_numpy(dtype=np.float64)

    value = parse_expr()
    if idx != len(tokens):
        raise ValueError(f"Unexpected token {tokens[idx]!r} in rule operand: {text!r}")
    return value


def compile_condition(condition: str, columns: list[str]):
    """Compile a rule condition string into ``fn(df) -> bool ndarray``.

    Grammar: comparisons joined by AND / OR, each comparison compares two
    arithmetic operands that may be numbers, feature names or sums such as
    ``(Fwd_Header_Length+Bwd_Header_Length)``. No Python ``eval`` is used.
    """
    resolve = make_column_resolver(columns)

    def compile_expr(expr: str):
        expr = _strip_outer_parens(expr)
        or_parts = _split_top_level(expr, "OR")
        if len(or_parts) > 1:
            fns = [compile_expr(p) for p in or_parts]

            def _or(df: pd.DataFrame) -> np.ndarray:
                return np.logical_or.reduce([f(df) for f in fns])

            return _or
        and_parts = _split_top_level(expr, "AND")
        if len(and_parts) > 1:
            fns = [compile_expr(p) for p in and_parts]

            def _and(df: pd.DataFrame) -> np.ndarray:
                return np.logical_and.reduce([f(df) for f in fns])

            return _and
        m = _COMPARISON_RE.match(expr)
        if not m:
            raise ValueError(f"Unsupported rule condition: {condition!r}")
        left, op, right = m.groups()

        def _compare(df: pd.DataFrame) -> np.ndarray:
            lv = _compile_operand(left, df, resolve)
            rv = _compile_operand(right, df, resolve)
            out = np.asarray(_OPS[op](lv, rv), dtype=bool)
            if out.ndim == 0:
                out = np.full(len(df), bool(out), dtype=bool)
            return out

        return _compare

    return compile_expr(condition)


# ---------------------------------------------------------------------------
# IDS artifacts and detection
# ---------------------------------------------------------------------------
@dataclass
class DetectionRule:
    rule_id: str
    description: str
    severity: str
    condition: str
    validator_metrics: dict | None
    fn: Callable[[pd.DataFrame], np.ndarray]


@dataclass
class ScanResult:
    decisions: pd.DataFrame
    alerts: pd.DataFrame
    summary: dict


class IDS:
    """Loads the trained artifacts and runs anomaly, rule and hybrid detection."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR,
                 rules_path: Path | str = DEFAULT_RULES,
                 features_path: Path | str | None = None):
        self.model_dir = Path(model_dir)
        self.rules_path = Path(rules_path)
        self.scaler = joblib.load(self.model_dir / "scaler.joblib")
        self.model = joblib.load(self.model_dir / "isolation_forest.joblib")
        threshold_info = json.loads((self.model_dir / "threshold.json").read_text())
        self.threshold = float(threshold_info["threshold"])
        self.threshold_info = threshold_info

        n_expected = int(getattr(self.scaler, "n_features_in_", 0))
        if getattr(self.model, "n_features_in_", n_expected) != n_expected:
            raise ValueError("Scaler and Isolation Forest feature counts do not match")

        self.features = self._load_features(features_path)
        if len(self.features) != n_expected:
            raise ValueError(
                f"Feature manifest has {len(self.features)} features but the "
                f"trained model expects {n_expected}"
            )
        self.rules = self._load_rules()

    # -- loading -----------------------------------------------------------
    def _load_features(self, features_path: Path | str | None) -> list[str]:
        manifest = Path(features_path) if features_path else self.model_dir / "features.json"
        if manifest.exists():
            data = json.loads(manifest.read_text())
            features = data["features"] if isinstance(data, dict) else data
            return [str(f) for f in features]
        # Fallback: infer the feature order from the saved benign training split.
        candidate = ROOT / "outputs" / "processed_train_benign.csv"
        if candidate.exists():
            cols = pd.read_csv(candidate, nrows=1).columns.tolist()
            return [c for c in cols if c != "Label"]
        raise FileNotFoundError(
            f"No feature manifest at {manifest} and no processed_train_benign.csv "
            "to infer feature order from. Create models/features.json first."
        )

    def _load_rules(self) -> list[DetectionRule]:
        if not self.rules_path.exists():
            raise FileNotFoundError(f"Rules file not found: {self.rules_path}")
        raw = json.loads(self.rules_path.read_text())
        rules: list[DetectionRule] = []
        for item in raw:
            fn = compile_condition(item["condition"], self.features)
            rules.append(DetectionRule(
                rule_id=str(item.get("id", f"RULE_{len(rules) + 1}")),
                description=str(item.get("description", "")),
                severity=str(item.get("severity", "medium")).lower(),
                condition=str(item["condition"]),
                validator_metrics=item.get("val_metrics"),
                fn=fn,
            ))
        return rules

    # -- validation --------------------------------------------------------
    def validate_features(self, df: pd.DataFrame, require: list[str] | None = None) -> None:
        needed = require if require is not None else self.features
        missing = [c for c in needed if c not in df.columns]
        if missing:
            shown = ", ".join(missing[:10])
            more = f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""
            raise ValueError(
                f"Input is missing {len(missing)} required feature column(s): {shown}{more}. "
                f"The model expects the {len(needed)} numeric flow features used during training."
            )
        bad_types = []
        for col in needed:
            series = df[col]
            if not pd.api.types.is_numeric_dtype(series):
                # Allow numeric strings, reject anything that cannot be converted.
                converted = pd.to_numeric(series, errors="coerce")
                if converted.isna().sum() > series.isna().sum():
                    bad_types.append(col)
        if bad_types:
            raise ValueError(
                "Non-numeric values found in feature column(s): "
                + ", ".join(bad_types[:10])
                + (f" (+{len(bad_types) - 10} more)" if len(bad_types) > 10 else "")
            )

    def _feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        self.validate_features(df)
        X = df[self.features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        bad = ~np.isfinite(X)
        if bad.any():
            bad_cols = [self.features[j] for j in np.where(bad.any(axis=0))[0]]
            raise ValueError(
                "Missing, infinite or non-numeric values in feature column(s): "
                + ", ".join(bad_cols[:10])
                + (f" (+{len(bad_cols) - 10} more)" if len(bad_cols) > 10 else "")
                + ". Clean the input flows before scanning."
            )
        return X

    # -- anomaly-based IDS -------------------------------------------------
    def anomaly_scores(self, df: pd.DataFrame) -> np.ndarray:
        X = self._feature_matrix(df)
        Z = self.scaler.transform(X)
        return -self.model.score_samples(Z)

    # -- rule-based IDS ----------------------------------------------------
    def rule_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Boolean matrix (n_flows, n_rules) of triggered rules."""
        if not self.rules:
            return np.zeros((len(df), 0), dtype=bool)
        self.validate_features(df, require=self._rule_required_features())
        cols = np.column_stack([rule.fn(df) for rule in self.rules])
        return cols.astype(bool)

    def _rule_required_features(self) -> list[str]:
        """Features referenced by the loaded rule conditions."""
        resolve = make_column_resolver(self.features)
        needed: list[str] = []
        for rule in self.rules:
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", rule.condition):
                if token.upper() in ("AND", "OR"):
                    continue
                try:
                    col = resolve(token)
                except KeyError:
                    continue
                if col not in needed:
                    needed.append(col)
        return needed

    # -- shared helpers ----------------------------------------------------
    @staticmethod
    def _identify(df: pd.DataFrame, provenance: pd.DataFrame | None,
                  source_column: str | None,
                  timestamp_column: str | None) -> tuple[list[str], list[str], list[str]]:
        n = len(df)
        if provenance is not None:
            if len(provenance) != n:
                raise ValueError(
                    f"Provenance has {len(provenance)} rows but input has {n} rows"
                )
            if {"source_file", "source_line"}.issubset(provenance.columns):
                flow_ids = [
                    f"{sf}:{int(sl)}"
                    for sf, sl in zip(provenance["source_file"], provenance["source_line"])
                ]
            elif "flow_id" in provenance.columns:
                flow_ids = provenance["flow_id"].astype(str).tolist()
            else:
                raise ValueError(
                    "Provenance must contain either 'source_file' + 'source_line' "
                    "or a 'flow_id' column"
                )
            sources = list(flow_ids)
        elif source_column:
            if source_column not in df.columns:
                raise ValueError(f"Source column '{source_column}' not found in input")
            sources = df[source_column].astype(str).tolist()
            flow_ids = list(sources)
        else:
            flow_ids = [f"row:{i + 1}" for i in range(n)]
            sources = list(flow_ids)

        if timestamp_column:
            if timestamp_column not in df.columns:
                raise ValueError(
                    f"Timestamp column '{timestamp_column}' not found in input"
                )
            timestamps = df[timestamp_column].astype(str).tolist()
        else:
            timestamps = ["unavailable in dataset"] * n
        return flow_ids, sources, timestamps

    # -- analysis ----------------------------------------------------------
    def analyze(self, df: pd.DataFrame, provenance: pd.DataFrame | None = None,
                source_column: str | None = None,
                timestamp_column: str | None = None) -> pd.DataFrame:
        """Score every flow with both layers and return per-flow decisions."""
        if len(df) == 0:
            raise ValueError("Input contains zero flows")
        scores = self.anomaly_scores(df)
        anomaly_flag = scores >= self.threshold
        matrix = self.rule_matrix(df)
        rule_flag = matrix.any(axis=1) if matrix.shape[1] else np.zeros(len(df), dtype=bool)
        flow_ids, sources, timestamps = self._identify(
            df, provenance, source_column, timestamp_column
        )

        n = len(df)
        triggered_rules: list[str] = []
        rule_severity: list[str] = []
        for i in range(n):
            hits = [r for j, r in enumerate(self.rules) if matrix[i, j]]
            triggered_rules.append(";".join(r.rule_id for r in hits) if hits else "none")
            if hits:
                rule_severity.append(
                    max((r.severity for r in hits), key=lambda s: SEVERITY_RANK.get(s, 0))
                )
            else:
                rule_severity.append("none")

        severity = []
        evidence = []
        for i in range(n):
            a, r = bool(anomaly_flag[i]), bool(rule_flag[i])
            if a and r:
                severity.append("high")
                evidence.append("anomaly+rule")
            elif r:
                severity.append(rule_severity[i])
                evidence.append("rule")
            elif a:
                severity.append("medium")
                evidence.append("anomaly")
            else:
                severity.append("none")
                evidence.append("none")

        decisions = pd.DataFrame({
            "flow_id": flow_ids,
            "source": sources,
            "timestamp": timestamps,
            "anomaly_score": scores.astype(float),
            "anomaly_threshold": self.threshold,
            "anomaly_flag": anomaly_flag.astype(bool),
            "rule_flag": rule_flag.astype(bool),
            "triggered_rules": triggered_rules,
            "rule_severity": rule_severity,
            "detected_by": evidence,
            "severity": severity,
            "verdict": np.where(anomaly_flag | rule_flag, "suspicious", "normal"),
        })
        for j, rule in enumerate(self.rules):
            decisions[f"flag_{rule.rule_id}"] = matrix[:, j].astype(bool)
        if "Label" in df.columns:
            labels = pd.to_numeric(df["Label"], errors="coerce").fillna(-1).astype(int).to_numpy()
            decisions["true_label"] = labels
            decisions["true_label_name"] = [
                LABEL_NAMES.get(int(lab), f"UNKNOWN({lab})") for lab in labels
            ]
        return decisions

    def build_alerts(self, decisions: pd.DataFrame, mode: str = "hybrid") -> pd.DataFrame:
        """Convert per-flow decisions into alert rows (one per flow/trigger)."""
        if mode not in ("hybrid", "anomaly", "rule"):
            raise ValueError(f"Unsupported mode: {mode}")

        n = len(decisions)
        anomaly_flag = decisions["anomaly_flag"].to_numpy(dtype=bool)
        rule_flag = decisions["rule_flag"].to_numpy(dtype=bool)
        scores = decisions["anomaly_score"].to_numpy(dtype=float)
        flow_ids = decisions["flow_id"].to_numpy()
        sources = decisions["source"].to_numpy()
        timestamps = decisions["timestamp"].to_numpy()
        has_label = "true_label_name" in decisions.columns
        labels = decisions["true_label_name"].to_numpy() if has_label else None
        rule_cols = [f"flag_{r.rule_id}" for r in self.rules]
        matrix = decisions[rule_cols].to_numpy(dtype=bool) if rule_cols else np.zeros((n, 0), dtype=bool)

        rows: list[dict[str, Any]] = []
        if mode in ("hybrid", "anomaly"):
            for i in np.where(anomaly_flag)[0]:
                corroborated = bool(rule_flag[i]) and mode == "hybrid"
                rows.append({
                    "flow_id": flow_ids[i],
                    "source": sources[i],
                    "timestamp": timestamps[i],
                    "detected_by": "anomaly",
                    "triggered_rule": ANOMALY_RULE_ID,
                    "description": (
                        f"Isolation Forest anomaly score {scores[i]:.6f} >= "
                        f"threshold {self.threshold:.6f}"
                    ),
                    "severity": "high" if corroborated else "medium",
                    "anomaly_score": float(scores[i]),
                    "anomaly_threshold": self.threshold,
                    "corroborated_by_rule": corroborated,
                    "corroborated_by_anomaly": bool(rule_flag[i]) if mode == "hybrid" else False,
                    "true_label": labels[i] if has_label else "",
                })
        if mode in ("hybrid", "rule"):
            for j, rule in enumerate(self.rules):
                for i in np.where(matrix[:, j])[0]:
                    rows.append({
                        "flow_id": flow_ids[i],
                        "source": sources[i],
                        "timestamp": timestamps[i],
                        "detected_by": "rule",
                        "triggered_rule": rule.rule_id,
                        "description": rule.description,
                        "severity": rule.severity,
                        "anomaly_score": float(scores[i]),
                        "anomaly_threshold": self.threshold,
                        "corroborated_by_rule": False,
                        "corroborated_by_anomaly": bool(anomaly_flag[i]) if mode == "hybrid" else False,
                        "true_label": labels[i] if has_label else "",
                    })

        cols = [
            "flow_id", "source", "timestamp", "detected_by", "triggered_rule",
            "description", "severity", "anomaly_score", "anomaly_threshold",
            "corroborated_by_rule", "corroborated_by_anomaly", "true_label",
        ]
        alerts = pd.DataFrame(rows, columns=cols)
        if len(alerts):
            alerts.insert(0, "alert_id", [f"A{i:07d}" for i in range(1, len(alerts) + 1)])
            alerts = alerts.sort_values(
                ["flow_id", "detected_by", "triggered_rule"], kind="stable"
            ).reset_index(drop=True)
            alerts["alert_id"] = [f"A{i:07d}" for i in range(1, len(alerts) + 1)]
        return alerts

    def scan(self, df: pd.DataFrame, mode: str = "hybrid",
             provenance: pd.DataFrame | None = None,
             source_column: str | None = None,
             timestamp_column: str | None = None) -> ScanResult:
        decisions = self.analyze(df, provenance, source_column, timestamp_column)
        anomaly_flag = decisions["anomaly_flag"].to_numpy(dtype=bool)
        rule_flag = decisions["rule_flag"].to_numpy(dtype=bool)
        if mode == "anomaly":
            selected = anomaly_flag
            decisions["detected_by"] = np.where(anomaly_flag, "anomaly", "none")
            decisions["severity"] = np.where(anomaly_flag, "medium", "none")
        elif mode == "rule":
            selected = rule_flag
            decisions["detected_by"] = np.where(rule_flag, "rule", "none")
            decisions["severity"] = np.where(
                rule_flag, decisions["rule_severity"].to_numpy(), "none"
            )
        else:
            selected = anomaly_flag | rule_flag
        decisions["verdict"] = np.where(selected, "suspicious", "normal")

        alerts = self.build_alerts(decisions, mode=mode)
        n = len(decisions)
        summary = {
            "mode": mode,
            "input_rows": int(n),
            "anomaly_threshold": self.threshold,
            "anomaly_flagged": int(anomaly_flag.sum()),
            "rule_flagged": int(rule_flag.sum()),
            "flagged": int(selected.sum()),
            "flagged_rate": safe_div(int(selected.sum()), n),
            "anomaly_only": int((anomaly_flag & ~rule_flag).sum()),
            "rule_only": int((~anomaly_flag & rule_flag).sum()),
            "both_layers": int((anomaly_flag & rule_flag).sum()),
            "alerts": int(len(alerts)),
            "alerts_by_trigger": {
                str(k): int(v)
                for k, v in alerts["triggered_rule"].value_counts().sort_index().items()
            },
            "severity_counts": {
                str(k): int(v)
                for k, v in decisions["severity"].value_counts().sort_index().items()
            },
            "top_suspicious_flows": [
                {
                    "flow_id": str(r.flow_id),
                    "source": str(r.source),
                    "anomaly_score": float(r.anomaly_score),
                    "triggered_rules": str(r.triggered_rules),
                    "detected_by": str(r.detected_by),
                    "severity": str(r.severity),
                }
                for r in decisions[selected]
                .sort_values("anomaly_score", ascending=False)
                .head(10)
                .itertuples(index=False)
            ] if selected.any() else [],
        }
        return ScanResult(decisions=decisions, alerts=alerts, summary=summary)

    # -- reporting helpers -------------------------------------------------
    def describe(self) -> dict:
        return {
            "model_dir": str(self.model_dir),
            "rules_path": str(self.rules_path),
            "anomaly_model": type(self.model).__name__,
            "scaler": type(self.scaler).__name__,
            "feature_count": len(self.features),
            "threshold": self.threshold,
            "threshold_selection": self.threshold_info.get("selection", ""),
            "score_definition": self.threshold_info.get("score_definition", ""),
            "n_estimators": getattr(self.model, "n_estimators", None),
            "rules": [
                {
                    "id": r.rule_id,
                    "severity": r.severity,
                    "description": r.description,
                    "condition": r.condition,
                }
                for r in self.rules
            ],
        }


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------
def _read_provenance(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Provenance file not found: {p}")
    return pd.read_csv(p)


def _load_input(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input CSV not found: {p}")
    return pd.read_csv(p)


def cmd_info(args: argparse.Namespace) -> int:
    ids = IDS(args.model_dir, args.rules)
    print(json.dumps(ids.describe(), indent=2))
    return 0


def cmd_rules(args: argparse.Namespace) -> int:
    ids = IDS(args.model_dir, args.rules)
    for i, rule in enumerate(ids.rules, 1):
        m = rule.validator_metrics or {}
        print(f"[{i}] {rule.rule_id}  (severity: {rule.severity})")
        print(f"    {rule.description}")
        print(f"    condition: {rule.condition}")
        if m:
            print(
                f"    validation: precision={m.get('precision', 0):.4f} "
                f"recall={m.get('recall', 0):.4f} f1={m.get('f1', 0):.4f} "
                f"fpr={m.get('fpr', 0):.4f}"
            )
        print()
    if not ids.rules:
        print("No rules loaded.")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    ids = IDS(args.model_dir, args.rules)
    df = _load_input(args.input)
    provenance = _read_provenance(args.provenance)
    result = ids.scan(
        df,
        mode=args.mode,
        provenance=provenance,
        source_column=args.source_column,
        timestamp_column=args.timestamp_column,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alerts_path = out_dir / "alerts.csv"
    decisions_path = out_dir / "flow_decisions.csv"
    summary_path = out_dir / "summary.json"
    result.alerts.to_csv(alerts_path, index=False)
    result.decisions.to_csv(decisions_path, index=False)
    summary = dict(result.summary)
    summary["input"] = str(Path(args.input).resolve())
    summary["outputs"] = {
        "alerts": str(alerts_path.resolve()),
        "flow_decisions": str(decisions_path.resolve()),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"IDS scan complete (mode={args.mode})")
    print(f"  input rows          : {summary['input_rows']:,}")
    print(f"  anomaly flagged     : {summary['anomaly_flagged']:,}")
    print(f"  rule flagged        : {summary['rule_flagged']:,}")
    print(f"  suspicious (selected): {summary['flagged']:,} "
          f"({summary['flagged_rate'] * 100:.2f}%)")
    print(f"  alerts              : {summary['alerts']:,}")
    print(f"  alerts saved        : {alerts_path}")
    print(f"  decisions saved     : {decisions_path}")
    print(f"  summary saved       : {summary_path}")
    return 0


def _confusion_figure(ids: IDS, systems: list[tuple[str, dict]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(systems), figsize=(5 * len(systems), 4.2))
    if len(systems) == 1:
        axes = [axes]
    for ax, (title, m) in zip(axes, systems):
        cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Normal", "Suspicious"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Normal", "Attack"])
        ax.set_title(title)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center")
    fig.suptitle("IDS confusion matrices - held-out test set")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _metrics_figure(systems: list[tuple[str, dict]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["Precision", "Recall", "F1", "FPR"]
    keys = ["precision", "recall", "f1", "fpr"]
    x = np.arange(len(names))
    width = 0.8 / max(1, len(systems))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, (title, m) in enumerate(systems):
        vals = [m[key] for key in keys]
        ax.bar(x + (k - (len(systems) - 1) / 2) * width, vals, width, label=title)
        for xi, v in zip(x + (k - (len(systems) - 1) / 2) * width, vals):
            ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Anomaly-based vs rule-based vs hybrid IDS - held-out test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cmd_evaluate(args: argparse.Namespace) -> int:
    ids = IDS(args.model_dir, args.rules)
    df = _load_input(args.input)
    if args.label_column not in df.columns:
        raise ValueError(f"Label column '{args.label_column}' not found in {args.input}")
    provenance = None if args.no_provenance else _read_provenance(args.provenance)

    y = pd.to_numeric(df[args.label_column], errors="raise").astype(int).to_numpy()
    decisions = ids.analyze(df, provenance=provenance)
    anomaly_pred = decisions["anomaly_flag"].to_numpy(dtype=int)
    rule_pred = decisions["rule_flag"].to_numpy(dtype=int)
    hybrid_pred = (decisions["anomaly_flag"] | decisions["rule_flag"]).to_numpy(dtype=int)

    m_anomaly = binary_metrics(y, anomaly_pred)
    m_rule = binary_metrics(y, rule_pred)
    m_hybrid = binary_metrics(y, hybrid_pred)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    alerts = ids.build_alerts(decisions, mode="hybrid")
    alerts_path = out_dir / "ids_alerts_test.csv"
    decisions_path = out_dir / "ids_flow_decisions_test.csv"
    alerts.to_csv(alerts_path, index=False)
    decisions.to_csv(decisions_path, index=False)

    # Per-rule activity on the test set.
    rule_rows = []
    for rule in ids.rules:
        hits = decisions[f"flag_{rule.rule_id}"].to_numpy(dtype=bool)
        rule_rows.append({
            "rule_id": rule.rule_id,
            "severity": rule.severity,
            "condition": rule.condition,
            "description": rule.description,
            "triggered": int(hits.sum()),
            "true_attacks": int((hits & (y != 0)).sum()),
            "false_positives": int((hits & (y == 0)).sum()),
            "precision": safe_div(int((hits & (y != 0)).sum()), int(hits.sum())),
            "recall": safe_div(int((hits & (y != 0)).sum()), int((y != 0).sum())),
        })

    # Compare with the saved metrics from run_ids_lab.py to prove the engine
    # applies the trained artifacts exactly as during training/evaluation.
    consistency: dict[str, Any] = {"checked_against": str(Path(args.results))}
    saved_ok = True
    if Path(args.results).exists():
        saved = json.loads(Path(args.results).read_text())
        checks = {
            "anomaly_test": (saved.get("anomaly_based", {}).get("test"), m_anomaly),
            "rule_test": (saved.get("rule_based", {}).get("test"), m_rule),
        }
        for name, (expected, actual) in checks.items():
            if not expected:
                continue
            diffs = {
                k: abs(float(expected[k]) - float(actual[k]))
                for k in ("TN", "FP", "FN", "TP", "precision", "recall", "f1", "fpr")
            }
            max_diff = max(diffs.values())
            consistency[name] = {"max_abs_diff": max_diff, "matches": max_diff < 1e-9}
            saved_ok = saved_ok and max_diff < 1e-9
    consistency["all_match"] = bool(saved_ok)

    # Per-class detection rate on test for each layer.
    per_class = []
    for lab, name in LABEL_NAMES.items():
        mask = y == lab
        if not mask.any():
            continue
        per_class.append({
            "label": lab, "class": name, "support": int(mask.sum()),
            "anomaly_detected": int((anomaly_pred.astype(bool) & mask).sum()),
            "rule_detected": int((rule_pred.astype(bool) & mask).sum()),
            "hybrid_detected": int((hybrid_pred.astype(bool) & mask).sum()),
            "anomaly_rate": safe_div(int((anomaly_pred.astype(bool) & mask).sum()), int(mask.sum())),
            "rule_rate": safe_div(int((rule_pred.astype(bool) & mask).sum()), int(mask.sum())),
            "hybrid_rate": safe_div(int((hybrid_pred.astype(bool) & mask).sum()), int(mask.sum())),
        })

    results = {
        "engine": "ids_engine.py (trained artifacts loaded, no retraining)",
        "input": str(Path(args.input).resolve()),
        "anomaly_threshold": ids.threshold,
        "rows": int(len(df)),
        "attack_rows": int((y != 0).sum()),
        "benign_rows": int((y == 0).sum()),
        "anomaly_based": m_anomaly,
        "rule_based": m_rule,
        "hybrid": m_hybrid,
        "hybrid_counts": {
            "anomaly_only": int((anomaly_pred.astype(bool) & ~rule_pred.astype(bool)).sum()),
            "rule_only": int((~anomaly_pred.astype(bool) & rule_pred.astype(bool)).sum()),
            "both_layers": int((anomaly_pred.astype(bool) & rule_pred.astype(bool)).sum()),
        },
        "rules": rule_rows,
        "per_class": per_class,
        "consistency_with_saved_results": consistency,
        "outputs": {
            "alerts": str(alerts_path.resolve()),
            "flow_decisions": str(decisions_path.resolve()),
        },
    }
    results_path = out_dir / "ids_engine_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    _confusion_figure(ids, [
        ("Anomaly-based (Isolation Forest)", m_anomaly),
        ("Rule-based engine", m_rule),
        ("Hybrid (anomaly OR rule)", m_hybrid),
    ], out_dir / "ids_engine_confusion_matrices_test.png")
    _metrics_figure([
        ("Anomaly-based", m_anomaly),
        ("Rule-based", m_rule),
        ("Hybrid", m_hybrid),
    ], out_dir / "ids_engine_metrics_test.png")

    # Markdown summary.
    def row(name: str, m: dict) -> str:
        return (f"| {name} | {m['TN']:,} | {m['FP']:,} | {m['FN']:,} | {m['TP']:,} | "
                f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['fpr']:.4f} |")

    lines = [
        "# IDS Engine - Evaluation on Held-out Test Set\n\n",
        "The trained Isolation Forest, RobustScaler, validation threshold and derived rules ",
        "were loaded from disk (`models/`, `outputs/rules.json`) - no retraining was performed.\n\n",
        "## Metrics\n\n",
        "| System | TN | FP | FN | TP | Precision | Recall | F1 | FPR |\n",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
        row("Anomaly-based (Isolation Forest)", m_anomaly), "\n",
        row("Rule-based engine", m_rule), "\n",
        row("Hybrid (anomaly OR rule)", m_hybrid), "\n\n",
        f"Anomaly threshold: `{ids.threshold:.6f}`. Rows: {len(df):,} "
        f"({int((y == 0).sum()):,} benign, {int((y != 0).sum()):,} attack).\n\n",
        "## Hybrid overlap\n\n",
        f"- Anomaly only: {results['hybrid_counts']['anomaly_only']:,}\n",
        f"- Rule only: {results['hybrid_counts']['rule_only']:,}\n",
        f"- Both layers agree (suspicious): {results['hybrid_counts']['both_layers']:,}\n\n",
        "## Rule activity on test set\n\n",
        "| Rule | Severity | Triggered | True attacks | False positives | Precision | Recall |\n",
        "|---|---|---:|---:|---:|---:|---:|\n",
    ]
    for r in rule_rows:
        lines.append(
            f"| {r['rule_id']} | {r['severity']} | {r['triggered']:,} | {r['true_attacks']:,} | "
            f"{r['false_positives']:,} | {r['precision']:.4f} | {r['recall']:.4f} |\n"
        )
    lines += [
        "\n## Consistency with saved lab results\n\n",
        f"- Anomaly test matches `results.json`: {consistency.get('anomaly_test', {}).get('matches')}\n",
        f"- Rule test matches `results.json`: {consistency.get('rule_test', {}).get('matches')}\n",
        f"- All saved metrics reproduced exactly: {consistency['all_match']}\n\n",
        "## Outputs\n\n",
        f"- `{alerts_path.name}` - alerts from both layers and hybrid (one row per flow/trigger).\n",
        f"- `{decisions_path.name}` - per-flow decisions with scores, flags, evidence and severity.\n",
        "- `ids_engine_confusion_matrices_test.png`, `ids_engine_metrics_test.png` - charts.\n",
        "- `ids_engine_results.json` - full metrics and per-class breakdown.\n",
    ]
    (out_dir / "ids_engine_results.md").write_text("".join(lines), encoding="utf-8")

    print("IDS evaluation complete (held-out test set)")
    print(f"  rows: {len(df):,} | threshold: {ids.threshold:.6f}")
    for title, m in [("Anomaly-based", m_anomaly), ("Rule-based", m_rule), ("Hybrid", m_hybrid)]:
        print(f"  {title:<14} Precision={m['precision']:.4f} Recall={m['recall']:.4f} "
              f"F1={m['f1']:.4f} FPR={m['fpr']:.4f} "
              f"(TN={m['TN']:,} FP={m['FP']:,} FN={m['FN']:,} TP={m['TP']:,})")
    print(f"  alerts exported : {alerts_path} ({len(alerts):,} alerts)")
    print(f"  results json    : {results_path}")
    if Path(args.results).exists():
        print(f"  reproduces saved results.json exactly: {consistency['all_match']}")
        if not consistency["all_match"]:
            print("  WARNING: engine metrics differ from outputs/results.json", file=sys.stderr)
            return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Anomaly-based + rule-based IDS using the lab's trained models."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR),
                       help="Directory with scaler.joblib, isolation_forest.joblib, threshold.json")
        p.add_argument("--rules", default=str(DEFAULT_RULES),
                       help="Path to rules.json derived in Part II")

    p_info = sub.add_parser("info", help="Show loaded model, threshold and rules")
    add_common(p_info)
    p_info.set_defaults(func=cmd_info)

    p_rules = sub.add_parser("rules", help="List the interpretable rules")
    add_common(p_rules)
    p_rules.set_defaults(func=cmd_rules)

    p_scan = sub.add_parser("scan", help="Score a flow CSV and emit alerts")
    add_common(p_scan)
    p_scan.add_argument("--input", required=True, help="CSV with the 77 flow features (Label optional)")
    p_scan.add_argument("--output-dir", default=str(DEFAULT_SCAN_OUT), help="Where to write alerts/decisions/summary")
    p_scan.add_argument("--mode", choices=["hybrid", "anomaly", "rule"], default="hybrid",
                        help="Which detection layer decides suspicious flows (default: hybrid)")
    p_scan.add_argument("--provenance", default=None,
                        help="Optional provenance CSV (source_file, source_line) aligned row-by-row with input")
    p_scan.add_argument("--source-column", default=None,
                        help="Optional input column to use as alert source when no provenance is given")
    p_scan.add_argument("--timestamp-column", default=None,
                        help="Optional input column with flow timestamps")
    p_scan.set_defaults(func=cmd_scan)

    p_eval = sub.add_parser("evaluate", help="Evaluate both layers (and hybrid) on the held-out test set")
    add_common(p_eval)
    p_eval.add_argument("--input", default=str(DEFAULT_EVAL_INPUT),
                        help="Labeled CSV, default outputs/processed_test.csv")
    p_eval.add_argument("--output-dir", default=str(DEFAULT_EVAL_OUT))
    p_eval.add_argument("--label-column", default="Label")
    p_eval.add_argument("--provenance", default=str(DEFAULT_PROVENANCE),
                        help="Provenance CSV aligned with the test rows")
    p_eval.add_argument("--no-provenance", action="store_true",
                        help="Ignore provenance and use row:N identifiers")
    p_eval.add_argument("--results", default=str(DEFAULT_RESULTS),
                        help="Saved results.json to verify the engine reproduces")
    p_eval.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
