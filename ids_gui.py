#!/usr/bin/env python3
"""Desktop GUI for the Anomaly-Based + Rule-Based IDS engine.

Run:
    python ids_gui.py

The GUI loads the trained artifacts through ``ids_engine.IDS`` (no retraining):
  * Scan & Detect       - pick a flow CSV, choose Hybrid/Anomaly/Rule, run the IDS.
  * Alerts & Decisions  - browse, filter, inspect and export alerts / per-flow results.
  * Detection Rules     - view the rules in outputs/rules.json with validation metrics.
  * Evaluation          - run/load the held-out test evaluation with charts and tables.
  * Model Info          - trained artifacts, threshold, feature list and file sizes.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

import ids_engine
from ids_engine import DEFAULT_EVAL_OUT, IDS, ROOT

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
BG = "#f1f5f9"
CARD = "#ffffff"
BORDER = "#dbe3ee"
SIDEBAR = "#0f172a"
SIDEBAR_HOVER = "#1e293b"
SIDEBAR_TEXT = "#cbd5e1"
ACCENT = "#2563eb"
ACCENT_DARK = "#1d4ed8"
TEXT = "#0f172a"
MUTED = "#64748b"
GREEN = "#16a34a"
RED = "#dc2626"
AMBER = "#d97706"
PURPLE = "#7c3aed"

FONT = "Segoe UI"
F_BODY = (FONT, 10)
F_SMALL = (FONT, 9)
F_TINY = (FONT, 8)
F_BOLD = (FONT, 10, "bold")
F_H1 = (FONT, 20, "bold")
F_VALUE = (FONT, 20, "bold")

try:
    _RESAMPLE = Image.Resampling.LANCZOS
except AttributeError:  # older Pillow
    _RESAMPLE = Image.LANCZOS

DEFAULT_SCAN_OUT = ROOT / "outputs" / "gui_scan"


# ---------------------------------------------------------------------------
# Embedded resizeable image panel (for matplotlib PNG charts)
# ---------------------------------------------------------------------------
class ImagePanel(tk.Frame):
    def __init__(self, parent, height=240, bg=CARD):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, height=height)
        self.canvas.pack(fill="both", expand=True)
        self._pil = None
        self._photo = None
        self._path: Path | None = None
        self.canvas.bind("<Configure>", lambda _e: self._render())

    def set_image(self, path: Path | str | None) -> None:
        self._path = Path(path) if path else None
        self._pil = None
        if self._path and self._path.exists():
            try:
                self._pil = Image.open(self._path).convert("RGB")
            except Exception:
                self._pil = None
        self._render()

    def _render(self) -> None:
        self.canvas.delete("all")
        if self._pil is None:
            w = max(self.canvas.winfo_width(), 200)
            h = max(self.canvas.winfo_height(), 120)
            self.canvas.create_text(
                w // 2, h // 2, text="No chart available yet — run the evaluation.",
                fill=MUTED, font=F_SMALL,
            )
            return
        w = max(self.canvas.winfo_width() - 10, 120)
        h = max(self.canvas.winfo_height() - 10, 80)
        scale = min(w / self._pil.width, h / self._pil.height)
        size = (max(1, int(self._pil.width * scale)), max(1, int(self._pil.height * scale)))
        self._photo = ImageTk.PhotoImage(self._pil.resize(size, _RESAMPLE))
        self.canvas.create_image(
            self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2,
            image=self._photo, anchor="center",
        )


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
class IDSGui(tk.Tk):
    ALERT_COLS = (
        "alert_id", "flow_id", "source", "timestamp", "detected_by",
        "triggered_rule", "severity", "anomaly_score", "true_label",
    )
    ALERT_HEADINGS = {
        "alert_id": "Alert ID", "flow_id": "Flow ID", "source": "Source",
        "timestamp": "Timestamp", "detected_by": "Detected by",
        "triggered_rule": "Triggered rule", "severity": "Severity",
        "anomaly_score": "Score", "true_label": "True label",
    }
    ALERT_WIDTHS = {
        "alert_id": 62, "flow_id": 104, "source": 88, "timestamp": 118,
        "detected_by": 86, "triggered_rule": 196, "severity": 64,
        "anomaly_score": 78, "true_label": 86,
    }
    DECISION_COLS = (
        "flow_id", "source", "anomaly_score", "anomaly_flag", "rule_flag",
        "triggered_rules", "detected_by", "severity", "verdict", "true_label_name",
    )
    DECISION_HEADINGS = {
        "flow_id": "Flow ID", "source": "Source", "anomaly_score": "Score",
        "anomaly_flag": "Anomaly", "rule_flag": "Rule",
        "triggered_rules": "Triggered rules", "detected_by": "Detected by",
        "severity": "Severity", "verdict": "Verdict", "true_label_name": "True label",
    }
    DECISION_WIDTHS = {
        "flow_id": 92, "source": 72, "anomaly_score": 78, "anomaly_flag": 76,
        "rule_flag": 56, "triggered_rules": 195, "detected_by": 86,
        "severity": 64, "verdict": 70, "true_label_name": 90,
    }
    DISPLAY_LIMIT = 2000

    def __init__(self):
        super().__init__()
        self.engine: IDS | None = None
        self.engine_error: str | None = None
        self._features: list[str] = self._read_feature_manifest()
        self.scan_result = None
        self.scan_out_dir: Path | None = None
        self.scan_summary: dict | None = None
        self.alerts_df: pd.DataFrame | None = None
        self.decisions_df: pd.DataFrame | None = None
        self._filtered_alerts: pd.DataFrame | None = None
        self._filtered_decisions: pd.DataFrame | None = None
        self._alert_row_map: dict[str, dict] = {}
        self._decision_row_map: dict[str, dict] = {}
        self._rules_raw: list[dict] = []
        self.eval_results: dict | None = None

        self._queue: queue.Queue = queue.Queue()
        self._busy = False
        self._pages: dict[str, tk.Frame] = {}
        self._nav: dict[str, tk.Button] = {}
        self._active_page = ""
        self._inspect_job = None
        self._alert_job = None
        self._decision_job = None
        self.model_vars: dict[str, tk.StringVar] = {}

        self.title("IDS Console — Anomaly-Based & Rule-Based Intrusion Detection")
        self.configure(bg=BG)
        self._size_window()
        self._setup_style()
        self._build_layout()

        self._load_engine()
        self._populate_rules_page()
        self._show_page("scan")
        self._load_existing_scan()
        self._load_existing_eval()
        self.after(100, self._poll_queue)

    # -- window / style ----------------------------------------------------
    def _size_window(self) -> None:
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1360, max(1000, sw - 60)), min(880, max(680, sh - 90))
        x, y = (sw - w) // 2, max(0, (sh - h) // 2 - 20)
        self.geometry(f"{w}x{h}+{x}+{y}")
        self.minsize(min(1120, w), min(700, h))

    def _setup_style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", font=F_BODY)
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT, font=F_BODY)
        style.configure("H1.TLabel", background=BG, foreground=TEXT, font=F_H1)
        style.configure("Sub.TLabel", background=BG, foreground=MUTED, font=F_BODY)
        style.configure("Card.TLabel", background=CARD, foreground=TEXT, font=F_BODY)
        style.configure("CardTitle.TLabel", background=CARD, foreground=TEXT, font=F_BOLD)
        style.configure("CardMuted.TLabel", background=CARD, foreground=MUTED, font=F_SMALL)
        style.configure("Card.TRadiobutton", background=CARD, foreground=TEXT, font=F_BODY)
        style.map("Card.TRadiobutton", background=[("active", CARD)], foreground=[("active", ACCENT_DARK)])
        style.configure("Accent.TButton", background=ACCENT, foreground="white",
                        font=(FONT, 10, "bold"), padding=(16, 8), borderwidth=0)
        style.map("Accent.TButton",
                  background=[("disabled", "#93c5fd"), ("pressed", ACCENT_DARK), ("active", "#1e40af")],
                  foreground=[("disabled", "white")])
        style.configure("Secondary.TButton", background="#e2e8f0", foreground=TEXT,
                        font=F_SMALL, padding=(12, 7), borderwidth=0)
        style.map("Secondary.TButton", background=[("active", "#cbd5e1")])
        style.configure("Card.TButton", background="#eef2f7", foreground=TEXT,
                        font=F_SMALL, padding=(10, 5), borderwidth=0)
        style.map("Card.TButton", background=[("active", "#dbe3ee"), ("disabled", "#f1f5f9")])
        style.configure("CardGhost.TButton", background=CARD, foreground=ACCENT,
                        font=F_SMALL, padding=(6, 4), borderwidth=0)
        style.map("CardGhost.TButton", background=[("active", "#eff6ff"), ("disabled", CARD)],
                  foreground=[("disabled", "#94a3b8")])
        style.configure("Treeview", background="white", fieldbackground="white", foreground=TEXT,
                        rowheight=28, font=F_SMALL, borderwidth=0)
        style.configure("Treeview.Heading", background="#e2e8f0", foreground="#334155",
                        font=(FONT, 9, "bold"), relief="flat", padding=(6, 6))
        style.map("Treeview.Heading", background=[("active", "#cbd5e1")])
        style.map("Treeview", background=[("selected", "#dbeafe")], foreground=[("selected", TEXT)])
        style.configure("TEntry", fieldbackground="white", foreground=TEXT, padding=5)
        style.configure("Card.TEntry", fieldbackground="white", foreground=TEXT, padding=5)
        style.configure("TCombobox", fieldbackground="white", foreground=TEXT, padding=3)
        style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure("TNotebook.Tab", font=(FONT, 9, "bold"), padding=(14, 8),
                        background="#e2e8f0", foreground="#475569")
        style.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", ACCENT)])
        style.configure("Horizontal.TProgressbar", troughcolor="#e2e8f0", background=ACCENT, thickness=6)
        style.configure("Vertical.TScrollbar", background="#cbd5e1", troughcolor=CARD, borderwidth=0, arrowsize=12)
        style.configure("Horizontal.TScrollbar", background="#cbd5e1", troughcolor=CARD, borderwidth=0, arrowsize=12)

    @staticmethod
    def _read_feature_manifest() -> list[str]:
        p = ROOT / "models" / "features.json"
        try:
            data = json.loads(p.read_text())
            feats = data["features"] if isinstance(data, dict) else data
            return [str(f) for f in feats]
        except Exception:
            return []

    # -- layout ------------------------------------------------------------
    def _build_layout(self) -> None:
        sidebar = tk.Frame(self, bg=SIDEBAR, width=236)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="IDS Console", bg=SIDEBAR, fg="white",
                 font=(FONT, 17, "bold"), anchor="w", padx=22).pack(fill="x", pady=(26, 0))
        tk.Label(sidebar, text="Anomaly + Rule-Based IDS", bg=SIDEBAR, fg="#94a3b8",
                 font=F_SMALL, anchor="w", padx=22).pack(fill="x", pady=(2, 22))
        tk.Frame(sidebar, bg="#1e293b", height=1).pack(fill="x", padx=18, pady=(0, 14))

        nav_items = [
            ("scan", "Scan & Detect"),
            ("results", "Alerts & Decisions"),
            ("rules", "Detection Rules"),
            ("eval", "Evaluation"),
            ("model", "Model Info"),
        ]
        for key, label in nav_items:
            btn = tk.Button(
                sidebar, text="   " + label, command=lambda k=key: self._show_page(k),
                bg=SIDEBAR, fg=SIDEBAR_TEXT, activebackground=SIDEBAR_HOVER,
                activeforeground="white", font=F_BODY, anchor="w", bd=0,
                padx=14, pady=11, cursor="hand2", highlightthickness=0,
            )
            btn.pack(fill="x", padx=12, pady=2)
            btn.bind("<Enter>", lambda _e, b=btn, k=key: self._nav_hover(b, k, True))
            btn.bind("<Leave>", lambda _e, b=btn, k=key: self._nav_hover(b, k, False))
            self._nav[key] = btn

        # Sidebar footer: engine status
        footer = tk.Frame(sidebar, bg="#111c33")
        footer.pack(side="bottom", fill="x", padx=12, pady=14)
        dot_row = tk.Frame(footer, bg="#111c33")
        dot_row.pack(fill="x", padx=12, pady=(10, 2))
        self.engine_dot = tk.Label(dot_row, text="●", bg="#111c33", fg=AMBER, font=(FONT, 10))
        self.engine_dot.pack(side="left")
        self.engine_status_lbl = tk.Label(dot_row, text="Loading engine...", bg="#111c33",
                                          fg="#e2e8f0", font=(FONT, 9, "bold"), anchor="w")
        self.engine_status_lbl.pack(side="left", padx=(6, 0))
        self.threshold_lbl = tk.Label(footer, text="", bg="#111c33", fg="#94a3b8",
                                      font=F_TINY, anchor="w", justify="left")
        self.threshold_lbl.pack(fill="x", padx=12, pady=(0, 10))

        # Main area: bottom status bar + page container
        content = tk.Frame(self, bg=BG)
        content.pack(side="left", fill="both", expand=True)

        statusbar = tk.Frame(content, bg="#e2e8f0", height=34)
        statusbar.pack(side="bottom", fill="x")
        statusbar.pack_propagate(False)
        self.status_lbl = tk.Label(statusbar, text="Starting...", bg="#e2e8f0", fg="#475569",
                                   font=F_SMALL, anchor="w", padx=16)
        self.status_lbl.pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(statusbar, mode="indeterminate", length=150,
                                        style="Horizontal.TProgressbar")

        self.pages_container = tk.Frame(content, bg=BG)
        self.pages_container.pack(fill="both", expand=True)

        self._pages["scan"] = self._build_scan_page(self.pages_container)
        self._pages["results"] = self._build_results_page(self.pages_container)
        self._pages["rules"] = self._build_rules_page(self.pages_container)
        self._pages["eval"] = self._build_eval_page(self.pages_container)
        self._pages["model"] = self._build_model_page(self.pages_container)

    def _nav_hover(self, btn: tk.Button, key: str, entering: bool) -> None:
        if key == self._active_page:
            return
        btn.configure(bg=SIDEBAR_HOVER if entering else SIDEBAR)

    def _show_page(self, key: str) -> None:
        if key not in self._pages:
            return
        for k, frame in self._pages.items():
            if k != key:
                frame.pack_forget()
        self._pages[key].pack(fill="both", expand=True)
        for k, btn in self._nav.items():
            active = k == key
            btn.configure(bg=ACCENT if active else SIDEBAR, fg="white" if active else SIDEBAR_TEXT,
                          font=(FONT, 10, "bold") if active else F_BODY)
        self._active_page = key
        if key == "eval" and self.eval_results is not None:
            self._render_eval_images()

    def _page_header(self, page: tk.Frame, title: str, subtitle: str) -> None:
        head = tk.Frame(page, bg=BG)
        head.pack(fill="x", padx=24, pady=(20, 12))
        ttk.Label(head, text=title, style="H1.TLabel").pack(anchor="w")
        ttk.Label(head, text=subtitle, style="Sub.TLabel", wraplength=980, justify="left").pack(anchor="w", pady=(2, 0))

    def _set_status(self, text: str) -> None:
        self.status_lbl.configure(text=text)

    def _set_busy(self, busy: bool, message: str | None = None) -> None:
        self._busy = busy
        if busy:
            for attr in ("run_btn", "eval_btn"):
                btn = getattr(self, attr, None)
                if btn is not None:
                    btn.state(["disabled"])
            if message:
                self._set_status(message)
            self.progress.pack(side="right", padx=14, pady=11)
            self.progress.start(12)
        else:
            for attr in ("run_btn", "eval_btn"):
                btn = getattr(self, attr, None)
                if btn is not None:
                    btn.state(["!disabled"])
            self.progress.stop()
            self.progress.pack_forget()

    # -- engine ------------------------------------------------------------
    def _load_engine(self) -> None:
        try:
            self.engine = IDS()
            self._features = list(self.engine.features)
            self.engine_error = None
            self.engine_dot.configure(fg=GREEN)
            self.engine_status_lbl.configure(text="Engine ready")
            self.threshold_lbl.configure(
                text=f"{len(self.engine.features)} features · {len(self.engine.rules)} rules\n"
                     f"Anomaly threshold: {self.engine.threshold:.6f}"
            )
            self._set_status("Ready — trained Isolation Forest, scaler, threshold and rules loaded")
        except Exception as exc:  # pragma: no cover - depends on artifacts
            self.engine = None
            self.engine_error = str(exc)
            self.engine_dot.configure(fg=RED)
            self.engine_status_lbl.configure(text="Engine failed to load")
            self.threshold_lbl.configure(text="")
            self._set_status(f"Engine failed to load: {exc}")
        self._refresh_model_info()

    # -- generic table helper ---------------------------------------------
    def _make_tree(self, parent: tk.Frame, columns, headings, widths, height=8,
                   padx=14, pady=(0, 12), expand=True):
        holder = tk.Frame(parent, bg=CARD)
        holder.pack(fill="both" if expand else "x", expand=expand, padx=padx, pady=pady)
        holder.grid_rowconfigure(0, weight=1)
        holder.grid_columnconfigure(0, weight=1)
        tree = ttk.Treeview(holder, columns=list(columns), show="headings",
                            height=height, selectmode="browse")
        ysb = ttk.Scrollbar(holder, orient="vertical", command=tree.yview)
        xsb = ttk.Scrollbar(holder, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        tree.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        for col in columns:
            tree.heading(col, text=headings.get(col, col), anchor="w")
            tree.column(col, width=widths.get(col, 120), minwidth=55, anchor="w", stretch=True)
        tree.tag_configure("high", background="#fee2e2", foreground="#7f1d1d")
        tree.tag_configure("medium", background="#fef3c7", foreground="#78350f")
        tree.tag_configure("low", background="#e0f2fe", foreground="#075985")
        tree.tag_configure("suspicious", background="#fff1f2", foreground="#9f1239")
        tree.tag_configure("normal", background="white", foreground=TEXT)
        return tree

    @staticmethod
    def _fmt_cell(value) -> str:
        if isinstance(value, (bool, np.bool_)):
            return "yes" if bool(value) else "no"
        if isinstance(value, (float, np.floating)):
            return "" if pd.isna(value) else f"{float(value):.4f}"
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return ""
        return str(value)

    @staticmethod
    def _row_tag(row: dict) -> tuple[str, ...]:
        sev = str(row.get("severity", "")).lower()
        if sev in ("high", "medium", "low"):
            return (sev,)
        if str(row.get("verdict", "")).lower() == "suspicious":
            return ("suspicious",)
        return ()

    def _fill_tree(self, tree: ttk.Treeview, frame: pd.DataFrame, columns,
                   row_map: dict[str, dict] | None = None, limit: int = 2000) -> None:
        tree.delete(*tree.get_children())
        if row_map is not None:
            row_map.clear()
        shown = frame.head(limit)
        for i, (_, row) in enumerate(shown.iterrows()):
            vals = [self._fmt_cell(row.get(c, "")) for c in columns]
            iid = f"i{i}"
            tree.insert("", "end", iid=iid, values=vals, tags=self._row_tag(row.to_dict()))
            if row_map is not None:
                row_map[iid] = row.to_dict()

    # -- threaded work polling --------------------------------------------
    def _poll_queue(self) -> None:
        try:
            while True:
                msg = self._queue.get_nowait()
                kind = msg[0]
                if kind == "scan_done":
                    self._set_busy(False)
                    self._on_scan_done(msg[1], msg[2], msg[3])
                elif kind == "eval_done":
                    self._set_busy(False)
                    code, log = msg[1], msg[2]
                    if code == 0:
                        self._load_eval_results(DEFAULT_EVAL_OUT)
                        if self.eval_results:
                            self._set_status("Evaluation complete — metrics, alerts and charts updated")
                    else:
                        self._set_status("Evaluation failed")
                        messagebox.showerror("Evaluation failed", (log or "Unknown error")[-3000:])
                elif kind == "error":
                    self._set_busy(False)
                    self._set_status(f"{msg[1]} failed: {msg[2]}")
                    messagebox.showerror(msg[1], msg[2])
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    # -- Scan page ---------------------------------------------------------
    def _build_scan_page(self, parent: tk.Frame) -> tk.Frame:
        page = tk.Frame(parent, bg=BG)
        self._page_header(
            page, "Scan network flows",
            "Choose flow data, pick a detection mode and run the trained anomaly + rule-based IDS.",
        )

        # Input card
        card = tk.Frame(page, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", padx=24, pady=(0, 10))
        inner = tk.Frame(card, bg=CARD)
        inner.pack(fill="x", padx=18, pady=12)
        inner.grid_columnconfigure(1, weight=1)

        ttk.Label(inner, text="Input flows CSV", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 12), pady=(0, 8))
        self.input_var = tk.StringVar()
        ttk.Entry(inner, textvariable=self.input_var, style="Card.TEntry").grid(
            row=0, column=1, sticky="ew", pady=(0, 8))
        ttk.Button(inner, text="Browse...", style="Card.TButton", command=self._browse_input).grid(
            row=0, column=2, padx=(8, 0), pady=(0, 8))
        ttk.Button(inner, text="Load demo", style="CardGhost.TButton", command=self._load_demo_input).grid(
            row=0, column=3, padx=(6, 0), pady=(0, 8))

        self.input_info = tk.Label(
            inner,
            text="No file selected. The CSV must contain the 77 numeric flow features used in training (Label optional).",
            bg=CARD, fg=MUTED, font=F_SMALL, anchor="w", justify="left",
        )
        self.input_info.grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 10))

        ttk.Label(inner, text="Provenance CSV (optional)", style="CardMuted.TLabel").grid(
            row=2, column=0, sticky="w", padx=(0, 12), pady=(0, 8))
        self.prov_var = tk.StringVar()
        ttk.Entry(inner, textvariable=self.prov_var, style="Card.TEntry").grid(
            row=2, column=1, sticky="ew", pady=(0, 8))
        ttk.Button(inner, text="Browse...", style="Card.TButton", command=self._browse_prov).grid(
            row=2, column=2, padx=(8, 0), pady=(0, 8))
        ttk.Button(inner, text="Clear", style="CardGhost.TButton",
                   command=lambda: self.prov_var.set("")).grid(row=2, column=3, padx=(6, 0), pady=(0, 8))

        cols_row = tk.Frame(inner, bg=CARD)
        cols_row.grid(row=3, column=0, columnspan=4, sticky="w")
        ttk.Label(cols_row, text="Alert source column", style="CardMuted.TLabel").pack(side="left")
        self.source_var = tk.StringVar(value="(none)")
        self.source_combo = ttk.Combobox(cols_row, textvariable=self.source_var, values=["(none)"],
                                         state="readonly", width=22)
        self.source_combo.pack(side="left", padx=(8, 22))
        ttk.Label(cols_row, text="Timestamp column", style="CardMuted.TLabel").pack(side="left")
        self.ts_var = tk.StringVar(value="(none)")
        self.ts_combo = ttk.Combobox(cols_row, textvariable=self.ts_var, values=["(none)"],
                                     state="readonly", width=22)
        self.ts_combo.pack(side="left", padx=(8, 16))

        # Settings card
        card2 = tk.Frame(page, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card2.pack(fill="x", padx=24, pady=(0, 10))
        inner2 = tk.Frame(card2, bg=CARD)
        inner2.pack(fill="x", padx=18, pady=12)
        inner2.grid_columnconfigure(1, weight=1)

        ttk.Label(inner2, text="Detection mode", style="CardTitle.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 8))
        self.mode_var = tk.StringVar(value="hybrid")
        mode_frame = tk.Frame(inner2, bg=CARD)
        mode_frame.grid(row=0, column=1, columnspan=3, sticky="w", pady=(0, 8))
        for val, text in [
            ("hybrid", "Hybrid — anomaly OR rule (recommended)"),
            ("anomaly", "Anomaly-based only (Isolation Forest)"),
            ("rule", "Rule-based only (rules.json)"),
        ]:
            ttk.Radiobutton(mode_frame, text=text, value=val, variable=self.mode_var,
                            style="Card.TRadiobutton").pack(side="left", padx=(0, 18))

        ttk.Label(inner2, text="Output folder", style="CardMuted.TLabel").grid(
            row=1, column=0, sticky="w", padx=(0, 12))
        self.out_var = tk.StringVar(value=str(DEFAULT_SCAN_OUT))
        ttk.Entry(inner2, textvariable=self.out_var, style="Card.TEntry").grid(
            row=1, column=1, sticky="ew")
        ttk.Button(inner2, text="Browse...", style="Card.TButton", command=self._browse_out).grid(
            row=1, column=2, padx=(8, 0))
        self.run_btn = ttk.Button(inner2, text="▶  Run scan", style="Accent.TButton",
                                  command=self._run_scan)
        self.run_btn.grid(row=1, column=3, padx=(12, 0))

        # Summary cards
        self.cards_frame = tk.Frame(page, bg=BG)
        self.cards_frame.pack(fill="x", padx=24, pady=(0, 10))
        self.card_values: dict[str, tuple[tk.Label, tk.Label]] = {}
        card_specs = [
            ("flows", "Flows scanned", TEXT),
            ("suspicious", "Suspicious", RED),
            ("anomaly", "Anomaly flagged", ACCENT),
            ("rule", "Rule flagged", AMBER),
            ("high", "High severity", RED),
            ("alerts", "Alerts", PURPLE),
        ]
        for i, (key, title, color) in enumerate(card_specs):
            self.cards_frame.grid_columnconfigure(i, weight=1, uniform="cards")
            box = tk.Frame(self.cards_frame, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
            box.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 8, 0))
            tk.Frame(box, bg=color, height=3).pack(fill="x")
            body = tk.Frame(box, bg=CARD)
            body.pack(fill="x", padx=14, pady=(8, 8))
            tk.Label(body, text=title, bg=CARD, fg=MUTED, font=F_SMALL, anchor="w").pack(fill="x")
            value = tk.Label(body, text="—", bg=CARD, fg=TEXT, font=F_VALUE, anchor="w")
            value.pack(fill="x")
            sub = tk.Label(body, text=" ", bg=CARD, fg=MUTED, font=F_TINY, anchor="w")
            sub.pack(fill="x")
            self.card_values[key] = (value, sub)

        # Top suspicious flows card
        top = tk.Frame(page, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        top.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        bar = tk.Frame(top, bg=CARD)
        bar.pack(fill="x", padx=16, pady=(10, 6))
        ttk.Label(bar, text="Top suspicious flows", style="CardTitle.TLabel").pack(side="left")
        self.scan_note = ttk.Label(bar, text="Run a scan to see detections here.",
                                   style="CardMuted.TLabel")
        self.scan_note.pack(side="left", padx=(12, 0))
        self.view_results_btn = ttk.Button(bar, text="View alerts →", style="CardGhost.TButton",
                                           command=lambda: self._show_page("results"), state="disabled")
        self.view_results_btn.pack(side="right")
        ttk.Button(bar, text="Open output folder", style="CardGhost.TButton",
                   command=self._open_scan_out).pack(side="right", padx=(0, 8))
        top_cols = ("source", "anomaly_score", "detected_by", "severity", "triggered_rules")
        top_headings = {
            "source": "Source", "anomaly_score": "Anomaly score", "detected_by": "Detected by",
            "severity": "Severity", "triggered_rules": "Triggered rules",
        }
        top_widths = {
            "source": 140, "anomaly_score": 100, "detected_by": 90,
            "severity": 72, "triggered_rules": 470,
        }
        self.top_tree = self._make_tree(top, top_cols, top_headings, top_widths, height=8,
                                        padx=14, pady=(0, 10))
        self.input_var.trace_add("write", self._schedule_inspect)
        return page

    # -- input selection ---------------------------------------------------
    def _current_features(self) -> list[str]:
        return list(self.engine.features) if self.engine is not None else list(self._features)

    def _schedule_inspect(self, *_args) -> None:
        if self._inspect_job is not None:
            try:
                self.after_cancel(self._inspect_job)
            except Exception:
                pass
        self._inspect_job = self.after(350, self._inspect_input)

    def _inspect_input(self) -> None:
        self._inspect_job = None
        path = self.input_var.get().strip()
        features = self._current_features()
        if not path:
            self.input_info.configure(
                text="No file selected. The CSV must contain the 77 numeric flow features used in training (Label optional).",
                fg=MUTED)
            self.source_combo["values"] = ["(none)"]
            self.ts_combo["values"] = ["(none)"]
            return
        p = Path(path)
        if not p.is_file():
            self.input_info.configure(text=f"File not found: {p}", fg=RED)
            return
        try:
            cols = list(pd.read_csv(p, nrows=0).columns)
            try:
                with open(p, "rb") as fh:
                    n_rows = max(sum(1 for _ in fh) - 1, 0)
            except Exception:
                n_rows = -1
            missing = [c for c in features if c not in cols]
            if missing and features:
                more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
                text = (f"Missing: {len(missing)} required feature(s): "
                        f"{', '.join(missing[:5])}{more}")
                color = RED
            else:
                extra = [c for c in cols if c not in features and c != "Label"]
                rows_txt = f"{n_rows:,} flows" if n_rows >= 0 else "row count unknown"
                text = (f"OK: all {len(features)} model features found · {rows_txt} · "
                        f"Label column: {'yes' if 'Label' in cols else 'no'} · "
                        f"extra columns: {len(extra)}")
                color = GREEN
            self.input_info.configure(text=text, fg=color)
            values = ["(none)"] + cols
            self.source_combo["values"] = values
            self.ts_combo["values"] = values
            if self.source_var.get() not in values:
                self.source_var.set("(none)")
            if self.ts_var.get() not in values:
                self.ts_var.set("(none)")
        except Exception as exc:
            self.input_info.configure(text=f"Cannot read CSV: {exc}", fg=RED)

    def _browse_input(self) -> None:
        initial = ROOT / "outputs"
        path = filedialog.askopenfilename(
            title="Select flow CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=str(initial if initial.exists() else ROOT),
        )
        if path:
            self.input_var.set(path)
            self._inspect_input()

    def _browse_prov(self) -> None:
        initial = ROOT / "outputs"
        path = filedialog.askopenfilename(
            title="Select provenance CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=str(initial if initial.exists() else ROOT),
        )
        if path:
            self.prov_var.set(path)

    def _browse_out(self) -> None:
        current = self.out_var.get().strip()
        initial = Path(current) if current else ROOT / "outputs"
        if not initial.exists():
            initial = ROOT / "outputs"
            initial.mkdir(parents=True, exist_ok=True)
        path = filedialog.askdirectory(title="Select output folder", initialdir=str(initial))
        if path:
            self.out_var.set(path)

    def _load_demo_input(self) -> None:
        demo = ROOT / "outputs" / "ids_scan_demo_input.csv"
        if not demo.exists():
            messagebox.showinfo(
                "Demo input",
                f"Demo file not found:\n{demo}\n\nInstead select outputs/processed_test.csv "
                "with outputs/processed_test_provenance.csv to scan the full held-out test set.",
            )
            return
        self.prov_var.set("")
        self.input_var.set(str(demo))
        self._inspect_input()
        if "src_ip" in self.source_combo["values"]:
            self.source_var.set("src_ip")
        if "flow_ts" in self.ts_combo["values"]:
            self.ts_var.set("flow_ts")
        self.out_var.set(str(DEFAULT_SCAN_OUT))
        self.mode_var.set("hybrid")

    # -- scan execution ----------------------------------------------------
    def _run_scan(self) -> None:
        if self._busy:
            return
        if self.engine is None:
            messagebox.showerror(
                "Engine not loaded",
                f"The trained model could not be loaded:\n{self.engine_error}",
            )
            return
        path = self.input_var.get().strip()
        if not path or not Path(path).is_file():
            messagebox.showerror("Input file", "Please choose an existing flow CSV file.")
            return
        mode = self.mode_var.get()
        prov_path = self.prov_var.get().strip() or None
        if prov_path and not Path(prov_path).is_file():
            messagebox.showerror("Provenance file", f"File not found:\n{prov_path}")
            return
        src = self.source_var.get()
        ts = self.ts_var.get()
        src_col = None if src in ("", "(none)") else src
        ts_col = None if ts in ("", "(none)") else ts
        out_dir = self.out_var.get().strip() or str(DEFAULT_SCAN_OUT)
        engine = self.engine
        self._set_busy(True, f"Scanning {Path(path).name} in {mode} mode...")

        def worker() -> None:
            try:
                df = pd.read_csv(path)
                prov = pd.read_csv(prov_path) if prov_path else None
                res = engine.scan(df, mode=mode, provenance=prov,
                                  source_column=src_col, timestamp_column=ts_col)
                out = Path(out_dir)
                out.mkdir(parents=True, exist_ok=True)
                alerts_path = out / "alerts.csv"
                decisions_path = out / "flow_decisions.csv"
                res.alerts.to_csv(alerts_path, index=False)
                res.decisions.to_csv(decisions_path, index=False)
                summary = dict(res.summary)
                summary["input"] = str(Path(path).resolve())
                summary["outputs"] = {
                    "alerts": str(alerts_path.resolve()),
                    "flow_decisions": str(decisions_path.resolve()),
                }
                (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                self._queue.put(("scan_done", res, str(out), summary))
            except Exception as exc:
                self._queue.put(("error", "Scan", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_scan_done(self, res, out_dir: str, summary: dict) -> None:
        self.scan_result = res
        self.scan_out_dir = Path(out_dir)
        self.scan_summary = summary
        self.alerts_df = res.alerts.copy()
        self.decisions_df = res.decisions.copy()
        self._update_scan_cards(summary)
        self._populate_top(summary.get("top_suspicious_flows", []))
        self.scan_note.configure(
            text=f"Input: {Path(summary.get('input', '')).name} · mode: {summary.get('mode', 'hybrid')}"
        )
        self.view_results_btn.state(["!disabled"])
        self._refresh_result_filters()
        self._refresh_alerts()
        self._refresh_decisions()
        self._set_status(
            f"Scan complete — {summary['flagged']:,} suspicious of {summary['input_rows']:,} flows · "
            f"{summary['alerts']:,} alerts saved to {out_dir}"
        )

    def _update_scan_cards(self, summary: dict) -> None:
        sev_counts = summary.get("severity_counts", {}) or {}
        high = int(sev_counts.get("high", 0))
        values = {
            "flows": (f"{summary.get('input_rows', 0):,}", f"mode: {summary.get('mode', 'hybrid')}"),
            "suspicious": (f"{summary.get('flagged', 0):,}",
                           f"{summary.get('flagged_rate', 0) * 100:.2f}% of flows"),
            "anomaly": (f"{summary.get('anomaly_flagged', 0):,}", "score ≥ threshold"),
            "rule": (f"{summary.get('rule_flagged', 0):,}", "any rule triggered"),
            "high": (f"{high:,}", "anomaly + rule agree"),
            "alerts": (f"{summary.get('alerts', 0):,}", "one per flow / trigger"),
        }
        for key, (value, sub) in values.items():
            self.card_values[key][0].configure(text=value)
            self.card_values[key][1].configure(text=sub)

    def _populate_top(self, flows: list[dict]) -> None:
        self.top_tree.delete(*self.top_tree.get_children())
        for i, f in enumerate(flows[:10]):
            vals = (
                str(f.get("source", f.get("flow_id", ""))),
                self._fmt_cell(f.get("anomaly_score", 0.0)),
                str(f.get("detected_by", "")),
                str(f.get("severity", "")),
                str(f.get("triggered_rules", "none")),
            )
            self.top_tree.insert("", "end", iid=f"t{i}", values=vals,
                                 tags=(str(f.get("severity", "")).lower(),))

    def _open_scan_out(self) -> None:
        target = self.scan_out_dir or (Path(self.out_var.get().strip()) if self.out_var.get().strip() else DEFAULT_SCAN_OUT)
        self._open_folder(target)

    def _open_folder(self, path: Path | str) -> None:
        p = Path(path)
        try:
            p.mkdir(parents=True, exist_ok=True)
            if hasattr(os, "startfile"):
                os.startfile(str(p))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(p)])
            self._set_status(f"Opened folder: {p}")
        except Exception as exc:
            messagebox.showerror("Open folder", str(exc))

    # -- Results page (alerts + decisions) ---------------------------------
    def _build_results_page(self, parent: tk.Frame) -> tk.Frame:
        page = tk.Frame(parent, bg=BG)
        self._page_header(
            page, "Alerts & flow decisions",
            "Filter, inspect (double-click a row) and export the detections from the last scan.",
        )
        self.results_nb = ttk.Notebook(page)
        self.results_nb.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        self._build_alerts_tab(self.results_nb)
        self._build_decisions_tab(self.results_nb)
        return page

    def _build_alerts_tab(self, nb: ttk.Notebook) -> None:
        tab = tk.Frame(nb, bg=CARD)
        nb.add(tab, text="Alerts")
        bar = tk.Frame(tab, bg=CARD)
        bar.pack(fill="x", padx=12, pady=(12, 8))

        ttk.Label(bar, text="Severity", style="CardMuted.TLabel").pack(side="left")
        self.f_sev_var = tk.StringVar(value="All")
        sev_combo = ttk.Combobox(bar, textvariable=self.f_sev_var, state="readonly", width=9,
                                 values=["All", "high", "medium", "low"])
        sev_combo.pack(side="left", padx=(6, 12))
        sev_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_alerts())

        ttk.Label(bar, text="Detected by", style="CardMuted.TLabel").pack(side="left")
        self.f_det_var = tk.StringVar(value="All")
        det_combo = ttk.Combobox(bar, textvariable=self.f_det_var, state="readonly", width=10,
                                 values=["All", "anomaly", "rule"])
        det_combo.pack(side="left", padx=(6, 12))
        det_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_alerts())

        ttk.Label(bar, text="Rule", style="CardMuted.TLabel").pack(side="left")
        self.f_rule_var = tk.StringVar(value="All")
        self.f_rule_combo = ttk.Combobox(bar, textvariable=self.f_rule_var, state="readonly",
                                         width=26, values=["All"])
        self.f_rule_combo.pack(side="left", padx=(6, 12))
        self.f_rule_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_alerts())

        self.f_search_var = tk.StringVar()
        search = ttk.Entry(bar, textvariable=self.f_search_var, style="Card.TEntry", width=22)
        search.pack(side="left", padx=(0, 6))
        search.bind("<Return>", lambda _e: self._refresh_alerts())
        self.f_search_var.trace_add("write", self._schedule_alerts)
        self._alert_search_entry = search

        ttk.Button(bar, text="Reset", style="CardGhost.TButton",
                   command=self._reset_alert_filters).pack(side="left")
        ttk.Button(bar, text="Export filtered...", style="CardGhost.TButton",
                   command=self._export_filtered_alerts).pack(side="right")

        self.alert_count_lbl = ttk.Label(tab, text="No alerts loaded. Run a scan on the Scan page.",
                                         style="CardMuted.TLabel")
        self.alert_count_lbl.pack(anchor="w", padx=14, pady=(0, 4))
        self.alerts_tree = self._make_tree(tab, self.ALERT_COLS, self.ALERT_HEADINGS,
                                           self.ALERT_WIDTHS, height=20, padx=12, pady=(0, 10))
        self.alerts_tree.bind("<Double-1>", lambda _e: self._on_tree_double(
            self.alerts_tree, self._alert_row_map, "Alert details"))

    def _build_decisions_tab(self, nb: ttk.Notebook) -> None:
        tab = tk.Frame(nb, bg=CARD)
        nb.add(tab, text="Flow decisions")
        bar = tk.Frame(tab, bg=CARD)
        bar.pack(fill="x", padx=12, pady=(12, 8))

        ttk.Label(bar, text="Verdict", style="CardMuted.TLabel").pack(side="left")
        self.f_verdict_var = tk.StringVar(value="All")
        verdict_combo = ttk.Combobox(bar, textvariable=self.f_verdict_var, state="readonly",
                                     width=12, values=["All", "suspicious", "normal"])
        verdict_combo.pack(side="left", padx=(6, 12))
        verdict_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_decisions())

        ttk.Label(bar, text="Detected by", style="CardMuted.TLabel").pack(side="left")
        self.f_ddet_var = tk.StringVar(value="All")
        ddet_combo = ttk.Combobox(bar, textvariable=self.f_ddet_var, state="readonly", width=13,
                                  values=["All", "anomaly+rule", "anomaly", "rule", "none"])
        ddet_combo.pack(side="left", padx=(6, 12))
        ddet_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_decisions())

        self.f_dsearch_var = tk.StringVar()
        search = ttk.Entry(bar, textvariable=self.f_dsearch_var, style="Card.TEntry", width=24)
        search.pack(side="left", padx=(0, 6))
        search.bind("<Return>", lambda _e: self._refresh_decisions())
        self.f_dsearch_var.trace_add("write", self._schedule_decisions)

        ttk.Button(bar, text="Reset", style="CardGhost.TButton",
                   command=self._reset_decision_filters).pack(side="left")
        ttk.Button(bar, text="Export filtered...", style="CardGhost.TButton",
                   command=self._export_filtered_decisions).pack(side="right")

        self.decision_count_lbl = ttk.Label(tab, text="No flow decisions loaded. Run a scan on the Scan page.",
                                            style="CardMuted.TLabel")
        self.decision_count_lbl.pack(anchor="w", padx=14, pady=(0, 4))
        self.decisions_tree = self._make_tree(tab, self.DECISION_COLS, self.DECISION_HEADINGS,
                                              self.DECISION_WIDTHS, height=20, padx=12, pady=(0, 10))
        self.decisions_tree.bind("<Double-1>", lambda _e: self._on_tree_double(
            self.decisions_tree, self._decision_row_map, "Flow decision details"))

    def _schedule_alerts(self, *_args) -> None:
        if self._alert_job is not None:
            try:
                self.after_cancel(self._alert_job)
            except Exception:
                pass
        self._alert_job = self.after(250, self._refresh_alerts)

    def _schedule_decisions(self, *_args) -> None:
        if self._decision_job is not None:
            try:
                self.after_cancel(self._decision_job)
            except Exception:
                pass
        self._decision_job = self.after(250, self._refresh_decisions)

    def _refresh_result_filters(self) -> None:
        if self.alerts_df is not None:
            rules = ["All"]
            if "triggered_rule" in self.alerts_df.columns:
                rules += sorted(self.alerts_df["triggered_rule"].dropna().astype(str).unique().tolist())
            self.f_rule_combo["values"] = rules
        self.f_sev_var.set("All")
        self.f_det_var.set("All")
        self.f_rule_var.set("All")
        self.f_search_var.set("")
        self.f_verdict_var.set("All")
        self.f_ddet_var.set("All")
        self.f_dsearch_var.set("")

    def _reset_alert_filters(self) -> None:
        self.f_sev_var.set("All")
        self.f_det_var.set("All")
        self.f_rule_var.set("All")
        self.f_search_var.set("")
        self._refresh_alerts()

    def _reset_decision_filters(self) -> None:
        self.f_verdict_var.set("All")
        self.f_ddet_var.set("All")
        self.f_dsearch_var.set("")
        self._refresh_decisions()

    def _refresh_alerts(self) -> None:
        self._alert_job = None
        if self.alerts_df is None or len(self.alerts_df) == 0:
            self._filtered_alerts = None
            self._fill_tree(self.alerts_tree, pd.DataFrame(), self.ALERT_COLS, self._alert_row_map)
            self.alert_count_lbl.configure(text="No alerts loaded. Run a scan on the Scan page.")
            return
        df = self.alerts_df
        sev = self.f_sev_var.get()
        det = self.f_det_var.get()
        rule = self.f_rule_var.get()
        query = self.f_search_var.get().strip().lower()
        if sev != "All" and "severity" in df.columns:
            df = df[df["severity"].astype(str).str.lower() == sev.lower()]
        if det != "All" and "detected_by" in df.columns:
            df = df[df["detected_by"].astype(str) == det]
        if rule != "All" and "triggered_rule" in df.columns:
            df = df[df["triggered_rule"].astype(str) == rule]
        if query:
            mask = pd.Series(False, index=df.index)
            for col in ("flow_id", "source", "triggered_rule", "timestamp"):
                if col in df.columns:
                    mask |= df[col].astype(str).str.lower().str.contains(query, regex=False)
            df = df[mask]
        self._filtered_alerts = df
        self._fill_tree(self.alerts_tree, df, self.ALERT_COLS, self._alert_row_map,
                        limit=self.DISPLAY_LIMIT)
        n, total = len(df), len(self.alerts_df)
        shown = min(n, self.DISPLAY_LIMIT)
        if n == 0:
            text = f"No alerts match the current filters (of {total:,} alerts)."
        elif n != total:
            text = f"Showing {shown:,} of {n:,} filtered alerts (from {total:,})"
            if n > self.DISPLAY_LIMIT:
                text += f" — first {self.DISPLAY_LIMIT:,} displayed; refine filters to see the rest."
        else:
            text = f"Showing {shown:,} of {total:,} alerts"
            if total > self.DISPLAY_LIMIT:
                text += f" — first {self.DISPLAY_LIMIT:,} displayed; use filters to narrow the list."
        self.alert_count_lbl.configure(text=text)

    def _refresh_decisions(self) -> None:
        self._decision_job = None
        if self.decisions_df is None or len(self.decisions_df) == 0:
            self._filtered_decisions = None
            self._fill_tree(self.decisions_tree, pd.DataFrame(), self.DECISION_COLS,
                            self._decision_row_map)
            self.decision_count_lbl.configure(text="No flow decisions loaded. Run a scan on the Scan page.")
            return
        df = self.decisions_df
        verdict = self.f_verdict_var.get()
        det = self.f_ddet_var.get()
        query = self.f_dsearch_var.get().strip().lower()
        if verdict != "All" and "verdict" in df.columns:
            df = df[df["verdict"].astype(str).str.lower() == verdict.lower()]
        if det != "All" and "detected_by" in df.columns:
            df = df[df["detected_by"].astype(str) == det]
        if query:
            mask = pd.Series(False, index=df.index)
            for col in ("flow_id", "source", "triggered_rules", "true_label_name"):
                if col in df.columns:
                    mask |= df[col].astype(str).str.lower().str.contains(query, regex=False)
            df = df[mask]
        self._filtered_decisions = df
        self._fill_tree(self.decisions_tree, df, self.DECISION_COLS, self._decision_row_map,
                        limit=self.DISPLAY_LIMIT)
        n, total = len(df), len(self.decisions_df)
        shown = min(n, self.DISPLAY_LIMIT)
        if n == 0:
            text = f"No flows match the current filters (of {total:,} flows)."
        elif n != total:
            text = f"Showing {shown:,} of {n:,} filtered flows (from {total:,})"
            if n > self.DISPLAY_LIMIT:
                text += f" — first {self.DISPLAY_LIMIT:,} displayed; refine filters to see the rest."
        else:
            text = f"Showing {shown:,} of {total:,} flows"
            if total > self.DISPLAY_LIMIT:
                text += f" — first {self.DISPLAY_LIMIT:,} displayed; use filters to narrow the list."
        self.decision_count_lbl.configure(text=text)

    def _export_filtered_alerts(self) -> None:
        if self._filtered_alerts is None or len(self._filtered_alerts) == 0:
            messagebox.showinfo("Export", "There are no filtered alerts to export.")
            return
        path = filedialog.asksaveasfilename(
            title="Export filtered alerts", defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")], initialfile="filtered_alerts.csv",
        )
        if not path:
            return
        self._filtered_alerts.to_csv(path, index=False)
        self._set_status(f"Exported {len(self._filtered_alerts):,} filtered alerts to {path}")

    def _export_filtered_decisions(self) -> None:
        if self._filtered_decisions is None or len(self._filtered_decisions) == 0:
            messagebox.showinfo("Export", "There are no filtered flows to export.")
            return
        path = filedialog.asksaveasfilename(
            title="Export filtered flow decisions", defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")], initialfile="filtered_flow_decisions.csv",
        )
        if not path:
            return
        self._filtered_decisions.to_csv(path, index=False)
        self._set_status(f"Exported {len(self._filtered_decisions):,} filtered flows to {path}")

    def _on_tree_double(self, tree: ttk.Treeview, row_map: dict[str, dict], title: str) -> None:
        sel = tree.selection()
        if not sel:
            return
        row = row_map.get(sel[0])
        if row:
            self._show_detail(title, row)

    def _show_detail(self, title: str, row: dict) -> None:
        top = tk.Toplevel(self)
        top.title(title)
        top.configure(bg=CARD)
        top.geometry("680x560")
        top.transient(self)
        lines = [f"{str(k):<28}: {self._fmt_cell(v)}" for k, v in row.items()]
        head = tk.Frame(top, bg=CARD)
        head.pack(fill="x", padx=16, pady=(14, 8))
        ttk.Label(head, text=title, style="CardTitle.TLabel").pack(side="left")

        def copy_text() -> None:
            self.clipboard_clear()
            self.clipboard_append("\n".join(lines))
            self._set_status("Row copied to clipboard")

        ttk.Button(head, text="Copy", style="CardGhost.TButton", command=copy_text).pack(side="right")
        body = tk.Frame(top, bg=CARD)
        body.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        text = tk.Text(body, bg="#f8fafc", fg=TEXT, font=("Consolas", 9), wrap="word",
                       bd=0, padx=14, pady=12, highlightthickness=1,
                       highlightbackground=BORDER, highlightcolor=BORDER)
        scroll = ttk.Scrollbar(body, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        text.insert("1.0", "\n".join(lines))
        text.configure(state="disabled")

    # -- Rules page --------------------------------------------------------
    def _build_rules_page(self, parent: tk.Frame) -> tk.Frame:
        page = tk.Frame(parent, bg=BG)
        self._page_header(
            page, "Detection rules",
            "Interpretable rules derived in Part II from benign training statistics and anomalous "
            "validation flows (outputs/rules.json).",
        )
        card = tk.Frame(page, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        bar = tk.Frame(card, bg=CARD)
        bar.pack(fill="x", padx=16, pady=(12, 8))
        self.rules_title = ttk.Label(bar, text="Rules", style="CardTitle.TLabel")
        self.rules_title.pack(side="left")
        ttk.Label(bar, text="Select a row to see the full condition and validation metrics.",
                  style="CardMuted.TLabel").pack(side="left", padx=(12, 0))

        cols = ("id", "severity", "condition", "precision", "recall", "f1", "fpr")
        headings = {
            "id": "Rule ID", "severity": "Severity", "condition": "Condition",
            "precision": "Val precision", "recall": "Val recall", "f1": "Val F1", "fpr": "Val FPR",
        }
        widths = {
            "id": 200, "severity": 62, "condition": 322,
            "precision": 85, "recall": 80, "f1": 65, "fpr": 68,
        }
        self.rules_tree = self._make_tree(card, cols, headings, widths, height=5,
                                          padx=14, pady=(0, 8), expand=False)
        self.rules_tree.bind("<<TreeviewSelect>>", self._on_rule_select)

        detail_card = tk.Frame(card, bg=CARD)
        detail_card.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        ttk.Label(detail_card, text="Rule detail", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 6))
        box = tk.Frame(detail_card, bg="#f8fafc", highlightbackground=BORDER, highlightthickness=1)
        box.pack(fill="both", expand=True)
        self.rule_detail = tk.Text(box, bg="#f8fafc", fg=TEXT, font=("Consolas", 9), wrap="word",
                                   bd=0, padx=14, pady=12, height=8)
        self.rule_detail.pack(fill="both", expand=True)
        self.rule_detail.configure(state="disabled")
        return page

    def _populate_rules_page(self) -> None:
        if self.engine is not None:
            self._rules_raw = [
                {
                    "id": r.rule_id, "severity": r.severity, "description": r.description,
                    "condition": r.condition, "val_metrics": r.validator_metrics,
                }
                for r in self.engine.rules
            ]
        else:
            try:
                self._rules_raw = json.loads((ROOT / "outputs" / "rules.json").read_text())
            except Exception:
                self._rules_raw = []
        tree = self.rules_tree
        tree.delete(*tree.get_children())
        for i, rule in enumerate(self._rules_raw):
            m = rule.get("val_metrics") or rule.get("validator_metrics") or {}
            tree.insert("", "end", iid=f"r{i}", values=(
                str(rule.get("id", "")),
                str(rule.get("severity", "")),
                str(rule.get("condition", "")),
                f"{float(m.get('precision', 0.0)):.4f}",
                f"{float(m.get('recall', 0.0)):.4f}",
                f"{float(m.get('f1', 0.0)):.4f}",
                f"{float(m.get('fpr', 0.0)):.4f}",
            ))
        self.rules_title.configure(text=f"{len(self._rules_raw)} rule(s) loaded")
        if self._rules_raw:
            tree.selection_set("r0")
            tree.focus("r0")
            self._on_rule_select()
        else:
            self._set_rule_detail("No rules found in outputs/rules.json.")

    def _set_rule_detail(self, text: str) -> None:
        self.rule_detail.configure(state="normal")
        self.rule_detail.delete("1.0", "end")
        self.rule_detail.insert("1.0", text)
        self.rule_detail.configure(state="disabled")

    def _on_rule_select(self, _event=None) -> None:
        sel = self.rules_tree.selection()
        if not sel:
            return
        try:
            idx = int(sel[0][1:])
        except (ValueError, IndexError):
            return
        if idx >= len(self._rules_raw):
            return
        rule = self._rules_raw[idx]
        m = rule.get("val_metrics") or rule.get("validator_metrics") or {}
        lines = [
            f"Rule ID     : {rule.get('id', '')}",
            f"Severity    : {rule.get('severity', '')}",
            f"Description : {rule.get('description', '')}",
            f"Condition   : {rule.get('condition', '')}",
            "",
            "Validation performance:",
        ]
        if m:
            lines += [
                f"  TN={int(m.get('TN', 0)):,}  FP={int(m.get('FP', 0)):,}  "
                f"FN={int(m.get('FN', 0)):,}  TP={int(m.get('TP', 0)):,}",
                f"  Precision={float(m.get('precision', 0.0)):.4f}  "
                f"Recall={float(m.get('recall', 0.0)):.4f}  "
                f"F1={float(m.get('f1', 0.0)):.4f}  FPR={float(m.get('fpr', 0.0)):.4f}",
            ]
        else:
            lines.append("  (no validation metrics saved)")
        lines += [
            "",
            "How it fires: the Python rule engine compiles the condition above into a boolean",
            "mask over the flows and raises an alert carrying this rule ID and severity whenever",
            "the condition is true. Short feature names (e.g. Fwd_Header_Length, Flow_Bytes_per_s)",
            "are mapped to the real dataset columns by ids_engine.py.",
        ]
        self._set_rule_detail("\n".join(lines))

    # -- Evaluation page ---------------------------------------------------
    def _build_eval_page(self, parent: tk.Frame) -> tk.Frame:
        page = tk.Frame(parent, bg=BG)
        self._page_header(
            page, "Evaluation",
            "Anomaly-based vs rule-based vs hybrid IDS on the same held-out test set "
            "(outputs/processed_test.csv, 61,407 flows).",
        )
        ctrl = tk.Frame(page, bg=BG)
        ctrl.pack(fill="x", padx=24, pady=(0, 8))
        self.eval_btn = ttk.Button(ctrl, text="▶  Run evaluation on test set", style="Accent.TButton",
                                   command=self._run_eval)
        self.eval_btn.pack(side="left")
        ttk.Button(ctrl, text="Open output folder", style="Secondary.TButton",
                   command=lambda: self._open_folder(DEFAULT_EVAL_OUT)).pack(side="left", padx=(8, 0))
        self.eval_status = ttk.Label(
            ctrl, text="No evaluation loaded yet — click 'Run evaluation on test set'.",
            style="Sub.TLabel", wraplength=620, justify="left",
        )
        self.eval_status.pack(side="left", padx=(14, 0))

        self.eval_nb = ttk.Notebook(page)
        self.eval_nb.pack(fill="both", expand=True, padx=24, pady=(0, 14))

        # Tab 1: comparison table + metrics chart
        tab1 = tk.Frame(self.eval_nb, bg=CARD)
        self.eval_nb.add(tab1, text="Comparison")
        top1 = tk.Frame(tab1, bg=CARD)
        top1.pack(fill="x", padx=12, pady=(12, 4))
        cols = ("system", "tn", "fp", "fn", "tp", "precision", "recall", "f1", "fpr")
        headings = {
            "system": "System", "tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP",
            "precision": "Precision", "recall": "Recall", "f1": "F1", "fpr": "FPR",
        }
        widths = {"system": 200, "tn": 64, "fp": 64, "fn": 64, "tp": 68,
                  "precision": 78, "recall": 70, "f1": 62, "fpr": 62}
        self.eval_tree = self._make_tree(top1, cols, headings, widths, height=4,
                                         padx=0, pady=0, expand=False)
        self.eval_metrics_img = ImagePanel(tab1, height=230, bg=CARD)
        self.eval_metrics_img.pack(fill="both", expand=True, padx=12, pady=(4, 10))

        # Tab 2: confusion matrices
        tab2 = tk.Frame(self.eval_nb, bg=CARD)
        self.eval_nb.add(tab2, text="Confusion matrices")
        self.eval_consistency_lbl = ttk.Label(
            tab2, text="Run the evaluation to verify that the engine reproduces outputs/results.json.",
            style="CardMuted.TLabel", wraplength=800, justify="left",
        )
        self.eval_consistency_lbl.pack(side="bottom", anchor="w", padx=14, pady=(0, 10))
        self.eval_conf_img = ImagePanel(tab2, height=300, bg=CARD)
        self.eval_conf_img.pack(fill="both", expand=True, padx=12, pady=(12, 4))

        # Tab 3: per-class detection rates
        tab3 = tk.Frame(self.eval_nb, bg=CARD)
        self.eval_nb.add(tab3, text="Per-class detection")
        ttk.Label(
            tab3,
            text="For BENIGN the rate is the false-positive rate; for attack classes it is recall.",
            style="CardMuted.TLabel",
        ).pack(side="bottom", anchor="w", padx=14, pady=(0, 10))
        cls_cols = ("class", "support", "anomaly_rate", "rule_rate", "hybrid_rate")
        cls_headings = {
            "class": "Class", "support": "Support", "anomaly_rate": "Anomaly rate",
            "rule_rate": "Rule rate", "hybrid_rate": "Hybrid rate",
        }
        cls_widths = {"class": 200, "support": 80, "anomaly_rate": 120,
                      "rule_rate": 120, "hybrid_rate": 120}
        self.eval_class_tree = self._make_tree(tab3, cls_cols, cls_headings, cls_widths,
                                               height=12, padx=12, pady=(12, 10))

        # Tab 4: rule activity on test set
        tab4 = tk.Frame(self.eval_nb, bg=CARD)
        self.eval_nb.add(tab4, text="Rule activity")
        ra_cols = ("rule_id", "severity", "triggered", "true_attacks", "false_positives",
                   "precision", "recall")
        ra_headings = {
            "rule_id": "Rule ID", "severity": "Severity", "triggered": "Triggered",
            "true_attacks": "True attacks", "false_positives": "False positives",
            "precision": "Precision", "recall": "Recall",
        }
        ra_widths = {"rule_id": 210, "severity": 75, "triggered": 85, "true_attacks": 95,
                     "false_positives": 105, "precision": 82, "recall": 75}
        self.eval_rule_tree = self._make_tree(tab4, ra_cols, ra_headings, ra_widths,
                                              height=8, padx=12, pady=(12, 10))
        return page

    def _render_eval_images(self) -> None:
        for panel in (getattr(self, "eval_metrics_img", None), getattr(self, "eval_conf_img", None)):
            if panel is not None:
                panel._render()

    def _load_existing_eval(self) -> None:
        if (Path(DEFAULT_EVAL_OUT) / "ids_engine_results.json").exists():
            self._load_eval_results(DEFAULT_EVAL_OUT)

    def _load_eval_results(self, out_dir: Path | str) -> None:
        out_dir = Path(out_dir)
        path = out_dir / "ids_engine_results.json"
        if not path.exists():
            return
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            self._set_status(f"Could not read evaluation results: {exc}")
            return
        self.eval_results = r

        tree = self.eval_tree
        tree.delete(*tree.get_children())
        systems = [
            ("Anomaly-based (Isolation Forest)", r.get("anomaly_based", {})),
            ("Rule-based engine", r.get("rule_based", {})),
            ("Hybrid (anomaly OR rule)", r.get("hybrid", {})),
        ]
        for i, (name, m) in enumerate(systems):
            if not m:
                continue
            tree.insert("", "end", iid=f"s{i}", values=(
                name, f"{int(m.get('TN', 0)):,}", f"{int(m.get('FP', 0)):,}",
                f"{int(m.get('FN', 0)):,}", f"{int(m.get('TP', 0)):,}",
                f"{float(m.get('precision', 0.0)):.4f}", f"{float(m.get('recall', 0.0)):.4f}",
                f"{float(m.get('f1', 0.0)):.4f}", f"{float(m.get('fpr', 0.0)):.4f}",
            ))

        ct = self.eval_class_tree
        ct.delete(*ct.get_children())
        for i, row in enumerate(r.get("per_class", [])):
            tags = ("suspicious",) if str(row.get("class")) == "BENIGN" else ()
            ct.insert("", "end", iid=f"c{i}", tags=tags, values=(
                str(row.get("class", "")), f"{int(row.get('support', 0)):,}",
                f"{float(row.get('anomaly_rate', 0.0)):.4f}",
                f"{float(row.get('rule_rate', 0.0)):.4f}",
                f"{float(row.get('hybrid_rate', 0.0)):.4f}",
            ))

        rt = self.eval_rule_tree
        rt.delete(*rt.get_children())
        for i, row in enumerate(r.get("rules", [])):
            rt.insert("", "end", iid=f"ra{i}", values=(
                str(row.get("rule_id", "")), str(row.get("severity", "")),
                f"{int(row.get('triggered', 0)):,}", f"{int(row.get('true_attacks', 0)):,}",
                f"{int(row.get('false_positives', 0)):,}",
                f"{float(row.get('precision', 0.0)):.4f}", f"{float(row.get('recall', 0.0)):.4f}",
            ))

        c = r.get("consistency_with_saved_results", {}) or {}
        self.eval_status.configure(
            text=f"{int(r.get('rows', 0)):,} test flows · threshold "
                 f"{float(r.get('anomaly_threshold', 0.0)):.6f} · reproduces saved results: "
                 f"{c.get('all_match')}"
        )
        am = c.get("anomaly_test", {}) or {}
        rm = c.get("rule_test", {}) or {}
        self.eval_consistency_lbl.configure(
            text="Consistency check against outputs/results.json — "
                 f"anomaly test: matches={am.get('matches')} (max |diff|={am.get('max_abs_diff')}); "
                 f"rule test: matches={rm.get('matches')} (max |diff|={rm.get('max_abs_diff')}); "
                 f"all saved metrics reproduced exactly: {c.get('all_match')}."
        )
        self.eval_metrics_img.set_image(out_dir / "ids_engine_metrics_test.png")
        self.eval_conf_img.set_image(out_dir / "ids_engine_confusion_matrices_test.png")

    def _run_eval(self) -> None:
        if self._busy:
            return
        if self.engine is None:
            messagebox.showerror("Engine not loaded",
                                 f"The trained model could not be loaded:\n{self.engine_error}")
            return
        out = str(DEFAULT_EVAL_OUT)
        self._set_busy(True, "Evaluating on the held-out test set (about 10 seconds)...")

        def worker() -> None:
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    code = ids_engine.main(["evaluate", "--output-dir", out])
                self._queue.put(("eval_done", code, buf.getvalue()))
            except Exception as exc:
                self._queue.put(("error", "Evaluation", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    # -- existing scan loader ---------------------------------------------
    def _load_existing_scan(self) -> None:
        out_dir = DEFAULT_SCAN_OUT
        alerts_path = out_dir / "alerts.csv"
        decisions_path = out_dir / "flow_decisions.csv"
        summary_path = out_dir / "summary.json"
        if not (alerts_path.exists() and decisions_path.exists() and summary_path.exists()):
            return
        try:
            alerts = pd.read_csv(alerts_path)
            decisions = pd.read_csv(decisions_path, low_memory=False)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.alerts_df = alerts
        self.decisions_df = decisions
        self.scan_out_dir = out_dir
        self.scan_summary = summary
        self._update_scan_cards(summary)
        self._populate_top(summary.get("top_suspicious_flows", []))
        source_name = Path(str(summary.get("input", "previous scan"))).name or "previous scan"
        self.scan_note.configure(
            text=f"Last scan: {source_name} · mode: {summary.get('mode', 'hybrid')}"
        )
        self.view_results_btn.state(["!disabled"])
        self._refresh_result_filters()
        self._refresh_alerts()
        self._refresh_decisions()

    # -- Model Info page ---------------------------------------------------
    def _build_model_page(self, parent: tk.Frame) -> tk.Frame:
        page = tk.Frame(parent, bg=BG)
        self._page_header(
            page, "Model & artifacts",
            "Trained anomaly detector, preprocessing, threshold, rules and feature manifest "
            "loaded by the IDS engine (no retraining).",
        )
        body = tk.Frame(page, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1)

        left = tk.Frame(body, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        right = tk.Frame(body, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")

        inner = tk.Frame(left, bg=CARD)
        inner.pack(fill="both", expand=True, padx=16, pady=14)
        ttk.Label(inner, text="Loaded artifacts", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 10))
        grid = tk.Frame(inner, bg=CARD)
        grid.pack(fill="x")
        grid.grid_columnconfigure(1, weight=1)
        rows = [
            ("model", "Anomaly model"), ("estimators", "Estimators"),
            ("scaler", "Preprocessing"), ("features", "Features"),
            ("threshold", "Anomaly threshold"), ("selection", "Threshold selection"),
            ("score", "Score definition"), ("rules", "Rules loaded"),
            ("model_dir", "Model folder"), ("rules_path", "Rules file"),
        ]
        for i, (key, label) in enumerate(rows):
            var = tk.StringVar(value="—")
            self.model_vars[key] = var
            tk.Label(grid, text=label, bg=CARD, fg=MUTED, font=F_SMALL, anchor="nw").grid(
                row=i, column=0, sticky="nw", padx=(0, 12), pady=3)
            tk.Label(grid, textvariable=var, bg=CARD, fg=TEXT, font=F_SMALL, anchor="w",
                     justify="left", wraplength=320).grid(row=i, column=1, sticky="w", pady=3)
        tk.Frame(inner, bg=BORDER, height=1).pack(fill="x", pady=(12, 10))
        ttk.Label(inner, text="Artifact files", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 6))
        self.model_vars["files"] = tk.StringVar(value="")
        tk.Label(inner, textvariable=self.model_vars["files"], bg=CARD, fg=TEXT,
                 font=("Consolas", 9), anchor="w", justify="left").pack(fill="x")

        rinner = tk.Frame(right, bg=CARD)
        rinner.pack(fill="both", expand=True, padx=16, pady=14)
        self.features_title = ttk.Label(rinner, text="Model features", style="CardTitle.TLabel")
        self.features_title.pack(anchor="w", pady=(0, 8))
        self.features_tree = self._make_tree(
            rinner, ("idx", "feature"), {"idx": "#", "feature": "Feature"},
            {"idx": 45, "feature": 300}, height=20, padx=0, pady=0,
        )
        return page

    @staticmethod
    def _display_path(value) -> str:
        """Show paths relative to the project root when possible."""
        try:
            return Path(value).resolve().relative_to(ROOT).as_posix() or "."
        except Exception:
            return str(value)

    def _refresh_model_info(self) -> None:
        if not self.model_vars:
            return
        if self.engine is not None:
            if not self._features:
                self._features = list(self.engine.features)
            d = self.engine.describe()
            self.model_vars["model"].set(str(d.get("anomaly_model", "—")))
            self.model_vars["estimators"].set(str(d.get("n_estimators", "—")))
            self.model_vars["scaler"].set(str(d.get("scaler", "—")))
            self.model_vars["features"].set(str(d.get("feature_count", "—")))
            self.model_vars["threshold"].set(f"{float(d.get('threshold', 0.0)):.6f}")
            self.model_vars["selection"].set(str(d.get("threshold_selection", "—")))
            self.model_vars["score"].set(str(d.get("score_definition", "—")))
            self.model_vars["rules"].set(str(len(d.get("rules", []))))
            self.model_vars["model_dir"].set(self._display_path(d.get("model_dir", "")))
            self.model_vars["rules_path"].set(self._display_path(d.get("rules_path", "")))
        else:
            self.model_vars["model"].set("Engine failed to load")
            self.model_vars["score"].set(str(self.engine_error or ""))
            for key in ("estimators", "scaler", "features", "threshold", "selection",
                        "rules", "model_dir", "rules_path"):
                self.model_vars[key].set("—")

        lines = []
        for rel in ("models/scaler.joblib", "models/isolation_forest.joblib",
                    "models/threshold.json", "models/features.json", "outputs/rules.json"):
            p = ROOT / rel
            if p.exists():
                size = p.stat().st_size
                size_txt = f"{size / 1024:,.1f} KB" if size < 1024 * 1024 else f"{size / (1024 * 1024):,.2f} MB"
                lines.append(f"{rel:<36}{size_txt:>12}")
            else:
                lines.append(f"{rel:<36}{'missing':>12}")
        self.model_vars["files"].set("\n".join(lines))

        ft = getattr(self, "features_tree", None)
        if ft is not None:
            ft.delete(*ft.get_children())
            for i, feat in enumerate(self._features):
                ft.insert("", "end", iid=f"f{i}", values=(i + 1, feat))
            self.features_title.configure(
                text=f"Model features ({len(self._features)}) — passed to the scaler in this order"
            )


def main() -> int:
    try:
        app = IDSGui()
    except Exception as exc:  # pragma: no cover
        print(f"Failed to start the IDS GUI: {exc}", file=sys.stderr)
        raise
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
