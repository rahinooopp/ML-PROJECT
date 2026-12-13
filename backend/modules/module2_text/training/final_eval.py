"""Phase 4: the one test pass, its tables and the gate report (Reference section 5).

open_test_once() writes a log line the first time and refuses afterwards, so the test split is opened once
(risk 10: "more than one log line" means the test set was looked at repeatedly).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .metrics import bootstrap_ci, evaluate, length_bucket, report_by


def open_test_once(log_path: str | Path, note: str, force: bool = False) -> None:
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {note}\n"
    if p.exists() and p.read_text(encoding="utf-8").strip():
        if not force:
            raise RuntimeError(f"The test split was already opened:\n{p.read_text(encoding='utf-8')}"
                               "Do not tune on it. If a run crashed before results were saved, call with force=True; the extra line is part of the record.")
        with p.open("a", encoding="utf-8") as f:
            f.write(line)
        return
    p.write_text(line, encoding="utf-8")


def test_tables(df: pd.DataFrame, p, threshold: float = 0.5) -> dict[str, pd.DataFrame]:
    """Section 5 protocol: every metric per language, origin, source and length bucket."""
    d = df.assign(p=np.asarray(p, float), bucket=length_bucket(df["n_words"]).astype(str))
    return {"by_lang": report_by(d, "p", ["lang"], threshold), "by_origin": report_by(d, "p", ["origin"], threshold),
            "by_source": report_by(d, "p", ["source", "origin"], threshold), "by_bucket": report_by(d, "p", ["lang", "bucket"], threshold)}


def ci_table(df: pd.DataFrame, p, langs: Sequence[str] = ("latin", "ar"), n_boot: int = 1000) -> pd.DataFrame:
    """95% bootstrap intervals (1,000 resamples) for Macro-F1 and ROC-AUC per language."""
    p = np.asarray(p, float)
    f1 = lambda y, q: evaluate(y, q)["macro_f1"]
    auc = lambda y, q: evaluate(y, q)["roc_auc"]
    rows = []
    for lang in langs:
        m = (df["lang"] == lang).to_numpy()
        if m.sum() == 0:
            continue
        y = df["label"].to_numpy()[m]
        rows.append({"lang": lang, "n": int(m.sum()), "macro_f1": round(f1(y, p[m]), 4),
                     "f1_ci": tuple(round(v, 4) for v in bootstrap_ci(y, p[m], f1, n_boot)),
                     "roc_auc": round(auc(y, p[m]), 4), "auc_ci": tuple(round(v, 4) for v in bootstrap_ci(y, p[m], auc, n_boot))})
    return pd.DataFrame(rows)


def seed_table(df: pd.DataFrame, probs_by_seed: dict[str, Any], langs: Sequence[str] = ("latin", "ar")) -> pd.DataFrame:
    """Macro-F1 per language for each seed, plus mean and standard deviation (E5)."""
    rows = []
    for name, p in probs_by_seed.items():
        p = np.asarray(p, float)
        rows.append({"run": name, **{l: evaluate(df["label"].to_numpy()[(df["lang"] == l).to_numpy()],
                                                  p[(df["lang"] == l).to_numpy()])["macro_f1"] for l in langs}})
    t = pd.DataFrame(rows).set_index("run")
    t.loc["mean"] = t.mean()
    t.loc["sd"] = t.iloc[:-1].std(ddof=1)
    return t.round(4)


def gate_report(df: pd.DataFrame, p, probs_by_seed: dict[str, Any], *, e8_diff_points: float | None,
                train_val_gap: float | None) -> list[dict[str, Any]]:
    """The acceptance gates of section 5 on the test split. passed=None means "not evaluated" (see the report notes)."""
    p = np.asarray(p, float)
    y = df["label"].to_numpy()
    lang = df["lang"].to_numpy()
    m = {l: evaluate(y[lang == l], p[lang == l]) for l in ("latin", "ar") if (lang == l).any()}
    sd = seed_table(df, probs_by_seed).loc["sd"] if len(probs_by_seed) >= 2 else None
    overall = evaluate(y, p)["macro_f1"]
    long_mask = (length_bucket(df["n_words"]).astype(str) == ">300").to_numpy()
    long_f1 = evaluate(y[long_mask], p[long_mask])["macro_f1"] if long_mask.sum() >= 30 and len(set(y[long_mask])) == 2 else float("nan")
    g = lambda tid, name, value, gate, ok, kind: {"id": tid, "test": name, "value": value, "gate": gate, "passed": ok, "type": kind}
    return [
        g("E1", "English Macro-F1 and ROC-AUC", f"{m['latin']['macro_f1']:.4f} / {m['latin']['roc_auc']:.4f}", ">= 0.97 and >= 0.99",
          m["latin"]["macro_f1"] >= 0.97 and m["latin"]["roc_auc"] >= 0.99, "Must"),
        g("E2", "Arabic Macro-F1 and ROC-AUC", f"{m['ar']['macro_f1']:.4f} / {m['ar']['roc_auc']:.4f}", ">= 0.90 and >= 0.96",
          m["ar"]["macro_f1"] >= 0.90 and m["ar"]["roc_auc"] >= 0.96, "Must"),
        g("E3", "Recall at 1% false positives (English / Arabic)", f"{m['latin']['recall@1%fpr']:.3f} / {m['ar']['recall@1%fpr']:.3f}",
          ">= 0.95 / >= 0.85", m["latin"]["recall@1%fpr"] >= 0.95 and m["ar"]["recall@1%fpr"] >= 0.85, "Should"),
        g("E5", "Seed stability (sd of Macro-F1, English / Arabic)", "n/a" if sd is None else f"{sd['latin']:.4f} / {sd['ar']:.4f}",
          "<= 0.01 each", None if sd is None else bool(sd["latin"] <= 0.01 and sd["ar"] <= 0.01), "Must"),
        g("E6", "Train minus val gap (best step)", "n/a" if train_val_gap is None else f"{train_val_gap:.4f}", "<= 0.03",
          None if train_val_gap is None else train_val_gap <= 0.03, "Should"),
        g("E8", "Serving vs training Macro-F1 (points)", "n/a" if e8_diff_points is None else f"{e8_diff_points:.3f}", "<= 1.0",
          None if e8_diff_points is None else e8_diff_points <= 1.0, "Must"),
        g("E9", "Over-300-word emails within 5 points of overall", "n/a" if np.isnan(long_f1) else f"{long_f1:.4f} vs {overall:.4f}",
          "gap <= 0.05", None if np.isnan(long_f1) else abs(overall - long_f1) <= 0.05, "Should"),
        g("E10", "Brier / ECE reported (raw, before Module 5 recalibration)", f"{evaluate(y, p)['brier']:.4f} / {evaluate(y, p)['ece']:.4f}", "report", True, "Report"),
        g("E4", "Cross-source English test", "not run", "no independent email source available", None, "Should"),
        g("E7", "Beats the baseline on two of: native Arabic, cross-source, challenge sets", "not evaluable", "no native Arabic test, no cross-source set, no challenge sets", None, "Should"),
    ]
