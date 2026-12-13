"""Metrics for Module 2 (Reference section 5), shared by the TF-IDF baseline and the QLoRA model.

All functions take y (0/1 array) and p (P(scam) array). Slices with only one class return NaN for
the threshold-free metrics instead of crashing, because small Arabic slices can be one-sided.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def _two_classes(y) -> bool:
    return len(np.unique(y)) == 2


def recall_at_fpr(y, p, fpr: float = 0.01) -> float:
    """Highest recall reachable while the false-positive rate stays at or below `fpr`."""
    if not _two_classes(y):
        return float("nan")
    f, t, _ = roc_curve(y, p)
    return float(t[f <= fpr].max())


def threshold_at_fpr(y, p, fpr: float = 0.02) -> float:
    """tau*: the lowest threshold whose false-positive rate is at most `fpr` (highest recall)."""
    f, _, thr = roc_curve(y, p)
    ok = np.where(f <= fpr)[0]
    return float(thr[ok.max()])


def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def evaluate(y, p, threshold: float = 0.5) -> dict[str, float]:
    """The metric set from section 5 for one slice."""
    y, p = np.asarray(y), np.asarray(p, float)
    pred = (p >= threshold).astype(int)
    two = _two_classes(y)
    return {
        "n": int(len(y)), "n_scam": int(y.sum()),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if two else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if two else float("nan"),
        "recall@1%fpr": recall_at_fpr(y, p, 0.01),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


def bootstrap_ci(y, p, metric: Callable[[np.ndarray, np.ndarray], float], n_boot: int = 1000,
                 seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """95% percentile bootstrap interval (1,000 resamples) for one metric."""
    y, p = np.asarray(y), np.asarray(p, float)
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if _two_classes(y[i]):
            vals.append(metric(y[i], p[i]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def report_by(df: pd.DataFrame, p_col: str, by: list[str], threshold: float = 0.5) -> pd.DataFrame:
    """One row of metrics per group (for example by lang, source, origin or length bucket)."""
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **evaluate(g["label"].to_numpy(), g[p_col].to_numpy(), threshold)})
    return pd.DataFrame(rows).round(4)


def length_bucket(n_words: pd.Series) -> pd.Series:
    """Section 5 length buckets: under 20, 20 to 100, 100 to 300, over 300 words."""
    return pd.cut(n_words, [-1, 19, 100, 300, 10**9], labels=["<20", "20-100", "100-300", ">300"])


def paired_bootstrap_diff(y, p_a, p_b, metric: Callable[[np.ndarray, np.ndarray], float], n_boot: int = 1000,
                          seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """metric(A) - metric(B) on the same rows, with a 95% bootstrap interval of the difference.

    Both models are scored on the SAME resampled rows, so the interval says whether A really beats B,
    not just whether the two numbers differ. If the interval contains 0, the difference is noise.
    Returns (difference, low, high).
    """
    y, a, b = np.asarray(y), np.asarray(p_a, float), np.asarray(p_b, float)
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        if _two_classes(y[i]):
            diffs.append(metric(y[i], a[i]) - metric(y[i], b[i]))
    point = metric(y, a) - metric(y, b)
    if not diffs:
        return float(point), float("nan"), float("nan")
    return float(point), float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))
