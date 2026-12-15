"""Phase 4 exports for Module 5 and the drift engine (Reference section 8), with the H1-H6 checks.

Only the serving-configuration model (full-precision base + merged adapter) may produce these files.
Holdout feeds calibration and the drift baseline; test feeds one final check of Module 5.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_file(weights_dir: str | Path) -> Path:
    d = Path(weights_dir)
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"no adapter_model.* in {d}")


def build_manifest(*, weights_dir, run_name: str, config: dict, table_hash: str, git_commit: str,
                   holdout_df: pd.DataFrame, max_length: int, truncation: str, serving_dtype: str = "float32") -> dict[str, Any]:
    counts = holdout_df.groupby(["lang", "label"]).size()
    by_lang: dict[str, dict[str, int]] = {}
    for (lang, label), n in counts.items():
        by_lang.setdefault(str(lang), {})[str(int(label))] = int(n)
    af = adapter_file(weights_dir)
    return {"adapter_file": af.name, "adapter_sha256": sha256_file(af), "run_name": run_name, "config": config,
            "data_table_hash": table_hash, "git_commit": git_commit,
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_holdout": int(len(holdout_df)),
            "label_counts_by_lang": by_lang, "max_length": int(max_length), "truncation": truncation,
            "serving_dtype": serving_dtype}


def write_exports(out_dir: str | Path, *, holdout_df: pd.DataFrame, p_holdout, test_df: pd.DataFrame, p_test,
                  manifest: dict) -> dict[str, Path]:
    out = Path(out_dir)
    (out / "baseline_distributions").mkdir(parents=True, exist_ok=True)
    ph = np.asarray(p_holdout, dtype=np.float32)
    np.save(out / "P_text_holdout.npy", ph)
    np.save(out / "y_holdout.npy", holdout_df["label"].to_numpy().astype(np.int8))
    holdout_df[["id", "lang", "origin", "source"]].to_csv(out / "holdout_index.csv", index=False, encoding="utf-8")
    np.save(out / "P_text_test.npy", np.asarray(p_test, dtype=np.float32))
    np.save(out / "y_test.npy", test_df["label"].to_numpy().astype(np.int8))
    lang = holdout_df["lang"].to_numpy()
    for group, mask in (("all", np.ones(len(ph), bool)), ("ar", lang == "ar"), ("latin", lang == "latin"), ("mixed", lang == "mixed")):
        np.save(out / "baseline_distributions" / f"p_text_holdout_{group}.npy", ph[mask])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return {p.name: p for p in sorted(out.rglob("*")) if p.is_file()}


def check_exports(out_dir: str | Path, holdout_df: pd.DataFrame, weights_dir: str | Path, reference_auc: float, *,
                  predict_fn: Callable[[str], float] | None = None, second_probs=None,
                  n_samples: int = 20, seed: int = 42) -> list[dict[str, Any]]:
    """H1-H6. `predict_fn(text) -> probability` should be the real predict_text (H3); `second_probs` is a second
    full pass over the holdout with the same model (H6, identical to 1e-6)."""
    out = Path(out_dir)
    p = np.load(out / "P_text_holdout.npy")
    y = np.load(out / "y_holdout.npy")
    idx = pd.read_csv(out / "holdout_index.csv")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    res = []

    def add(tid, name, ok, detail):
        res.append({"id": tid, "test": name, "passed": bool(ok), "detail": detail})

    add("H1", "shape and type", p.dtype == np.float32 and p.shape == (len(holdout_df),) and idx["id"].is_unique
        and len(idx) == len(holdout_df), f"dtype {p.dtype}, shape {p.shape}, rows {len(holdout_df)}, ids unique {idx['id'].is_unique}")
    add("H2", "range", bool(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()), f"min {p.min():.6f}, max {p.max():.6f}")

    if predict_fn is None:
        add("H3", "order", False, "skipped: no predict_fn given")
    else:
        rows = np.random.RandomState(seed).choice(len(holdout_df), min(n_samples, len(holdout_df)), replace=False)
        diffs = [abs(float(predict_fn(holdout_df["text"].iloc[i])) - float(p[i])) for i in rows]
        add("H3", "order", max(diffs) <= 1e-4, f"max difference over {len(rows)} rows: {max(diffs):.2e}")

    want = holdout_df.groupby(["lang", "label"]).size().to_dict()
    got = pd.DataFrame({"lang": idx["lang"], "label": y}).groupby(["lang", "label"]).size().to_dict()
    add("H4", "labels", want == got, f"{len(want)} (language, label) cells compared")

    auc = float(roc_auc_score(y, p))
    add("H5", "metric match", abs(auc - reference_auc) <= 1e-6, f"export AUC {auc:.8f} vs evaluation {reference_auc:.8f}")

    same_hash = manifest["adapter_sha256"] == sha256_file(adapter_file(weights_dir))
    stable = True if second_probs is None else bool(np.abs(np.asarray(second_probs, np.float64) - p).max() <= 1e-6)
    add("H6", "provenance", same_hash and stable,
        f"manifest hash matches adapter: {same_hash}; second pass identical to 1e-6: {'not checked' if second_probs is None else stable}")
    return res
