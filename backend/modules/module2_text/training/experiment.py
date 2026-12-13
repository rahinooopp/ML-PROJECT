"""One training experiment end to end, so an accuracy sweep is a loop (Reference section 5, ablations).

run_experiment(...) = tokenize -> build LoRA/QLoRA model -> train -> serving-config check (E8) ->
save val probabilities and a run record. The run record is written LAST, so its presence means the run
finished: re-running a queue after a Colab disconnect skips finished runs and resumes a half-done one
from its last checkpoint.

Needs torch/peft/a GPU; the parts that do not (skipping, summaries) are unit-tested.
"""
from __future__ import annotations

import dataclasses
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import CFG
from . import train as T
from .metrics import evaluate


def run_name(tag: str, quantize_4bit: bool, max_length: int, truncation: str, seed: int) -> str:
    return f"xlmr_{'qlora' if quantize_4bit else 'lora16'}_len{max_length}_{truncation}_{tag}_seed{seed}"


def summarize(rec: dict[str, Any]) -> dict[str, Any]:
    hist = rec.get("history") or [{}]
    best = max(hist, key=lambda r: r.get("score", -1))
    return {"run": rec.get("run_name"), "tag": rec.get("tag"), "best_step": best.get("step"),
            "score": best.get("score"), "f1_latin": best.get("f1_latin"), "f1_ar": best.get("f1_ar"),
            "gap": best.get("gap"), "e8_diff_points": rec.get("e8_diff_points"),
            "adapter_mb": rec.get("adapter_mb"), "minutes": rec.get("minutes")}


def probe_rows(train_df: pd.DataFrame, n_latin: int = 800, n_ar: int = 200, seed: int = 1) -> pd.DataFrame:
    """A fixed sample of TRAIN rows scored at every evaluation (for the train-minus-val gap, test E6)."""
    parts = []
    for lang, n in (("latin", n_latin), ("ar", n_ar)):
        d = train_df[train_df["lang"] == lang]
        parts.append(d.sample(min(n, len(d)), random_state=seed))
    return pd.concat(parts).reset_index(drop=True)


def load_val_probs(out_root: str | Path, name: str) -> np.ndarray:
    return np.load(Path(out_root) / name / "val_probs.npy")


def run_experiment(*, tag: str, train_df: pd.DataFrame, val_df: pd.DataFrame, table_hash: str,
                   out_root: str | Path, repo: str | Path, max_length: int = 256, truncation: str = "head",
                   quantize_4bit: bool = False, overrides: dict[str, Any] | None = None,
                   device: str = "cuda", log=print) -> dict[str, Any]:
    cfg = dataclasses.replace(CFG, **(overrides or {}))
    name = run_name(tag, quantize_4bit, max_length, truncation, cfg.seed)
    out = Path(out_root) / name
    rec_path = out / "run_record.json"
    if rec_path.exists():
        log(f"[{name}] already finished, skipping")
        return summarize(json.loads(rec_path.read_text(encoding="utf-8")))

    import torch
    from ..qlora_model import adapter_size_mb, build_training_model, check_parameter_count, load_inference_model
    from ..tokenizer import TextTokenizer

    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    T.set_seed(cfg.seed)                                  # before the model is built: LoRA and head initialisation are random
    log(f"[{name}] tokenizing")
    tk = TextTokenizer.from_pretrained(cfg.base_model, max_length=max_length, truncation=truncation)
    enc_tr, enc_va = tk.encode_many(train_df["text"]), tk.encode_many(val_df["text"])
    probe = probe_rows(train_df)
    probe_enc = tk.encode_many(probe["text"])

    model = build_training_model(cfg, quantize_4bit=quantize_4bit, device=device)
    counts = check_parameter_count(model, expected=None)
    log(f"[{name}] trainable {counts['trainable']:,} of {counts['total']:,}")
    history = T.train_model(model, enc_tr, train_df["label"].tolist(), train_df["lang"].tolist(), enc_va, val_df,
                            out_dir=out, pad_id=tk.pad_id, cfg=cfg, class_w=T.class_weights(train_df["label"]),
                            device=device, probe=(probe_enc, probe), log=log)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # E8: the serving configuration (full-precision base + merged adapter) must match training-time scoring
    serving = load_inference_model(out / "best_adapter", cfg, device=device)
    probs = T.predict_probs(serving, enc_va, tk.pad_id, device=device, use_amp=False)
    np.save(out / "val_probs.npy", probs)
    ids_path = Path(out_root) / "val_ids.csv"
    if not ids_path.exists():
        pd.DataFrame({"id": val_df["id"]}).to_csv(ids_path, index=False)
    best = max(history, key=lambda r: r["score"])
    e8 = abs(evaluate(val_df["label"].to_numpy(), probs)["macro_f1"] - best["val_macro_f1"]) * 100
    del serving
    gc.collect()
    torch.cuda.empty_cache()

    T.write_run_record(rec_path, run_name=name, cfg=cfg, table_hash=table_hash, quantize_4bit=quantize_4bit,
                       max_length=max_length, truncation=truncation, history=history, repo=Path(repo),
                       extra={"tag": tag, "overrides": {k: str(v) for k, v in (overrides or {}).items()},
                              "trainable": counts["trainable"], "adapter_mb": round(adapter_size_mb(out / "best_adapter"), 2),
                              "e8_diff_points": round(e8, 3), "minutes": round((time.perf_counter() - t0) / 60, 1)})
    return summarize(json.loads(rec_path.read_text(encoding="utf-8")))


def val_errors(df: pd.DataFrame, probs, threshold: float = 0.5, n: int | None = 40, text_chars: int = 220) -> pd.DataFrame:
    """Misclassified rows, most confident mistakes first. Read these to separate wrong labels from real model errors."""
    d = df.assign(p=np.asarray(probs, float))
    err = d[(d["p"] >= threshold).astype(int) != d["label"]].copy()
    err["confidence"] = (err["p"] - 0.5).abs().round(3)
    err["p"] = err["p"].round(3)
    err["text"] = err["text"].str[:text_chars]
    err = err.sort_values("confidence", ascending=False)[["id", "lang", "source", "label", "p", "confidence", "text"]]
    return err.head(n) if n else err
