"""Phase 3 training for Module 2 (Reference section 4).

The helpers at the top are pure Python/numpy and unit-tested. `train_model` and `predict_probs` need
torch, peft and a GPU, so they are exercised by the smoke test in the training notebook on Colab.

Choices that go beyond the doc, so you can challenge them:
  * Model selection and early stopping use the MEAN of per-language val Macro-F1 (latin and ar).
    Overall Macro-F1 would be ~87% English and would hide Arabic problems.
  * Checkpoints: the best adapter is written the moment val improves; `last.pt` (trainable weights,
    optimizer, scheduler, scaler, position in the epoch) is written at every evaluation, so a dropped
    Colab session resumes exactly where it stopped.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd

from ..config import CFG, Module2Config
from .metrics import evaluate


# --------------------------------------------------------------------- helpers
def arabic_factor(lang: Sequence[str], min_share: float) -> float:
    """How many times Arabic rows are repeated per epoch so that they make up `min_share` (1.0 = no change)."""
    lang = np.asarray(lang)
    n_ar, n = int((lang == "ar").sum()), len(lang)
    if n_ar == 0 or n_ar / n >= min_share:
        return 1.0
    return (n - n_ar) * min_share / (1 - min_share) / n_ar


def epoch_order(lang: Sequence[str], seed: int, epoch: int,
                min_share: float = CFG.min_arabic_share_train) -> tuple[np.ndarray, float]:
    """Row positions for one epoch (Arabic oversampled if under `min_share`) and the factor used. Deterministic."""
    lang = np.asarray(lang)
    rng = np.random.RandomState(seed * 1000 + epoch)
    ar, other = np.where(lang == "ar")[0], np.where(lang != "ar")[0]
    f = arabic_factor(lang, min_share)
    whole = int(math.floor(f))
    parts = [other] + [ar] * whole
    extra = int(round((f - whole) * len(ar)))
    if extra > 0:
        parts.append(rng.choice(ar, extra, replace=False))
    order = np.concatenate(parts)
    rng.shuffle(order)
    return order, f


def class_weights(labels: Sequence[int]) -> list[float] | None:
    """Balanced weights, but only if the train label ratio is worse than 60/40 (section 4)."""
    y = np.asarray(labels)
    share = float(y.mean())
    if max(share, 1 - share) <= 0.6:
        return None
    n = len(y)
    return [n / (2 * int((y == 0).sum())), n / (2 * int((y == 1).sum()))]


def selection_score(val_df: pd.DataFrame, probs: np.ndarray, min_rows: int = 20) -> float:
    """Mean of per-language Macro-F1 over latin and ar (falls back to overall if neither has enough rows)."""
    y = val_df["label"].to_numpy()
    scores = []
    for lang in ("latin", "ar"):
        m = (val_df["lang"] == lang).to_numpy()
        if m.sum() >= min_rows:
            scores.append(evaluate(y[m], probs[m])["macro_f1"])
    return float(np.mean(scores)) if scores else float(evaluate(y, probs)["macro_f1"])


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-7) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def iter_batches(encoded: Sequence, labels: Sequence[int] | None, order: Sequence[int], batch_size: int,
                 pad_id: int) -> Iterator[dict[str, Any]]:
    """Dynamic-padded batches (python lists) following `order`."""
    for i in range(0, len(order), batch_size):
        idx = list(order[i:i + batch_size])
        longest = max(len(encoded[j].input_ids) for j in idx)
        yield {
            "idx": idx,
            "input_ids": [encoded[j].input_ids + [pad_id] * (longest - len(encoded[j].input_ids)) for j in idx],
            "attention_mask": [encoded[j].attention_mask + [0] * (longest - len(encoded[j].attention_mask)) for j in idx],
            "labels": [int(labels[j]) for j in idx] if labels is not None else None,
        }


def _git_commit(repo: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or "no-git"
    except Exception:
        return "no-git"


def write_run_record(path: str | Path, *, run_name: str, cfg: Module2Config, table_hash: str, quantize_4bit: bool,
                     max_length: int, truncation: str, history: list[dict], repo: Path, extra: dict | None = None) -> dict:
    """One record per run: seed, config, data-file hash, git commit, pip freeze and val metrics."""
    rec = {
        "run_name": run_name, "seed": cfg.seed, "quantize_4bit": quantize_4bit,
        "max_length": max_length, "truncation": truncation, "data_table_hash": table_hash,
        "git_commit": _git_commit(repo),
        "config": {k: str(v) for k, v in asdict(cfg).items()},
        "pip_freeze": subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines(),
        "history": history, **(extra or {}),
    }
    Path(path).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    return rec


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (CPU and GPU). Same seed gives near-identical runs (GPU kernels are not bit-exact)."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------ torch parts
def predict_probs(model, encoded: Sequence, pad_id: int, device: str = "cuda", use_amp: bool = True,
                  batch_size: int = 64) -> np.ndarray:
    """P(scam) for every item, in the original order. Batches are length-sorted for speed."""
    import torch

    model.eval()
    out = np.zeros(len(encoded), dtype=np.float64)
    order = np.argsort([len(e.input_ids) for e in encoded])
    with torch.no_grad():
        for b in iter_batches(encoded, None, order, batch_size, pad_id):
            ids = torch.tensor(b["input_ids"], device=device)
            mask = torch.tensor(b["attention_mask"], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp and device == "cuda"):
                logits = model(input_ids=ids, attention_mask=mask).logits
            out[b["idx"]] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    return out


class WeightEma:
    """Exponential moving average of the trainable weights (about 1.2M values).

    Why: validation scores jump by 1-3 Arabic points between evaluations of ONE run, because the weights
    wobble from step to step. Averaging the last ~200 steps removes most of that wobble (this is the doc's
    "average the weights of the last checkpoints" fallback for E5, done continuously). It costs nothing at
    serving time: the saved adapter has the same size and shape.
    Written against plain tensor methods (detach, clone, mul_, add_, copy_) so it can be unit-tested.
    """

    def __init__(self, params, decay: float = 0.995):
        self.decay = decay
        self.shadow = [p.detach().clone() for p in params]
        self._backup = None

    def update(self, params, step: int) -> None:
        d = min(self.decay, (1 + step) / (10 + step))          # warm-up: follow the weights closely at the start
        for s, p in zip(self.shadow, params):
            s.mul_(d).add_(p.detach(), alpha=1 - d)

    def swap_in(self, params) -> None:
        """Put the averaged weights into the model (keeping a copy of the raw ones)."""
        self._backup = [p.detach().clone() for p in params]
        for p, s in zip(params, self.shadow):
            p.data.copy_(s)

    def restore(self, params) -> None:
        for p, b in zip(params, self._backup):
            p.data.copy_(b)
        self._backup = None

    def state(self):
        return [s.detach().clone().cpu() for s in self.shadow]

    def load(self, tensors) -> None:
        for s, t in zip(self.shadow, tensors):
            s.copy_(t)


def train_model(model, encoded_train: Sequence, y_train: Sequence[int], lang_train: Sequence[str],
                encoded_val: Sequence, val_df: pd.DataFrame, *, out_dir: str | Path, pad_id: int,
                cfg: Module2Config = CFG, class_w: list[float] | None = None, max_steps: int | None = None,
                device: str = "cuda", use_amp: bool = True, resume: bool = True, log=print,
                probe: tuple[Sequence, pd.DataFrame] | None = None) -> list[dict]:
    """Train with AdamW, warmup + linear decay, gradient accumulation, periodic val evaluation,
    early stopping, and resumable checkpoints. Returns the evaluation history.

    `probe` = (encoded rows, DataFrame) of a few hundred TRAIN rows. It is scored at every evaluation so the
    history shows the train-minus-val gap (test E6: at most 3 points, i.e. 0.03)."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from torch import nn
    from transformers import get_linear_schedule_with_warmup

    set_seed(cfg.seed)                                     # dropout and anything random inside the loop
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:                                       # GradScaler cannot unscale fp16 gradients
        if p.dtype != torch.float32:
            p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    ema = WeightEma(params, cfg.ema_decay) if cfg.ema_decay > 0 else None

    first_order, factor = epoch_order(lang_train, cfg.seed, 0, cfg.min_arabic_share_train)
    micro_per_epoch = math.ceil(len(first_order) / cfg.batch_size)
    steps_per_epoch = math.ceil(micro_per_epoch / cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.max_epochs
    if max_steps:
        total_steps = min(total_steps, max_steps)
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device == "cuda")
    weight = torch.tensor(class_w, dtype=torch.float32, device=device) if class_w else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    y_val = val_df["label"].to_numpy()
    log(f"Arabic oversampling factor {factor:.2f}; {steps_per_epoch} optimizer steps per epoch; "
        f"{total_steps} in total; class weights {class_w}")

    state = {"step": 0, "epoch": 0, "micro_pos": 0, "best": -1.0, "bad": 0, "history": []}
    last = out_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        set_peft_model_state_dict(model, ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        if ema is not None and ck.get("ema") is not None:
            ema.load(ck["ema"])
        log(f"Resumed at step {state['step']} (epoch {state['epoch']}, micro-batch {state['micro_pos']})")

    def evaluate_and_checkpoint() -> bool:
        if ema is not None:
            ema.swap_in(params)                            # everything below (scores, probe, saved adapter) uses the averaged weights
        try:
            probs = predict_probs(model, encoded_val, pad_id, device, use_amp)
            overall = evaluate(y_val, probs)
            score = selection_score(val_df, probs)
            rec = {"step": state["step"], "score": round(score, 4), "val_macro_f1": round(overall["macro_f1"], 4),
                   "val_roc_auc": round(overall["roc_auc"], 4), "val_loss": round(log_loss(y_val, probs), 4),
                   "train_loss": round(float(np.mean(run_loss)) if run_loss else float("nan"), 4)}
            for lang in ("latin", "ar"):
                m = (val_df["lang"] == lang).to_numpy()
                if m.sum() >= 20:
                    rec[f"f1_{lang}"] = round(evaluate(y_val[m], probs[m])["macro_f1"], 4)
            if probe is not None:
                probe_probs = predict_probs(model, probe[0], pad_id, device, use_amp)
                rec["train_probe_score"] = round(selection_score(probe[1], probe_probs), 4)
                rec["gap"] = round(rec["train_probe_score"] - rec["score"], 4)
            state["history"].append(rec)
            log(rec)
            if score > state["best"]:
                state["best"], state["bad"] = score, 0
                model.save_pretrained(out_dir / "best_adapter")
            else:
                state["bad"] += 1
        finally:
            if ema is not None:
                ema.restore(params)                        # training continues from the RAW weights
        torch.save({"model": get_peft_model_state_dict(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": state, "ema": ema.state() if ema is not None else None}, last)
        run_loss.clear()
        model.train()
        return state["bad"] >= cfg.early_stop_patience

    run_loss: list[float] = []
    model.train()
    t0, accum, stop = time.perf_counter(), 0, False
    while state["epoch"] < cfg.max_epochs and not stop:
        order, _ = epoch_order(lang_train, cfg.seed, state["epoch"], cfg.min_arabic_share_train)
        for micro, b in enumerate(iter_batches(encoded_train, y_train, order, cfg.batch_size, pad_id)):
            if micro < state["micro_pos"]:
                continue
            ids = torch.tensor(b["input_ids"], device=device)
            mask = torch.tensor(b["attention_mask"], device=device)
            y = torch.tensor(b["labels"], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp and device == "cuda"):
                logits = model(input_ids=ids, attention_mask=mask).logits
            loss = loss_fn(logits.float(), y) / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            run_loss.append(loss.detach().item() * cfg.grad_accum_steps)
            accum += 1
            state["micro_pos"] = micro + 1
            if accum == cfg.grad_accum_steps:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                accum, state["step"] = 0, state["step"] + 1
                if ema is not None:
                    ema.update(params, state["step"])
                if state["step"] % 50 == 0:
                    log(f"step {state['step']}/{total_steps}  loss {np.mean(run_loss[-50:]):.4f}  "
                        f"lr {sched.get_last_lr()[0]:.2e}  {time.perf_counter() - t0:.0f}s")
                at_end = max_steps is not None and state["step"] >= total_steps
                if state["step"] % cfg.eval_every_steps == 0 or at_end:
                    stop = evaluate_and_checkpoint() or at_end
                    if stop:
                        break
        else:
            state["epoch"] += 1
            state["micro_pos"] = 0
            continue
        break
    if not state["history"] or state["history"][-1]["step"] != state["step"]:
        evaluate_and_checkpoint()
    log(f"Done: {state['step']} steps in {time.perf_counter() - t0:.0f}s; best score {state['best']:.4f}")
    return state["history"]


def compare_runs(root: str | Path) -> pd.DataFrame:
    """One row per saved run (best evaluation of each), sorted by selection score. Reads run_record.json files."""
    rows = []
    for f in sorted(Path(root).glob("*/run_record.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        hist = rec.get("history") or []
        if not hist:
            continue
        best = max(hist, key=lambda r: r.get("score", -1))
        cfg = rec.get("config", {})
        rows.append({
            "run": rec.get("run_name"), "base": cfg.get("base_model"), "4bit": rec.get("quantize_4bit"),
            "len": rec.get("max_length"), "trunc": rec.get("truncation"), "r": cfg.get("lora_r"),
            "targets": "regex" if cfg.get("lora_target_regex") not in (None, "None") else "q,v",
            "lr": cfg.get("learning_rate"), "best_step": best.get("step"), "score": best.get("score"),
            "f1_latin": best.get("f1_latin"), "f1_ar": best.get("f1_ar"), "auc": best.get("val_roc_auc"),
            "val_loss": best.get("val_loss"), "gap": best.get("gap"),
        })
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def seed_summary(root: str | Path) -> pd.DataFrame:
    """Runs that differ only in seed, grouped: mean and standard deviation of the best-evaluation scores.

    E5 (a Must gate, on test): standard deviation of Macro-F1 across seeds at most 1.0 point (0.01) per language.
    """
    runs = compare_runs(root)
    if runs.empty:
        return runs
    runs["config"] = runs["run"].str.replace(r"_seed\d+$", "", regex=True)
    out = runs.groupby("config").agg(seeds=("run", "size"), score_mean=("score", "mean"), score_sd=("score", "std"),
                                     latin_mean=("f1_latin", "mean"), latin_sd=("f1_latin", "std"),
                                     ar_mean=("f1_ar", "mean"), ar_sd=("f1_ar", "std")).reset_index()
    out = out[out["seeds"] >= 2].copy()
    out["E5_ok"] = (out["latin_sd"] <= 0.01) & (out["ar_sd"] <= 0.01)
    return out.round(4).reset_index(drop=True)
