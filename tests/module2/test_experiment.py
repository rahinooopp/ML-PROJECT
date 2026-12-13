"""experiment.py: the parts that need no GPU (finished-run skipping, summaries, probe rows) and paired_bootstrap_diff."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from backend.modules.module2_text.training import experiment, metrics


def test_run_name_encodes_the_setting():
    assert experiment.run_name("base", False, 256, "head", 42) == "xlmr_lora16_len256_head_base_seed42"
    assert experiment.run_name("x", True, 512, "head_tail", 43) == "xlmr_qlora_len512_head_tail_x_seed43"


def test_a_finished_run_is_skipped_without_touching_torch():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "xlmr_lora16_len256_head_demo_seed42"
        out.mkdir()
        hist = [{"step": 200, "score": 0.9, "f1_latin": 0.91, "f1_ar": 0.89, "gap": 0.01},
                {"step": 400, "score": 0.95, "f1_latin": 0.96, "f1_ar": 0.94, "gap": 0.02}]
        (out / "run_record.json").write_text(json.dumps({"run_name": out.name, "tag": "demo", "history": hist,
                                                         "e8_diff_points": 0.0, "adapter_mb": 4.7, "minutes": 9.1}))
        msgs = []
        res = experiment.run_experiment(tag="demo", train_df=pd.DataFrame(), val_df=pd.DataFrame(), table_hash="h",
                                        out_root=d, repo=d, log=msgs.append)
    assert res["score"] == 0.95 and res["best_step"] == 400 and res["adapter_mb"] == 4.7
    assert "already finished" in msgs[0]


def test_probe_rows_are_fixed_and_capped():
    df = pd.DataFrame({"lang": ["latin"] * 900 + ["ar"] * 50, "text": ["t"] * 950, "label": [0] * 950})
    a, b = experiment.probe_rows(df), experiment.probe_rows(df)
    assert len(a) == 850 and (a["lang"] == "ar").sum() == 50 and a.equals(b)


def test_paired_bootstrap_detects_a_real_improvement_and_calls_noise_noise():
    rng = np.random.RandomState(0)
    y = np.array([0] * 400 + [1] * 400)
    good = np.concatenate([rng.beta(1, 9, 400), rng.beta(9, 1, 400)])          # clearly separates
    weak = np.concatenate([rng.beta(3, 6, 400), rng.beta(6, 3, 400)])          # overlaps more
    auc = lambda a, b: metrics.evaluate(a, b)["roc_auc"]
    diff, lo, hi = metrics.paired_bootstrap_diff(y, good, weak, auc)
    assert diff > 0 and lo > 0                                                  # A really beats B
    jitter = good + rng.normal(0, 1e-4, len(good))                              # same model, tiny numeric noise
    diff2, lo2, hi2 = metrics.paired_bootstrap_diff(y, good, jitter, auc)
    assert lo2 <= 0 <= hi2                                                      # no real difference
    assert (diff, lo, hi) == metrics.paired_bootstrap_diff(y, good, weak, auc)  # deterministic


def test_set_seed_makes_numpy_and_python_draws_repeatable():
    import random

    from backend.modules.module2_text.training import train

    train.set_seed(7); a = (np.random.rand(3).tolist(), random.random())
    train.set_seed(7); b = (np.random.rand(3).tolist(), random.random())
    train.set_seed(8); c = np.random.rand(3).tolist()
    assert a == b and a[0] != c


def test_val_errors_lists_only_mistakes_most_confident_first():
    df = pd.DataFrame({"id": list("abcdef"), "lang": ["latin"] * 6, "source": ["s"] * 6, "label": [1, 0, 1, 0, 1, 0],
                       "text": ["x" * 400] * 6})
    probs = [0.95, 0.99, 0.10, 0.20, 0.55, 0.45]          # mistakes: b (0.99 for a safe row), c (0.10 for a scam)
    err = experiment.val_errors(df, probs)
    assert err["id"].tolist() == ["b", "c"] and err["text"].str.len().max() == 220
    assert len(experiment.val_errors(df, probs, n=1)) == 1


def test_seed_summary_groups_runs_that_differ_only_by_seed_and_checks_e5():
    from backend.modules.module2_text.training import train

    with tempfile.TemporaryDirectory() as d:
        def add(name, score, lat, ar):
            (Path(d) / name).mkdir()
            rec = {"run_name": name, "max_length": 256, "truncation": "head", "quantize_4bit": False,
                   "config": {"lora_r": "16", "learning_rate": "0.0002", "base_model": "xlm-roberta-base", "lora_target_regex": "None"},
                   "history": [{"step": 1, "score": score, "f1_latin": lat, "f1_ar": ar, "val_roc_auc": 0.99, "val_loss": 0.1, "gap": 0.01}]}
            (Path(d) / name / "run_record.json").write_text(json.dumps(rec))
        for seed, (sc, lat, ar) in zip((42, 43, 44), ((0.980, 0.985, 0.975), (0.978, 0.984, 0.972), (0.982, 0.986, 0.978))):
            add(f"xlmr_lora16_len256_head_stable_seed{seed}", sc, lat, ar)
        for seed, ar in zip((42, 43), (0.95, 0.90)):
            add(f"xlmr_lora16_len256_head_shaky_seed{seed}", 0.96, 0.98, ar)
        add("xlmr_lora16_len256_head_single_seed42", 0.97, 0.98, 0.96)
        table = train.seed_summary(d).set_index("config")
    assert set(table.index) == {"xlmr_lora16_len256_head_stable", "xlmr_lora16_len256_head_shaky"}
    assert bool(table.loc["xlmr_lora16_len256_head_stable", "E5_ok"]) and not bool(table.loc["xlmr_lora16_len256_head_shaky", "E5_ok"])


class _T:
    """Tiny numpy stand-in for the torch tensor methods WeightEma uses."""
    def __init__(self, a): self.a = np.array(a, float)
    def detach(self): return self
    def clone(self): return _T(self.a.copy())
    def cpu(self): return self
    def mul_(self, x): self.a *= x; return self
    def add_(self, other, alpha=1.0): self.a += alpha * other.a; return self
    def copy_(self, other): self.a[...] = other.a; return self
    @property
    def data(self): return self


def test_weight_ema_averages_swaps_in_and_restores_the_raw_weights():
    from backend.modules.module2_text.training.train import WeightEma

    params = [_T([0.0, 0.0]), _T([10.0])]
    ema = WeightEma(params, decay=0.5)
    for step in range(1, 40):                                   # weights jump around between 0 and 2 (mean 1)
        params[0].a[:] = 2.0 if step % 2 else 0.0
        ema.update(params, step)
    assert abs(ema.shadow[0].a[0] - 1.0) < 0.7                  # the average sits near the mean, not at the last value
    raw = [p.a.copy() for p in params]
    ema.swap_in(params)
    assert np.allclose(params[0].a, ema.shadow[0].a) and np.allclose(params[1].a, ema.shadow[1].a)
    ema.restore(params)
    assert all(np.allclose(p.a, r) for p, r in zip(params, raw))


def test_weight_ema_warmup_follows_early_weights_and_state_roundtrips():
    from backend.modules.module2_text.training.train import WeightEma

    p = [_T([0.0])]
    ema = WeightEma(p, decay=0.995)
    p[0].a[:] = 5.0
    ema.update(p, 0)                                            # step 0: decay = 0.1, so it jumps most of the way
    assert ema.shadow[0].a[0] > 4.0
    saved = ema.state()
    other = WeightEma([_T([0.0])], decay=0.995)
    other.load(saved)
    assert np.allclose(other.shadow[0].a, ema.shadow[0].a)
