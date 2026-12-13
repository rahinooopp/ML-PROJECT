"""Tests for training/metrics.py and training/baseline.py on synthetic data."""
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from backend.modules.module2_text.training import baseline, metrics
from backend.modules.module2_text.training.data import (
    SourceSpec, build_dataset, load_table, save_table, table_hash,
)
from tests.module2.test_data_pipeline import ARABIC, LATIN, _word

SCAM_WORDS = ["verify", "account", "urgent", "suspended", "password", "prize"]


def _frame(n, alphabet, rng, scam_len=60, safe_len=60, signal=True):
    rows = []
    for i in range(n):
        label = i % 2
        words = [_word(rng, alphabet) for _ in range(scam_len if label else safe_len)]
        if label and signal and alphabet is LATIN:
            for _ in range(5):
                words[rng.randrange(len(words))] = rng.choice(SCAM_WORDS)
        rows.append((" ".join(words), label))
    return pd.DataFrame(rows, columns=["body", "kind"])


def _spec(frame, source):
    return SourceSpec(frame=frame, text_col="body", label_col="kind", source=source,
                      label_map={0: 0, 1: 1}, origin="native")


def test_metrics_perfect_and_random_scores():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1] * 25)
    perfect = evaluate_perfect = metrics.evaluate(y, y.astype(float))
    assert perfect["macro_f1"] == 1.0 and perfect["roc_auc"] == 1.0 and perfect["recall@1%fpr"] == 1.0
    rng = np.random.RandomState(0)
    rand = metrics.evaluate(y, rng.rand(len(y)))
    assert 0.35 < rand["roc_auc"] < 0.65


def test_metrics_single_class_slice_does_not_crash():
    m = metrics.evaluate(np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7]))
    assert np.isnan(m["roc_auc"]) and np.isnan(m["recall@1%fpr"]) and m["n"] == 3


def test_threshold_at_fpr_respects_the_false_positive_budget():
    rng = np.random.RandomState(1)
    y = np.array([0] * 500 + [1] * 500)
    p = np.concatenate([rng.beta(2, 8, 500), rng.beta(8, 2, 500)])
    tau = metrics.threshold_at_fpr(y, p, 0.02)
    assert (p[y == 0] >= tau).mean() <= 0.02


def test_ece_is_zero_for_perfectly_calibrated_and_large_for_overconfident():
    y = np.array([0] * 50 + [1] * 50)
    assert metrics.expected_calibration_error(y, np.full(100, 0.5)) < 1e-9
    assert metrics.expected_calibration_error(y, np.where(y == 1, 0.999, 0.999)) > 0.4


def test_bootstrap_interval_contains_the_point_estimate_and_is_deterministic():
    rng = np.random.RandomState(2)
    y = np.array([0] * 200 + [1] * 200)
    p = np.concatenate([rng.beta(2, 6, 200), rng.beta(6, 2, 200)])
    f = lambda a, b: metrics.evaluate(a, b)["roc_auc"]
    lo, hi = metrics.bootstrap_ci(y, p, f)
    assert lo <= f(y, p) <= hi and (lo, hi) == metrics.bootstrap_ci(y, p, f)


def test_length_bucket_edges():
    b = metrics.length_bucket(pd.Series([5, 19, 20, 100, 101, 300, 301]))
    assert b.astype(str).tolist() == ["<20", "<20", "20-100", "20-100", "100-300", "100-300", ">300"]


def test_tfidf_baseline_learns_signal_uses_val_only_and_report_by_works():
    rng = random.Random(1)
    df, _ = build_dataset([_spec(_frame(900, LATIN, rng), "en_syn")])
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    model = baseline.fit_tfidf_lr(tr, va, c_grid=(1, 10), word_features=5000, char_features=5000)
    p = model.predict_proba(va)
    assert metrics.evaluate(va["label"], p)["roc_auc"] > 0.95
    assert list(model.tuning.columns) == ["C", "val_macro_f1", "val_roc_auc"] and model.best_C in (1, 10)
    rep = metrics.report_by(va.assign(p=p), "p", ["lang", "source"])
    assert rep.loc[0, "n"] == len(va)


def test_length_only_baseline_exposes_a_length_confound_and_ignores_a_fair_split():
    rng = random.Random(2)
    # Arabic: scams are 6x longer than safe messages, with NO content signal at all
    confounded, _ = build_dataset([_spec(_frame(900, ARABIC, rng, scam_len=120, safe_len=20, signal=False), "ar_conf")])
    fair, _ = build_dataset([_spec(_frame(900, ARABIC, rng, scam_len=60, safe_len=60, signal=False), "ar_fair")])
    for df, expect_high in ((confounded, True), (fair, False)):
        predict = baseline.length_only(df[df["split"] == "train"])
        va = df[df["split"] == "val"]
        auc = metrics.evaluate(va["label"], predict(va))["roc_auc"]
        assert (auc > 0.95) if expect_high else (0.3 < auc < 0.7), auc


def test_choose_max_length_follows_the_five_percent_rule():
    rng = np.random.RandomState(3)
    short = rng.randint(20, 120, 1000)
    assert baseline.choose_max_length(short) == 128
    mixed = np.concatenate([rng.randint(20, 120, 900), rng.randint(300, 380, 100)])      # 10% above 128 and 256, 0% above 384
    assert baseline.choose_max_length(mixed) == 384
    assert baseline.choose_max_length(rng.randint(600, 900, 100)) is None


def test_profile_and_length_table_with_a_fake_tokenizer():
    df = pd.DataFrame({"text": ["a b c", "a " * 300, "x y"], "lang": ["latin", "latin", "ar"]})
    counter = lambda batch: [len(t.split()) + 2 for t in batch]
    lengths = baseline.profile_token_lengths(df["text"].tolist(), counter, batch=2)
    assert lengths.tolist() == [5, 302, 4]
    table = baseline.length_table(df, lengths)
    assert table.set_index("lang").loc["latin", "trunc@256"] == 0.5 and table.set_index("lang").loc["ar", "trunc@128"] == 0.0


def test_save_load_table_roundtrip_keeps_na_looking_text_and_hash_is_stable():
    rng = random.Random(4)
    frame = _frame(120, LATIN, rng)
    frame.loc[0, "body"] = "NA " + frame.loc[0, "body"]
    df, _ = build_dataset([_spec(frame, "syn")])
    df.loc[df.index[0], "text"] = "None"
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "table.csv.gz"
        h = save_table(df, path)
        back = load_table(path)
    assert back["text"].iloc[0] == "None" and len(back) == len(df)
    assert table_hash(back) == h == table_hash(df.sample(frac=1, random_state=1))
