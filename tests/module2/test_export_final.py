"""export.py and final_eval.py on synthetic data (no torch)."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from backend.modules.module2_text.training import export, final_eval


def _df(n=400, seed=0):
    rng = np.random.RandomState(seed)
    lang = np.where(np.arange(n) % 5 == 0, "ar", "latin")
    y = (np.arange(n) % 2).astype(int)
    p = np.clip(np.where(y == 1, rng.beta(8, 1.5, n), rng.beta(1.5, 8, n)), 0, 1)
    df = pd.DataFrame({"id": [f"id{i}" for i in range(n)], "text": [f"email number {i} verify account" for i in range(n)],
                       "label": y, "lang": lang, "origin": "native", "source": "syn", "n_words": rng.randint(5, 400, n)})
    return df, p


def _weights(d):
    d = Path(d) / "weights"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"adapter-bytes" * 100)
    return d


def test_exports_roundtrip_and_all_h_checks_pass():
    hold, p = _df()
    test, pt = _df(120, 1)
    with tempfile.TemporaryDirectory() as t:
        w = _weights(t)
        man = export.build_manifest(weights_dir=w, run_name="r", config={"a": 1}, table_hash="h", git_commit="g",
                                    holdout_df=hold, max_length=256, truncation="head")
        files = export.write_exports(Path(t) / "out", holdout_df=hold, p_holdout=p, test_df=test, p_test=pt, manifest=man)
        assert {"P_text_holdout.npy", "y_holdout.npy", "holdout_index.csv", "manifest.json", "P_text_test.npy",
                "y_test.npy", "p_text_holdout_ar.npy", "p_text_holdout_latin.npy", "p_text_holdout_mixed.npy",
                "p_text_holdout_all.npy"} <= set(files)
        lookup = dict(zip(hold["text"], p))
        ref_auc = float(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(hold["label"], p))
        res = export.check_exports(Path(t) / "out", hold, w, ref_auc, predict_fn=lambda txt: lookup[txt], second_probs=p)
    assert [r["id"] for r in res] == ["H1", "H2", "H3", "H4", "H5", "H6"]
    assert all(r["passed"] for r in res), [r for r in res if not r["passed"]]
    assert man["label_counts_by_lang"]["ar"] == {"0": 40, "1": 40} or sum(man["label_counts_by_lang"]["ar"].values()) == 80


def test_checks_catch_a_wrong_order_a_changed_adapter_and_out_of_range_values():
    hold, p = _df()
    with tempfile.TemporaryDirectory() as t:
        w = _weights(t)
        man = export.build_manifest(weights_dir=w, run_name="r", config={}, table_hash="h", git_commit="g",
                                    holdout_df=hold, max_length=256, truncation="head")
        export.write_exports(Path(t) / "out", holdout_df=hold, p_holdout=p, test_df=hold, p_test=p, manifest=man)
        lookup = dict(zip(hold["text"], p[::-1]))                              # predict_fn disagrees with the file order
        (w / "adapter_model.safetensors").write_bytes(b"changed")              # adapter replaced after the export
        np.save(Path(t) / "out" / "P_text_holdout.npy", np.full(len(p), 1.5, dtype=np.float32))
        res = {r["id"]: r for r in export.check_exports(Path(t) / "out", hold, w, 0.9, predict_fn=lambda x: lookup[x])}
    assert not res["H2"]["passed"] and not res["H3"]["passed"] and not res["H6"]["passed"] and not res["H5"]["passed"]


def test_test_split_can_only_be_opened_once_unless_forced():
    with tempfile.TemporaryDirectory() as t:
        log = Path(t) / "test_open_log.txt"
        final_eval.open_test_once(log, "final evaluation")
        try:
            final_eval.open_test_once(log, "again")
            raise AssertionError("expected RuntimeError")
        except RuntimeError as e:
            assert "already opened" in str(e)
        final_eval.open_test_once(log, "crash recovery", force=True)
        assert len(log.read_text().strip().splitlines()) == 2


def test_gate_report_passes_a_good_model_flags_a_bad_one_and_marks_unrun_gates():
    df, p = _df(600)
    seeds = {"s42": p, "s43": np.clip(p + 0.01, 0, 1), "s44": np.clip(p - 0.01, 0, 1)}
    good = {g["id"]: g for g in final_eval.gate_report(df, p, seeds, e8_diff_points=0.0, train_val_gap=0.01)}
    assert good["E1"]["passed"] is False or good["E1"]["passed"] is True            # computed, not None
    assert good["E8"]["passed"] is True and good["E6"]["passed"] is True and good["E10"]["passed"] is True
    assert good["E4"]["passed"] is None and good["E7"]["passed"] is None
    bad = {g["id"]: g for g in final_eval.gate_report(df, 1 - p, seeds, e8_diff_points=2.5, train_val_gap=0.08)}
    assert bad["E1"]["passed"] is False and bad["E2"]["passed"] is False and bad["E8"]["passed"] is False and bad["E6"]["passed"] is False


def test_seed_table_and_ci_table():
    df, p = _df(500)
    t = final_eval.seed_table(df, {"a": p, "b": np.clip(p * 0.9, 0, 1)})
    assert list(t.index) == ["a", "b", "mean", "sd"] and set(t.columns) == {"latin", "ar"}
    ci = final_eval.ci_table(df, p)
    assert ci.loc[0, "f1_ci"][0] <= ci.loc[0, "macro_f1"] <= ci.loc[0, "f1_ci"][1]
    tabs = final_eval.test_tables(df, p)
    assert set(tabs) == {"by_lang", "by_origin", "by_source", "by_bucket"}
