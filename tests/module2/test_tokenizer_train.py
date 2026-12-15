"""Tests for tokenizer.py and the pure helpers in training/train.py (no torch needed)."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from backend.modules.module2_text.config import CFG
from backend.modules.module2_text.tokenizer import TextTokenizer
from backend.modules.module2_text.training import train


class FakeEnc(dict):
    def __init__(self, ids, wids):
        super().__init__(input_ids=ids)
        self._w = wids

    def word_ids(self, batch_index=0):
        return self._w


class FakeHF:
    """Each word becomes 1-3 tokens, like a sub-word tokenizer would do."""
    cls_token_id, sep_token_id, pad_token_id = 0, 2, 1

    def __call__(self, words, is_split_into_words=True, add_special_tokens=False, truncation=False):
        ids, wids = [], []
        for i, w in enumerate(words):
            for k in range(1 + len(w) % 3):
                ids.append(10 + (sum(map(ord, w)) + k) % 1000)
                wids.append(i)
        return FakeEnc(ids, wids)


def _text(n):
    return " ".join(f"word{i}" for i in range(n))


def test_short_text_structure_and_word_ids():
    tk = TextTokenizer(FakeHF(), max_length=256)
    e = tk.encode("verify your account")
    assert e.input_ids[0] == 0 and e.input_ids[-1] == 2 and not e.truncated
    assert e.word_ids[0] is None and e.word_ids[-1] is None
    assert set(w for w in e.word_ids if w is not None) == {0, 1, 2}
    assert e.attention_mask == [1] * len(e.input_ids) and e.n_words == 3


def test_head_truncation_keeps_the_start_and_exact_length():
    tk = TextTokenizer(FakeHF(), max_length=32, truncation="head")
    e = tk.encode(_text(200))
    assert len(e.input_ids) == 32 and e.truncated and e.input_ids[-1] == 2
    assert max(w for w in e.word_ids if w is not None) < 199          # the last words were cut
    assert e.word_ids[1] == 0


def test_head_tail_is_192_plus_64_at_256_including_special_tokens():
    full = TextTokenizer(FakeHF(), max_length=10_000).encode(_text(600))
    body = full.input_ids[1:-1]
    e = TextTokenizer(FakeHF(), max_length=256, truncation="head_tail", tail_tokens=64).encode(_text(600))
    assert len(e.input_ids) == 256 and e.truncated
    assert e.input_ids[:192] == [0] + body[:191]                      # first 192 tokens, <s> included
    assert e.input_ids[-64:] == body[-63:] + [2]                      # last 64 tokens, </s> included
    assert e.word_ids[-2] == full.word_ids[-2] == 599                 # the final word is kept and aligned
    assert e.word_ids[1] == 0 and e.word_ids[0] is None and e.word_ids[-1] is None


def test_exact_fit_is_not_truncated():
    tk = TextTokenizer(FakeHF(), max_length=64)
    n_tokens = len(FakeHF()(_text(10).split())["input_ids"])
    tk2 = TextTokenizer(FakeHF(), max_length=n_tokens + 2)
    assert not tk2.encode(_text(10)).truncated and tk.encode(_text(10)).truncated is False


def test_empty_text_gives_only_special_tokens_and_bad_options_raise():
    assert TextTokenizer(FakeHF()).encode("   ").input_ids == [0, 2]
    try:
        TextTokenizer(FakeHF(), truncation="middle")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_padding_is_dynamic_and_masked():
    tk = TextTokenizer(FakeHF(), max_length=64)
    batch = tk.pad([tk.encode("a b"), tk.encode(_text(12))])
    assert len({len(x) for x in batch["input_ids"]}) == 1
    first = batch["attention_mask"][0]
    assert first[-1] == 0 and sum(first) < len(first) and batch["input_ids"][0][-1] == 1


def test_arabic_oversampling_reaches_25_percent_and_is_deterministic():
    lang = np.array(["latin"] * 900 + ["ar"] * 100)
    order, f = train.epoch_order(lang, seed=42, epoch=0)
    share = (lang[order] == "ar").mean()
    assert abs(share - 0.25) < 0.01 and abs(f - 3.0) < 1e-9
    assert set(range(1000)) <= set(order.tolist())                    # every row appears at least once
    again, _ = train.epoch_order(lang, 42, 0)
    other, _ = train.epoch_order(lang, 42, 1)
    assert (order == again).all() and not (order == other).all()


def test_no_oversampling_when_arabic_is_already_large_or_missing():
    big = np.array(["latin"] * 60 + ["ar"] * 40)
    assert train.arabic_factor(big, 0.25) == 1.0 and len(train.epoch_order(big, 1, 0)[0]) == 100
    none = np.array(["latin"] * 50)
    assert train.arabic_factor(none, 0.25) == 1.0


def test_class_weights_only_when_worse_than_60_40():
    assert train.class_weights([0] * 63 + [1] * 37) == [100 / (2 * 63), 100 / (2 * 37)]
    assert train.class_weights([0] * 55 + [1] * 45) is None


def test_selection_score_averages_languages_so_arabic_counts():
    rng = np.random.RandomState(0)
    lang = np.array(["latin"] * 200 + ["ar"] * 40)
    y = np.array(([0, 1] * 100) + ([0, 1] * 20))
    perfect_en_random_ar = np.concatenate([y[:200].astype(float), rng.rand(40)])
    overall = train.evaluate(y, perfect_en_random_ar)["macro_f1"]
    score = train.selection_score(pd.DataFrame({"label": y, "lang": lang}), perfect_en_random_ar)
    assert score < overall - 0.05                                     # Arabic weakness is not hidden by English


def test_iter_batches_pads_and_keeps_order():
    tk = TextTokenizer(FakeHF(), max_length=64)
    enc = tk.encode_many(["a", _text(10), "b c"])
    batches = list(train.iter_batches(enc, [0, 1, 0], [2, 0, 1], batch_size=2, pad_id=1))
    assert [b["idx"] for b in batches] == [[2, 0], [1]] and batches[0]["labels"] == [0, 0]
    assert len({len(x) for x in batches[0]["input_ids"]}) == 1
    assert next(train.iter_batches(enc, None, [0], 1, 1))["labels"] is None


def test_log_loss_and_run_record():
    y = np.array([0, 1, 1])
    assert train.log_loss(y, np.array([0.0, 1.0, 1.0])) < 1e-5
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "run.json"
        rec = train.write_run_record(path, run_name="t", cfg=CFG, table_hash="abc", quantize_4bit=False,
                                     max_length=256, truncation="head", history=[{"step": 1}], repo=Path(d))
        assert json.loads(path.read_text())["data_table_hash"] == "abc"
        assert rec["seed"] == 42 and rec["git_commit"] and isinstance(rec["pip_freeze"], list)
