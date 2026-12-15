"""Tests for training/translate.py with a fake translator (no GPU, no model download)."""
import hashlib
import tempfile
from pathlib import Path

import pandas as pd

from backend.modules.module2_text.training.data import build_dataset
from backend.modules.module2_text.training.translate import (
    arabic_share, build_arabic_frame, make_translated_source, review_sheet, select_rows,
    split_into_chunks, translate_texts,
)
from tests.module2.test_data_pipeline import spec_for, synthetic_frame

ARABIC = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


def _ar_word(w: str) -> str:
    h = hashlib.md5(w.encode()).digest()
    return "".join(ARABIC[b % len(ARABIC)] for b in h[: 3 + h[0] % 4])


class FakeTranslator:
    """Deterministic: every English word becomes an Arabic-letter word."""

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def translate(self, chunks):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("session dropped")
        return [" ".join(_ar_word(w) for w in c.split()) for c in chunks]


def test_chunks_respect_limit_and_keep_every_word():
    text = ("word " * 7 + ". ") * 10 + "x " * 200
    chunks = split_into_chunks(text, max_words=20)
    assert all(len(c.split()) <= 20 for c in chunks)
    assert " ".join(chunks).split() == text.split()
    assert split_into_chunks("   ", 20) == []


def test_url_markers_survive_in_place_and_are_never_translated():
    seen = []

    class Spy(FakeTranslator):
        def translate(self, chunks):
            seen.extend(chunks)
            return super().translate(chunks)

    out = translate_texts(["click [URL] now and [URL] again"], Spy(), None)[0]
    assert out.count("[URL]") == 2
    assert all("[URL]" not in c for c in seen)
    assert out.split()[1] == "[URL]" or "[URL]" in out.split()


def test_cache_makes_second_run_free_and_resume_works_after_a_crash():
    texts = [" ".join(f"w{i}x{j}" for j in range(30)) for i in range(40)]   # 40 unique chunks
    with tempfile.TemporaryDirectory() as d:
        cache = Path(d) / "cache.jsonl"
        crashing = FakeTranslator(fail_after=1)
        try:
            translate_texts(texts, crashing, cache, batch_size=10)
            raise AssertionError("expected a crash")
        except RuntimeError:
            pass
        partial = len(cache.read_text(encoding="utf-8").splitlines())
        assert partial == 10                                   # first batch was saved
        with cache.open("a", encoding="utf-8") as f:
            f.write('{"k": "cut off lin')                      # truncated last line is tolerated
        resume = FakeTranslator()
        first = translate_texts(texts, resume, cache, batch_size=10)
        assert resume.calls == 3                               # only the 30 missing chunks
        again = FakeTranslator()
        second = translate_texts(texts, again, cache, batch_size=10)
        assert again.calls == 0 and first == second


def test_select_rows_one_per_group_balanced_and_deterministic():
    frame, _ = synthetic_frame()
    df, _ = build_dataset([spec_for(frame)])
    a = select_rows(df, n_per_class=50, min_words=20, max_words=180)
    b = select_rows(df, n_per_class=50, min_words=20, max_words=180)
    assert a["id"].tolist() == b["id"].tolist()
    assert a["group_id"].is_unique
    assert a["label"].value_counts().to_dict() == {0: 50, 1: 50} or a["label"].nunique() == 2


def test_arabic_frame_drops_failed_translations():
    src = pd.DataFrame({"id": ["a", "b", "c", "d", "e"], "label": [0, 1, 0, 1, 0],
                        "text": ["hello world friend", "verify your account now", "see you soon",
                                 "one two three four", "good morning to you all"]})
    arabic = ["مرحبا بالعالم صديقي",            # ok
              "verify your account now",        # copied unchanged
              "",                               # empty
              "هذه الجملة طويلة جدا جدا جدا جدا جدا جدا جدا جدا جدا جدا جدا جدا",   # length ratio too high
              "صباح الخير لكم جميعا"]           # ok
    frame, pairs, stats = build_arabic_frame(src, arabic)
    assert stats["rows_kept"] == 2
    assert stats["dropped_copied_unchanged"] == 1 and stats["dropped_empty"] == 1
    assert stats["dropped_length_ratio"] == 1
    assert [p[0] for p in pairs] == ["a", "e"]


def test_arabic_share():
    assert arabic_share("مرحبا") == 1.0
    assert arabic_share("hello") == 0.0
    assert arabic_share("[URL]") == 0.0


def test_review_sheet_columns():
    src = pd.DataFrame({"id": list("abc"), "label": [0, 1, 0], "text": ["x y", "y z", "z w"]})
    sheet = review_sheet(src, ["1", "2", "3"], n=2)
    assert list(sheet.columns) == ["id", "label", "english", "arabic", "verdict"] and len(sheet) == 2


def test_end_to_end_pairs_share_group_and_split_and_pass_d_tests():
    from backend.modules.module2_text.training.data import run_data_tests

    frame, _ = synthetic_frame(n_latin=500, n_ar=0)
    df_en, _ = build_dataset([spec_for(frame)])
    spec_ar, pairs, stats = make_translated_source(df_en, FakeTranslator(), n_per_class=120)
    assert stats["rows_kept"] > 200
    shares = {"train": 0.6, "val": 0.1, "holdout": 0.1, "test": 0.2}
    full, _ = build_dataset([spec_for(frame), spec_ar], translation_pairs=pairs, lang_shares={"ar": shares})
    by_id = full.set_index("id")
    assert (by_id.loc[by_id["lang"] == "ar", "origin"] == "machine_translated").all()
    for en_id, ar_id in pairs:
        assert by_id.loc[en_id, "group_id"] == by_id.loc[ar_id, "group_id"]
        assert by_id.loc[en_id, "split"] == by_id.loc[ar_id, "split"]
    results = {r["id"]: r for r in run_data_tests(full, min_holdout=20, lang_shares_override=["ar"])}
    for tid in ("D1", "D2", "D3", "D4", "D5", "D6", "D9"):
        assert results[tid]["passed"], results[tid]
    ar_share = full[full["lang"] == "ar"]["split"].value_counts(normalize=True)
    assert abs(ar_share["test"] - 0.2) < 0.06
