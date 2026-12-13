"""Phase 2: baselines and the max_length decision (Reference sections 4 and 5).

* fit_tfidf_lr      TF-IDF word 1-2-grams + character 2-5-grams, logistic regression, C tuned on val.
* length_only       logistic regression on log(word count) alone. If this scores high on a slice, the
                    slice can be solved by length and a high model score there proves nothing.
* profile / choose  token lengths of the train set and the smallest max_length with <= 5% truncated.

Test data is never touched here: tune and report on val only (the test set opens once, in Phase 4).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .metrics import evaluate


# ------------------------------------------------------------------- TF-IDF + LR
@dataclass
class TfidfBaseline:
    word: TfidfVectorizer
    char: TfidfVectorizer
    clf: LogisticRegression
    max_chars: int
    best_C: float
    tuning: pd.DataFrame

    def _features(self, df: pd.DataFrame):
        texts = df["text"].str[: self.max_chars]
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self._features(df))[:, 1]


def fit_tfidf_lr(train: pd.DataFrame, val: pd.DataFrame, c_grid: Sequence[float] = (0.3, 1, 3, 10, 30),
                 max_chars: int = 3000, word_features: int = 300_000, char_features: int = 500_000,
                 min_df: int = 2, seed: int = 42) -> TfidfBaseline:
    """Fit on train, choose C by val Macro-F1. Uses class weights only if the train ratio is worse than 60/40."""
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=min_df, max_features=word_features,
                           sublinear_tf=True, token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=min_df, max_features=char_features,
                           sublinear_tf=True, dtype=np.float32)
    tr_text = train["text"].str[:max_chars]
    Xtr = hstack([word.fit_transform(tr_text), char.fit_transform(tr_text)]).tocsr()
    ytr = train["label"].to_numpy()
    weight = "balanced" if max(ytr.mean(), 1 - ytr.mean()) > 0.6 else None

    shell = TfidfBaseline(word, char, None, max_chars, float("nan"), pd.DataFrame())
    Xva, yva = shell._features(val), val["label"].to_numpy()
    rows, best = [], None
    for c in c_grid:
        clf = LogisticRegression(C=c, solver="liblinear", class_weight=weight, random_state=seed, max_iter=200)
        clf.fit(Xtr, ytr)
        m = evaluate(yva, clf.predict_proba(Xva)[:, 1])
        rows.append({"C": c, "val_macro_f1": round(m["macro_f1"], 4), "val_roc_auc": round(m["roc_auc"], 4)})
        if best is None or m["macro_f1"] > best[0]:
            best = (m["macro_f1"], clf, c)
    shell.clf, shell.best_C, shell.tuning = best[1], best[2], pd.DataFrame(rows)
    return shell


# ------------------------------------------------------------------- length only
def length_only(train: pd.DataFrame) -> Callable[[pd.DataFrame], np.ndarray]:
    """A model that sees only log(word count). Returns a predict function."""
    clf = LogisticRegression(C=1.0, solver="lbfgs")
    clf.fit(np.log1p(train[["n_words"]].to_numpy(float)), train["label"].to_numpy())
    return lambda df: clf.predict_proba(np.log1p(df[["n_words"]].to_numpy(float)))[:, 1]


# ------------------------------------------------------------- token-length profile
def hf_token_counter(tokenizer, max_chars: int = 8000) -> Callable[[list[str]], list[int]]:
    """Token count per text the way the model will see it: words in, special tokens added, no truncation."""
    def count(batch: list[str]) -> list[int]:
        enc = tokenizer([t[:max_chars].split() for t in batch], is_split_into_words=True,
                        add_special_tokens=True, truncation=False)
        return [len(ids) for ids in enc["input_ids"]]
    return count


def profile_token_lengths(texts: Sequence[str], counter: Callable[[list[str]], list[int]], batch: int = 512) -> np.ndarray:
    out: list[int] = []
    for i in range(0, len(texts), batch):
        out.extend(counter(list(texts[i:i + batch])))
    return np.asarray(out)


def length_table(df: pd.DataFrame, lengths: np.ndarray, by: str = "lang",
                 candidates: Sequence[int] = (128, 256, 384, 512)) -> pd.DataFrame:
    """Token-length percentiles and the share of emails truncated at each candidate max_length."""
    d = df.assign(tokens=lengths)
    rows = []
    for key, g in d.groupby(by):
        r = {by: key, "n": len(g), **{f"p{q}": int(np.percentile(g["tokens"], q)) for q in (50, 90, 95, 99)}}
        for c in candidates:
            r[f"trunc@{c}"] = round(float((g["tokens"] > c).mean()), 3)
        rows.append(r)
    return pd.DataFrame(rows)


def choose_max_length(lengths: np.ndarray, candidates: Sequence[int] = (128, 256, 384, 512),
                      max_truncated: float = 0.05) -> int | None:
    """Smallest candidate that truncates at most `max_truncated` of the emails; None if even the largest does not."""
    for c in candidates:
        if float((lengths > c).mean()) <= max_truncated:
            return c
    return None
