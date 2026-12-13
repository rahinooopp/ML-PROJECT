"""Phase 1 data pipeline for Module 2 (Reference section 3).

    raw source frames
      -> build_table      clean_text, drop empty rows, map labels, add id/lang/n_words
      -> dedupe_exact     identical lowercased text: drop conflicting-label copies, keep one
      -> add_groups       MinHash near-duplicate clusters (+ translation-pair links)
      -> assign_splits    whole clusters to train/val/holdout/test, stratified, seed 42
      -> run_data_tests   D1-D7 (+ D9 idempotence); D8 and D10 helpers below

Everything here is deterministic: no Python hash(), fixed seeds, sorted iteration.
Needs numpy and pandas only (both preinstalled on Colab).
"""
from __future__ import annotations

import hashlib
import random
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd

from ..preprocess import clean_text, detect_lang, has_text_content

COLUMNS = ["id", "text_raw", "text", "label", "lang", "source", "origin",
           "group_id", "n_words", "split"]
SPLITS = ("train", "val", "holdout", "test")
DEFAULT_SHARES = {"train": 0.70, "val": 0.10, "holdout": 0.10, "test": 0.10}
ORIGINS = ("native", "human_translated", "machine_translated", "synthetic")
LANGS = ("ar", "latin", "mixed", "other")


# ------------------------------------------------------------------ build table
@dataclass
class SourceSpec:
    """One raw source and how to read it. label_map maps raw label -> 0, 1 or None (drop)."""
    frame: pd.DataFrame
    text_col: str
    label_col: str
    source: str                       # e.g. "en_zefang"
    label_map: dict[Any, int | None]
    origin: str = "native"


def make_id(cleaned: str) -> str:
    """First 16 hex characters of the SHA-256 of the cleaned text."""
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]


def build_table(spec: SourceSpec) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean one source into the unified schema (without group_id and split)."""
    if spec.origin not in ORIGINS:
        raise ValueError(f"origin must be one of {ORIGINS}, got {spec.origin!r}")
    stats = Counter(rows_in=len(spec.frame))
    rows = []
    for raw_text, raw_label in zip(spec.frame[spec.text_col], spec.frame[spec.label_col]):
        label = spec.label_map.get(raw_label)
        if label is None:
            stats["dropped_label_not_mapped"] += 1
            continue
        if not isinstance(raw_text, str):
            stats["dropped_text_not_str"] += 1
            continue
        text = clean_text(raw_text)
        if not has_text_content(text):
            stats["dropped_empty_after_cleaning"] += 1
            continue
        rows.append({
            "id": make_id(text), "text_raw": raw_text, "text": text, "label": int(label),
            "lang": detect_lang(text), "source": spec.source, "origin": spec.origin,
            "n_words": len(text.split()),
        })
    stats["rows_kept"] = len(rows)
    df = pd.DataFrame(rows, columns=[c for c in COLUMNS if c not in ("group_id", "split")])
    return df, dict(stats)


def dedupe_exact(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Identical lowercased text: conflicting labels -> drop every copy; otherwise keep the first."""
    key = df["text"].str.lower()
    conflict = df.groupby(key)["label"].transform("nunique") > 1
    kept = df[~conflict]
    is_dup = kept["text"].str.lower().duplicated(keep="first")
    out = kept[~is_dup].reset_index(drop=True)
    stats = {
        "rows_in": len(df),
        "dropped_conflicting_label_copies": int(conflict.sum()),
        "dropped_exact_duplicates": int(is_dup.sum()),
        "rows_kept": len(out),
    }
    return out, stats


# ------------------------------------------------------------ near-duplicates
_P = (1 << 31) - 1          # prime for the MinHash permutations
N_PERM = 128
BANDS = 16                  # 16 bands x 8 rows: a pair at Jaccard 0.9 is a candidate with p > 0.999
SHINGLE = 5


def _shingle_hashes(text: str, k: int = SHINGLE) -> np.ndarray:
    """Sorted unique crc32 hashes of the word k-grams (lowercased). Fewer than k words: one shingle."""
    words = text.lower().split()
    if len(words) < k:
        grams = [" ".join(words)]
    else:
        grams = [" ".join(words[i:i + k]) for i in range(len(words) - k + 1)]
    return np.unique(np.fromiter((zlib.crc32(g.encode("utf-8")) for g in grams),
                                 dtype=np.uint32, count=len(grams)))


def _minhash(hashes: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    h = hashes.astype(np.uint64) % np.uint64(_P)
    return ((a[:, None] * h[None, :] + b[:, None]) % np.uint64(_P)).min(axis=1)


def _jaccard(x: np.ndarray, y: np.ndarray) -> float:
    inter = np.intersect1d(x, y, assume_unique=True).size
    return inter / (x.size + y.size - inter)


def _signatures(texts: list[str], seed: int) -> tuple[list[np.ndarray], np.ndarray]:
    rng = np.random.RandomState(seed)
    a = rng.randint(1, _P, size=N_PERM, dtype=np.int64).astype(np.uint64)
    b = rng.randint(0, _P, size=N_PERM, dtype=np.int64).astype(np.uint64)
    shingles = [_shingle_hashes(t) for t in texts]
    sigs = np.vstack([_minhash(s, a, b) for s in shingles]) if shingles else np.empty((0, N_PERM), np.uint64)
    return shingles, sigs


def _candidate_buckets(sigs: np.ndarray) -> Iterator[list[int]]:
    rows = N_PERM // BANDS
    for band in range(BANDS):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        for i in range(sigs.shape[0]):
            buckets[sigs[i, band * rows:(band + 1) * rows].tobytes()].append(i)
        for members in buckets.values():
            if len(members) > 1:
                yield members


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[max(rx, ry)] = min(rx, ry)   # smallest index is the root: stable ids


SHORT_WORDS = 15            # texts with fewer words than this are compared as word sets
SHORT_JACCARD = 0.6


def _short_pairs(texts: list[str], threshold: float = SHORT_JACCARD,
                 max_words: int = SHORT_WORDS) -> Iterator[tuple[int, int]]:
    """Pairs of SHORT texts whose word-set Jaccard is at least `threshold`.

    Word 5-grams cannot see templates in short messages: "send your bank details now" and
    "send your bank details within an hour" share almost no 5-grams, yet they are the same
    scam. This inverted-index search finds such variants exactly (no sampling).
    """
    sets: dict[int, frozenset[str]] = {}
    postings: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(texts):
        words = t.lower().split()
        if 0 < len(words) < max_words:
            sets[i] = frozenset(words)
            for w in sets[i]:
                postings[w].append(i)
    for i in sorted(sets):
        shared: Counter = Counter()
        for w in sets[i]:
            for j in postings[w]:
                if j > i:
                    shared[j] += 1
        for j, inter in shared.items():
            if inter / (len(sets[i]) + len(sets[j]) - inter) >= threshold:
                yield i, j


def cluster_texts(texts: list[str], threshold: float = 0.9, seed: int = 42,
                  extra_links: Iterable[tuple[int, int]] = ()) -> list[int]:
    """Cluster root index per text. Linked when word-5-gram Jaccard >= threshold,
    plus any `extra_links` (translation pairs). Every candidate pair at or above the
    threshold ends up in one cluster, directly or through other members."""
    shingles, sigs = _signatures(texts, seed)
    uf = _UnionFind(len(texts))
    for i, j in extra_links:
        uf.union(i, j)
    checked: set[tuple[int, int]] = set()
    for members in _candidate_buckets(sigs):
        for pos, i in enumerate(members):
            for j in members[pos + 1:]:
                if uf.find(i) == uf.find(j) or (i, j) in checked:
                    continue
                checked.add((i, j))
                if _jaccard(shingles[i], shingles[j]) >= threshold:
                    uf.union(i, j)
    for i, j in _short_pairs(texts):          # template variants of short messages
        uf.union(i, j)
    return [uf.find(i) for i in range(len(texts))]


def add_groups(df: pd.DataFrame, threshold: float = 0.9, seed: int = 42,
               translation_pairs: Iterable[tuple[str, str]] = ()) -> pd.DataFrame:
    """Add group_id. translation_pairs are (id_a, id_b) of rows that must share a group."""
    df = df.reset_index(drop=True).copy()
    index_of = {rid: i for i, rid in enumerate(df["id"])}
    links = [(index_of[a], index_of[b]) for a, b in translation_pairs if a in index_of and b in index_of]
    roots = cluster_texts(df["text"].tolist(), threshold, seed, links)
    df["group_id"] = [f"g{r:07d}" for r in roots]
    return df


# ----------------------------------------------------------------------- splits
def _majority(values) -> Any:
    """Most common value; ties go to the smallest, so the result never depends on row order."""
    return sorted(Counter(values).items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]


def assign_splits(df: pd.DataFrame, seed: int = 42,
                  shares: dict[str, float] | None = None,
                  lang_shares: dict[str, dict[str, float]] | None = None) -> pd.DataFrame:
    """Assign whole groups to splits, stratified by (label, lang, origin).

    Origin is part of the stratum on purpose: translation-pair groups (two rows) are the
    largest groups, and in a shared stratum they were handed out first and all went to
    train, starving val and test of the best Arabic source. Each stratum now gets its own
    shuffle (seeded from `seed` and the stratum), so adding a source never reshuffles the others.

    Inside a stratum, groups go largest first to the split furthest below its target row
    count. `lang_shares` overrides the shares for a language, e.g.
    {"ar": {"train": .55, "val": .15, "holdout": .10, "test": .20}}; list "mixed" too if
    Arabic-with-Latin rows should follow it. Log any override in the data card.
    """
    shares = shares or DEFAULT_SHARES
    lang_shares = lang_shares or {}
    df = df.copy()
    grp = df.groupby("group_id").agg(size=("id", "size"), label=("label", _majority),
                                     lang=("lang", _majority), origin=("origin", _majority))
    assignment: dict[str, str] = {}
    for (label, lang, origin), sub in sorted(grp.groupby(["label", "lang", "origin"]), key=lambda kv: kv[0]):
        sh = lang_shares.get(lang, shares)
        rng = random.Random(f"{seed}|{label}|{lang}|{origin}")
        order = sorted(sub.index)
        rng.shuffle(order)
        order.sort(key=lambda g: -sub.loc[g, "size"])        # stable: ties keep the shuffled order
        target = {sp: sh[sp] * int(sub["size"].sum()) for sp in SPLITS}
        got = {sp: 0 for sp in SPLITS}
        for g in order:
            best = max(SPLITS, key=lambda sp: (target[sp] - got[sp], -SPLITS.index(sp)))
            assignment[g] = best
            got[best] += int(sub.loc[g, "size"])
    df["split"] = df["group_id"].map(assignment)
    return df


# ------------------------------------------------------------------- pipeline
def build_dataset(specs: list[SourceSpec], seed: int = 42,
                  lang_shares: dict[str, dict[str, float]] | None = None,
                  translation_pairs: Iterable[tuple[str, str]] = ()) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the whole Phase 1 pipeline. The stats dict feeds DATA_CARD.md."""
    stats: dict[str, Any] = {"sources": {}}
    tables = []
    for spec in specs:
        t, s = build_table(spec)
        stats["sources"][spec.source] = s
        tables.append(t)
    df = pd.concat(tables, ignore_index=True)
    stats["rows_after_cleaning"] = len(df)
    df, s = dedupe_exact(df)
    stats["exact_dedupe"] = s
    df = add_groups(df, seed=seed, translation_pairs=translation_pairs)
    stats["n_groups"] = int(df["group_id"].nunique())
    df = assign_splits(df, seed=seed, lang_shares=lang_shares)
    stats["lang_shares_override"] = lang_shares or None
    return df[COLUMNS], stats


def count_table(df: pd.DataFrame) -> pd.DataFrame:
    """Table T1: rows by source, origin, language, label and split."""
    return (df.groupby(["source", "origin", "lang", "label", "split"]).size()
              .unstack("split", fill_value=0).reindex(columns=list(SPLITS), fill_value=0)
              .assign(total=lambda t: t.sum(axis=1)))


def length_gap(df: pd.DataFrame, min_rows: int = 20) -> pd.DataFrame:
    """Median words per class for each source, and the ratio between the longer and shorter class.

    A big ratio (say above 3) lets a model separate the classes by length alone, which makes
    a high score on that source meaningless. Check it before trusting any Arabic result.
    """
    med = df.groupby(["source", "label"])["n_words"].median().unstack("label")
    cnt = df.groupby(["source", "label"]).size().unstack("label")
    med = med[(cnt.min(axis=1) >= min_rows)] if len(med) else med
    med["ratio"] = med.max(axis=1) / med[[c for c in med.columns if c != "ratio"]].min(axis=1).clip(lower=1)
    return med.round(1)


# ---------------------------------------------------------------------- D tests
def _result(tid: str, name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"id": tid, "test": name, "passed": bool(passed), "detail": detail}


def cross_split_near_duplicates(df: pd.DataFrame, threshold: float = 0.9, seed: int = 42) -> int:
    """Count row pairs in different splits with Jaccard >= threshold (D4).

    Uses the same candidate search as clustering but never skips a pair because its
    members are already linked, so it does not just re-check the clustering result.
    """
    df = df.reset_index(drop=True)
    shingles, sigs = _signatures(df["text"].tolist(), seed)
    split = df["split"].to_numpy()
    seen: set[tuple[int, int]] = set()
    bad = 0
    for members in _candidate_buckets(sigs):
        for pos, i in enumerate(members):
            for j in members[pos + 1:]:
                if split[i] == split[j] or (i, j) in seen:
                    continue
                seen.add((i, j))
                if _jaccard(shingles[i], shingles[j]) >= threshold:
                    bad += 1
    return bad


def cross_split_short_templates(df: pd.DataFrame) -> int:
    """Count pairs of short texts in different splits with word-set Jaccard >= 0.6 (D4b).

    D4 cannot see these: two short variants of one template share almost no word 5-grams.
    """
    df = df.reset_index(drop=True)
    split = df["split"].to_numpy()
    return sum(1 for i, j in _short_pairs(df["text"].tolist()) if split[i] != split[j])


def check_cleaning_idempotent(texts: Iterable[str], limit: int = 10_000) -> int:
    """Number of rows where clean_text(clean_text(x)) != clean_text(x) (D9, first part)."""
    bad = 0
    for n, t in enumerate(texts):
        if n >= limit:
            break
        c = clean_text(t)
        bad += clean_text(c) != c
    return bad


def run_data_tests(df: pd.DataFrame, *, min_ar_test: int = 300, min_ar_test_per_class: int = 100,
                   min_ar_val: int = 200, min_holdout: int = 1500, threshold: float = 0.9,
                   check_near_dups: bool = True, seed: int = 42,
                   lang_shares_override: Iterable[str] = ()) -> list[dict[str, Any]]:
    """D1-D7 and the idempotence part of D9. D8 (hand label audit) and D10 (hash) have helpers below.

    `lang_shares_override`: languages that were given their own split shares; D6 leaves them
    out of the language-share check (it would trip on purpose) but still checks labels.
    """
    out: list[dict[str, Any]] = []

    # D1 schema
    problems = []
    if list(df.columns) != COLUMNS:
        problems.append(f"columns {list(df.columns)}")
    if df[COLUMNS].isna().any().any():
        problems.append("nulls present")
    if not set(df["label"].unique()) <= {0, 1}:
        problems.append("label outside {0,1}")
    if not set(df["split"].unique()) <= set(SPLITS):
        problems.append("unknown split value")
    if not set(df["lang"].unique()) <= set(LANGS):
        problems.append("unknown lang value")
    if not set(df["origin"].unique()) <= set(ORIGINS):
        problems.append("unknown origin value")
    if df["id"].duplicated().any():
        problems.append("duplicate ids")
    out.append(_result("D1", "schema", not problems, "; ".join(problems) or "ok"))

    # D2 no empty text
    empty = int((~df["text"].map(has_text_content)).sum())
    out.append(_result("D2", "no empty text", empty == 0, f"{empty} rows empty after cleaning"))

    # D3 exact leakage
    key = df["text"].str.lower()
    nsplit = df.groupby(key)["split"].nunique()
    leaks = int((nsplit > 1).sum())
    out.append(_result("D3", "exact leakage", leaks == 0, f"{leaks} texts appear in more than one split"))

    # D4 near-duplicate leakage
    if check_near_dups:
        bad = cross_split_near_duplicates(df, threshold, seed)
        out.append(_result("D4", "near-duplicate leakage", bad == 0, f"{bad} cross-split pairs with Jaccard >= {threshold}"))
        bad_short = cross_split_short_templates(df)
        out.append(_result("D4b", "short-template leakage", bad_short == 0,
                           f"{bad_short} cross-split pairs of short texts with word-set Jaccard >= {SHORT_JACCARD}"))
    else:
        out.append(_result("D4", "near-duplicate leakage", False, "skipped"))

    # D5 group integrity
    spl = df.groupby("group_id")["split"].nunique()
    broken = int((spl > 1).sum())
    out.append(_result("D5", "group integrity", broken == 0, f"{broken} groups span more than one split"))

    # D6 stratification (within 2 points of the whole)
    # Labels are checked on all rows. Language shares are checked only among languages
    # without an override, re-normalised, because an override for one language moves the
    # share of every other language in each split too.
    probs = []
    skip_lang = set(lang_shares_override)
    rest = df[~df["lang"].isin(skip_lang)]
    whole_label = df["label"].value_counts(normalize=True)
    whole_lang = rest["lang"].value_counts(normalize=True)
    for s in SPLITS:
        sub = df[df["split"] == s]
        if sub.empty:
            probs.append(f"{s} is empty")
            continue
        lab = sub["label"].value_counts(normalize=True)
        for k in whole_label.index:
            if abs(lab.get(k, 0) - whole_label[k]) > 0.02:
                probs.append(f"{s}: label {k} share {lab.get(k, 0):.3f} vs {whole_label[k]:.3f}")
        sub_rest = rest[rest["split"] == s]
        lng = sub_rest["lang"].value_counts(normalize=True)
        for k in whole_lang.index:
            if abs(lng.get(k, 0) - whole_lang[k]) > 0.02:
                probs.append(f"{s}: lang {k} share {lng.get(k, 0):.3f} vs {whole_lang[k]:.3f}")
    out.append(_result("D6", "stratification", not probs, "; ".join(probs[:6]) or "ok"))

    # D7 size
    ar = df[df["lang"] == "ar"]
    ar_test = ar[ar["split"] == "test"]
    per_class = ar_test["label"].value_counts()
    ar_val = int((ar["split"] == "val").sum())
    n_hold = int((df["split"] == "holdout").sum())
    ok7 = (len(ar_test) >= min_ar_test and int(per_class.min() if len(per_class) == 2 else 0) >= min_ar_test_per_class
           and ar_val >= min_ar_val and n_hold >= min_holdout)
    out.append(_result("D7", "size", ok7,
                       f"Arabic test {len(ar_test)} (per class {per_class.to_dict()}), "
                       f"Arabic val {ar_val}, holdout {n_hold}; "
                       f"needs {min_ar_test}/{min_ar_test_per_class}/{min_ar_val}/{min_holdout}"))

    # D9 (first part) cleaning idempotent
    bad9 = check_cleaning_idempotent(df["text_raw"])
    out.append(_result("D9", "clean_text idempotent", bad9 == 0, f"{bad9} of {min(len(df), 10_000)} rows changed on a second pass"))
    return out


def format_results(results: list[dict[str, Any]]) -> str:
    return "\n".join(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']:<3} {r['test']:<24} {r['detail']}" for r in results)


# ---------------------------------------------------------- D8 / D10 and files
def audit_sample(df: pd.DataFrame, n_per_cell: int = 50, seed: int = 42,
                 langs: tuple[str, ...] = ("ar", "latin")) -> pd.DataFrame:
    """D8: random train rows per language and label, for a hand label audit (200 rows by default)."""
    train = df[df["split"] == "train"]
    parts = []
    for lang in langs:
        for label in (0, 1):
            cell = train[(train["lang"] == lang) & (train["label"] == label)]
            parts.append(cell.sample(n=min(n_per_cell, len(cell)), random_state=seed))
    out = pd.concat(parts)[["id", "lang", "label", "source", "text"]].copy()
    out["audit_correct"] = ""        # fill in with y / n by hand
    return out.reset_index(drop=True)


def split_file(df: pd.DataFrame) -> pd.DataFrame:
    """The deliverable splits file: ids and split, plus the columns later tests slice by."""
    return (df[["id", "split", "group_id", "label", "lang", "source", "origin"]]
            .sort_values("id").reset_index(drop=True))


def split_file_hash(df: pd.DataFrame) -> str:
    """D10: identical across re-runs with seed 42."""
    s = split_file(df)
    blob = "\n".join(f"{r.id},{r.split},{r.group_id}" for r in s.itertuples(index=False))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ------------------------------------------------------------- saving the table
def table_hash(df: pd.DataFrame) -> str:
    """SHA-256 of the table's content. Goes in every run record as the data-file hash."""
    return hashlib.sha256(df[COLUMNS].sort_values("id").to_csv(index=False).encode("utf-8")).hexdigest()


def save_table(df: pd.DataFrame, path) -> str:
    """Write the full table (csv, gzip if the name ends in .gz) and return its content hash."""
    df[COLUMNS].to_csv(path, index=False, encoding="utf-8")
    return table_hash(df)


def load_table(path) -> pd.DataFrame:
    """Read a saved table. Strings like "NA" or "None" in emails must stay text, hence no NA parsing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[], dtype={"label": int, "n_words": int})
