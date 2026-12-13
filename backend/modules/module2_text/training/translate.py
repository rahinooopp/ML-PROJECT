"""English -> Arabic machine translation for Phase 1 (Reference section 3 / risk 1 fallback).

Why: no confirmed Arabic phishing-email corpus can be downloaded yet. The doc's fallback
is to machine-translate English cases, label them `machine_translated`, and report them
separately. Each Arabic row is linked to its English source row so the pair always lands
in the same split (translation pairs share a group_id).

Flow:
    select_rows        one English row per group, balanced by label
    translate_texts    chunk -> translate -> reassemble ([URL] markers kept), resumable cache
    build_arabic_frame clean the output, drop failed translations, make (en_id, ar_id) pairs
    make_translated_source   all of the above -> SourceSpec + pairs + stats for build_dataset

The translator is a plain object with .translate(list[str]) -> list[str]. NLLBTranslator
needs a GPU runtime and the `transformers` package; tests use a fake translator.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from ..preprocess import URL_TOKEN, _is_arabic_script, clean_text, has_text_content
from .data import SourceSpec, make_id


class Translator(Protocol):
    def translate(self, chunks: list[str]) -> list[str]: ...


# ------------------------------------------------------------------- chunking
_SENT = re.compile(r"(?<=[.!?])\s+")


def split_into_chunks(text: str, max_words: int = 60) -> list[str]:
    """Pack sentences into chunks of at most max_words words (long sentences are cut)."""
    chunks: list[str] = []
    cur: list[str] = []
    for sent in _SENT.split(text):
        words = sent.split()
        while len(words) > max_words:
            if cur:
                chunks.append(" ".join(cur))
                cur = []
            chunks.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if cur and len(cur) + len(words) > max_words:
            chunks.append(" ".join(cur))
            cur = []
        cur.extend(words)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _key(chunk: str) -> str:
    return hashlib.sha1(chunk.encode("utf-8")).hexdigest()[:20]


# ------------------------------------------------------------ resumable cache
def _load_cache(path: Path | None) -> dict[str, str]:
    cache: dict[str, str] = {}
    if path is not None and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                cache[rec["k"]] = rec["t"]
            except (ValueError, KeyError):
                continue            # a line cut off by a dropped session
    return cache


def _append_cache(path: Path | None, items: list[tuple[str, str]]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as f:
            f.seek(-1, 2)
            needs_newline = f.read(1) != b"\n"      # a crash can leave a half-written last line
    with path.open("a", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        for k, t in items:
            f.write(json.dumps({"k": k, "t": t}, ensure_ascii=False) + "\n")


def translate_texts(texts: list[str], translator: Translator, cache_path: str | Path | None = None,
                    max_words: int = 60, batch_size: int = 16, log_every: int = 20) -> list[str]:
    """Translate whole texts. [URL] markers are kept in place and never sent to the model.

    Chunks are cached on disk after every batch, so a dropped Colab session resumes where it
    stopped. Use one cache file per translation model.
    """
    cache_path = Path(cache_path) if cache_path else None
    plans = [[split_into_chunks(part, max_words) for part in t.split(URL_TOKEN)] for t in texts]
    unique = sorted({c for plan in plans for part in plan for c in part}, key=lambda c: (len(c), c))
    cache = _load_cache(cache_path)
    todo = [c for c in unique if _key(c) not in cache]
    t0 = time.perf_counter()
    for b, i in enumerate(range(0, len(todo), batch_size), start=1):
        batch = todo[i:i + batch_size]
        outs = translator.translate(batch)
        if len(outs) != len(batch):
            raise RuntimeError(f"translator returned {len(outs)} outputs for {len(batch)} chunks")
        items = [(_key(c), o) for c, o in zip(batch, outs)]
        cache.update(items)
        _append_cache(cache_path, items)
        if log_every and b % log_every == 0:
            done = min(i + batch_size, len(todo))
            rate = done / (time.perf_counter() - t0)
            print(f"  translated {done}/{len(todo)} chunks ({rate:.1f}/s)")
    results = []
    for plan in plans:
        segments = [" ".join(cache[_key(c)] for c in part) for part in plan]
        results.append(f" {URL_TOKEN} ".join(segments).strip())
    return results


# --------------------------------------------------------------- real translator
class NLLBTranslator:
    """facebook/nllb-200-distilled-600M, English -> Modern Standard Arabic. Needs a GPU for speed.

    Licence: check the model card before the report cites it (I believe NLLB-200 is
    non-commercial, CC-BY-NC); record it in DATA_CARD.md either way.
    """

    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M",
                 src_lang: str = "eng_Latn", tgt_lang: str = "arb_Arab",
                 num_beams: int = 2, max_new_tokens: int = 256):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_name, src_lang=src_lang)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        self.tgt_id = self.tok.convert_tokens_to_ids(tgt_lang)
        self.num_beams, self.max_new_tokens = num_beams, max_new_tokens
        self.name = model_name

    def translate(self, chunks: list[str]) -> list[str]:
        enc = self.tok(chunks, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, forced_bos_token_id=self.tgt_id,
                                      num_beams=self.num_beams, max_new_tokens=self.max_new_tokens)
        return self.tok.batch_decode(out, skip_special_tokens=True)


# --------------------------------------------------------------- selection etc.
def select_rows(df: pd.DataFrame, n_per_class: int = 1100, min_words: int = 20,
                max_words: int = 180, seed: int = 42) -> pd.DataFrame:
    """English rows to translate: one per group (no campaign duplicates), balanced by label.

    Default is a random sample. Once the Phase 2 baseline exists, "hard" cases (the ones it
    gets wrong or is unsure about) can replace this selection.
    """
    pool = df[(df["lang"] == "latin") & df["n_words"].between(min_words, max_words)]
    pool = pool.sort_values("id").drop_duplicates("group_id")
    parts = []
    for label in (0, 1):
        sub = pool[pool["label"] == label]
        parts.append(sub.sample(n=min(n_per_class, len(sub)), random_state=seed))
    return pd.concat(parts).sort_values("id").reset_index(drop=True)


def arabic_share(text: str) -> float:
    letters = [ch for ch in text.replace(URL_TOKEN, "") if ch.isalpha()]
    return sum(_is_arabic_script(ord(ch)) for ch in letters) / len(letters) if letters else 0.0


def build_arabic_frame(src: pd.DataFrame, arabic_raw: list[str], min_arabic_share: float = 0.5,
                       length_ratio: tuple[float, float] = (0.4, 2.5)) -> tuple[pd.DataFrame, list[tuple[str, str]], dict[str, int]]:
    """Clean translations, drop failures, and return (frame, (en_id, ar_id) pairs, stats)."""
    stats: Counter = Counter(rows_in=len(src))
    rows: list[dict[str, Any]] = []
    pairs: list[tuple[str, str]] = []
    for (sid, label, en), ar_raw in zip(src[["id", "label", "text"]].itertuples(index=False), arabic_raw):
        ar = clean_text(ar_raw)
        if not has_text_content(ar):
            stats["dropped_empty"] += 1
        elif ar.lower() == en.lower():
            stats["dropped_copied_unchanged"] += 1
        elif arabic_share(ar) < min_arabic_share:
            stats["dropped_not_mostly_arabic"] += 1
        elif not (length_ratio[0] <= len(ar.split()) / max(1, len(en.split())) <= length_ratio[1]):
            stats["dropped_length_ratio"] += 1
        else:
            rows.append({"text": ar, "label": int(label), "src_id": sid})
            pairs.append((sid, make_id(ar)))
    stats["rows_kept"] = len(rows)
    return pd.DataFrame(rows, columns=["text", "label", "src_id"]), pairs, dict(stats)


def review_sheet(src: pd.DataFrame, arabic_raw: list[str], n: int = 30, seed: int = 42) -> pd.DataFrame:
    """Side-by-side sample for an Arabic-fluent reviewer. verdict: good / usable / bad."""
    sheet = pd.DataFrame({"id": src["id"], "label": src["label"],
                          "english": src["text"].str[:350], "arabic": [a[:350] for a in arabic_raw]})
    sheet = sheet.sample(n=min(n, len(sheet)), random_state=seed).reset_index(drop=True)
    sheet["verdict"] = ""
    return sheet


def make_translated_source(df: pd.DataFrame, translator: Translator, *, n_per_class: int = 1100,
                           cache_path: str | Path | None = None, seed: int = 42,
                           source: str = "ar_mt_zefang") -> tuple[SourceSpec, list[tuple[str, str]], dict[str, int]]:
    """Select, translate, filter. Feed the result to build_dataset(..., translation_pairs=pairs)."""
    src = select_rows(df, n_per_class=n_per_class, seed=seed)
    arabic_raw = translate_texts(src["text"].tolist(), translator, cache_path)
    frame, pairs, stats = build_arabic_frame(src, arabic_raw)
    spec = SourceSpec(frame=frame, text_col="text", label_col="label", source=source,
                      label_map={0: 0, 1: 1}, origin="machine_translated")
    return spec, pairs, stats
