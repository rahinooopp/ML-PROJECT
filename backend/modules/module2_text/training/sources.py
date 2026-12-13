"""Loaders for the public corpora listed in Reference section 3.

Only source 1 (zefang-liu/phishing-email-dataset) is wired up so far: its columns
and labels were read on the dataset page. Sources 2 to 6 are added after you inspect
them on Colab (Q2): print `.columns`, label counts and the licence first, then we
write the loader against what you actually see.

These functions need internet and the `datasets` package, so they run on Colab.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..preprocess import clean_text
from .data import SourceSpec, make_id
from .translate import arabic_share

ZEFANG_ID = "zefang-liu/phishing-email-dataset"
ZEFANG_TEXT_COL = "Email Text"
ZEFANG_LABEL_COL = "Email Type"
ZEFANG_LABELS = {"Safe Email": 0, "Phishing Email": 1}


def load_zefang_raw() -> pd.DataFrame:
    """All splits of the dataset as one DataFrame."""
    from datasets import load_dataset

    ds = load_dataset(ZEFANG_ID)
    return pd.concat([ds[name].to_pandas() for name in ds.keys()], ignore_index=True)


def zefang_spec(raw: pd.DataFrame) -> SourceSpec:
    missing = {ZEFANG_TEXT_COL, ZEFANG_LABEL_COL} - set(raw.columns)
    if missing:
        raise ValueError(f"{ZEFANG_ID}: expected columns {sorted(missing)} not found; got {list(raw.columns)}")
    unknown = set(raw[ZEFANG_LABEL_COL].dropna().unique()) - set(ZEFANG_LABELS)
    if unknown:
        print(f"WARNING: unmapped labels will be dropped: {sorted(unknown)}")
    return SourceSpec(frame=raw, text_col=ZEFANG_TEXT_COL, label_col=ZEFANG_LABEL_COL,
                      source="en_zefang", label_map=ZEFANG_LABELS, origin="native")


# =============================================================================
# Arabic sources found on Kaggle and GitHub (columns read from the real files)
# Each *_spec / *_specs function takes DataFrames, so it can be tested without files.
# Origins here are the CONSERVATIVE reading; an Arabic-fluent reviewer can change them.
# =============================================================================
def _spec(frame: pd.DataFrame, source: str, origin: str, label_map: dict | None = None) -> SourceSpec:
    return SourceSpec(frame=frame, text_col="text", label_col="label", source=source,
                      label_map=label_map or {0: 0, 1: 1}, origin=origin)


# --- Salloum English/Arabic phishing email corpus (Kaggle: saidasalloum/...) ----------
# legit-bilingual.csv has its two headers SWAPPED ("Arabic Text" holds English), so the
# Arabic side is chosen per row by script, never by column name.
def salloum_specs(legit: pd.DataFrame, phishing: pd.DataFrame) -> tuple[SourceSpec, SourceSpec, list[tuple[str, str]]]:
    """Return (arabic spec, english spec, (english_id, arabic_id) pairs).

    Add BOTH specs to build_dataset and pass the pairs as translation_pairs, so each pair
    (and any near-duplicate of its English side in source 1) stays in one split.
    """
    ar_rows, en_rows, pairs = [], [], []
    for frame, label in ((legit, 0), (phishing, 1)):
        for a, e in zip(frame["Arabic Text"], frame["English Text"]):
            if not (isinstance(a, str) and isinstance(e, str)):
                continue
            if arabic_share(a) < arabic_share(e):
                a, e = e, a
            ar_rows.append({"text": a, "label": label})
            en_rows.append({"text": e, "label": label})
            pairs.append((make_id(clean_text(e)), make_id(clean_text(a))))
    return (_spec(pd.DataFrame(ar_rows), "ar_salloum", "human_translated"),
            _spec(pd.DataFrame(en_rows), "en_salloum", "native"), pairs)


def load_salloum(folder: str | Path):
    folder = Path(folder)
    return salloum_specs(pd.read_csv(folder / "legit-bilingual.csv"),
                         pd.read_csv(folder / "phishing-bilingual.csv"))


# --- "Arabic Phishing and Legitimate emails" xlsx (Kaggle: bacartaleb/...) -------------
APE_CONTENT = "\u0645\u062d\u062a\u0648\u0649 \u0627\u0644\u0625\u064a\u0645\u064a\u0644"   # email content
APE_TYPE = "\u0646\u0648\u0639 \u0627\u0644\u0625\u064a\u0645\u064a\u0644"                   # email type ("Phish Email - 1", ...)


def ape_spec(df: pd.DataFrame, origin: str = "machine_translated") -> SourceSpec:
    """The phishing rows are Arabic versions of English 419 letters, so they are translated;
    whether by hand or machine is unknown, hence the conservative default."""
    kind = df[APE_TYPE].astype(str).str.strip().str.lower()
    is_legit = kind.str.startswith("legit") | kind.str.startswith("legal")      # the file says "Legal Email"
    label = np.where(kind.str.startswith("phish"), 1, np.where(is_legit, 0, -1))
    if (label < 0).any():
        seen = sorted(df.loc[label < 0, APE_TYPE].astype(str).str.split(" - ").str[0].unique())[:10]
        raise ValueError(f"unrecognised values in '{APE_TYPE}': {seen}")
    frame = pd.DataFrame({"text": df[APE_CONTENT], "label": label})
    return _spec(frame, "ar_ape_xlsx", origin)


def load_ape(path: str | Path, origin: str = "machine_translated") -> SourceSpec:
    return ape_spec(pd.read_excel(path), origin)


# --- small synthetic Arabic sets (Kaggle) -----------------------------------------------
def dialectal_spec(df: pd.DataFrame) -> SourceSpec:
    """500 short dialect messages, ~1/3 exact duplicates; synthetic (sultannizar/...)."""
    return _spec(df[["text", "label"]], "ar_dialectal_synth", "synthetic", {"phishing": 1, "safe": 0})


def zeyad_spec(df: pd.DataFrame) -> SourceSpec:
    """10,000 rows but only ~280 unique, templated sentences (zeyadkarim/...). Low value."""
    return _spec(df[["text", "label"]], "ar_zeyad_synth", "synthetic")


# --- LLM-generated Arabic phishing (GitHub: F0u4d8/llm-phishing-shift, CC BY 4.0) --------
_DEFANGED_SCHEME = re.compile(r"hxxp(s?)://", re.I)


def refang(text: str) -> str:
    """hxxp://evil[.]tld -> http://evil.tld, so clean_text turns it into [URL] like a real link."""
    return _DEFANGED_SCHEME.sub(lambda m: "http" + m.group(1) + "://", text).replace("[.]", ".")


def generated_ar(folder: str | Path) -> pd.DataFrame:
    """All Arabic email and SMS files as one frame (text, label=1, source, generator, channel).

    These are scam-only and synthetic, so they must NOT enter train/val/holdout/test: the
    model would learn "LLM-style Arabic = scam". Use them as the CS4 modern-phishing set.
    Defanged links are converted with refang() so they become [URL] after cleaning.
    """
    parts = []
    for f in sorted(Path(folder).glob("*_ar_*.csv")):
        try:
            d = pd.read_csv(f)
        except pd.errors.ParserError:
            d = pd.read_csv(f, engine="python", on_bad_lines="skip")
        generator, channel = f.stem.split("_ar_")
        if "body" in d.columns:                         # never use full_text: it starts with "SCENARIO: sNN"
            text = d["subject"].fillna("").astype(str) + ". " + d["body"].fillna("").astype(str)
        else:
            text = d["message"].astype(str)
        text = text.map(refang)
        parts.append(pd.DataFrame({"text": text, "label": 1, "source": f"ar_gen_{generator}_{channel}",
                                   "generator": generator, "channel": channel,
                                   "scenario_id": d.get("scenario_id")}))
    return pd.concat(parts, ignore_index=True)
