"""Module 2 public entry point: predict_text(email_body, explain=True).

This is the only function other members call (Reference section 2).

Guarantees kept here:
  1. predict_text never raises; every failure returns status "error".
  2. Same text -> same probability and same attributions.
  3. probability is a plain Python float (never numpy/torch).
  4. words == whitespace split of the cleaned text.
  5. Attribution scores are clipped at 0 and divided by the email's maximum.
  6. Until trained weights exist (weights/manifest.json), the stub engine returns the same schema with
     meta.engine == "stub". Stub numbers are never reported as results.
  7. With weights present, QLoRAEngine runs the merged XLM-R + LoRA model (meta.engine == "qlora", the
     name fixed by the contract, whichever training method produced the adapter). It has NO word-level
     explanations yet (Captum was not built): xai_data.details and xai_data.words stay empty and
     meta.explained is false. A loading failure is reported as status "error", never as a silent stub.

Call `load_engine()` once at server start-up so the first request does not pay the model-loading time.
"""
from __future__ import annotations

import json
import math
import os
import string
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import CFG
from .preprocess import URL_TOKEN, clean_text, detect_lang, has_text_content

# ------------------------------------------------------------------- engines
@dataclass
class EngineOutput:
    probability: float
    n_tokens: int
    truncated: bool


class Engine(Protocol):
    name: str
    supports_explain: bool

    def predict(self, cleaned: str) -> EngineOutput: ...

    def explain(self, words: list[str]) -> list[float]:
        """Raw attribution per word, aligned with `words`. May be negative."""
        ...


# Tiny bilingual lexicon so the UI team can see highlights before training.
_STUB_LEXICON: dict[str, float] = {
    "urgent": 0.8, "verify": 0.9, "suspended": 1.0, "password": 0.7,
    "account": 0.5, "click": 0.6, "immediately": 0.7, "confirm": 0.6,
    "login": 0.6, "winner": 0.8, "prize": 0.8, "locked": 0.8,
    "expire": 0.6, "expires": 0.6, "bank": 0.4, "security": 0.4,
    "حسابك": 0.6, "تحقق": 0.9, "تأكيد": 0.7, "عاجل": 0.8, "فورا": 0.7,
    "إيقاف": 0.9, "تعليق": 0.7, "جائزة": 0.8, "رابط": 0.5, "اضغط": 0.6,
    "البنك": 0.4,
}
_EDGE_PUNCT = string.punctuation + "\u060c\u061b\u061f\u00ab\u00bb\u201c\u201d\u2018\u2019\u2026"


def _word_key(word: str) -> str:
    """Key used in xai_data.details: [URL] stays, others lose edge punctuation."""
    if URL_TOKEN in word:
        return URL_TOKEN
    return word.strip(_EDGE_PUNCT).lower()


class StubEngine:
    """Deterministic placeholder. Not a model; do not report its numbers."""

    name = "stub"
    supports_explain = True

    def predict(self, cleaned: str) -> EngineOutput:
        words = cleaned.split()
        s = sum(_STUB_LEXICON.get(_word_key(w), 0.0) for w in words)
        p = 1.0 / (1.0 + math.exp(-(-2.0 + 1.1 * s)))
        return EngineOutput(min(max(p, 0.02), 0.98), n_tokens=len(words), truncated=False)

    def explain(self, words: list[str]) -> list[float]:
        return [_STUB_LEXICON.get(_word_key(w), 0.0) for w in words]


class QLoRAEngine:
    """XLM-RoBERTa-base + the trained LoRA adapter, merged, in full precision (the serving configuration, E8).

    Reads weights/manifest.json for max_length and truncation so that serving tokenizes exactly as training did.
    Plain prediction needs no lock; torch.inference_mode makes it safe to call from several threads.
    """

    name = "qlora"
    supports_explain = False

    def __init__(self, weights_dir: Path | str | None = None, device: str | None = None):
        import torch

        from .qlora_model import load_inference_model
        from .tokenizer import TextTokenizer

        weights_dir = Path(weights_dir or CFG.weights_dir)
        self.manifest = json.loads((weights_dir / "manifest.json").read_text(encoding="utf-8"))
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = TextTokenizer.from_pretrained(
            CFG.base_model, max_length=int(self.manifest["max_length"]), truncation=self.manifest["truncation"])
        self.model = load_inference_model(weights_dir, CFG, device=self.device)

    def predict(self, cleaned: str) -> EngineOutput:
        enc = self.tokenizer.encode(cleaned)
        ids = self.torch.tensor([enc.input_ids], device=self.device)
        mask = self.torch.tensor([enc.attention_mask], device=self.device)
        with self.torch.inference_mode():
            logits = self.model(input_ids=ids, attention_mask=mask).logits
        p = float(self.torch.softmax(logits.float(), dim=-1)[0, 1])
        return EngineOutput(p, n_tokens=len(enc.input_ids), truncated=enc.truncated)

    def explain(self, words: list[str]) -> list[float]:
        return []                                        # no Captum in this release


_ENGINE: Engine | None = None
_ENGINE_ERROR: str | None = None
_ENGINE_LOCK = threading.Lock()
_EXPLAIN_LOCK = threading.Lock()  # Captum registers hooks, so one explanation at a time


def _build_engine() -> Engine:
    """Real engine if trained weights are shipped, stub if there are none (development only)."""
    manifest = CFG.weights_dir / "manifest.json"
    if manifest.exists():
        return QLoRAEngine(CFG.weights_dir)
    if os.environ.get("MODULE2_REQUIRE_MODEL") == "1":
        raise FileNotFoundError(f"MODULE2_REQUIRE_MODEL=1 but {manifest} is missing: the weights/ folder was not copied")
    return StubEngine()


def get_engine() -> Engine:
    global _ENGINE, _ENGINE_ERROR
    if _ENGINE is None:
        with _ENGINE_LOCK:
            if _ENGINE is None:
                if _ENGINE_ERROR is not None:               # do not retry a slow, failing load on every request
                    raise RuntimeError(f"model failed to load earlier: {_ENGINE_ERROR}")
                try:
                    _ENGINE = _build_engine()
                except Exception as exc:
                    _ENGINE_ERROR = f"{type(exc).__name__}: {exc}"
                    raise
    return _ENGINE


def load_engine() -> str:
    """Call once at server start-up. Returns the engine name ("qlora" or "stub"); raises if the model cannot load."""
    return get_engine().name


def set_engine(engine: Engine | None) -> None:
    """For tests: inject an engine, or pass None to rebuild on next call."""
    global _ENGINE, _ENGINE_ERROR
    with _ENGINE_LOCK:
        _ENGINE, _ENGINE_ERROR = engine, None


# ------------------------------------------------------------ result building
def _engine_name() -> str:
    """Name of the engine in use, also for no_input/error results, so "stub" never appears next to a real model."""
    if _ENGINE is not None:
        return _ENGINE.name
    return "qlora" if (CFG.weights_dir / "manifest.json").exists() else "stub"


def _latency_ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def _result(
    status: str,
    t0: float,
    *,
    probability: float | None = None,
    details: dict[str, float] | None = None,
    words: list[list[Any]] | None = None,
    lang: str = "other",
    n_tokens: int = 0,
    truncated: bool = False,
    engine: str | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "module_name": CFG.module_name,
        "probability": probability,
        "status": status,
        "xai_data": {
            "type": "token_attribution",
            "details": details or {},
            "words": words or [],
        },
        "meta": {
            "lang": lang,
            "n_tokens": n_tokens,
            "truncated": truncated,
            "latency_ms": _latency_ms(t0),
            "engine": engine or _engine_name(),
            "explained": bool(words),                      # additive field: false means "no word highlights available"
        },
    }
    if message is not None:
        res["message"] = message
    return res


def _normalise(raw: list[float]) -> list[float] | None:
    """Clip at 0, divide by the maximum. None if the maximum is 0 or below."""
    clipped = [float(x) if (isinstance(x, (int, float)) and math.isfinite(x) and x > 0) else 0.0 for x in raw]
    top = max(clipped, default=0.0)
    if top <= 0.0:
        return None
    return [x / top for x in clipped]


def _build_xai(words: list[str], scores: list[float]) -> tuple[dict[str, float], list[list[Any]]]:
    pairs = [[w, round(s, CFG.prob_decimals)] for w, s in zip(words, scores)]
    best: dict[str, float] = {}
    for w, s in pairs:
        key = _word_key(w)
        if key and s > 0.0 and s > best.get(key, 0.0):
            best[key] = s
    top = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[: CFG.top_k_details]
    return dict(top), pairs


# --------------------------------------------------------------- public entry
def _predict(email_body: Any, explain: bool, t0: float) -> dict[str, Any]:
    if email_body is None:
        return _result("no_input", t0)
    if not isinstance(email_body, str):
        return _result("error", t0, message=f"email_body must be str, got {type(email_body).__name__}")

    cleaned = clean_text(email_body)
    if not has_text_content(cleaned):
        return _result("no_input", t0)

    engine = get_engine()
    out = engine.predict(cleaned)
    p = float(out.probability)
    if not math.isfinite(p):
        raise ValueError("engine returned a non-finite probability")
    p = round(min(max(p, 0.0), 1.0), CFG.prob_decimals)

    details: dict[str, float] = {}
    words: list[list[Any]] = []
    if explain and p >= CFG.explain_min_p and getattr(engine, "supports_explain", True):
        word_list = cleaned.split()
        with _EXPLAIN_LOCK:
            raw = engine.explain(word_list)
        scores = _normalise(raw)
        if scores is not None:
            details, words = _build_xai(word_list, scores)

    return _result(
        "success", t0,
        probability=p, details=details, words=words,
        lang=detect_lang(cleaned), n_tokens=int(out.n_tokens),
        truncated=bool(out.truncated), engine=engine.name,
    )


def predict_text(email_body: Any, explain: bool = True) -> dict[str, Any]:
    """Score one email body. Always returns the contract dict; never raises."""
    t0 = time.perf_counter()
    try:
        return _predict(email_body, explain, t0)
    except Exception as exc:  # guarantee 1: every failure becomes status "error"
        return _result("error", t0, message=f"{type(exc).__name__}: {exc}")
