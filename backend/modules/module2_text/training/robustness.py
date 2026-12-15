"""Robustness tests (Reference section 7): deterministic perturbations (CS5), benign edits (B9), retained recall.

A perturbation is "handled by cleaning" when clean_text maps the perturbed text back to the original cleaned text
(zero-width characters, full-width letters, Arabic tatweel, HTML tags). Those must keep retained recall >= 99% (B6) and
are checked WITHOUT any model. The others (leetspeak, spaced letters, homoglyphs) are model-dependent (B7: >= 90% or
document the number).
"""
from __future__ import annotations

import hashlib
import random
from typing import Callable, Sequence

import numpy as np

from ..preprocess import clean_text

HANDLED = ("zero_width", "fullwidth", "tatweel", "html_tags")
UNHANDLED = ("leetspeak", "spaced_letters", "homoglyphs")
KINDS = HANDLED + UNHANDLED

_LEET = str.maketrans({"a": "@", "e": "3", "i": "1", "o": "0"})
_HOMOGLYPH = str.maketrans({"a": "\u0430", "e": "\u0435", "o": "\u043e", "p": "\u0440", "c": "\u0441", "x": "\u0445", "y": "\u0443"})
_ARABIC = range(0x0621, 0x064B)


def _rng(text: str, kind: str, seed: int) -> random.Random:
    return random.Random(f"{seed}|{kind}|{hashlib.sha256(text.encode('utf-8')).hexdigest()}")


def _is_arabic_word(w: str) -> bool:
    return any(ord(c) in _ARABIC for c in w)


def perturb(text: str, kind: str, seed: int = 42, rate: float = 0.3) -> str:
    """Deterministic perturbation of about `rate` of the eligible words."""
    if kind not in KINDS:
        raise ValueError(f"unknown perturbation {kind!r}")
    rng = _rng(text, kind, seed)
    out = []
    for w in text.split():
        hit = rng.random() < rate
        if not hit:
            out.append(w)
        elif kind == "zero_width" and len(w) >= 4:
            i = rng.randint(1, len(w) - 1)
            out.append(w[:i] + "\u200b" + w[i:])
        elif kind == "fullwidth":
            out.append("".join(chr(ord(c) + 0xFEE0) if ("a" <= c <= "z" or "A" <= c <= "Z" or "0" <= c <= "9") else c for c in w))
        elif kind == "tatweel" and _is_arabic_word(w) and len(w) >= 3:
            i = rng.randint(1, len(w) - 1)
            out.append(w[:i] + "\u0640" + w[i:])
        elif kind == "html_tags" and len(w) >= 2:
            out.append(f"<b>{w}</b>" if rng.random() < 0.5 else w[: len(w) // 2] + "<i></i>" + w[len(w) // 2:])
        elif kind == "leetspeak" and len(w) >= 4:
            out.append(w.lower().translate(_LEET))
        elif kind == "spaced_letters" and len(w) >= 5 and w.isalpha():
            out.append(" ".join(w))
        elif kind == "homoglyphs":
            out.append(w.translate(_HOMOGLYPH))
        else:
            out.append(w)
    return " ".join(out)


def cleaning_undoes(texts: Sequence[str], kind: str, seed: int = 42) -> float:
    """Share of texts whose cleaned perturbed version equals the cleaned original (B6, no model needed)."""
    same = sum(clean_text(perturb(t, kind, seed)) == clean_text(t) for t in texts)
    return same / max(1, len(texts))


def retained_recall(p_clean: np.ndarray, p_perturbed: np.ndarray, tau: float = 0.5) -> tuple[float, int]:
    """Of the scams caught when clean (p >= tau), the share still caught after the perturbation, and how many were caught."""
    caught = np.asarray(p_clean) >= tau
    if caught.sum() == 0:
        return float("nan"), 0
    return float((np.asarray(p_perturbed)[caught] >= tau).mean()), int(caught.sum())


def benign_edits(text: str) -> dict[str, str]:
    """Edits that must not change the verdict (B9)."""
    return {"trailing_whitespace": text + "  \n\n \t", "phone_footer": text + "\n\nSent from my phone"}


def edit_stability(p_original: np.ndarray, p_edited: np.ndarray, tolerance: float = 0.05) -> float:
    """Share of emails whose probability moved by at most `tolerance` (B9 gate: >= 95%)."""
    return float((np.abs(np.asarray(p_original) - np.asarray(p_edited)) <= tolerance).mean())
