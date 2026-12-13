"""Cleaning, content check and language detection for Module 2.

Pure Python, no torch. Training and serving both import `clean_text` from here
(Reference section 3: "same function at training and serving").

Cleaning order (section 3):
  1. cut at 50,000 characters
  2. remove <style>/<script> blocks (and HTML comments); <a href=...> -> [URL]
  3. strip remaining tags; unescape HTML entities
  4. Unicode NFKC
  5. delete zero-width, soft-hyphen, BOM and bidi control characters
  6. delete Arabic diacritics and tatweel
  7. replace URLs with [URL]; merge repeated markers
  8. collapse whitespace

Two small deviations, both on purpose:
  * Step 5 deletes every Unicode "format" (Cf), control (Cc) and surrogate (Cs)
    character except whitespace. That covers the listed ones and also null
    bytes and lone surrogates, which must never crash the module.
  * The pipeline repeats until the text stops changing (max 5 passes). This
    makes clean_text idempotent (test D9) even for double-encoded HTML such as
    "&amp;lt;b&amp;gt;" and for NFKC producing new "<" characters.

All scanning loops are linear in the input length (no regex that can go
quadratic on "<script" repeated 10,000 times).
"""
from __future__ import annotations

import html
import re
import unicodedata

from .config import CFG

URL_TOKEN = CFG.url_token
_MAX_PASSES = 5

# --------------------------------------------------------------------------- HTML
_INLINE_TAGS = frozenset(
    "a abbr b bdi bdo big cite code del em font i ins kbd mark q s small span "
    "strike strong sub sup tt u".split()
)

_COMMENT_OPEN = re.compile(r"<!--")
_COMMENT_CLOSE = re.compile(r"-->")
_STYLE_OPEN = re.compile(r"<style\b", re.I)
_STYLE_CLOSE = re.compile(r"</style\s*>", re.I)
_SCRIPT_OPEN = re.compile(r"<script\b", re.I)
_SCRIPT_CLOSE = re.compile(r"</script\s*>", re.I)

_TAG_START = re.compile(r"<(?:/?[A-Za-z]|[!?])")
_TAG_NAME = re.compile(r"</?([A-Za-z][A-Za-z0-9]*)")
_HREF = re.compile(r"\bhref\s*=", re.I)


def _drop_spans(text: str, open_re: re.Pattern, close_re: re.Pattern, repl: str = " ") -> str:
    """Remove every open..close span. An unclosed opener is left alone."""
    out: list[str] = []
    pos = 0
    while True:
        m = open_re.search(text, pos)
        if m is None:
            break
        c = close_re.search(text, m.end())
        if c is None:  # no closer anywhere after this point
            break
        out.append(text[pos:m.start()])
        out.append(repl)
        pos = c.end()
    out.append(text[pos:])
    return "".join(out)


def _tag_replacement(tag: str) -> str:
    m = _TAG_NAME.match(tag)
    if m is None:                      # <!DOCTYPE ...>, <?xml ...>
        return " "
    name = m.group(1).lower()
    if name == "a" and not tag.startswith("</") and _HREF.search(tag):
        return f" {URL_TOKEN} "
    # Inline tags vanish so "v<b>e</b>rify" becomes "verify"; block tags
    # become a space so "Hello<br>World" stays two words.
    return "" if name in _INLINE_TAGS else " "


def _replace_tags(text: str) -> str:
    out: list[str] = []
    pos = 0
    while True:
        m = _TAG_START.search(text, pos)
        if m is None:
            break
        end = text.find(">", m.end())
        if end == -1:                  # no ">" left, so no more tags
            break
        out.append(text[pos:m.start()])
        out.append(_tag_replacement(text[m.start():end + 1]))
        pos = end + 1
    out.append(text[pos:])
    return "".join(out)


# ------------------------------------------------------------------ invisibles
_ARABIC_MARKS = re.compile(
    "[\u0610-\u061A"      # Arabic small high signs
    "\u064B-\u065F"       # fathatan ... wavy hamza (harakat)
    "\u0670"              # superscript alef
    "\u06D6-\u06ED"       # Quranic annotation marks
    "\u0640]"             # tatweel
)


def _strip_invisible(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch.isspace():
            out.append(ch)
        elif unicodedata.category(ch) not in ("Cf", "Cc", "Cs"):
            out.append(ch)
    return "".join(out)


# ------------------------------------------------------------------------ URLs
_URL_RE = re.compile(
    r"(?:(?:https?|ftp)://|www\.)"
    r"[^\s<>\"'\u00a0]*"
    r"[^\s<>\"'\u00a0.,;:!?)\]}\u060c\u061b\u061f\u00bb\u201d\u2019]",
    re.I,
)
_URL_MERGE = re.compile(re.escape(URL_TOKEN) + r"(?:\s*" + re.escape(URL_TOKEN) + r")+")
_WS = re.compile(r"\s+")


def _clean_once(text: str) -> str:
    text = text[: CFG.max_chars]
    text = _drop_spans(text, _COMMENT_OPEN, _COMMENT_CLOSE, "")
    text = _drop_spans(text, _STYLE_OPEN, _STYLE_CLOSE)
    text = _drop_spans(text, _SCRIPT_OPEN, _SCRIPT_CLOSE)
    text = _replace_tags(text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = _strip_invisible(text)
    text = _ARABIC_MARKS.sub("", text)
    text = _URL_RE.sub(f" {URL_TOKEN} ", text)
    text = _URL_MERGE.sub(URL_TOKEN, text)
    return _WS.sub(" ", text).strip()


def clean_text(text: str) -> str:
    """Clean one email body. Raises TypeError for non-str input.

    Callers that must never raise (predict_text) check the type first.
    """
    if not isinstance(text, str):
        raise TypeError(f"clean_text expects str, got {type(text).__name__}")
    prev = text
    for _ in range(_MAX_PASSES):
        cur = _clean_once(prev)
        if cur == prev:
            return cur
        prev = cur
    return prev


def has_text_content(cleaned: str) -> bool:
    """True if the cleaned text has at least one letter outside [URL] markers."""
    return any(ch.isalpha() for ch in cleaned.replace(URL_TOKEN, ""))


# -------------------------------------------------------------------- language
def _is_arabic_script(cp: int) -> bool:
    return (
        0x0600 <= cp <= 0x06FF
        or 0x0750 <= cp <= 0x077F
        or 0x08A0 <= cp <= 0x08FF
        or 0xFB50 <= cp <= 0xFDFF
        or 0xFE70 <= cp <= 0xFEFF
    )


def _is_latin_script(cp: int) -> bool:
    return (
        0x41 <= cp <= 0x5A
        or 0x61 <= cp <= 0x7A
        or 0x00C0 <= cp <= 0x024F
        or 0x1E00 <= cp <= 0x1EFF
    )


def detect_lang(cleaned: str) -> str:
    """'ar', 'latin', 'mixed' or 'other' (section 2, meta.lang rule).

    r = Arabic-script letters / all letters.
    ar if r >= 0.8, latin if r <= 0.2, mixed in between, and other if fewer
    than half of the letters are Arabic or Latin (or there are no letters).
    """
    letters = arabic = latin = 0
    for ch in cleaned.replace(URL_TOKEN, ""):
        if not ch.isalpha():
            continue
        letters += 1
        cp = ord(ch)
        if _is_arabic_script(cp):
            arabic += 1
        elif _is_latin_script(cp):
            latin += 1
    if letters == 0 or (arabic + latin) * 2 < letters:
        return "other"
    r = arabic / letters
    if r >= 0.8:
        return "ar"
    if r <= 0.2:
        return "latin"
    return "mixed"
