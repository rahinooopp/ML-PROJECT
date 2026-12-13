"""Tests for preprocess.py (Reference section 3 cleaning, D9; section 2 meta.lang, B8).

Run from the repo root:  python -m pytest tests/module2 -q
"""
import random
import time

from backend.modules.module2_text.preprocess import clean_text, detect_lang, has_text_content


def test_html_tags_stripped_and_words_kept():
    assert clean_text("<p>Your <b>account</b> is suspended</p>") == "Your account is suspended"


def test_inline_tag_inside_word_is_joined_but_block_tag_splits():
    assert clean_text("v<b>e</b>rify") == "verify"
    assert clean_text("Hello<br>World") == "Hello World"


def test_style_script_and_comments_removed():
    assert clean_text("<style>a{color:red}</style>Hello<script>alert(1)</script> there") == "Hello there"
    assert clean_text("Hi<!-- hidden > text --> you") == "Hi you"


def test_anchor_becomes_url_marker_and_repeats_merge():
    assert clean_text('<a href="http://evil.com/login">Click here</a>') == "[URL] Click here"
    assert clean_text('<a href="http://evil.com">http://evil.com</a>') == "[URL]"


def test_plain_urls_replaced_and_trailing_punctuation_kept_out():
    out = clean_text("Visit http://evil.com/a?b=1. Now, or www.evil.org/x!")
    assert "http" not in out and "www" not in out
    assert out.count("[URL]") == 2
    assert out.endswith("!")


def test_entities_unescaped_and_nbsp_becomes_space():
    assert clean_text("Tom &amp; Jerry&nbsp;win") == "Tom & Jerry win"


def test_zero_width_bidi_bom_and_soft_hyphen_removed():
    assert clean_text("ver\u200bify") == "verify"
    assert clean_text("\ufeffpass\u00adword") == "password"
    assert clean_text("\u202eevil\u202c") == "evil"


def test_fullwidth_letters_fold_with_nfkc():
    assert clean_text("\uff56\uff45\uff52\uff49\uff46\uff59") == "verify"


def test_arabic_diacritics_and_tatweel_removed():
    assert clean_text("حسـابك") == "حسابك"
    assert clean_text("فَوْرًا") == "فورا"


def test_null_bytes_and_lone_surrogates_never_crash():
    assert clean_text("a\x00b") == "ab"
    assert clean_text("a\ud800b") == "ab"
    assert clean_text("\U0001F600 hello \U0001F600") == "\U0001F600 hello \U0001F600"


def test_whitespace_collapsed():
    assert clean_text("  a \n\t b   c ") == "a b c"


def test_cut_at_50000_chars():
    out = clean_text("a" * 200_000)
    assert len(out) == 50_000


def test_unclosed_script_and_unterminated_tag_do_not_hang():
    start = time.perf_counter()
    clean_text("<script>" * 6000 + "x" * 1000)
    clean_text("<a " * 15000)
    clean_text("<style " * 6000)
    assert time.perf_counter() - start < 2.0


def test_double_encoded_html_is_stable():
    once = clean_text("&amp;lt;b&amp;gt;hi&amp;lt;/b&amp;gt;")
    assert clean_text(once) == once


def test_idempotent_on_10000_random_tricky_strings():
    """D9: clean_text(clean_text(x)) == clean_text(x) on 10,000 rows."""
    pieces = [
        "<a href='http://x.com'>", "</a>", "<b>", "</b>", "<br>", "&amp;", "&lt;", "&gt;",
        "&#x3c;b&#x3e;", "http://evil.com/a", "www.evil.org", "[URL]", "\u200b", "\u0640",
        "\u064e", "\uff57\uff57\uff57.ex.com", " ", "\n", "hello", "مرحبا", "<script>", "</script>",
        "<style>", "</style>", "<!--", "-->", "<", ">", "\ufeff", "\u202e", "\x00", "&nbsp;",
    ]
    rng = random.Random(42)
    for _ in range(10_000):
        s = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 30)))
        c = clean_text(s)
        assert clean_text(c) == c, repr(s)


def test_has_text_content():
    assert has_text_content("hello")
    assert has_text_content("مرحبا")
    assert not has_text_content("")
    assert not has_text_content("[URL]")
    assert not has_text_content("[URL] [URL]")
    assert not has_text_content("12345 !!!")


def test_detect_lang_four_values():
    assert detect_lang("Hello world, please verify your account") == "latin"
    assert detect_lang("مرحبا بكم في موقعنا الرسمي") == "ar"
    assert detect_lang("يرجى عمل Verify لحسابك في البنك عبر Link") == "mixed"
    assert detect_lang("你好世界请验证你的账户") == "other"
    assert detect_lang("12345") == "other"
    assert detect_lang("") == "other"
    assert detect_lang("[URL]") == "other"
