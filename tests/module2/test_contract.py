"""Contract and edge-case tests for predict_text (Reference sections 2 and 7: S7, B1).

Run from the repo root:  python -m pytest tests/module2 -q
"""
import json
import threading
import time

import pytest

from backend.modules.module2_text import inference, predict_text
from backend.modules.module2_text.preprocess import clean_text

inference.set_engine(inference.StubEngine())   # these tests check the CONTRACT, so they always use the stub

SCAM_EN = "Your account has been suspended. Verify your password immediately: http://evil.example/login"
SCAM_AR = "حسابك معلق. تحقق من حسابك فورًا اضغط على الرابط"
BENIGN = "See you at the meeting tomorrow"


def check_contract(res: dict) -> None:
    """Schema rules from section 2. Reused by every test below."""
    assert res["module_name"] == "module_2_text"
    assert res["status"] in {"success", "no_input", "error"}
    json.dumps(res, ensure_ascii=False)  # serialisable, so no numpy/torch scalars

    if res["status"] == "success":
        assert type(res["probability"]) is float
        assert 0.0 <= res["probability"] <= 1.0
    else:
        assert res["probability"] is None
    assert ("message" in res) == (res["status"] == "error")

    xai = res["xai_data"]
    assert xai["type"] == "token_attribution"
    details, words = xai["details"], xai["words"]
    assert len(details) <= 10
    scores = list(details.values())
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 < s <= 1.0 for s in scores)
    assert all(isinstance(w, list) and len(w) == 2 and 0.0 <= w[1] <= 1.0 for w in words)
    if words:
        assert max(w[1] for w in words) == 1.0

    meta = res["meta"]
    assert meta["lang"] in {"ar", "latin", "mixed", "other"}
    assert isinstance(meta["n_tokens"], int) and isinstance(meta["truncated"], bool)
    assert isinstance(meta["latency_ms"], int)
    assert meta["engine"] in {"qlora", "stub"}
    assert isinstance(meta["explained"], bool) and meta["explained"] == bool(words)


def test_english_scam_full_contract():
    res = predict_text(SCAM_EN)
    check_contract(res)
    assert res["status"] == "success" and res["meta"]["lang"] == "latin"
    assert res["xai_data"]["details"]  # P is above explain_min_p, so evidence is present
    assert [w for w, _ in res["xai_data"]["words"]] == clean_text(SCAM_EN).split()
    assert "[URL]" in [w for w, _ in res["xai_data"]["words"]]


def test_arabic_scam_full_contract():
    res = predict_text(SCAM_AR)
    check_contract(res)
    assert res["status"] == "success" and res["meta"]["lang"] == "ar"
    assert res["xai_data"]["details"]


def test_low_probability_email_has_empty_evidence():
    res = predict_text(BENIGN)
    check_contract(res)
    assert res["status"] == "success"
    assert res["probability"] < 0.30
    assert res["xai_data"] == {"type": "token_attribution", "details": {}, "words": []}


def test_explain_false_skips_evidence():
    res = predict_text(SCAM_EN, explain=False)
    check_contract(res)
    assert res["status"] == "success"
    assert res["xai_data"]["details"] == {} and res["xai_data"]["words"] == []


def test_no_input_cases():
    for bad in ["", "   \n\t ", None, "http://evil.example/only-a-url",
                "<html><body><img src='x.png'></body></html>", "<style>p{}</style>",
                "12345", "\u200b\u200b"]:
        res = predict_text(bad)
        check_contract(res)
        assert res["status"] == "no_input", repr(bad)
        assert res["probability"] is None


def test_wrong_type_returns_error_not_exception():
    for bad in [123, 1.5, b"bytes", ["a", "b"], {"a": 1}, object()]:
        res = predict_text(bad)
        check_contract(res)
        assert res["status"] == "error", repr(bad)
        assert isinstance(res["message"], str) and res["message"]


def test_exception_inside_engine_becomes_error():
    class Broken:
        name = "stub"

        def predict(self, cleaned):
            raise RuntimeError("boom")

        def explain(self, words):
            return []

    inference.set_engine(Broken())
    try:
        res = predict_text("hello there")
        check_contract(res)
        assert res["status"] == "error" and "boom" in res["message"]
    finally:
        inference.set_engine(inference.StubEngine())


def test_nan_probability_becomes_error():
    class NanEngine:
        name = "stub"

        def predict(self, cleaned):
            return inference.EngineOutput(float("nan"), 1, False)

        def explain(self, words):
            return []

    inference.set_engine(NanEngine())
    try:
        assert predict_text("hello")["status"] == "error"
    finally:
        inference.set_engine(inference.StubEngine())


def test_hello_succeeds():
    res = predict_text("Hello")
    check_contract(res)
    assert res["status"] == "success"


def test_awkward_inputs_never_raise():
    awkward = [
        "\U0001F600" * 50 + " hello",
        "\u202e" + "evil text" + "\u202c",
        "lone surrogate \ud800 inside text",
        "null\x00byte inside text",
        "你好世界 please verify",
        "urgent " * 10_000,
    ]
    for text in awkward:
        res = predict_text(text)
        check_contract(res)
        assert res["status"] == "success", repr(text[:30])


def test_chinese_is_other_but_still_scored():
    res = predict_text("你好世界请立即验证你的账户")
    check_contract(res)
    assert res["status"] == "success" and res["meta"]["lang"] == "other"


def test_huge_input_finishes_fast():
    start = time.perf_counter()
    res = predict_text("verify your account now. " * 10_000)  # 250,000 characters
    assert time.perf_counter() - start < 2.0
    check_contract(res)
    assert res["status"] == "success"


def test_deterministic():
    a, b = predict_text(SCAM_EN), predict_text(SCAM_EN)
    for r in (a, b):
        r["meta"].pop("latency_ms")
    assert a == b


def test_probability_has_at_most_six_decimals():
    p = predict_text(SCAM_EN)["probability"]
    assert p == round(p, 6)


def test_eight_parallel_calls_do_not_cross_talk():
    texts = [f"Your account {i} has been suspended. Verify password {i} immediately" for i in range(8)]
    results: dict[int, dict] = {}

    def run(i: int) -> None:
        results[i] = predict_text(texts[i], explain=True)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i, text in enumerate(texts):
        check_contract(results[i])
        assert [w for w, _ in results[i]["xai_data"]["words"]] == clean_text(text).split()


@pytest.mark.skip(reason="needs the real tokenizer and max_length (Phase 2/3); stub never truncates")
def test_5000_word_email_is_truncated():
    res = predict_text("verify your account " * 1700)
    assert res["status"] == "success" and res["meta"]["truncated"] is True


def test_a_model_that_fails_to_load_is_an_error_not_a_silent_stub_and_is_not_retried():
    calls = []

    def broken_build():
        calls.append(1)
        raise OSError("base model not found and HF_HUB_OFFLINE=1")

    original = inference._build_engine
    inference._build_engine = broken_build
    inference.set_engine(None)
    try:
        first, second = predict_text("hello there friend"), predict_text("hello there friend")
        check_contract(first); check_contract(second)
        assert first["status"] == second["status"] == "error" and "base model not found" in first["message"]
        assert "failed to load earlier" in second["message"] and len(calls) == 1
        try:
            inference.load_engine()
            raise AssertionError("expected an exception")
        except RuntimeError:
            pass
    finally:
        inference._build_engine = original
        inference.set_engine(inference.StubEngine())


def test_engine_without_explanations_returns_success_with_empty_evidence_and_explained_false():
    class NoExplain:
        name = "qlora"
        supports_explain = False

        def predict(self, cleaned):
            return inference.EngineOutput(0.97, 12, False)

        def explain(self, words):
            raise AssertionError("explain must not be called")

    inference.set_engine(NoExplain())
    try:
        res = predict_text(SCAM_EN, explain=True)
        check_contract(res)
        assert res["status"] == "success" and res["probability"] == 0.97 and res["meta"]["engine"] == "qlora"
        assert res["xai_data"]["details"] == {} and res["xai_data"]["words"] == [] and res["meta"]["explained"] is False
    finally:
        inference.set_engine(inference.StubEngine())
