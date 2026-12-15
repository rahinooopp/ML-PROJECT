"""Smoke test of the REAL model through predict_text. Skipped automatically when no trained weights are present
(weights/manifest.json) or torch/transformers/peft are not installed, so the suite stays green in development."""
import threading

import pytest

from backend.modules.module2_text import inference, predict_text
from backend.modules.module2_text.config import CFG
from tests.module2.test_contract import check_contract

try:
    import peft, torch, transformers  # noqa: F401
    LIBS = True
except ImportError:
    LIBS = False
HAVE_WEIGHTS = (CFG.weights_dir / "manifest.json").exists()

SCAM = "Your account has been suspended. Verify your password immediately: http://secure-login.example/verify"
SCAM_AR = "تم إيقاف حسابك البنكي مؤقتا. يرجى تأكيد بياناتك فورا عبر الرابط التالي لتجنب الحظر http://bank-secure.example"
SAFE = "Hi team, just a reminder that our weekly meeting is tomorrow at 10 in the usual room. Please bring your notes."


@pytest.mark.skipif(not (LIBS and HAVE_WEIGHTS), reason="needs weights/manifest.json and torch, transformers, peft")
def test_real_model_answers_the_contract_and_gets_obvious_examples_right():
    inference.set_engine(None)
    try:
        assert inference.load_engine() == "qlora"
        scam, scam_ar, safe = predict_text(SCAM), predict_text(SCAM_AR), predict_text(SAFE)
        for r in (scam, scam_ar, safe):
            check_contract(r)
            assert r["status"] == "success" and r["meta"]["engine"] == "qlora"
            assert r["xai_data"]["details"] == {} and r["xai_data"]["words"] == [] and r["meta"]["explained"] is False
        assert scam["probability"] > 0.5 and scam_ar["probability"] > 0.5 and safe["probability"] < 0.5
        assert scam["meta"]["lang"] == "latin" and scam_ar["meta"]["lang"] in ("ar", "mixed")
        assert predict_text(SCAM)["probability"] == scam["probability"]                      # deterministic
        assert predict_text("")["status"] == "no_input" and predict_text(123)["status"] == "error"
        assert predict_text("word " * 5000)["meta"]["truncated"] is True

        out = {}
        def run(i, text):
            out[i] = predict_text(text)["probability"]
        threads = [threading.Thread(target=run, args=(i, t)) for i, t in enumerate([SCAM, SAFE] * 4)]
        [t.start() for t in threads]; [t.join() for t in threads]
        assert all(abs(out[i] - (scam if i % 2 == 0 else safe)["probability"]) < 1e-4 for i in range(8))   # no cross-talk
    finally:
        inference.set_engine(inference.StubEngine())
