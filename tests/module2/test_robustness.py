"""robustness.py: perturbations are deterministic, cleaning undoes the handled ones, and the unhandled ones really change the text."""
import random

import numpy as np

from backend.modules.module2_text.preprocess import clean_text
from backend.modules.module2_text.training import robustness as R

EN = [("Dear customer your account has been suspended please verify your password immediately at the link below "
       "to avoid permanent closure of your online banking access number %d" % i) for i in range(40)]
AR = [("عزيزي العميل تم إيقاف حسابك البنكي مؤقتا يرجى تأكيد بياناتك وكلمة المرور فورا لتجنب إغلاق الحساب نهائيا رقم %d" % i) for i in range(40)]


def test_every_perturbation_is_deterministic_and_changes_a_long_text():
    for kind in R.KINDS:
        texts = AR if kind == "tatweel" else EN
        a, b = R.perturb(texts[0], kind), R.perturb(texts[0], kind)
        assert a == b and a != texts[0], kind
    assert R.perturb(EN[0], "leetspeak", seed=1) == R.perturb(EN[0], "leetspeak", seed=1)


def test_cleaning_undoes_the_handled_perturbations_completely_B6():
    for kind in R.HANDLED:
        texts = AR if kind == "tatweel" else EN + AR
        assert R.cleaning_undoes(texts, kind) == 1.0, kind


def test_unhandled_perturbations_survive_cleaning_so_the_model_must_cope():
    for kind in R.UNHANDLED:
        assert R.cleaning_undoes(EN, kind) < 0.1, kind
    assert "p@ssw0rd" in R.perturb("password", "leetspeak", rate=1.0)
    assert R.perturb("verify", "spaced_letters", rate=1.0) == "v e r i f y"
    assert R.perturb("account", "homoglyphs", rate=1.0) != "account" and R.perturb("account", "homoglyphs", rate=1.0).isascii() is False


def test_retained_recall_counts_only_emails_caught_when_clean():
    clean = np.array([0.9, 0.8, 0.2, 0.7])
    pert = np.array([0.9, 0.3, 0.9, 0.6])
    rec, n = R.retained_recall(clean, pert)
    assert n == 3 and abs(rec - 2 / 3) < 1e-9
    assert np.isnan(R.retained_recall(np.array([0.1]), np.array([0.9]))[0])


def test_benign_edits_do_not_change_the_cleaned_text_except_the_footer():
    edits = R.benign_edits("Hello team, see you at ten.")
    assert clean_text(edits["trailing_whitespace"]) == clean_text("Hello team, see you at ten.")
    assert clean_text(edits["phone_footer"]).endswith("Sent from my phone")
    assert R.edit_stability(np.array([0.5, 0.5, 0.5]), np.array([0.52, 0.56, 0.5])) == 2 / 3


def test_unknown_kind_raises():
    try:
        R.perturb("x", "nope")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
