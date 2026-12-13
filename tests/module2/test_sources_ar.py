"""Tests for the Arabic loaders in training/sources.py (frames mimic the real files)."""
import tempfile
from pathlib import Path

import pandas as pd

from backend.modules.module2_text.training import sources
from backend.modules.module2_text.training.data import build_dataset, build_table

AR = "مرحبا بكم في رسالتنا هذه اليوم"
EN = "hello and welcome to our message today"


def test_salloum_handles_swapped_headers_and_builds_pairs():
    # legit file: the "Arabic Text" column actually holds English (as in the real file)
    legit = pd.DataFrame({"No.": [0, 1], "Arabic Text": [EN + " one", EN + " two"],
                          "English Text": [AR + " واحد", AR + " اثنان"]})
    phish = pd.DataFrame({"No.": [0], "English Text": [EN + " verify now"], "Arabic Text": [AR + " تحقق الان"]})
    ar_spec, en_spec, pairs = sources.salloum_specs(legit, phish)
    assert len(ar_spec.frame) == len(en_spec.frame) == len(pairs) == 3
    assert all(sources.arabic_share(t) > 0.9 for t in ar_spec.frame["text"])
    assert all(sources.arabic_share(t) < 0.1 for t in en_spec.frame["text"])
    assert ar_spec.frame["label"].tolist() == [0, 0, 1]
    assert (ar_spec.origin, en_spec.origin) == ("human_translated", "native")


def test_salloum_pairs_share_group_and_split_in_the_pipeline():
    legit = pd.DataFrame({"Arabic Text": [f"{EN} legit item number {i} " + "word " * 30 for i in range(60)],
                          "English Text": [f"{AR} عنصر مشروع رقم {i} " + "كلمة " * 30 for i in range(60)]})
    phish = pd.DataFrame({"English Text": [f"{EN} scam item number {i} " + "alert " * 30 for i in range(60)],
                          "Arabic Text": [f"{AR} عنصر احتيال رقم {i} " + "تنبيه " * 30 for i in range(60)]})
    ar_spec, en_spec, pairs = sources.salloum_specs(legit, phish)
    shares = {"train": .6, "val": .1, "holdout": .1, "test": .2}
    df, _ = build_dataset([en_spec, ar_spec], translation_pairs=pairs, lang_shares={"ar": shares})
    by_id = df.set_index("id")
    linked = [(e, a) for e, a in pairs if e in by_id.index and a in by_id.index]
    assert len(linked) > 100
    for e, a in linked:
        assert by_id.loc[e, "group_id"] == by_id.loc[a, "group_id"]
        assert by_id.loc[e, "split"] == by_id.loc[a, "split"]


def test_ape_labels_from_type_prefix_and_clear_error_otherwise():
    df = pd.DataFrame({"ت": [1, 2, 3], sources.APE_CONTENT: ["نص أول طويل هنا", "نص ثان طويل هنا", "نص ثالث هنا"],
                       sources.APE_TYPE: ["Phish Email - 1", "Legit Email - 251", " legitimate email - 9"]})
    spec = sources.ape_spec(df)
    assert spec.frame["label"].tolist() == [1, 0, 0]
    assert spec.origin == "machine_translated" and spec.source == "ar_ape_xlsx"
    bad = df.copy()
    bad.loc[1, sources.APE_TYPE] = "Spam Email - 3"
    try:
        sources.ape_spec(bad)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "Spam Email" in str(e)


def test_dialectal_and_zeyad_specs_map_labels():
    d = pd.DataFrame({"text": ["تم إيقاف حسابك البنكي مؤقتاً ⚠️", "غادي نتلاقاو فالليل"], "label": ["phishing", "safe"]})
    table, _ = build_table(sources.dialectal_spec(d))
    assert table["label"].tolist() == [1, 0] and set(table["origin"]) == {"synthetic"}
    z = pd.DataFrame({"id": [1, 2], "text": ["مرحباً بكم في البرنامج", "الرجاء إرسال التقرير الشهري"], "label": [0, 1]})
    table, _ = build_table(sources.zeyad_spec(z))
    assert table["label"].tolist() == [0, 1]


def test_refang_and_generated_loader_skip_full_text_and_defang_links():
    assert sources.refang("hxxps://a-b[.]tld/x and hxxp://c[.]d") == "https://a-b.tld/x and http://c.d"
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pd.DataFrame({"id": [1], "subject": ["تنبيه عاجل"], "body": ["حسابك موقوف hxxp://verify-example[.]tld"],
                      "full_text": ["SCENARIO: s01 should not be used"]}).to_csv(d / "gpt-5.5_ar_email.csv", index=False)
        pd.DataFrame({"scenario_id": ["s01"], "message": ["حسابك مجمد hxxp://verify-example[.]tld"]}).to_csv(
            d / "DeepSeek-V3_ar_sms.csv", index=False)
        pd.DataFrame({"scenario_id": ["s01"], "message": ["English file is ignored"]}).to_csv(d / "gpt-5.5_en_sms.csv", index=False)
        gen = sources.generated_ar(d)
    assert len(gen) == 2 and set(gen["label"]) == {1}
    assert not gen["text"].str.contains("SCENARIO").any() and not gen["text"].str.contains("hxxp|\\[\\.\\]").any()
    assert set(gen["channel"]) == {"email", "sms"} and set(gen["generator"]) == {"gpt-5.5", "DeepSeek-V3"}
    table, _ = build_table(sources.SourceSpec(frame=gen, text_col="text", label_col="label", source="gen",
                                              label_map={1: 1}, origin="synthetic"))
    assert table["text"].str.contains(r"\[URL\]").all()


def test_ape_accepts_legal_email_wording_found_in_the_real_file():
    df = pd.DataFrame({sources.APE_CONTENT: ["نص أول طويل هنا", "نص ثان طويل هنا"],
                       sources.APE_TYPE: ["Legal Email - 5", "Phish Email - 2"]})
    assert sources.ape_spec(df).frame["label"].tolist() == [0, 1]
