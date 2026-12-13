"""Tests for training/data.py on a synthetic corpus (Reference section 3, D1-D10).

The corpus is random pseudo-words, so distinct emails are far apart; near-duplicates
are made by changing one word of a 150-word email (Jaccard about 0.93, above 0.9).
"""
import random

import pandas as pd

from backend.modules.module2_text.training.data import (
    COLUMNS, SourceSpec, add_groups, assign_splits, audit_sample, build_dataset, build_table,
    cluster_texts, count_table, dedupe_exact, make_id, run_data_tests, split_file_hash,
)

LATIN = "abcdefghijklmnopqrstuvwxyz"
ARABIC = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


def _word(rng, alphabet):
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(3, 8)))


def _email(rng, alphabet, n=150):
    return " ".join(_word(rng, alphabet) for _ in range(n))


def _mutate(text, rng):
    w = text.split()
    w[len(w) // 2] = _word(rng, LATIN) + "x"
    return " ".join(w)


def synthetic_frame(seed=1, n_latin=300, n_ar=150):
    rng = random.Random(seed)
    rows = []
    for alphabet, n in ((LATIN, n_latin), (ARABIC, n_ar)):
        for i in range(n):
            rows.append((_email(rng, alphabet), i % 2))
    base = list(rows)
    # exact duplicate, case-only duplicate, HTML-wrapped duplicate (same after cleaning)
    rows.append((base[0][0], base[0][1]))
    rows.append((base[1][0].upper(), base[1][1]))
    rows.append((f"<p>{base[2][0]}</p>", base[2][1]))
    # conflicting-label copy of base[3]
    rows.append((base[3][0], 1 - base[3][1]))
    # near-duplicates of base[4] (several, like a phishing campaign)
    for _ in range(5):
        rows.append((_mutate(base[4][0], rng), base[4][1]))
    # unusable rows
    rows += [("", 0), ("http://only-a-url.example", 1), ("<img src=x>", 0), (None, 1), ("text", "weird-label")]
    return pd.DataFrame(rows, columns=["body", "kind"]), base


def spec_for(frame):
    return SourceSpec(frame=frame, text_col="body", label_col="kind", source="synthetic",
                      label_map={0: 0, 1: 1}, origin="native")


def test_build_table_schema_and_drops():
    frame, _ = synthetic_frame()
    table, stats = build_table(spec_for(frame))
    assert stats["dropped_label_not_mapped"] == 1          # "weird-label"
    assert stats["dropped_text_not_str"] == 1              # None
    assert stats["dropped_empty_after_cleaning"] == 3      # "", only-URL, only-HTML
    assert set(table.columns) == set(COLUMNS) - {"group_id", "split"}
    assert (table["id"] == table["text"].map(make_id)).all()
    assert set(table["lang"]) == {"latin", "ar"}


def test_exact_dedupe_drops_conflicts_and_copies():
    frame, base = synthetic_frame()
    table, _ = build_table(spec_for(frame))
    out, stats = dedupe_exact(table)
    texts = set(out["text"].str.lower())
    assert base[3][0].lower() not in texts                 # every copy of the conflict is gone
    assert stats["dropped_conflicting_label_copies"] == 2  # original + conflicting copy
    assert stats["dropped_exact_duplicates"] == 3          # exact, case-only, html-wrapped
    assert not out["text"].str.lower().duplicated().any()


def test_near_duplicates_share_one_cluster_and_distinct_emails_do_not():
    rng = random.Random(7)
    base = _email(rng, LATIN)
    texts = [base, _mutate(base, rng), _mutate(base, rng), _email(rng, LATIN), _email(rng, LATIN)]
    roots = cluster_texts(texts)
    assert roots[0] == roots[1] == roots[2]
    assert len({roots[0], roots[3], roots[4]}) == 3


def test_translation_pairs_share_a_group():
    frame, _ = synthetic_frame()
    table, _ = build_table(spec_for(frame))
    table, _ = dedupe_exact(table)
    en, ar = table[table["lang"] == "latin"].iloc[0], table[table["lang"] == "ar"].iloc[0]
    grouped = add_groups(table, translation_pairs=[(en["id"], ar["id"])])
    g = grouped.set_index("id")["group_id"]
    assert g[en["id"]] == g[ar["id"]]


def test_full_pipeline_passes_d1_to_d6_and_d9():
    frame, _ = synthetic_frame()
    df, stats = build_dataset([spec_for(frame)])
    results = {r["id"]: r for r in run_data_tests(df, min_holdout=20)}
    for tid in ("D1", "D2", "D3", "D4", "D5", "D6", "D9"):
        assert results[tid]["passed"], results[tid]
    assert stats["n_groups"] <= stats["exact_dedupe"]["rows_kept"]


def test_d7_fails_when_arabic_is_too_small():
    frame, _ = synthetic_frame(n_ar=40)
    df, _ = build_dataset([spec_for(frame)])
    d7 = [r for r in run_data_tests(df) if r["id"] == "D7"][0]
    assert not d7["passed"]


def test_campaign_cluster_stays_in_one_split():
    frame, base = synthetic_frame()
    df, _ = build_dataset([spec_for(frame)])
    gid = df.loc[df["text"] == base[4][0], "group_id"].iloc[0]
    campaign = df[df["group_id"] == gid]
    assert len(campaign) == 6                       # the original plus 5 near-duplicates
    assert campaign["split"].nunique() == 1


def test_split_is_reproducible_with_seed_42_and_changes_with_other_seed():
    frame, _ = synthetic_frame()
    h1 = split_file_hash(build_dataset([spec_for(frame)], seed=42)[0])
    h2 = split_file_hash(build_dataset([spec_for(frame)], seed=42)[0])
    h3 = split_file_hash(build_dataset([spec_for(frame)], seed=43)[0])
    assert h1 == h2
    assert h1 != h3


def test_split_shares_are_close_to_70_10_10_10():
    frame, _ = synthetic_frame(n_latin=600, n_ar=300)
    df, _ = build_dataset([spec_for(frame)])
    share = df["split"].value_counts(normalize=True)
    for name, target in (("train", 0.7), ("val", 0.1), ("holdout", 0.1), ("test", 0.1)):
        assert abs(share[name] - target) < 0.03, (name, share[name])


def test_arabic_share_override_is_applied():
    frame, _ = synthetic_frame(n_latin=300, n_ar=300)
    shares = {"train": 0.6, "val": 0.1, "holdout": 0.1, "test": 0.2}
    df, _ = build_dataset([spec_for(frame)], lang_shares={"ar": shares})
    ar = df[df["lang"] == "ar"]["split"].value_counts(normalize=True)
    assert abs(ar["test"] - 0.2) < 0.04 and abs(ar["train"] - 0.6) < 0.04
    results = {r["id"]: r for r in run_data_tests(df, min_holdout=20, lang_shares_override=["ar"])}
    assert results["D6"]["passed"], results["D6"]


def test_helpers_audit_sample_and_count_table():
    frame, _ = synthetic_frame()
    df, _ = build_dataset([spec_for(frame)])
    audit = audit_sample(df, n_per_cell=10)
    assert len(audit) == 40 and set(audit["lang"]) == {"ar", "latin"}
    t1 = count_table(df)
    assert int(t1["total"].sum()) == len(df)


def test_translation_pair_groups_get_their_share_of_val_and_test():
    """Regression: pair groups (size 2) used to be handed out first and ALL landed in train."""
    from backend.modules.module2_text.preprocess import clean_text
    from tests.module2.test_data_pipeline import ARABIC as AR_ALPHA, LATIN as LA_ALPHA

    rng = random.Random(3)

    def frame(alpha, n):
        return pd.DataFrame({"text": [_email(rng, alpha) for _ in range(n)], "label": [i % 2 for i in range(n)]})

    def spec(f, src, origin):
        return SourceSpec(frame=f, text_col="text", label_col="label", source=src,
                          label_map={0: 0, 1: 1}, origin=origin)

    en_pairs, ar_pairs, ar_single, en_main = frame(LA_ALPHA, 100), frame(AR_ALPHA, 100), frame(AR_ALPHA, 400), frame(LA_ALPHA, 600)
    pairs = [(make_id(clean_text(a)), make_id(clean_text(b))) for a, b in zip(en_pairs["text"], ar_pairs["text"])]
    shares = {"train": .6, "val": .1, "holdout": .1, "test": .2}
    df, _ = build_dataset([spec(en_main, "en_main", "native"), spec(en_pairs, "en_pairs", "native"),
                           spec(ar_pairs, "ar_pairs", "human_translated"), spec(ar_single, "ar_singles", "synthetic")],
                          translation_pairs=pairs, lang_shares={"ar": shares})
    for source in ("ar_pairs", "ar_singles"):
        share = df[df["source"] == source]["split"].value_counts(normalize=True)
        assert abs(share["test"] - 0.2) < 0.05 and abs(share["train"] - 0.6) < 0.05, (source, share.to_dict())


def test_assign_splits_is_stable_when_another_stratum_is_added():
    """Per-stratum shuffles: adding Arabic rows must not reshuffle the English splits."""
    frame, _ = synthetic_frame(n_latin=300, n_ar=0)
    only_en, _ = build_dataset([spec_for(frame)])
    frame2, _ = synthetic_frame(n_latin=300, n_ar=0)
    extra = pd.DataFrame({"body": [" ".join(random.Random(i).choice(ARABIC) * 4 for _ in range(40)) for i in range(80)],
                          "kind": [i % 2 for i in range(80)]})
    both, _ = build_dataset([spec_for(frame2), SourceSpec(frame=extra, text_col="body", label_col="kind", source="ar_x",
                                                         label_map={0: 0, 1: 1}, origin="synthetic")])
    a = only_en.set_index("id")["split"]
    b = both[both["source"] == "synthetic"].set_index("id")["split"]
    common = a.index.intersection(b.index)
    assert len(common) > 250 and (a[common] == b[common]).all()


def test_length_gap_flags_a_length_confound():
    from backend.modules.module2_text.training.data import length_gap

    rows = [("long_vs_short", 0, 10)] * 30 + [("long_vs_short", 1, 120)] * 30 + \
           [("balanced", 0, 50)] * 30 + [("balanced", 1, 55)] * 30 + [("tiny", 0, 5)] * 3 + [("tiny", 1, 90)] * 3
    gap = length_gap(pd.DataFrame(rows, columns=["source", "label", "n_words"]))
    assert gap.loc["long_vs_short", "ratio"] == 12.0 and gap.loc["balanced", "ratio"] < 1.2
    assert "tiny" not in gap.index                           # fewer than min_rows per class


def test_short_template_variants_share_a_group_but_different_messages_do_not():
    from backend.modules.module2_text.training.data import cluster_texts

    texts = ["خدمة أونلاين بخلص كبير، صيفط معلوماتك البنكية حالا",
             "خدمة أونلاين بخلص كبير، صيفط معلوماتك البنكية خلال ساعة",
             "خدمة أونلاين بخلص كبير، صيفط معلوماتك البنكية pls",
             "أنا في الطريق اهو", "لا تنسى اجتماع الساعة ٣ اليوم"]
    roots = cluster_texts(texts)
    assert roots[0] == roots[1] == roots[2]
    assert len({roots[0], roots[3], roots[4]}) == 3


def test_d4b_detects_template_leakage_that_d4_cannot_see():
    from backend.modules.module2_text.training.data import cross_split_short_templates

    df = pd.DataFrame({"text": ["send your bank details now please", "send your bank details today please",
                                "see you at lunch tomorrow"],
                       "split": ["train", "test", "test"]})
    assert cross_split_short_templates(df) == 1
    df["split"] = "train"
    assert cross_split_short_templates(df) == 0


def test_pipeline_keeps_short_template_variants_in_one_split():
    from backend.modules.module2_text.training.data import run_data_tests

    rng = random.Random(5)
    stems = [" ".join(_word(rng, LATIN) for _ in range(6)) for _ in range(40)]
    rows = [(f"{stem} {tail}", i % 2) for i, stem in enumerate(stems) for tail in ("now", "today", "please", "soon")]
    rows += [(_email(rng, LATIN), i % 2) for i in range(200)]
    df, _ = build_dataset([spec_for(pd.DataFrame(rows, columns=["body", "kind"]))])
    res = {r["id"]: r for r in run_data_tests(df, min_holdout=10)}
    assert res["D4b"]["passed"], res["D4b"]
