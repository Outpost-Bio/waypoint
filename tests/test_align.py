"""Aligning a table to a checkpoint's vocabulary, as `waypoint align` does."""

from __future__ import annotations

import pandas as pd
import pytest

from waypoint_bio.align import align_table

LACHNO = "k__Bacteria;p__Firmicutes;c__Clostridia;o__Clostridiales;f__Lachnospiraceae"
VOCAB = {
    "g__Blautia": 0, "g__[Ruminococcus]": 1, "g__Ruminococcus": 2,
    "f__Lachnospiraceae": 3, "g__Candidatus_Soleaferrea": 4, "k__Bacteria": 5,
    "c__Clostridia": 6,
}


def matrix(cols, index=("s1",)):
    return pd.DataFrame({k: list(v) if isinstance(v, (list, tuple)) else [v]
                         for k, v in cols.items()}, index=list(index))


def test_an_exact_label_is_never_changed():
    lab = f"{LACHNO};g__[Ruminococcus]"
    r = align_table(matrix({lab: 1.0}), VOCAB)
    assert r.how == {lab: "exact"}
    assert r.emitted[lab] == lab
    assert r.token[lab] == "g__[Ruminococcus]"


def test_coverage_is_what_the_tokenizer_reads_from_the_emitted_labels():
    m = matrix({
        f"{LACHNO};g__Blautia": 0.5,             # exact
        f"{LACHNO};g__": 0.2,                    # exact only after normalising
        "k__Bacteria;g__Candidatus Soleaferrea": 0.1,   # spelling
        f"{LACHNO};g__Unknownia": 0.2,           # unmatched
    })
    r = align_table(m, VOCAB, consolidate_first=False)
    sample = r.per_sample().loc["s1"]
    assert sample["as_given"] == pytest.approx(0.5)
    assert sample["applied"] == pytest.approx(0.8)
    assert sample["with_family_fallback"] == pytest.approx(1.0)
    assert r.how[f"{LACHNO};g__Unknownia"] == "unmatched"


def test_family_fallback_is_off_by_default_but_reported():
    lab = f"{LACHNO};g__Unknownia"
    off = align_table(matrix({lab: 1.0}), VOCAB)
    assert off.how[lab] == "unmatched"
    assert off.fallback[lab][1] == "f__Lachnospiraceae"
    assert "--family_fallback" in off.summary()
    on = align_table(matrix({lab: 1.0}), VOCAB, family_fallback=True)
    assert on.how[lab] == "family_fallback"
    assert on.token[lab] == "f__Lachnospiraceae"


def test_the_fallback_stops_at_its_cap():
    lab = "k__Bacteria;p__Firmicutes;c__Clostridia;o__Unknownales;f__Unknownaceae"
    assert align_table(matrix({lab: 1.0}), VOCAB).fallback == {}
    r = align_table(matrix({lab: 1.0}), VOCAB, family_fallback=True, cap="class")
    assert r.token[lab] == "c__Clostridia"


def test_two_genera_that_fall_back_to_one_family_stay_two_entries():
    # Repeated tokens are ordinary model input; summing distinct lineages would
    # change what the model sees.
    a, b = f"{LACHNO};g__Unknownia", f"{LACHNO};g__Otheria"
    r = align_table(matrix({a: 0.3, b: 0.7}), VOCAB, family_fallback=True)
    out = r.to_waypoint_df()
    assert out.loc["s1", "Taxa"] == [LACHNO, LACHNO]
    assert out.loc["s1", "Relative Abundances"] == pytest.approx([0.3, 0.7])


def test_organelle_reads_are_not_sent_to_a_fallback():
    lab = "k__Bacteria;p__Cyanobacteria;c__Clostridia;o__Chloroplast"
    r = align_table(matrix({lab: 1.0}), VOCAB, family_fallback=True, cap="kingdom")
    assert r.how[lab] == "unmatched"
    assert r.organelles == [lab]


def test_empty_samples_are_kept_as_empty_rows():
    m = matrix({f"{LACHNO};g__Blautia": [1.0, 0.0]}, index=("s1", "s2"))
    r = align_table(m, VOCAB)
    out = r.to_waypoint_df()
    assert list(out.index) == ["s1", "s2"]
    assert out.loc["s2", "Taxa"] == []
    assert pd.isna(r.per_sample().loc["s2", "applied"])
    assert "1 empty" in r.summary()


def test_a_respelled_label_merges_into_the_lineage_it_spells():
    m = matrix({"k__Bacteria;g__Candidatus Soleaferrea": 0.2,
                "k__Bacteria;g__Candidatus_Soleaferrea": 0.8})
    r = align_table(m, VOCAB, consolidate_first=False)
    assert list(r.matrix.columns) == ["k__Bacteria;g__Candidatus_Soleaferrea"]
    assert r.matrix.iloc[0, 0] == pytest.approx(1.0)


def test_aligning_twice_changes_nothing_more():
    m = matrix({f"{LACHNO};g__": 0.4, "k__Bacteria;g__Candidatus Soleaferrea": 0.6})
    once = align_table(m, VOCAB)
    twice = align_table(once.matrix.rename(columns=once.emitted), VOCAB)
    assert set(twice.how.values()) <= {"exact"}
    assert twice.per_sample()["applied"].tolist() == once.per_sample()["applied"].tolist()


def test_the_per_label_table_says_how_each_label_was_reached():
    m = matrix({f"{LACHNO};g__Blautia": 0.6, f"{LACHNO};g__Unknownia": 0.4})
    table = align_table(m, VOCAB).per_label().set_index("label")
    assert table.loc[f"{LACHNO};g__Blautia", "how"] == "exact"
    assert table.loc[f"{LACHNO};g__Unknownia", "family_fallback_token"] == "f__Lachnospiraceae"
    assert table["mean_sample_share"].sum() == pytest.approx(1.0)


def test_read_depth_is_reported_for_counts():
    m = matrix({f"{LACHNO};g__Blautia": [3000.0, 2.0], f"{LACHNO};g__Unknownia": [1000.0, 1.0]},
               index=("deep", "shallow"))
    r = align_table(m, VOCAB, consolidate_first=False)
    assert r.per_sample()["reads"].tolist() == [4000.0, 3.0]
    assert "1 sample(s) (50%) under 1,000 reads" in r.summary()


def test_read_depth_is_unknown_for_relative_abundances():
    r = align_table(matrix({f"{LACHNO};g__Blautia": 0.6, f"{LACHNO};g__Unknownia": 0.4}), VOCAB)
    assert "reads" not in r.per_sample().columns
    assert "read depth unknown" in r.summary()
