"""Checks on a taxonomy matrix before the model sees it."""

from __future__ import annotations

import pandas as pd
import pytest

from waypoint_bio.inputs import (
    audit_coverage,
    consolidate,
    normalise_taxonomy,
    translate,
)


def report(matrix):
    """The consolidation report, without keeping the consolidated matrix."""
    return consolidate(matrix)[1]

# A MetaPhlAn-shaped export: one row per node of the tree, so every level
# restates the reads of the level below it.
NESTED = pd.DataFrame(
    {
        "k__Bacteria": [100.0],
        "k__Bacteria|p__Firmicutes": [60.0],
        "k__Bacteria|p__Bacteroidetes": [40.0],
        "k__Bacteria|p__Firmicutes|c__Clostridia|f__Lachnospiraceae|g__Blautia": [60.0],
        "k__Bacteria|p__Bacteroidetes|c__Bacteroidia|f__Bacteroidaceae|g__Bacteroides": [40.0],
    },
    index=["sample_001"],
)

FLAT = pd.DataFrame(
    {
        "k__Bacteria;p__Firmicutes;c__Clostridia;f__Lachnospiraceae;g__Blautia": [0.6],
        "k__Bacteria;p__Bacteroidetes;c__Bacteroidia;f__Bacteroidaceae;g__Bacteroides": [0.4],
    },
    index=["sample_001"],
)


# ── re-spelling, never renaming ───────────────────────────────────────────────

@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("k__Bacteria|p__Firmicutes|g__Blautia", "k__Bacteria;p__Firmicutes;g__Blautia"),
        ("D_0__Bacteria;D_1__Firmicutes;D_5__Blautia",
         "k__Bacteria;p__Firmicutes;g__Blautia"),
        ("d__Bacteria;p__Bacillota;g__Blautia", "k__Bacteria;p__Bacillota;g__Blautia"),
        ("k__Bacteria; p__Firmicutes; g__[Ruminococcus]",
         "k__Bacteria;p__Firmicutes;g__[Ruminococcus]"),
        ("sk__Bacteria;k__Bacillati;p__Bacillota", "k__Bacteria;p__Bacillota"),
        ("k__Bacillati;p__Bacillota", "k__Bacteria;p__Bacillota"),
        ("sk__Eukaryota;k__", "k__Eukaryota"),
    ],
)
def test_dialects_are_respelled_into_this_packages_convention(given, expected):
    assert normalise_taxonomy(given)[0] == expected


def test_a_rank_this_package_does_not_model_is_dropped():
    # MetaPhlAn's strain level sits below species; keeping it would leave a
    # segment extract_taxon_label skips anyway.
    fixed, notes = normalise_taxonomy(
        "k__Bacteria|p__Firmicutes|s__Blautia_wexlerae|t__SGB4844")
    assert fixed.endswith("s__Blautia_wexlerae")
    assert any("t__" in n for n in notes)


def test_no_taxon_is_ever_renamed():
    # The one thing this module must not do. Bacillota stays Bacillota, because
    # deciding it is Firmicutes needs a curated table and a judgement.
    assert "Bacillota" in normalise_taxonomy("d__Bacteria;p__Bacillota")[0]
    assert "Firmicutes" not in normalise_taxonomy("d__Bacteria;p__Bacillota")[0]


def test_an_empty_label_is_reported_not_crashed():
    fixed, notes = normalise_taxonomy("")
    assert fixed == ""
    assert notes


# ── nesting ───────────────────────────────────────────────────────────────────

def test_restated_parents_are_flagged():
    # Reported in the consolidated spelling: detection runs after re-spelling,
    # so that a parent is compared once rather than once per dialect.
    r = report(NESTED)
    assert sorted(r.restated) == [
        "k__Bacteria",
        "k__Bacteria;p__Bacteroidetes",
        "k__Bacteria;p__Firmicutes",
    ]


def test_the_size_of_the_double_count_is_reported_not_just_its_presence():
    # Knowing that rows are restated does not say how much it costs; here the
    # restated parents carry 200 of the 300 the matrix sums to.
    r = report(NESTED)
    assert r.restated_share == pytest.approx(200 / 300)


def test_cleaning_keeps_only_the_deepest_row_of_each_lineage():
    cleaned, _ = consolidate(NESTED)
    assert list(cleaned.columns) == [
        "k__Bacteria;p__Firmicutes;c__Clostridia;f__Lachnospiraceae;g__Blautia",
        "k__Bacteria;p__Bacteroidetes;c__Bacteroidia;f__Bacteroidaceae;g__Bacteroides",
    ]
    assert cleaned.iloc[0].sum() == pytest.approx(100.0)


def test_a_flat_matrix_is_left_alone():
    r = report(FLAT)
    assert not r.changed
    cleaned, _ = consolidate(FLAT)
    assert list(cleaned.columns) == list(FLAT.columns)


def test_whitespace_after_a_separator_is_not_reported_as_a_problem():
    # extract_taxon_label strips each segment, so flagging this would make the
    # report cry wolf on nearly every well-formed label.
    spaced = pd.DataFrame({"k__Bacteria; p__Firmicutes; g__Blautia": [1.0]},
                          index=["s1"])
    assert not report(spaced).respelled


def test_a_dialect_that_loses_a_rank_is_reported():
    # d__ is absent from TAXON_RANK_PREFIXES, so the root rank is skipped.
    gtdb = pd.DataFrame({"d__Bacteria;p__Bacillota;g__Blautia": [1.0]}, index=["s1"])
    assert report(gtdb).respelled


def test_two_spellings_of_one_lineage_are_summed_not_dropped():
    both = pd.DataFrame(
        {"k__Bacteria|p__Firmicutes|g__Blautia": [0.3],
         "k__Bacteria;p__Firmicutes;g__Blautia": [0.2]},
        index=["s1"],
    )
    cleaned, _ = consolidate(both)
    assert cleaned.shape[1] == 1
    assert cleaned.iloc[0, 0] == pytest.approx(0.5)


def test_a_label_with_no_readable_rank_is_flagged():
    junk = pd.DataFrame({"OTU_12345": [1.0], "k__Bacteria;g__Blautia": [1.0]},
                        index=["s1"])
    assert report(junk).unreadable == ["OTU_12345"]


def test_the_report_summarises_without_a_tokenizer():
    text = report(NESTED).summary()
    assert "restated" in text
    assert "66.7%" in text


# ── coverage against a real vocabulary ────────────────────────────────────────

class _Vocab:
    """Minimal stand-in for a loaded tokenizer; only get_vocab is used."""

    def __init__(self, tokens):
        self._v = {t: i for i, t in enumerate(tokens)}

    def get_vocab(self):
        return self._v


def test_coverage_is_weighted_by_abundance_not_label_count():
    # One abundant genus missing matters more than several rare ones.
    m = pd.DataFrame(
        {"k__Bacteria;g__Blautia": [0.9], "k__Bacteria;g__Thermotoga": [0.1]},
        index=["s1"],
    )
    r = audit_coverage(m, _Vocab(["g__Blautia"]), rank="genus")
    assert r.addressable_after_translation == pytest.approx(0.9)
    assert list(r.unknown) == ["k__Bacteria;g__Thermotoga"]


def test_coverage_counts_a_dialect_label_that_respelling_rescues():
    # The label only reaches the vocabulary once its prefixes are re-spelled,
    # which is the whole reason the audit normalises first.
    m = pd.DataFrame({"D_0__Bacteria;D_5__Blautia": [1.0]}, index=["s1"])
    assert audit_coverage(m, _Vocab(["g__Blautia"]), rank="genus").addressable_after_translation == 1.0


def test_coverage_uses_the_higher_rank_fallback_when_asked():
    m = pd.DataFrame({"k__Bacteria;p__Firmicutes;f__Lachnospiraceae": [1.0]},
                     index=["s1"])
    v = _Vocab(["f__Lachnospiraceae"])
    assert audit_coverage(m, v, rank="genus",
                          fallback_to_higher_rank=True).addressable_after_translation == 1.0
    assert audit_coverage(m, v, rank="genus",
                          fallback_to_higher_rank=False).addressable_after_translation == 0.0


def test_an_unknown_rank_is_rejected():
    with pytest.raises(ValueError):
        audit_coverage(FLAT, _Vocab([]), rank="subspecies")


def test_the_coverage_report_names_what_remains_unfixable():
    # Renames are applied before anything is called unknown, so what is left is
    # what no table can reach: split genera, placeholders, clade codes.
    m = pd.DataFrame({"k__Bacteria;g__Blautia": [0.5],
                      "k__Bacteria;g__Thermotoga": [0.5]}, index=["s1"])
    text = audit_coverage(m, _Vocab(["g__Blautia"]), rank="genus").summary()
    assert "not in this model's vocabulary" in text
    assert "even after renames" in text


# ── restated reads vs reads assigned only that far ────────────────────────────
# Both look identical in the labels. One is a double-count that must be refused;
# the other is correct, complete data that must not be. Getting this wrong in
# the strict direction is worse than the silence it replaces, since it would
# reject working profiles.

#: A phylum row holding reads that could not be placed deeper. The parent is
#: unrelated to the level below and the sample sums to 1, as the example shipped
#: in examples/abundance_matrix.tsv does.
ASSIGNED_ONLY_THAT_FAR = pd.DataFrame(
    {
        "k__Bacteria": [0.002],
        "k__Bacteria;p__Firmicutes": [0.030],
        "k__Bacteria;p__Firmicutes;c__Clostridia;f__Lachnospiraceae;g__Blautia": [0.568],
        "k__Bacteria;p__Bacteroidetes;c__Bacteroidia;f__Bacteroidaceae;g__Bacteroides": [0.400],
    },
    index=["sample_001"],
)


def test_reads_assigned_only_that_far_are_not_treated_as_restated():
    r = report(ASSIGNED_ONLY_THAT_FAR)
    assert r.restated == []
    assert not r.changed
    # And the report says it looked rather than that it saw nothing.
    # Recorded as looked-at-and-kept, not silently ignored.
    assert r.left_alone


def test_restated_reads_are_identified_by_the_arithmetic_not_the_shape():
    # Same label shape as the fixture above; the difference is that each parent
    # equals the level below it.
    assert set(report(NESTED).restated) == {
        "k__Bacteria",
        "k__Bacteria;p__Firmicutes",
        "k__Bacteria;p__Bacteroidetes",
    }


def test_an_absent_intermediate_rank_does_not_defeat_the_test():
    # Exports often skip ranks: here phylum's children are four segments deeper.
    skipped = pd.DataFrame(
        {
            "k__Bacteria;p__Firmicutes": [100.0],
            "k__Bacteria;p__Firmicutes;c__Clostridia;o__Clostridiales;f__Lachnospiraceae;g__Blautia": [60.0],
            "k__Bacteria;p__Firmicutes;c__Clostridia;o__Clostridiales;f__Lachnospiraceae;g__Roseburia": [40.0],
        },
        index=["s1"],
    )
    assert report(skipped).restated == ["k__Bacteria;p__Firmicutes"]


def test_a_parent_of_zero_is_not_restating_anything():
    zero_parent = pd.DataFrame(
        {"k__Bacteria;p__Firmicutes": [0.0],
         "k__Bacteria;p__Firmicutes;g__Blautia": [1.0]},
        index=["s1"],
    )
    assert report(zero_parent).restated == []


# ── failing loudly ────────────────────────────────────────────────────────────

def test_conversion_consolidates_a_restated_matrix_and_says_so():
    # It no longer refuses: there is one correct reading of a restated parent,
    # so handing the problem back would be pedantic. It fixes it and warns,
    # which is the loud part.
    import warnings

    from waypoint_bio.abundance_matrix import matrix_to_waypoint_df

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        row = matrix_to_waypoint_df(NESTED).iloc[0]
    assert len(caught) == 1
    assert "restated" in str(caught[0].message)
    shares = dict(zip(row["Taxa"], row["Relative Abundances"]))
    assert [v for k, v in shares.items() if "Blautia" in k] == [pytest.approx(0.6)]


def test_conversion_accepts_a_matrix_that_is_merely_shallow():
    from waypoint_bio.abundance_matrix import matrix_to_waypoint_df

    df = matrix_to_waypoint_df(ASSIGNED_ONLY_THAT_FAR)
    assert len(df) == 1


def test_consolidation_can_be_turned_off():
    from waypoint_bio.abundance_matrix import matrix_to_waypoint_df

    df = matrix_to_waypoint_df(NESTED, consolidate=False)
    assert len(df) == 1


def test_cleaning_then_converting_gives_the_right_composition():
    # Without the fix, Blautia arrives at half its true share, split across its
    # genus row and the phylum row that restates it.
    from waypoint_bio.abundance_matrix import matrix_to_waypoint_df

    cleaned, _ = consolidate(NESTED)
    row = matrix_to_waypoint_df(cleaned, consolidate=False).iloc[0]
    shares = dict(zip(row["Taxa"], row["Relative Abundances"]))
    blautia = [v for k, v in shares.items() if "Blautia" in k]
    assert blautia == [pytest.approx(0.6)]


def test_the_shipped_example_still_converts():
    # It is the one a reader runs first; a check that rejected it would be wrong.
    from pathlib import Path

    from waypoint_bio.abundance_matrix import (
        load_abundance_matrix,
        matrix_to_waypoint_df,
    )

    example = Path(__file__).resolve().parents[1] / "examples" / "abundance_matrix.tsv"
    if not example.is_file():
        pytest.skip("example not present")
    df = matrix_to_waypoint_df(load_abundance_matrix(example))
    assert len(df) == 6


# ── renames ───────────────────────────────────────────────────────────────────
# The one thing arithmetic and string conventions cannot do. The table is
# derived from NCBI Taxonomy by scripts/build_taxon_renames.py and ships in the
# wheel, so these need no network.

def test_the_shipped_rename_table_loads():
    from waypoint_bio.inputs import renames

    table = renames()
    if not table:
        pytest.skip("rename table not built; run scripts/build_taxon_renames.py")
    assert table["phylum"]["firmicutes"] == "Bacillota"
    assert table["species"]["clostridium difficile"] == "Clostridioides difficile"


def test_the_table_is_rank_keyed_because_a_name_can_be_two_ranks():
    # 'Actinobacteria' is both the old phylum name and a class name. A table
    # keyed on the name alone resolves p__Actinobacteria to a class.
    from waypoint_bio.inputs import renames

    table = renames()
    if not table:
        pytest.skip("rename table not built")
    assert table["phylum"]["actinobacteria"] == "Actinomycetota"
    assert table["class"]["actinobacteria"] == "Actinomycetes"


def test_a_split_genus_has_no_rename():
    # Lactobacillus became twenty-five genera and Ruminococcus several; nothing
    # in either name says which one a read belongs to, so NCBI keeps them as
    # valid genera. Finding no rename is the right answer, not a gap.
    from waypoint_bio.inputs import renames

    table = renames()
    if not table:
        pytest.skip("rename table not built")
    for genus in ("lactobacillus", "ruminococcus", "eubacterium"):
        assert genus not in table["genus"]


def test_vernacular_never_became_a_rename():
    # 'firmicutes' is only reachable through NCBI's common-name class, which is
    # also where the vernacular lives. Admitting the class without a guard would
    # pull in 'low G+C Gram-positive bacteria'.
    from waypoint_bio.inputs import renames

    table = renames()
    if not table:
        pytest.skip("rename table not built")
    for junk in ("low g+c gram-positive bacteria", "bacteria", "clostridial firmicutes"):
        assert junk not in table["phylum"]


def test_a_label_is_translated_into_an_older_vocabularys_spelling():
    # The direction that matters. A checkpoint trained before the 2021 phylum
    # renames answers only to the old spelling, so a current label has to go
    # backwards into it.
    from waypoint_bio.inputs import renames

    if not renames():
        pytest.skip("rename table not built")
    old_corpus = {"p__Firmicutes", "g__Blautia"}
    assert translate("k__Bacteria;p__Bacillota", old_corpus,
                          rank="phylum") == ("p__Firmicutes", "renamed_back")


def test_a_label_is_translated_forward_when_that_is_what_the_vocabulary_holds():
    from waypoint_bio.inputs import renames

    if not renames():
        pytest.skip("rename table not built")
    new_corpus = {"p__Bacillota"}
    assert translate("k__Bacteria;p__Firmicutes", new_corpus,
                          rank="phylum") == ("p__Bacillota", "renamed")


def test_an_exact_hit_is_never_translated_away():
    both = {"p__Firmicutes", "p__Bacillota"}
    assert translate("k__Bacteria;p__Firmicutes", both,
                          rank="phylum") == ("p__Firmicutes", "exact")


def test_the_audit_reports_what_renames_recovered_separately():
    # The number that says whether the table earns its place on a given dataset.
    from waypoint_bio.inputs import renames

    if not renames():
        pytest.skip("rename table not built")
    m = pd.DataFrame(
        {"k__Bacteria;p__Bacillota;g__Blautia": [0.6],
         "k__Bacteria;p__Bacteroidota": [0.4]},
        index=["s1"],
    )
    r = audit_coverage(m, _Vocab(["g__Blautia", "p__Bacteroidetes"]), rank="genus")
    assert r.addressable_after_translation == pytest.approx(1.0)
    assert r.exact == pytest.approx(0.6)
    assert r.rescued_share == pytest.approx(0.4)
    assert "renames recovered" in r.summary()


def test_a_dataset_already_in_the_models_dialect_gains_nothing_from_renames():
    # The honest answer when there is nothing to fix.
    r = audit_coverage(FLAT, _Vocab(["g__Blautia", "g__Bacteroides"]), rank="genus")
    assert r.addressable_after_translation == pytest.approx(1.0)
    assert r.rescued == {}


# ── empty rank segments ───────────────────────────────────────────────────────
# The largest real failure found against the published Waypoint-170m vocabulary:
# bigger than renames by an order of magnitude, and nothing to do with naming.

def test_an_empty_rank_segment_is_dropped():
    # "g__" with nothing after it says the classifier made no assignment there.
    fixed, notes = normalise_taxonomy(
        "k__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__;s__")
    assert fixed == "k__Bacteria;p__Firmicutes;f__Lachnospiraceae"
    assert any("empty" in n for n in notes)


def test_an_empty_genus_no_longer_blocks_the_rank_fallback():
    # Kept, "g__" matches the target rank literally, so extract_taxon_label
    # returns it, misses the vocabulary and yields the unknown token -- with the
    # known family sitting in the same string, unused. On a real Greengenes
    # profile against the real 170m vocabulary that was ~8% of abundance, which
    # is forty times what renames were worth on the same data.
    m = pd.DataFrame(
        {"k__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__;s__": [1.0]},
        index=["s1"],
    )
    r = audit_coverage(m, _Vocab(["f__Lachnospiraceae"]), rank="genus")
    assert r.addressable_after_translation == pytest.approx(1.0)


def test_a_populated_genus_is_still_preferred_over_its_family():
    # The fallback must only fire when the genus is genuinely absent.
    m = pd.DataFrame(
        {"k__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__Blautia": [1.0]},
        index=["s1"],
    )
    r = audit_coverage(m, _Vocab(["f__Lachnospiraceae", "g__Blautia"]), rank="genus")
    assert r.addressable_after_translation == pytest.approx(1.0)
    assert translate("k__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__Blautia",
                     {"f__Lachnospiraceae", "g__Blautia"}, rank="genus") == (
        "g__Blautia", "exact")


# ── the two silent cases found by mapping the limitations ─────────────────────

def test_a_comma_joined_lineage_is_split():
    # The worst dialect, because it was not merely unread: the whole string
    # stayed one segment whose leading k__ *is* recognised, so it tokenised as a
    # kingdom-shaped token and was not even reported unreadable.
    assert normalise_taxonomy("k__Bacteria,p__Firmicutes,g__Blautia")[0] == (
        "k__Bacteria;p__Firmicutes;g__Blautia")


def test_a_comma_joined_lineage_now_reaches_the_vocabulary():
    m = pd.DataFrame({"k__Bacteria,p__Firmicutes,g__Blautia": [1.0]}, index=["s1"])
    assert audit_coverage(m, _Vocab(["g__Blautia"]), rank="genus").addressable_after_translation == 1.0


def _merged_nested_and_flat(n=12):
    """s1 from a nested export, s2 from one that counts each read once.

    Twelve phyla with two genera each, so each sample has enough parent/child
    cells to be judged on its own (NESTED_MIN_CELLS).
    """
    cols = {}
    for i in range(n):
        phylum = f"k__Bacteria;p__P{i}"
        cols[phylum] = [100.0, 5.0 + i]                      # s1 restates, s2 own reads
        cols[phylum + f";g__G{i}a"] = [60.0, 40.0]
        cols[phylum + f";g__G{i}b"] = [40.0, 30.0]
    return pd.DataFrame(cols, index=["s1", "s2"])


def test_restatement_is_resolved_per_sample_not_per_column():
    # A matrix merged from a nested export and a flat one restates in some
    # samples and not others. Zeroing the whole column would delete valid
    # phylum-only abundance; keeping it would leave a double-count. Neither is
    # a threshold question, which is why the earlier share-based version was
    # wrong whatever threshold it used.
    out, r = consolidate(_merged_nested_and_flat())
    assert "k__Bacteria;p__P0" in r.restated
    assert out.loc["s1", "k__Bacteria;p__P0"] == 0.0   # restated here
    assert out.loc["s2", "k__Bacteria;p__P0"] == 5.0   # assigned only that far
    assert r.partially_restated["k__Bacteria;p__P0"] == ["s1"]
    assert r.not_nested == ["s2"]
    assert "only some samples" in r.summary()


def test_one_restating_sample_costs_only_that_sample():
    # A table that counts each read once (MGnify) has no restatements, only
    # coincidences: a parent that happens to equal its children here is reads
    # of its own, and zeroing it deleted them. Found on real MGnify v5 tables,
    # where it removed up to 16,373 reads from one 72,216-read sample.
    mostly_flat = pd.DataFrame(
        {"k__Bacteria;p__Firmicutes": [100.0, 7.0, 3.0, 9.0],
         "k__Bacteria;p__Firmicutes;g__Blautia": [60.0, 60.0, 60.0, 60.0],
         "k__Bacteria;p__Firmicutes;g__Roseburia": [40.0, 40.0, 40.0, 40.0]},
        index=list("abcd"),
    )
    out, r = consolidate(mostly_flat)
    assert list(out["k__Bacteria;p__Firmicutes"]) == [100.0, 7.0, 3.0, 9.0]
    assert r.restated == []
    assert r.not_nested == list("abcd")
    assert "not nested" in r.summary()


def test_a_nested_export_is_still_recognised_as_nested():
    out, r = consolidate(NESTED)
    assert r.nesting == pytest.approx(1.0)
    assert r.not_nested == []


def test_unanimous_restatement_is_not_reported_as_partial():
    assert report(NESTED).partially_restated == {}


# ── from review of c250fb4 (saif_ob) ─────────────────────────────────────────
# The first two reproduced errors that changed the composition the model
# receives. Both are kept verbatim from the review.

def test_partial_restatement_keeps_the_parent_where_it_does_not_restate():
    m = pd.DataFrame({
        "k__B;p__Firmicutes":            [60, 30],
        "k__B;p__Firmicutes;g__Blautia": [60,  0],
        "k__B;p__Bacteroidota":          [40, 70],
    }, index=["s1", "s2"])
    out, _ = consolidate(m)
    assert out.loc["s1"].sum() == 100
    assert out.loc["s2", "k__B;p__Firmicutes"] == 30


def test_a_strain_row_restating_its_species_is_not_summed():
    G = "k__B;p__Bacillota;g__Blautia"
    S = G + ";s__Blautia_wexlerae"
    T = S + ";t__SGB4837"
    m = pd.DataFrame({G: [50.0], S: [50.0], T: [50.0], "k__B;g__Bacteroides": [50.0]})
    out, what = consolidate(m)
    assert out.iloc[0].sum() == 100
    assert not what.merged


def test_a_metaphlan4_strain_export_gives_the_right_composition():
    # The whole point of the one above: with t__ stripped before detection, the
    # strain was summed into its species and Blautia arrived at 0.75.
    G = "k__B;p__Bacillota;g__Blautia"
    S = G + ";s__Blautia_wexlerae"
    T = S + ";t__SGB4837"
    m = pd.DataFrame({G: [50.0], S: [50.0], T: [50.0], "k__B;g__Bacteroides": [50.0]})
    out, _ = consolidate(m)
    norm = out.div(out.sum(axis=1), axis=0).iloc[0]
    by_name = {k.split(";")[-1]: round(v, 3) for k, v in norm.items()}
    assert by_name == {"s__Blautia_wexlerae": 0.5, "g__Bacteroides": 0.5}


def test_consolidating_twice_changes_nothing_the_second_time():
    # One function must give a stable result: detecting restatement before
    # summing equivalent spellings left a split parent matching neither child
    # sum, so a second call removed a row the first had missed.
    m = pd.DataFrame({
        "k__B;p__Firmicutes":            [40.0],
        "k__B|p__Firmicutes":            [60.0],
        "k__B;p__Firmicutes;g__Blautia": [100.0],
    })
    once, _ = consolidate(m)
    twice, what = consolidate(once)
    assert list(once.columns) == list(twice.columns)
    assert once.iloc[0].tolist() == twice.iloc[0].tolist()
    assert not what.changed


def test_two_spellings_of_a_parent_are_summed_before_being_compared():
    # 40 + 60 = 100 matches the child, so the parent restates. Compared
    # separately, neither 40 nor 60 matches and the double-count survives.
    m = pd.DataFrame({
        "k__B;p__Firmicutes":            [40.0],
        "k__B|p__Firmicutes":            [60.0],
        "k__B;p__Firmicutes;g__Blautia": [100.0],
    })
    out, what = consolidate(m)
    assert out.iloc[0].sum() == 100.0
    assert "k__B;p__Firmicutes" in what.restated


def test_the_child_index_finds_only_real_ancestors():
    # Replaces a quadratic all-pairs scan: 10,036 labels went from 5.8s to 0.11s.
    from waypoint_bio.inputs import _children_by_parent

    idx = _children_by_parent([
        "k__B;p__F", "k__B;p__F;g__X", "k__B;p__F;g__X;s__y", "k__B;p__Other",
    ])
    assert idx["k__B;p__F"] == [("k__B;p__F;g__X", 1), ("k__B;p__F;g__X;s__y", 2)]
    assert "k__B;p__Other" not in idx
    # A prefix that is not itself a label is not a parent.
    assert "k__B" not in idx


def test_consolidating_a_wide_matrix_stays_quick():
    # A generous bound: the quadratic version needed 5.8s for this shape.
    import time

    cols = {f"k__B;p__P{i % 30};f__F{i % 900};g__G{i}": [1.0] for i in range(5000)}
    m = pd.DataFrame(cols)
    start = time.perf_counter()
    consolidate(m)
    assert time.perf_counter() - start < 2.0


def test_translate_matrix_is_how_the_model_actually_sees_a_rename():
    # audit_coverage reports what translating would reach; nothing in the model
    # path applies it, because the tokenizer does an exact lookup.
    from waypoint_bio.inputs import translate_matrix

    vocab = {"p__Firmicutes", "g__Blautia"}
    m = pd.DataFrame({"k__Bacteria;p__Bacillota": [1.0]}, index=["s1"])
    out, changed = translate_matrix(m, vocab, rank="phylum")
    # The lineage is kept; only the segment the tokenizer reads is rewritten.
    assert list(out.columns) == ["k__Bacteria;p__Firmicutes"]
    assert changed == {"k__Bacteria;p__Bacillota": "p__Firmicutes"}


def test_translate_matrix_leaves_an_exact_label_alone():
    from waypoint_bio.inputs import translate_matrix

    out, changed = translate_matrix(
        pd.DataFrame({"k__Bacteria;p__Firmicutes;g__Blautia": [1.0]}),
        {"g__Blautia"}, rank="genus")
    assert changed == {}
    assert list(out.columns) == ["k__Bacteria;p__Firmicutes;g__Blautia"]


def test_the_coverage_report_distinguishes_what_the_model_gets_today():
    m = pd.DataFrame({"k__Bacteria;p__Bacillota": [0.5],
                      "k__Bacteria;p__Firmicutes": [0.5]}, index=["s1"])
    r = audit_coverage(m, _Vocab(["p__Firmicutes"]), rank="phylum")
    text = r.summary()
    assert "the model reaches 50.0%" in text
    assert "100.0% after translating" in text
    assert "translate_matrix()" in text


# ── vocabularies that spell one taxon two ways ───────────────────────────────
# A corpus assembled across pipeline versions holds both vintages of a renamed
# taxon: 91 such taxa / 199 tokens in the published Waypoint-170m vocabulary.

def test_collisions_are_enumerable():
    from waypoint_bio.inputs import renames, vocab_collisions

    if not renames():
        pytest.skip("rename table not built")
    # Firmicutes/Bacillota is a rename the table knows; a vocabulary holding
    # both is one organism with its evidence split across two embeddings.
    both = {"p__Firmicutes", "p__Bacillota", "g__Blautia"}
    col = vocab_collisions(both)
    assert col == {"p__Bacillota": ["p__Bacillota", "p__Firmicutes"]}
    # One spelling only is not a collision.
    assert vocab_collisions({"p__Firmicutes", "g__Blautia"}) == {}


def test_a_collision_costs_no_abundance():
    # Worth stating because it is the question people ask first: both spellings
    # are real tokens, so a profile using either reaches one. What was lost was
    # lost at training time, when the corpus split the organism's reads.
    m = pd.DataFrame({"k__B;p__Firmicutes": [0.4], "k__B;p__Bacillota": [0.6]},
                     index=["s1"])
    r = audit_coverage(m, _Vocab(["p__Firmicutes", "p__Bacillota"]), rank="phylum")
    assert r.addressable_after_translation == pytest.approx(1.0)
    assert r.exact == pytest.approx(1.0)


def test_a_forced_choice_is_deterministic_and_marked():
    # Only reachable when the current name is absent from the vocabulary and
    # more than one superseded spelling is present. Two such cases exist in the
    # real 170m vocabulary, so this is pinned on a constructed one.
    from waypoint_bio.inputs import renames, translate

    if not renames():
        pytest.skip("rename table not built")
    table = renames()["class"]
    olds = sorted(o for o, cur in table.items() if cur.lower() == "terriglobia")
    if len(olds) < 2:
        pytest.skip("rename table does not know this split")
    vocab = {f"c__{o.capitalize()}" for o in olds}
    first = translate("k__B;p__X;c__Terriglobia", vocab, rank="class")
    assert first[0] == min(vocab)                # alphabetical, so reproducible
    assert first[1].endswith("_ambiguous")       # and never presented as settled
    assert translate("k__B;p__X;c__Terriglobia", vocab, rank="class") == first


def test_an_exact_match_is_never_called_ambiguous():
    # The common case: both spellings present and the label is one of them.
    from waypoint_bio.inputs import translate

    both = {"p__Firmicutes", "p__Bacillota"}
    assert translate("k__B;p__Bacillota", both, rank="phylum") == (
        "p__Bacillota", "exact")


def test_a_still_valid_genus_is_never_a_rename_key():
    # NCBI lists "Bacillus" on the record of Paenibacillus, split out of it in
    # 1993, and "Leuconostoc" on Weissella. Taken at face value those map a
    # living genus onto one of its own split products, which is the error this
    # table is supposed to avoid. A name that is itself a current scientific
    # name has not been superseded.
    from waypoint_bio.inputs import renames

    table = renames()
    if not table:
        pytest.skip("rename table not built")
    for genus in ("bacillus", "leuconostoc", "clostridium", "lactobacillus",
                  "ruminococcus", "eubacterium"):
        assert genus not in table["genus"], genus
    # A genuine rename at the same rank still works.
    assert table["family"]["ruminococcaceae"] == "Oscillospiraceae"


# ── from review of fb1b574 (saif_ob) ─────────────────────────────────────────
# Which level counts as "below" is per sample, for the same reason restatement
# is: a middle rank populated in one sample and empty in another changes what
# the parent must be compared against. Both kept verbatim from the review.

def test_an_empty_middle_rank_does_not_hide_the_level_below():
    P = "k__B;p__Firmicutes"; G = P + ";g__Blautia"
    S = G + ";s__Blautia_wexlerae"; O = "k__B;p__Bacteroidota"
    m = pd.DataFrame({P: [60.0, 30.0], G: [60.0, 0.0], S: [60.0, 30.0], O: [40.0, 70.0]},
                     index=["s1", "s2"])
    once, _ = consolidate(m)
    assert once.loc["s2"].sum() == pytest.approx(100.0)
    assert once.loc["s2", O] / once.loc["s2"].sum() == pytest.approx(0.70)
    twice, what = consolidate(once)
    pd.testing.assert_frame_equal(once, twice, check_dtype=False)
    assert not what.changed


def test_a_branch_that_skips_a_rank_still_counts_toward_its_parent():
    P = "k__B;p__Firmicutes"
    m = pd.DataFrame({P: [90.0], P + ";g__A": [60.0],
                      P + ";g__B;s__B_x": [30.0], "k__B;p__Bacteroidota": [10.0]},
                     index=["s1"])
    out, _ = consolidate(m)
    assert P not in out.columns
    assert out.iloc[0].sum() == pytest.approx(100.0)


@pytest.mark.parametrize(("label", "vocab", "expected"), [
    ("k__B;s__Clostridium difficile", {"s__Clostridioides difficile"},
     "s__Clostridioides difficile"),
    ("k__B;s__Clostridium_difficile", {"s__Clostridioides_difficile"},
     "s__Clostridioides_difficile"),
    ("k__B;s__Clostridium_difficile", {"s__Clostridioides difficile"},
     "s__Clostridioides difficile"),
    ("k__B;s__Clostridioides_difficile", {"s__Clostridium_difficile"},
     "s__Clostridium_difficile"),
])
def test_species_renames_accept_either_separator(label, vocab, expected):
    # GTDB writes Genus_species; the table is keyed on spaces. The result uses
    # whichever separator the vocabulary holds, in both directions.
    token, how = translate(label, vocab, rank="species")
    assert token == expected
    assert how.startswith(("renamed", "renamed_back"))


def test_the_shipped_table_satisfies_the_guard_fixture():
    # The builder's --check and this test read the same fixture, so a guard
    # cannot be satisfied in one place and not the other.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_taxon_renames import EXPECTED, FORBIDDEN

    from waypoint_bio.inputs import renames

    table = renames()
    if not table:
        pytest.skip("rename table not built")
    assert EXPECTED and FORBIDDEN, "guard fixture did not load"
    for rank, old, expected in EXPECTED:
        assert table.get(rank, {}).get(old) == expected, f"{rank}/{old}"
    for rank, old in FORBIDDEN:
        assert old not in table.get(rank, {}), f"{rank}/{old} must not be a rename"


# ── found by running real exports (MetaPhlAn 4, SILVA 132/138, MGnify v6) ────

def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


METAPHLAN_MERGED = (
    "{header}\tC1\tC2\n"
    "k__Bacteria\t100\t100\n"
    "k__Bacteria|p__Firmicutes\t60\t100\n"
    "k__Bacteria|p__Firmicutes|g__Blautia\t60\t100\n"
    "k__Bacteria|p__Bacteroidetes\t40\t0\n"
    "k__Bacteria|p__Bacteroidetes|g__Bacteroides\t40\t0\n"
)


@pytest.mark.parametrize("header", ["ID", "clade_name", "Sample"])
def test_a_merged_metaphlan_table_is_read_as_taxa_by_rows(tmp_path, header):
    # MetaPhlAn's merge script writes `clade_name`; pipelines rename it (`ID`).
    # The header name is not a reliable signal; the lineage-shaped values are.
    from waypoint_bio.abundance_matrix import load_abundance_matrix

    m = load_abundance_matrix(_write(tmp_path, "mpa.tsv", METAPHLAN_MERGED.format(header=header)))
    assert list(m.index) == ["C1", "C2"]
    assert "k__Bacteria|p__Firmicutes|g__Blautia" in m.columns


def test_a_leading_metaphlan_comment_line_is_skipped(tmp_path):
    from waypoint_bio.abundance_matrix import load_abundance_matrix

    text = "#mpa_vJun23_CHOCOPhlAnSGB_202403\n" + METAPHLAN_MERGED.format(header="clade_name")
    m = load_abundance_matrix(_write(tmp_path, "mpa.tsv", text))
    assert m.shape == (2, 5)


def test_a_samples_by_rows_table_with_an_id_column_is_not_transposed(tmp_path):
    # `ID` is also a common sample-ID header; the taxa are then the headers.
    from waypoint_bio.abundance_matrix import load_abundance_matrix

    text = ("ID,k__Bacteria;p__Firmicutes;g__Blautia,k__Bacteria;p__Bacteroidetes;g__Bacteroides\n"
            "s1,60,40\ns2,10,90\n")
    m = load_abundance_matrix(_write(tmp_path, "qiime.csv", text))
    assert list(m.index) == ["s1", "s2"]


def test_bare_genus_names_still_load_without_complaint(tmp_path):
    # --taxonomy_format genus inputs carry no prefixes; nothing looks like a
    # lineage either way, so the header rule decides and nothing is refused.
    from waypoint_bio.abundance_matrix import load_abundance_matrix

    m = load_abundance_matrix(_write(tmp_path, "g.csv", "sample,Blautia,Bacteroides\ns1,6,4\n"))
    assert list(m.columns) == ["Blautia", "Bacteroides"]


def test_an_explicit_orientation_that_contradicts_the_file_is_refused(tmp_path):
    # Silently transposing junk into a dataset is worse than stopping.
    from waypoint_bio.abundance_matrix import load_abundance_matrix

    path = _write(tmp_path, "mpa.tsv", METAPHLAN_MERGED.format(header="ID"))
    with pytest.raises(ValueError, match="taxa_as_rows"):
        load_abundance_matrix(path, orientation="samples_as_rows")


def test_a_taxon_absent_from_a_sample_is_not_partial_restatement():
    # MetaPhlAn: Bacteroidetes restates its genus in C1 and is simply absent
    # (zero) in C2. Nothing was kept anywhere, so nothing is "partial".
    m = pd.DataFrame({"k__B": [100.0, 100.0],
                      "k__B;p__Firmicutes": [60.0, 100.0],
                      "k__B;p__Firmicutes;g__Blautia": [60.0, 100.0],
                      "k__B;p__Bacteroidetes": [40.0, 0.0],
                      "k__B;p__Bacteroidetes;g__Bacteroides": [40.0, 0.0]},
                     index=["C1", "C2"])
    r = report(m)
    assert r.partially_restated == {}
    assert "merged from" not in r.summary() and "only some samples" not in r.summary()


def test_restated_rows_are_not_also_reported_as_kept():
    # Every parent in NESTED is restated; the '|' spelling must not hide that
    # from the "kept inner nodes" count.
    r = report(NESTED)
    assert r.left_alone == []
    assert "kept" not in r.summary()


def test_strains_summed_into_their_species_are_reported_as_folded():
    S = "k__B;g__Blautia;s__Blautia_wexlerae"
    m = pd.DataFrame({S: [50.0], S + ";t__SGB1": [30.0], S + ";t__SGB2": [20.0],
                      "k__B;g__Bacteroides": [50.0]}, index=["s1"])
    out, what = consolidate(m)
    assert out.loc["s1", S] == pytest.approx(50.0)
    assert what.merged == {}
    assert what.folded == {S: [S + ";t__SGB1", S + ";t__SGB2"]}
    assert "strain" in what.summary()


# ── what the model receives, not what translate claims ───────────────────────
# Found testing benchmark v1 tasks 3-8 (taxon_renames_v1_findings.pdf) and in
# review of the token-alignment plan.

def test_a_greengenes_bracketed_genus_keeps_its_own_token():
    # [Ruminococcus] is a Lachnospiraceae genus; Ruminococcus is another taxon.
    # The published vocabulary holds both, so stripping the brackets sent reads
    # to the wrong embedding and still counted them as matched.
    lab = "k__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__[Ruminococcus]"
    vocab = {"g__[Ruminococcus]", "g__Ruminococcus"}
    assert translate(lab, vocab) == ("g__[Ruminococcus]", "exact")
    out, _ = consolidate(pd.DataFrame({lab: [1.0]}, index=["s1"]))
    assert list(out.columns) == [lab]


def test_a_bracketed_genus_and_the_plain_genus_are_never_summed():
    m = pd.DataFrame({
        "k__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__[Ruminococcus]": [0.3],
        "k__Bacteria;p__Firmicutes;f__Ruminococcaceae;g__Ruminococcus": [0.7],
    }, index=["s1"])
    out, what = consolidate(m)
    assert out.shape[1] == 2
    assert what.merged == {}


def test_a_bracketed_genus_missing_from_the_vocab_does_not_fall_back_to_the_plain_genus():
    lab = "k__Bacteria;f__Lachnospiraceae;g__[Ruminococcus]"
    assert translate(lab, {"g__Ruminococcus"}) == ("", "")


def test_translate_matrix_rewrites_a_label_that_is_exact_only_after_normalising():
    # translate() reads "...;g__" as its family once the empty genus is dropped
    # and calls that exact; the tokenizer reads the label as given and finds
    # "g__", which is unknown. The emitted column is what counts.
    from waypoint_bio.inputs import translate_matrix

    lab = "k__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__"
    out, changed = translate_matrix(pd.DataFrame({lab: [1.0]}), {"f__Lachnospiraceae"})
    assert list(out.columns) == ["k__Bacteria;p__Firmicutes;f__Lachnospiraceae"]
    assert changed == {lab: "f__Lachnospiraceae"}


def test_the_audit_counts_as_exact_only_what_the_tokenizer_reads_as_given():
    lab = "k__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__"
    r = audit_coverage(pd.DataFrame({lab: [1.0]}, index=["s1"]),
                       _Vocab(["f__Lachnospiraceae"]), rank="genus")
    assert r.exact == 0.0
    assert r.addressable_after_translation == pytest.approx(1.0)


def test_two_spellings_of_one_lineage_are_summed_once_translated():
    from waypoint_bio.inputs import renames, translate_matrix

    if not renames():
        pytest.skip("rename table not built")
    m = pd.DataFrame({"p__Bacillota": [0.2], "k__Bacteria;p__Firmicutes": [0.3]},
                     index=["s1"])
    out, _ = translate_matrix(m, {"p__Firmicutes"}, rank="phylum")
    assert list(out.columns) == ["k__Bacteria;p__Firmicutes"]
    assert out.loc["s1"].sum() == pytest.approx(0.5)


def test_distinct_lineages_that_share_a_token_stay_separate():
    # Repeated tokens are ordinary model input: training scores each one.
    from waypoint_bio.inputs import translate_matrix

    m = pd.DataFrame({
        "k__Bacteria;p__Firmicutes;f__Lachnospiraceae;g__": [0.4],
        "k__Bacteria;p__Other;f__Lachnospiraceae": [0.6],
    }, index=["s1"])
    out, _ = translate_matrix(m, {"f__Lachnospiraceae"})
    assert out.shape[1] == 2


def test_a_rewritten_label_that_is_the_same_lineage_is_summed():
    from waypoint_bio.inputs import translate_matrix

    m = pd.DataFrame({
        "k__Bacteria;f__Lachnospiraceae;g__": [0.4],
        "k__Bacteria;p__Firmicutes;f__Lachnospiraceae": [0.6],
    }, index=["s1"])
    out, _ = translate_matrix(m, {"f__Lachnospiraceae"})
    assert list(out.columns) == ["k__Bacteria;p__Firmicutes;f__Lachnospiraceae"]


def test_a_genus_alias_never_merges_into_species_rows_below_it():
    from waypoint_bio.inputs import translate_matrix

    m = pd.DataFrame({
        "k__Bacteria;g__Candidatus Soleaferrea": [0.2],
        "k__Bacteria;g__Candidatus_Soleaferrea;s__a": [0.4],
        "k__Bacteria;g__Candidatus_Soleaferrea;s__b": [0.4],
    }, index=["s1"])
    out, _ = translate_matrix(m, {"g__Candidatus_Soleaferrea"})
    assert out.shape[1] == 3


def test_spaces_and_underscores_are_tried_at_every_rank():
    v = {"g__Candidatus_Soleaferrea", "f__Some family"}
    assert translate("k__Bacteria;g__Candidatus Soleaferrea", v) == (
        "g__Candidatus_Soleaferrea", "respelled")
    assert translate("k__Bacteria;f__Some_family", v, rank="family") == (
        "f__Some family", "respelled")


def test_renames_chain_through_the_current_name():
    # SILVA 138's p__Actinobacteriota and the vocabulary's p__Actinobacteria are
    # both superseded names of Actinomycetota; neither renames to the other.
    from waypoint_bio.inputs import renames

    if not renames():
        pytest.skip("rename table not built")
    assert translate("k__Bacteria;p__Actinobacteriota", {"p__Actinobacteria"},
                     rank="phylum") == ("p__Actinobacteria", "renamed_back")


def test_an_ncbi_kingdom_reads_as_its_domain():
    assert translate("k__Bacillati", {"k__Bacteria"}) == ("k__Bacteria", "exact")


def test_an_ncbi_kingdom_is_held_through_restatement_detection():
    # Collapsing the kingdom first makes a restating child identical to its
    # parent, and the two are summed: 40 + 40 = 80.
    parent, child = "sk__Eukaryota", "sk__Eukaryota;k__Metazoa"
    m = pd.DataFrame({parent: [40.0, 40.0], child: [40.0, 10.0]}, index=["s1", "s2"])
    out, _ = consolidate(m)
    assert list(out.columns) == ["k__Eukaryota"]
    assert out.loc["s1", "k__Eukaryota"] == pytest.approx(40.0)   # restated
    assert out.loc["s2", "k__Eukaryota"] == pytest.approx(50.0)   # own reads kept
