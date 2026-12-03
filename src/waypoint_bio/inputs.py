"""
Checking a taxonomy matrix before the model sees it.

``matrix_to_waypoint_df`` takes your taxonomy strings exactly as given, and the
tokenizer looks each one up in a fixed vocabulary. Both are the right behaviour,
and together they mean two very ordinary properties of an exported profile pass
through silently:

**Nesting.** Tools like MetaPhlAn emit one row per node of the taxonomy tree —
a row for the kingdom, one for each phylum, and so on down. Every level restates
the same reads, so the rows sum to several hundred percent while no individual
row is wrong. Row-normalising that does not fail; it produces a composition in
which the parents dilute their own children. The example shipped in
``examples/abundance_matrix.tsv`` has this shape, with small enough parent values
that nothing looks amiss.

**Dialect.** The rank prefixes in :data:`~waypoint_bio.tokenizer.TAXON_RANK_PREFIXES`
are one convention among several. GTDB and SILVA 138 write the root rank as
``d__`` rather than ``k__``; SILVA 132 numbers its ranks (``D_0__`` … ``D_6__``);
MetaPhlAn separates with ``|`` rather than ``;``; MGnify v6 and current NCBI
add a superkingdom (``sk__``) above NCBI's new kingdoms (``k__Bacillati``).
``extract_taxon_label`` skips any segment whose prefix it does not recognise, so
these lose ranks quietly and the lookup then misses.

Greengenes brackets are *not* a dialect. ``g__[Ruminococcus]`` is a different
genus from ``g__Ruminococcus``, and the published vocabulary holds 63 bracketed
tokens of its own, so brackets are kept exactly as given.

So this module does two things to an input, and reports a third.

**Consolidate** — collapse the matrix onto one row per lineage, dropping rows
whose reads are restated by their own children and summing spellings of the
same lineage. About file conventions, not biology: it never renames a taxon.
:func:`matrix_to_waypoint_df` does this by default and says what it did.

    from waypoint_bio.inputs import consolidate
    matrix, what = consolidate(matrix)
    print(what.summary())

**Translate** — map a label onto whichever spelling the checkpoint's vocabulary
holds. This one is about nomenclature, and needs a vocabulary, because there is
no correct answer without one.

    from waypoint_bio.inputs import translate
    token, how = translate("k__Bacteria;p__Bacillota", tokenizer.get_vocab())

And :func:`audit_coverage` reports how much of a profile reaches the vocabulary
at all, which is how you tell whether translating helped on your data.

    print(audit_coverage(matrix, tokenizer, rank="genus").summary())

Scope
-----
Nomenclature is handled by :func:`translate` and the table :func:`renames`
loads, separately from consolidation — because it is not a property of the file
but of the checkpoint. ``p__Bacillota`` and ``p__Firmicutes`` are one phylum, and which of
them is *correct* depends on which the model was trained on. The table is
derived from NCBI Taxonomy, public domain, and ships in the wheel; see
``scripts/build_taxon_renames.py``. Splits are not renames and are not
translated: ``Lactobacillus`` became twenty-five genera and nothing in the name
says which one a read belongs to.

Measured against the published checkpoint
-----------------------------------------
Figures below are from ``Waypoint-170m``'s own vocabulary (14,394 tokens) and a
real Greengenes 16S profile, not from fixtures. They are recorded because they
are easy to assume and were wrong twice when assumed.

The vocabulary is genus-rank with higher-rank fallback — ``g__`` 8,717,
``f__`` 3,417, ``o__`` 1,443, ``c__`` 531, ``p__`` 274, ``k__`` 7 — and its
vintage is split: pre-2021 at phylum (``p__Firmicutes``, not ``p__Bacillota``)
but partly modern at genus (``g__Phocaeicola`` present, ``g__Segatella`` not).

=========================================================  ==============
dropping empty rank segments, on a real profile            +8.9% abundance
renames, on the same profile                                +0.2%
tokens whose spelling a current classifier would miss       216 / 14,389 (1.5%)
  of those, reachable only by translating                   108
  concentrated at phylum                                    32 / 274 (11.7%)
taxa the vocabulary spells two ways                         91 (199 tokens)
abundance lost to that                                      0%
forced choices while translating                            2 / 14,394 tokens
unnameable clade codes (``g__UCG-002``, ``c__3BR-5F``)      714 (5.0%)
=========================================================  ==============

So the placeholder fix is worth forty times what translation is worth here, and
nothing about naming reaches the 5.0% that has no name. Do not transfer that
ratio to another profile: it measures an exporter convention, not a taxonomy.
Greengenes-style QIIME output pads an unassigned rank as a bare ``g__``, which
occupies the genus slot and defeats the fallback, while SILVA and MetaPhlAn
exports generally truncate at the last assigned rank and fall back correctly.
On a truncating profile this row should be near zero. :func:`audit_coverage`
is how you find out which case you are in. The two-spellings count
costs no abundance: both are real tokens. What it cost was paid at training,
when the corpus split one organism's reads across two embeddings.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from waypoint_bio._ranks import (
    PREFIX_TO_RANK,
    TAXON_RANK_PREFIXES,
    extract_taxon_label,
)

__all__ = [
    "Consolidation",
    "CoverageReport",
    "audit_coverage",
    "consolidate",
    "normalise_taxonomy",
    "renames",
    "translate",
    "translate_matrix",
    "vocab_collisions",
]


#: SILVA 132 numbers ranks by depth instead of naming them, so the same organism
#: keys differently across two releases of the same database.
_NUMBERED_RANKS = {
    "D_0__": "k__", "D_1__": "p__", "D_2__": "c__",
    "D_3__": "o__", "D_4__": "f__", "D_5__": "g__", "D_6__": "s__",
}

#: GTDB and SILVA 138 write the root rank as domain. This package models it as
#: kingdom, and ``PREFIX_TO_RANK`` has no entry for ``d__``, so the segment is
#: skipped rather than read.
_ROOT_ALIASES = ("d__",)

#: MetaPhlAn's strain/SGB level sits below species and no rank here models it.
_UNMODELLED_PREFIXES = ("t__",)

#: MGnify v6 and current NCBI write the domain as a superkingdom.
_SUPERKINGDOM = "sk__"

#: NCBI's kingdoms (2024) sit *below* the domain. This package's ``k__`` is the
#: domain -- the published vocabulary's seven ``k__`` tokens are all domains -- so
#: an NCBI kingdom is a rank no rank here models, like ``t__``. Where a label has
#: no domain of its own, the kingdom's domain stands in for it. Reviewed list;
#: a kingdom missing here is left as it is, unread, rather than guessed at.
_NCBI_KINGDOM_DOMAIN = {
    "Bacillati": "Bacteria", "Pseudomonadati": "Bacteria",
    "Fusobacteriati": "Bacteria", "Thermotogati": "Bacteria",
    "Methanobacteriati": "Archaea", "Nanobdellati": "Archaea",
    "Promethearchaeati": "Archaea", "Thermoproteati": "Archaea",
    "Metazoa": "Eukaryota", "Fungi": "Eukaryota", "Viridiplantae": "Eukaryota",
}

_RANK_PREFIX_RE = re.compile(r"^([a-zA-Z]__|D_\d+__)")


def normalise_taxonomy(
    label: str, *, keep_unmodelled: bool = False
) -> tuple[str, list[str]]:
    """Re-spell one taxonomy string in this package's convention.

    Returns ``(label, notes)``, where *notes* name each change made. Only the
    *spelling* of ranks is touched — delimiter, rank prefix, whitespace, and
    segments at ranks this package does not model. No taxon is renamed, so the
    result always denotes the same organism as the input. Greengenes brackets
    are part of a name, not of its spelling, and are kept.

    NCBI's kingdoms (``k__Bacillati``) and MGnify v6's superkingdom (``sk__``)
    are ranks this package does not model, so *keep_unmodelled* keeps them as
    given. Otherwise ``sk__X`` becomes the domain ``k__X``, and an NCBI kingdom
    is dropped below a domain or, where the label has none, replaced by its
    domain: ``k__Bacillati;p__Bacillota`` reads as ``k__Bacteria;p__Bacillota``.

    >>> normalise_taxonomy("k__Bacteria|p__Firmicutes|g__Blautia")[0]
    'k__Bacteria;p__Firmicutes;g__Blautia'
    >>> normalise_taxonomy("D_0__Bacteria;D_5__Blautia")[0]
    'k__Bacteria;g__Blautia'
    """
    text = str(label or "").strip()
    if not text:
        return "", ["empty label"]

    notes: list[str] = []
    if "|" in text:
        text = text.replace("|", ";")
        notes.append("MetaPhlAn '|' delimiter rewritten to ';'")
    if "," in text:
        # A comma-joined lineage is the worst of the dialects, because it is not
        # merely unread: the whole string stays one segment whose leading `k__`
        # *is* recognised, so it tokenises as a kingdom-shaped token and is not
        # even reported unreadable. No taxon name contains a comma.
        text = text.replace(",", ";")
        notes.append("',' delimiter rewritten to ';'")

    out: list[str] = []
    has_domain = False
    for raw in text.split(";"):
        seg = raw.strip()
        if not seg:
            continue
        for numbered, letter in _NUMBERED_RANKS.items():
            if seg.startswith(numbered):
                seg = letter + seg[len(numbered):]
                notes.append(f"SILVA 132 prefix {numbered!r} rewritten to {letter!r}")
                break
        for alias in _ROOT_ALIASES:
            if seg.startswith(alias):
                seg = "k__" + seg[len(alias):]
                notes.append(f"root rank {alias!r} rewritten to 'k__'")
                break
        if not keep_unmodelled and len(seg) > len(_SUPERKINGDOM) and seg.startswith(_SUPERKINGDOM):
            seg = "k__" + seg[len(_SUPERKINGDOM):]
            notes.append("superkingdom 'sk__' rewritten to the domain 'k__'")
        elif seg.startswith("k__") and seg[3:] in _NCBI_KINGDOM_DOMAIN:
            # Held as given through restatement detection, like t__: collapsing
            # "sk__Eukaryota;k__Metazoa" onto "sk__Eukaryota" first would make a
            # restating child identical to its parent and sum the two.
            if not keep_unmodelled:
                if has_domain:
                    notes.append(f"dropped NCBI kingdom {seg!r}; no rank here models it")
                    continue
                domain = _NCBI_KINGDOM_DOMAIN[seg[3:]]
                notes.append(f"NCBI kingdom {seg!r} read as its domain 'k__{domain}'")
                seg = f"k__{domain}"
        if seg.startswith("k__") and len(seg) > 3:
            has_domain = True
        if seg.startswith(_UNMODELLED_PREFIXES) and not keep_unmodelled:
            # Dropping these early makes a strain label identical to its species
            # label, which hides the restatement between them and then sums the
            # two as "spellings of one lineage". Consolidation therefore keeps
            # them until after detection; see :func:`consolidate`.
            notes.append(f"dropped {seg[:3]!r} segment; no rank here models it")
            continue
        # An empty rank segment -- "g__" with nothing after it -- says the
        # classifier made no assignment there. Kept, it defeats the tokenizer's
        # higher-rank fallback: extract_taxon_label matches the target rank
        # literally, returns "g__", misses the vocabulary and yields the unknown
        # token, with the known family sitting in the same string unused. On a
        # real Greengenes profile that is ~8% of abundance.
        if len(seg) <= 3 and seg[:3] in PREFIX_TO_RANK:
            notes.append(f"dropped empty {seg!r}; it would block the rank fallback")
            continue
        out.append(seg)

    return ";".join(out), notes


def _has_known_rank(label: str) -> bool:
    """Whether any segment carries a prefix ``extract_taxon_label`` reads."""
    return any(
        seg.strip()[:3] in PREFIX_TO_RANK
        for seg in str(label or "").split(";")
        if len(seg.strip()) >= 3
    )


def _readable_segments(label: str) -> tuple[str, ...]:
    """The segments ``extract_taxon_label`` would actually read, stripped."""
    out = []
    for raw in str(label or "").split(";"):
        seg = raw.strip()
        if len(seg) >= 3 and seg[:3] in PREFIX_TO_RANK:
            out.append(seg)
    return tuple(out)


def _children_by_parent(labels) -> dict[str, list[tuple[str, int]]]:
    """``parent -> [(child, ranks below)]`` for labels present in *labels*.

    Built by walking each label's own prefix-paths rather than comparing every
    label with every other, which was quadratic: 10,036 labels took 5.8s, and a
    real export can be wider than that. A label's only possible parents are its
    own ancestors, so this is linear in labels x depth.
    """
    present = set(labels)
    out: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for child in labels:
        parts = child.split(";")
        for cut in range(1, len(parts)):
            ancestor = ";".join(parts[:cut])
            if ancestor in present:
                out[ancestor].append((child, len(parts) - cut))
    return out


def _restatement_mask(matrix, rtol: float = 0.01) -> dict:
    """Per label, a boolean Series: does it restate the level below, per sample?

    Restatement is a property of a *cell*, not of a column. A profiler that
    reports every rank gives the parent the sum of its children, so counting
    both counts those reads twice — but the same column in another sample can
    hold reads the classifier placed at that rank and no deeper, which is
    correct and complete data. Returning one verdict for the whole column means
    either keeping a double-count or deleting valid abundance, and no threshold
    escapes that.

    *Which* level is "below" is also per sample, and for the same reason. A
    descendant counts toward a parent only where every row between the two is
    zero: a middle rank that is populated in one sample and empty in another
    changes what the parent should be compared against. Choosing the level once
    for the whole matrix compares the parent to a zero and keeps a restated row
    — s2 below totals 130 instead of 100 — and it makes the function
    non-idempotent, since a second pass then finds what the first missed.

    ======  =============  ===========  ====================  ===============
    sample  p__Firmicutes  g__Blautia   s__Blautia_wexlerae   p__Bacteroidota
    ======  =============  ===========  ====================  ===============
    s1      60             60           60                    40
    s2      30              0           30                    70
    ======  =============  ===========  ====================  ===============

    In s2 the phylum restates the species and the genus is empty, so the phylum
    must be compared with the species. The same rule finds a branch that skips a
    rank outright, where the intermediate label is absent from the matrix rather
    than zero in it.

    Found in review of fb1b574; the shape of the fix is Saif's.
    """
    labels = [str(c) for c in matrix.columns]
    present = set(labels)
    values = matrix.astype(float)
    masks: dict = {}          # label -> boolean Series over samples

    for col, below in _children_by_parent(labels).items():
        depth = col.count(";") + 1
        child_sum = None
        for child, _ in below:
            parts = child.split(";")
            # Rows strictly between parent and child that the matrix actually
            # has. Where any of them is non-zero in a sample, this descendant is
            # not the nearest populated one there and must not be counted.
            between = [
                ancestor
                for ancestor in (";".join(parts[:k]) for k in range(depth + 1, len(parts)))
                if ancestor in present
            ]
            contribution = values[child]
            if between:
                contribution = contribution.where(
                    (values[between] == 0).all(axis=1), 0.0)
            child_sum = contribution if child_sum is None else child_sum + contribution

        gap = (values[col] - child_sum).abs()
        tolerance = (child_sum.abs() * rtol).clip(lower=1e-12)
        mask = (gap <= tolerance) & (child_sum > 0)
        if bool(mask.any()):
            masks[col] = mask
    return masks


#: Below this share of parent/child cells with the parent covering its
#: children, data is not nested and nothing in it is a restatement. Measured:
#: every sample of a MetaPhlAn 4 export scores 100%; seven MGnify v4.1/v5.0 SSU
#: tables and a v6 study summary score 40-52%.
NESTED_MIN = 0.9

#: A sample is judged on its own only with at least this many informative
#: cells. Below it, chance decides: 27 of 144 MGnify infant-gut samples with
#: fewer than 5 cells scored >= 90%, and none of 3,600+ samples with 10 or more.
NESTED_MIN_CELLS = 10


def _nesting(matrix, rtol: float = 0.01):
    """``(table share, per-sample verdict)``: is this data nested?

    A cell is a (parent, sample) pair where the parent and its nearest children
    both hold reads; it is *covered* when the parent is at least the children's
    sum. A nested export (MetaPhlAn) gives every rank a row holding everything
    beneath it, so every cell is covered. An export that counts each read once,
    at the depth it was assigned (MGnify), has no relation between a parent's
    count and its children's, and a parent equal to its children there is
    coincidence -- zeroing it deletes real reads. A parent of 0 says nothing
    either way: nested exporters leave middle ranks empty too.

    Each sample with :data:`NESTED_MIN_CELLS` cells is judged on its own, so a
    matrix merged from a nested and a flat export is handled per sample; a
    sample with fewer takes the table's verdict. The table share is None when
    no parent has a child holding reads, as in a QIIME table collapsed to one
    level, where nothing can be restated anyway.
    """
    import pandas as pd

    values = matrix.astype(float)
    covered = pd.Series(0, index=values.index)
    cells = pd.Series(0, index=values.index)
    for parent, below in _children_by_parent([str(c) for c in values.columns]).items():
        nearest = min(depth for _, depth in below)
        children = values[[c for c, depth in below if depth == nearest]].sum(axis=1)
        held = (children > 0) & (values[parent] > 0)
        cells += held
        covered += held & (values[parent] >= children * (1 - rtol))
    total = int(cells.sum())
    table = float(covered.sum()) / total if total else None
    table_nested = table is None or table >= NESTED_MIN
    own = covered / cells.where(cells > 0)
    verdict = (own >= NESTED_MIN).where(cells >= NESTED_MIN_CELLS, table_nested)
    return table, verdict.astype(bool)


@dataclass
class Consolidation:
    """What consolidating a matrix did to it."""

    #: Rows dropped because their reads are restated by their own children.
    restated: list[str] = field(default_factory=list)
    #: Share of a sample's total those rows carried, worst sample — the size of
    #: the double-count that was removed.
    restated_share: float = 0.0
    #: ``original -> re-spelled``, where a dialect fix changed what the
    #: tokenizer reads.
    respelled: dict[str, str] = field(default_factory=dict)
    #: ``kept label -> labels summed into it``, for spellings of one lineage.
    merged: dict[str, list[str]] = field(default_factory=dict)
    #: ``lineage -> rows summed into it`` once ranks this package does not
    #: model were dropped: several SGBs (``t__``) of one species, or a row
    #: under an NCBI kingdom and its domain-level parent that held reads of its
    #: own. Not a spelling difference, so not reported under :attr:`merged`.
    folded: dict[str, list[str]] = field(default_factory=dict)
    #: Labels carrying no rank prefix this package reads. Left exactly as they
    #: are: they tokenise as unknown, and guessing at them would be worse.
    unreadable: list[str] = field(default_factory=list)
    #: Inner nodes that are NOT restatements — a parent whose value is unrelated
    #: to the level below holds reads assigned only that far, which is complete
    #: data rather than a double-count. Recorded so a reader can see the
    #: distinction was tested rather than missed.
    left_alone: list[str] = field(default_factory=list)
    #: ``label -> samples where it restated``, for rows zeroed in some samples
    #: and kept with their own reads in others. A row that is zero where it was
    #: not restating (the taxon is absent there) is not partial.
    partially_restated: dict[str, list[str]] = field(default_factory=dict)
    #: Share of parent/child cells where the parent covers its children (see
    #: :func:`_nesting`); None when no parent has a child holding reads.
    nesting: float | None = None
    #: Samples judged not nested -- each row holds its own reads -- where no
    #: cell was treated as restated.
    not_nested: list[str] = field(default_factory=list)


    @property
    def changed(self) -> bool:
        return bool(self.restated or self.respelled or self.merged or self.folded)

    def summary(self) -> str:
        if not (self.changed or self.unreadable or self.left_alone
                or self.not_nested):
            return "nothing to consolidate"
        lines: list[str] = []
        if self.not_nested:
            lines.append(
                f"{len(self.not_nested)} sample(s) are not nested: a parent covers "
                f"its children in only {self.nesting:.0%} of cases across the "
                "table, so each row holds its own reads and none was treated as "
                "restated there"
            )
        if self.restated:
            lines.append(
                f"dropped {len(self.restated)} restated row(s) carrying up to "
                f"{self.restated_share:.1%} of a sample — their reads are counted "
                "again by their own children"
            )
            lines += [f"  {label}" for label in self.restated[:6]]
        if self.respelled:
            lines.append(
                f"re-spelled {len(self.respelled)} label(s) into this package's "
                "rank prefixes"
            )
            lines += [f"  {before} -> {after}"
                      for before, after in list(self.respelled.items())[:6]]
        if self.merged:
            n = sum(len(v) for v in self.merged.values())
            lines.append(f"summed {n} label(s) onto {len(self.merged)} lineage(s) "
                         "they spell differently")
        if self.folded:
            n = sum(len(v) for v in self.folded.values())
            lines.append(f"summed {n} row(s) into the {len(self.folded)} lineage(s) "
                         "they belong to, after dropping ranks no rank here models "
                         "(strains, NCBI kingdoms)")
        if self.partially_restated:
            n = len(self.partially_restated)
            lines.append(
                f"{n} of those restate in only some samples; zeroed there and left "
                "untouched elsewhere, because the other samples hold reads "
                "assigned only that far"
            )
            lines += [f"  {label} in {', '.join(ids[:4])}"
                      for label, ids in list(self.partially_restated.items())[:4]]
        if self.left_alone:
            lines.append(
                f"kept {len(self.left_alone)} inner node(s): not the sum of the "
                "level below them, so they hold reads assigned only that far"
            )
        if self.unreadable:
            lines.append(
                f"left {len(self.unreadable)} label(s) alone: no rank prefix this "
                "package reads, so they tokenise as unknown"
            )
            lines += [f"  {label}" for label in self.unreadable[:6]]
        return "\n  ".join(lines)


def consolidate(matrix, *, drop_restated: bool = True, respell: bool = True):
    """Collapse a matrix onto one row per lineage. Returns ``(matrix, what)``.

    The order of the steps is load-bearing, so it is spelled out:

    1. Re-spell dialects, **keeping** ``t__`` segments. Dropping them first makes
       a strain label identical to its species label, which hides the
       restatement between them and then sums the two as "spellings of one
       lineage" — a 3x error on a MetaPhlAn 4 export, which writes ``t__`` rows
       by default.
    2. Sum labels that are genuinely the same lineage written differently, so a
       parent is compared once against its children rather than once per
       spelling. Detecting first left a split parent matching neither child sum,
       which made the function non-idempotent.
    3. Decide which samples are nested at all (:func:`_nesting`). Where not --
       an export that counts each read once, at its assigned depth -- skip
       steps 3-4: a parent equal to its children there is coincidence.
       Elsewhere find restatement **per sample**, not per column.
    4. Zero only the cells that restate. A column is removed only if it is zero
       everywhere.
    5. Drop ``t__`` and NCBI kingdoms from what remains, and sum any duplicates
       that creates. Both are held until now for the same reason as step 1.

    Restatement is a property of a cell: the same column can restate in one
    sample and hold reads assigned only that far in another, and no column-level
    threshold distinguishes them. See :func:`_restatement_mask`.
    """
    labels = [str(c) for c in matrix.columns]
    work = matrix.astype(float)

    # 1. re-spell, keeping strain segments for now
    respelled: dict[str, str] = {}
    if respell:
        full = {label: normalise_taxonomy(label, keep_unmodelled=True)[0]
                for label in labels}
        for label in labels:
            if _readable_segments(full[label]) != _readable_segments(label):
                # Reported in the form the caller will end up with.
                respelled[label] = normalise_taxonomy(label)[0]
        work = work.rename(columns=lambda c: full[str(c)])

    # 2. sum true duplicates before comparing parents with children
    merged: dict[str, list[str]] = {}
    if respell and work.columns.duplicated().any():
        groups: dict[str, list[str]] = {}
        for original, token in zip(labels, [str(c) for c in work.columns]):
            groups.setdefault(token, []).append(original)
        merged = {k: v for k, v in groups.items() if len(v) > 1}
        work = work.T.groupby(level=0).sum().T

    # 3 + 4. zero the restating cells only -- in a nested table. One that
    # counts each read once has no restatements, only coincidences.
    restated: list[str] = []
    partially_restated: dict[str, list[str]] = {}
    share = 0.0
    nesting, nested = _nesting(work)
    not_nested = [str(i) for i in nested.index[~nested]] if drop_restated else []
    if drop_restated:
        masks = {}
        for col, mask in _restatement_mask(work).items():
            mask = mask & nested
            if bool(mask.any()):
                masks[col] = mask
        if masks:
            totals = work.sum(axis=1)
            removed = sum((work[col].where(mask, 0.0) for col, mask in masks.items()),
                          start=work.iloc[:, 0] * 0.0)
            ratios = [r / t for r, t in zip(removed, totals) if t > 0]
            share = max(ratios) if ratios else 0.0
        work = work.copy()
        for col, mask in masks.items():
            restated.append(col)
            # Partial only where the row keeps reads of its own somewhere; a
            # zero cell is an absent taxon, not an inconsistency.
            kept_elsewhere = (work[col] > 0) & ~mask
            work.loc[mask, col] = 0.0
            if bool(kept_elsewhere.any()):
                partially_restated[col] = [str(i) for i in mask.index[mask]]
        # 5a. a column zeroed in every sample carries nothing
        empty = [c for c in restated if not bool((work[c] != 0).any())]
        if empty:
            work = work.drop(columns=empty)

    # 5b. strain segments go now, and any duplicate they were hiding is summed
    folded: dict[str, list[str]] = {}
    if respell:
        before = [str(c) for c in work.columns]
        work = work.rename(columns=lambda c: normalise_taxonomy(str(c))[0])
        if work.columns.duplicated().any():
            groups = {}
            for original, token in zip(before, [str(c) for c in work.columns]):
                groups.setdefault(token, []).append(original)
            folded = {token: originals for token, originals in groups.items()
                      if len(originals) > 1}
            work = work.T.groupby(level=0).sum().T

    unreadable = [
        label for label in labels
        if not _has_known_rank(normalise_taxonomy(label)[0])
    ]
    # Compared on the form detection used, so a '|' label whose ';' form was
    # restated is not also reported as kept.
    key = (lambda c: full[c]) if respell else (lambda c: c)
    gone = set(restated)
    has_children = _children_by_parent(sorted({key(c) for c in labels if key(c)}))
    left_alone = [c for c in labels if key(c) in has_children and key(c) not in gone]
    return work, Consolidation(
        restated=restated, restated_share=share, respelled=respelled,
        merged=merged, folded=folded, unreadable=unreadable,
        left_alone=left_alone, partially_restated=partially_restated,
        nesting=nesting, not_nested=not_nested,
    )


# ── renames ───────────────────────────────────────────────────────────────────

_RENAMES: dict | None = None


def renames() -> dict:
    """The shipped rename table: ``{rank: {old_name_lower: current_name}}``.

    Derived from NCBI Taxonomy (public domain) by
    ``scripts/build_taxon_renames.py`` and shipped in the wheel, so nothing is
    fetched at run time. Keyed by rank because a name can belong to two of them:
    ``Actinobacteria`` is both the old phylum and a class, and a table keyed on
    the name alone resolves ``p__Actinobacteria`` to the class.
    """
    global _RENAMES
    if _RENAMES is None:
        import gzip
        import json
        from pathlib import Path

        path = Path(__file__).with_name("data") / "taxon_renames.json.gz"
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                _RENAMES = json.load(fh)["renames"]
        else:
            # Returning {} quietly would make translate() a no-op and
            # audit_coverage report less coverage, with no way to see why --
            # exactly the kind of silent failure this module exists to remove.
            import warnings

            warnings.warn(
                f"No rename table at {path}. Names will not be translated and "
                "coverage will be understated. In a source tree, build it with "
                "`python scripts/build_taxon_renames.py --taxdump taxdump.tar.gz`; "
                "in an installed copy this means the wheel was built without its "
                "package data.",
                stacklevel=2,
            )
            _RENAMES = {}
    return _RENAMES


_REVERSE: dict | None = None


def _reverse_renames() -> dict:
    """``{rank: {current_name_lower: [old_name, ...]}}``.

    Needed because the direction of translation depends on the vocabulary, not
    on what is current. A checkpoint trained before a rename answers only to the
    *old* name, so a profile labelled by a newer classifier has to be translated
    backwards into it. See :func:`translate`.
    """
    global _REVERSE
    if _REVERSE is None:
        out: dict[str, dict[str, list[str]]] = {}
        for rank, mapping in renames().items():
            back: dict[str, list[str]] = {}
            for old, current in mapping.items():
                back.setdefault(current.lower(), []).append(old)
            out[rank] = back
        _REVERSE = out
    return _REVERSE


def _respell_segment(segment: str, name: str) -> str:
    return f"{segment[:3]}{name}"


def translate(
    label: str,
    vocab,
    *,
    rank: str = "genus",
    fallback_to_higher_rank: bool = True,
) -> tuple[str, str]:
    """Find the token in *vocab* that stands for *label*, and say how.

    Returns ``(token, how)`` with *how* one of ``exact``, ``respelled`` (spaces
    and underscores), ``renamed``, ``renamed_back`` or ``""`` when nothing
    matches. ``exact`` means after :func:`normalise_taxonomy`, so a label can be
    ``exact`` here and still read as unknown by the tokenizer as given; that is
    what :func:`translate_matrix` rewrites.

    The direction is the point. A vocabulary is fixed when the model is trained,
    so it is the target language and may well be out of date: if the corpus said
    ``p__Firmicutes``, then ``p__Firmicutes`` is the right token for a user who
    typed ``p__Bacillota``, however superseded that spelling is. So the label is
    tried as given, then renamed forward, then renamed *backwards* -- whichever
    the vocabulary actually holds.

    Renames only. A split genus is not translated: ``Lactobacillus`` became
    twenty-five genera and nothing in the name says which, so NCBI keeps it as a
    valid genus and this finds no rename for it. That is the correct answer
    rather than a gap.
    """
    text, _ = normalise_taxonomy(label)
    token = extract_taxon_label(text, rank, fallback_to_higher_rank)
    if token is None:
        return "", ""
    if token in vocab:
        return token, "exact"

    prefix, name = token[:3], token[3:]
    # Spelling only: SILVA writes "Candidatus Soleaferrea" where the vocabulary
    # holds "Candidatus_Soleaferrea". Tried before renames, which change names.
    for variant in (name.replace(" ", "_"), name.replace("_", " ")):
        if variant != name and prefix + variant in vocab:
            return prefix + variant, "respelled"
    at_rank = PREFIX_TO_RANK.get(prefix, rank)
    # GTDB writes a species as Genus_species; the table is keyed on spaces. The
    # separator the vocabulary uses is preserved in whatever is returned.
    lookup = name.replace("_", " ").lower() if at_rank == "species" else name.lower()

    forward = renames().get(at_rank, {}).get(lookup)
    def present(spellings):
        """Every candidate the vocabulary actually holds, deduplicated."""
        found = []
        for spelling in spellings:
            candidate = _respell_segment(token, spelling)
            if candidate in vocab and candidate not in found:
                found.append(candidate)
        return found

    hits = present((forward, forward.replace(" ", "_"))) if forward else []
    how = "renamed"
    if not hits:
        # From the taxon's current name, not only the label's own: SILVA 138's
        # p__Actinobacteriota and the vocabulary's p__Actinobacteria are both
        # superseded names of Actinomycetota, and neither renames to the other.
        # The table maps every old name straight to the current one, so one step
        # forward and one back is the longest chain there is.
        reverse = _reverse_renames().get(at_rank, {})
        back = list(reverse.get(lookup, []))
        if forward:
            back += [old for old in reverse.get(forward.lower(), []) if old != lookup]
        hits = present([sp for old in back for sp in
                        (old.capitalize(), old, old.capitalize().replace(" ", "_"),
                         old.replace(" ", "_"))])
        how = "renamed_back"
    if not hits:
        return "", ""
    if len(hits) > 1:
        # The vocabulary holds more than one spelling of this taxon -- 91 such
        # taxa in the published 170m vocabulary, because the corpus spans
        # several pipeline versions. Nothing here can tell which embedding saw
        # more of the organism's reads, so the choice is made alphabetically to
        # be reproducible and reported as forced rather than presented as
        # settled. No abundance is lost either way; the risk is attributing it
        # to whichever of two embeddings is the weaker.
        return min(hits), how + "_ambiguous"
    return hits[0], how


def vocab_collisions(vocab, *, ranks=None) -> dict[str, list[str]]:
    """Tokens in *vocab* that are two spellings of one taxon.

    ``{current spelling: [every spelling present]}``. A corpus assembled across
    pipeline versions contains both vintages of a renamed taxon — 91 taxa
    across 199 tokens in the published ``Waypoint-170m`` vocabulary, e.g.
    ``c__Fusobacteria`` beside ``c__Fusobacteriia``.

    This costs no abundance: both spellings are real tokens and a profile using
    either reaches one. What it costs is on the model's side and was paid at
    training time — each embedding saw part of that organism's reads, and no
    inference-time layer can merge what the weights learned apart. For this
    layer the consequence is narrower: a label that has to be *renamed* to
    reach the vocabulary could reach either, so :func:`translate` marks that
    choice ``_ambiguous``.
    """
    allowed = set(ranks) if ranks else set(TAXON_RANK_PREFIXES)
    table = renames()
    groups: dict[str, list[str]] = {}
    for token in vocab:
        rank = PREFIX_TO_RANK.get(token[:3])
        if rank is None or rank not in allowed:
            continue
        current = table.get(rank, {}).get(token[3:].lower())
        if not current:
            continue
        other = _respell_segment(token, current)
        if other in vocab:
            groups.setdefault(other, []).append(token)
    return {k: sorted({k, *v}) for k, v in groups.items()}


def _reads(label: str, vocab, rank: str, fallback_to_higher_rank: bool) -> str | None:
    """The token the tokenizer reads from *label* as given, or None for unknown.

    Mirrors ``TaxonomicTokenizer._convert_token_to_id``: a label that is itself
    a token is read as one; otherwise the rank segment is extracted and looked
    up. Coverage is measured with this, never with :func:`translate`'s *how*,
    because ``exact`` there means exact *after* normalising.
    """
    label = str(label).strip()
    if label in vocab:
        return label
    segment = extract_taxon_label(label, rank, fallback_to_higher_rank)
    return segment if segment in vocab else None


def _emit(label: str, token: str, rank: str, fallback_to_higher_rank: bool) -> str | None:
    """*label* rewritten so the tokenizer reads *token*, keeping its lineage.

    The normalised label with the segment at *token*'s rank replaced, or None
    if the result would not read as *token*. Never a bare token: two lineages
    that reach one token must stay two lineages (see :func:`translate_matrix`).
    """
    segments = [seg for seg in normalise_taxonomy(label)[0].split(";") if seg]
    for i in range(len(segments) - 1, -1, -1):
        if segments[i][:3] == token[:3]:
            segments[i] = token
            break
    else:
        return None
    out = ";".join(segments)
    return out if extract_taxon_label(out, rank, fallback_to_higher_rank) == token else None


def _same_lineage(a: str, b: str) -> bool:
    """Whether *a* and *b* name one lineage: the same deepest rank and name,
    and no rank where both hold a segment and the segments differ."""
    sa = _readable_segments(normalise_taxonomy(a)[0])
    sb = _readable_segments(normalise_taxonomy(b)[0])
    if not sa or not sb or sa[-1] != sb[-1]:
        return False
    by_rank = {seg[:3]: seg for seg in sb}
    return all(by_rank.get(seg[:3], seg) == seg for seg in sa)


def _merge_targets(rewritten: dict[str, str], readable: list[str]) -> dict[str, str]:
    """``label -> column it ends up in``, for labels rewritten by translation.

    A rewritten label joins another column only when the two are one lineage:
    identical after the rewrite, or exactly one *readable* column matches it at
    the same deepest rank with no conflicting rank. Anything less certain stays
    its own column -- a genus-only alias must not swallow the species rows under
    that genus, and two lineages that share a token are two observations of it.
    """
    out: dict[str, str] = {}
    for label, emitted in rewritten.items():
        if emitted in readable:
            out[label] = emitted
            continue
        matches = [other for other in readable if _same_lineage(emitted, other)]
        out[label] = matches[0] if len(matches) == 1 else emitted
    return out


def translate_matrix(matrix, vocab, *, rank: str = "genus",
                     fallback_to_higher_rank: bool = True):
    """Rewrite a matrix's labels so the tokenizer reads the spellings *vocab* holds.

    :func:`audit_coverage` reports what translating would reach, but nothing in
    the model path applies it: the tokenizer does an exact lookup and knows
    nothing about renames. This is how you make the model actually see the
    difference, before :func:`~waypoint_bio.abundance_matrix.matrix_to_waypoint_df`.

    A label the tokenizer already reads is left exactly as it is. Any other
    label that :func:`translate` resolves is rewritten -- including one that is
    ``exact`` only after normalising, such as ``...;f__Lachnospiraceae;g__``,
    whose empty genus reads as unknown as given. The rewrite keeps the lineage
    and replaces one segment; it never collapses a label to a bare token.

    Two columns are summed only when they are one lineage: identical after the
    rewrite, or a rewritten label that matches exactly one other column at the
    same deepest rank with no conflicting rank (``p__Bacillota`` beside
    ``k__Bacteria;p__Firmicutes``). Distinct lineages that merely reach the same
    token stay separate, as they did in training, where repeated tokens are
    scored one by one.

    Returns ``(matrix, {original: token})`` for the labels that changed.
    """
    labels = [str(c) for c in matrix.columns]
    changed: dict[str, str] = {}
    rewritten: dict[str, str] = {}
    for label in labels:
        if _reads(label, vocab, rank, fallback_to_higher_rank) is not None:
            continue
        token, _how = translate(label, vocab, rank=rank,
                                fallback_to_higher_rank=fallback_to_higher_rank)
        if not token:
            continue
        out = _emit(label, token, rank, fallback_to_higher_rank)
        if out is not None and out != label:
            rewritten[label] = out
            changed[label] = token
    if not rewritten:
        return matrix, {}

    readable = [label for label in labels if label not in rewritten
                and _reads(label, vocab, rank, fallback_to_higher_rank) is not None]
    final = {label: label for label in labels}
    final.update(_merge_targets(rewritten, readable))
    out = matrix.rename(columns=lambda c: final[str(c)])
    if out.columns.duplicated().any():
        out = out.T.groupby(level=0, sort=False).sum().T
    return out, changed


@dataclass
class CoverageReport:
    """How much of a profile the model's vocabulary can actually address."""

    rank: str = ""
    #: Share reaching a token *after* translating. Named at length because the
    #: short name invited code to read it as what the model receives, which it
    #: is not: the tokenizer does an exact lookup and applies no renames, so
    #: this figure only materialises if :func:`translate_matrix` is applied
    #: first. What the model receives as given is :attr:`exact`.
    addressable_after_translation: float = 0.0
    #: Share the model reaches today, with no translation. This is the number to
    #: quote when describing what a checkpoint sees.
    exact: float = 0.0
    rescued: dict[str, str] = field(default_factory=dict)     # label -> token
    rescued_share: float = 0.0      # share the rename table recovered
    #: ``label -> token`` where the vocabulary held more than one spelling of
    #: the taxon and the choice was forced. No abundance is lost; it may have
    #: been attributed to the weaker of two embeddings. See
    #: :func:`vocab_collisions`.
    ambiguous: dict[str, str] = field(default_factory=dict)
    ambiguous_share: float = 0.0
    unknown: dict[str, float] = field(default_factory=dict)   # label -> share
    n_labels: int = 0
    n_reached: int = 0

    def summary(self) -> str:
        header = (f"at {self.rank}: the model reaches {self.exact:.1%} of abundance "
                  f"as given; {self.addressable_after_translation:.1%} after translating "
                  f"({self.n_reached} of {self.n_labels} labels)")
        lines = [header]
        if self.rescued_share:
            note = ("  the difference needs translate_matrix(); the tokenizer "
                    "does an exact lookup and applies no renames itself")
            lines.append(note)
        if self.rescued:
            lines.append(
                f"  renames recovered {self.rescued_share:.1%} of abundance "
                f"({len(self.rescued)} label(s)) that an exact lookup misses:"
            )
            lines += [f"    {given} -> {token}"
                      for given, token in list(self.rescued.items())[:8]]
        if self.ambiguous:
            lines.append(
                f"  {self.ambiguous_share:.1%} of abundance reached a taxon the "
                f"vocabulary spells more than one way ({len(self.ambiguous)} "
                "label(s)); chosen alphabetically, so it may have gone to the "
                "weaker of two embeddings. See vocab_collisions()."
            )
        if self.unknown:
            lines.append("  not in this model's vocabulary:")
            worst = sorted(self.unknown.items(), key=lambda kv: -kv[1])
            lines += [f"    {share:7.2%}  {label}" for label, share in worst[:12]]
            lines.append(
                "  These tokenise as unknown even after renames. Split genera "
                "(Lactobacillus, Ruminococcus) are not renames and cannot be "
                "translated; placeholders and clade codes never will be."
            )
        return "\n".join(lines)


def audit_coverage(
    matrix,
    tokenizer,
    *,
    rank: str = "genus",
    fallback_to_higher_rank: bool = True,
) -> CoverageReport:
    """Measure what share of *matrix* reaches a real token in *tokenizer*.

    This is the number worth knowing before fine-tuning or embedding somebody
    else's data: a profile can be perfectly well-formed and still be mostly
    unknown to a given checkpoint, because a vocabulary is fixed at training
    time and names move.

    Weighted by abundance rather than by label count, since one abundant genus
    missing matters more than a hundred rare ones.
    """
    if rank not in TAXON_RANK_PREFIXES:
        raise ValueError(f"rank must be one of {list(TAXON_RANK_PREFIXES)}, got {rank!r}")

    vocab = tokenizer.get_vocab()
    totals = matrix.astype(float).sum(axis=0)
    grand = float(totals.sum()) or 1.0

    addressable_after_translation = exact_share = rescued_share = ambiguous_share = 0.0
    rescued: dict[str, str] = {}
    ambiguous: dict[str, str] = {}
    unknown: dict[str, float] = {}
    n_ok = 0
    for label, weight in totals.items():
        share = float(weight) / grand
        if _reads(str(label), vocab, rank, fallback_to_higher_rank) is not None:
            addressable_after_translation += share
            exact_share += share
            n_ok += 1
            continue
        token, how = translate(
            str(label), vocab, rank=rank,
            fallback_to_higher_rank=fallback_to_higher_rank,
        )
        # Counted only if the label translate_matrix would emit actually reads
        # as that token: what the model receives, not what translate claims.
        emitted = _emit(str(label), token, rank, fallback_to_higher_rank) if token else None
        if emitted is None or _reads(emitted, vocab, rank, fallback_to_higher_rank) != token:
            if share > 0:
                unknown[str(label)] = share
            continue
        addressable_after_translation += share
        n_ok += 1
        rescued_share += share
        rescued[str(label)] = token
        if how.endswith("_ambiguous"):
            ambiguous[str(label)] = token
            ambiguous_share += share

    return CoverageReport(
        rank=rank, addressable_after_translation=addressable_after_translation, exact=exact_share,
        rescued=rescued, rescued_share=rescued_share, unknown=unknown,
        ambiguous=ambiguous, ambiguous_share=ambiguous_share,
        n_labels=len(totals), n_reached=n_ok,
    )
