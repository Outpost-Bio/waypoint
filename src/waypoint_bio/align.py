"""
Align an abundance table to a checkpoint's vocabulary, before any analysis.

A Waypoint model reads one token per taxon from a vocabulary fixed when it was
trained. Whatever in a profile does not reach a token is read as unknown and
tells the model nothing, so the first question about somebody's own data is how
much of it the chosen checkpoint can read at all. This module answers that, then
recovers what it can, from the most specific match down:

==================  ==========================================================
``exact``           the tokenizer reads the label as given (never changed)
``respelled``       a dialect or spelling difference: MetaPhlAn ``|``, SILVA
                    ``D_n__``, ``d__``/``sk__``, NCBI kingdoms, empty segments,
                    spaces versus underscores
``renamed``         an NCBI rename, in whichever direction the vocabulary needs
``family_fallback`` opt-in: the nearest ancestor the vocabulary holds, no higher
                    than family by default. Lower resolution, so it is reported
                    apart and applied only when asked for
``unmatched``       nothing reaches a token
==================  ==========================================================

Every share is measured by reading the emitted labels the way the tokenizer
does, so the report is what the model receives. Labels at a rank the corpus
never produced cannot be recovered by any respelling; the report says how much
of each sample that is, and the user decides whether it is enough.

    waypoint align --input my_table.tsv \\
        --checkpoint outpost-bio/Waypoint-170m@eb7d871 \\
        --output my_table.aligned.parquet

Python callers pass a vocabulary directly, so nothing here needs transformers:

    from waypoint_bio.align import align_table
    result = align_table(matrix, tokenizer.get_vocab())
    print(result.summary())
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from waypoint_bio._ranks import PREFIX_TO_RANK, RANK_TO_IDX
from waypoint_bio.inputs import (
    Consolidation,
    _emit,
    _merge_targets,
    _reads,
    consolidate,
    normalise_taxonomy,
    translate,
)

__all__ = ["Alignment", "align_table"]

TIERS = ("exact", "respelled", "renamed", "family_fallback", "unmatched")

#: Organelle reads are a policy question, not a spelling one: map them, drop
#: them, or leave them. Until that is decided they are left alone, and the
#: fallback must not decide it for them -- unrestricted, it sends a SILVA 132
#: pond profile's plastid reads to p__Cyanobacteria (24% of a mean sample).
_ORGANELLE = re.compile(r"chloroplast|mitochondri", re.IGNORECASE)


def _fallback(label: str, vocab, rank: str, fallback_to_higher_rank: bool,
              cap: str) -> tuple[str, str] | None:
    """``(emitted label, token)`` for the nearest ancestor of *label* that reads
    as a token, at *cap* or below; None if there is none."""
    segments = [seg for seg in normalise_taxonomy(label)[0].split(";") if seg]
    for cut in range(len(segments) - 1, 0, -1):
        at = PREFIX_TO_RANK.get(segments[cut - 1][:3])
        if at is None:
            continue
        if RANK_TO_IDX[at] > RANK_TO_IDX[cap]:
            return None
        ancestor = ";".join(segments[:cut])
        token = _reads(ancestor, vocab, rank, fallback_to_higher_rank)
        if token:
            return ancestor, token
        token, _how = translate(ancestor, vocab, rank=rank,
                                fallback_to_higher_rank=fallback_to_higher_rank)
        emitted = _emit(ancestor, token, rank, fallback_to_higher_rank) if token else None
        if emitted and _reads(emitted, vocab, rank, fallback_to_higher_rank) == token:
            return emitted, token
    return None


def _shares(matrix: pd.DataFrame, reached: pd.Series) -> pd.Series:
    """Per sample, the share of abundance in columns where *reached* is true."""
    totals = matrix.sum(axis=1)
    hit = matrix.loc[:, reached.reindex(matrix.columns, fill_value=False).to_numpy()]
    return (hit.sum(axis=1) / totals).where(totals > 0)


@dataclass
class Alignment:
    """An aligned table and what aligning it did, per label and per sample."""

    #: The matrix after consolidation and merging, keyed by its own labels.
    matrix: pd.DataFrame
    #: ``column -> label written to the output``.
    emitted: dict[str, str]
    #: ``column -> tier`` (see :data:`TIERS`).
    how: dict[str, str]
    #: ``column -> token the model reads`` (None where unmatched).
    token: dict[str, str | None]
    #: ``column -> (label, token)`` a family-level fallback would give, whether
    #: or not it was applied.
    fallback: dict[str, tuple[str, str]] = field(default_factory=dict)
    #: Per-sample coverage of the input as given, before anything ran.
    as_given: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    #: Per-sample coverage after consolidation alone.
    consolidated: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    #: The same two, pooled over all samples.
    as_given_pooled: float = 0.0
    consolidated_pooled: float = 0.0
    consolidation: Consolidation | None = None
    #: Reads per sample after consolidation, when the input holds read counts;
    #: None for relative abundances, where depth is unknown. Not seen by the
    #: model, which takes relative abundances, but it says how much a sample's
    #: coverage figure rests on.
    depth: pd.Series | None = None
    #: Samples under this many reads are counted as shallow in the report.
    shallow: int = 1000
    organelles: list[str] = field(default_factory=list)
    family_fallback_applied: bool = False
    cap: str = "family"
    checkpoint: str = ""

    # ── coverage ────────────────────────────────────────────────────────────
    def _coverage(self, tiers) -> pd.Series:
        reached = pd.Series({c: self.how[c] in tiers for c in self.matrix.columns})
        return _shares(self.matrix, reached)

    def _available(self) -> pd.Series:
        reached = pd.Series({c: self.how[c] != "unmatched" or c in self.fallback
                             for c in self.matrix.columns})
        return _shares(self.matrix, reached)

    def _pooled(self, tiers) -> float:
        cols = [c for c in self.matrix.columns if self.how[c] in tiers]
        total = float(self.matrix.to_numpy().sum())
        return float(self.matrix[cols].to_numpy().sum()) / total if total else 0.0

    def per_sample(self) -> pd.DataFrame:
        """Coverage per sample at each stage. Empty samples are NaN."""
        reached = [t for t in TIERS if t != "unmatched"]
        out = pd.DataFrame({
            **({"reads": self.depth} if self.depth is not None else {}),
            "as_given": self.as_given,
            "after_consolidation": self.consolidated,
            "applied": self._coverage(reached),
            "with_family_fallback": self._available(),
        })
        out.index.name = "sample_id"
        return out

    def per_label(self) -> pd.DataFrame:
        """One row per column: what was emitted, how, and its share."""
        totals = self.matrix.sum(axis=1)
        nonempty = totals > 0
        share = self.matrix[nonempty].div(totals[nonempty], axis=0).mean()
        grand = float(self.matrix.to_numpy().sum()) or 1.0
        rows = []
        for c in self.matrix.columns:
            token = self.token.get(c)
            rows.append({
                "label": c,
                "emitted": self.emitted[c],
                "token": token or "",
                "how": self.how[c],
                "rank": PREFIX_TO_RANK.get(token[:3], "") if token else "",
                "mean_sample_share": float(share.get(c, 0.0)),
                "pooled_share": float(self.matrix[c].sum()) / grand,
                "family_fallback_token": self.fallback.get(c, ("", ""))[1],
                "organelle": c in self.organelles,
            })
        return pd.DataFrame(rows).sort_values("mean_sample_share", ascending=False)

    # ── output ──────────────────────────────────────────────────────────────
    def to_waypoint_df(self) -> pd.DataFrame:
        """``Taxa`` / ``Relative Abundances`` lists, one entry per column.

        Two columns that reach one token stay two entries, as they would have
        in training. Empty samples are kept as empty lists, so row counts match
        the input.
        """
        taxa, ras = [], []
        labels = [self.emitted[c] for c in self.matrix.columns]
        for _, row in self.matrix.iterrows():
            total = float(row.sum())
            keep = [(lab, v / total) for lab, v in zip(labels, row.to_numpy())
                    if total > 0 and v > 0]
            taxa.append([lab for lab, _ in keep])
            ras.append([float(v) for _, v in keep])
        out = pd.DataFrame({"Taxa": taxa, "Relative Abundances": ras},
                           index=self.matrix.index)
        out.index.name = self.matrix.index.name or "sample_id"
        return out

    def summary(self, top: int = 10) -> str:
        sample = self.per_sample()
        nonempty = sample["after_consolidation"].notna()
        n_empty = int((~nonempty).sum())
        reached_base = ("exact",)
        steps = [("respelled", "+ respelled (dialects, spelling)"),
                 ("renamed", "+ renamed (NCBI, incl. chained)")]
        if self.family_fallback_applied:
            steps.append(("family_fallback", f"+ fallback to {self.cap} or below"))

        def row(name, per, pooled):
            per = per.reindex(sample.index)[nonempty]
            low = f"{per.min():>10.1%}" if len(per) else ""
            return f"  {name:<36}{per.mean():>9.1%}{pooled:>9.1%}{low}"

        def delta(name, per, pooled):
            return f"  {name:<36}{per[nonempty].mean() * 100:>+8.1f}{pooled * 100:>+9.1f}"

        lines = [
            f"Coverage against {self.checkpoint or 'the given vocabulary'}"
            f"     samples: {len(sample)}"
            + (f" ({n_empty} empty, excluded)" if n_empty else ""),
            self._depth_line(),
            f"  {'':<36}{'mean':>9}{'pooled':>9}{'min':>10}",
            row("as given", self.as_given, self.as_given_pooled),
            row("after consolidation", self.consolidated, self.consolidated_pooled),
        ]
        tiers = list(reached_base)
        for tier, name in steps:
            tiers.append(tier)
            lines.append(delta(name, self._coverage((tier,)), self._pooled((tier,))))
        lines.append(row("= applied", self._coverage(tuple(tiers)),
                         self._pooled(tuple(tiers))))
        if not self.family_fallback_applied:
            extra = [c for c in self.matrix.columns
                     if self.how[c] == "unmatched" and c in self.fallback]
            per = _shares(self.matrix, pd.Series({c: c in extra for c in self.matrix.columns}))
            total = float(self.matrix.to_numpy().sum()) or 1.0
            pooled = float(self.matrix[extra].to_numpy().sum()) / total
            lines += ["  available, not applied:",
                      delta(f"  fallback to {self.cap} or below", per, pooled)
                      + "   (--family_fallback)"]
        if self.organelles:
            share = self.per_label().query("organelle")["mean_sample_share"].sum()
            lines.append(f"  organelle reads left as they are: {share:.1%} of a mean "
                         "sample (not sent to a fallback)")

        labels = self.per_label()
        missing = labels[labels["how"] == "unmatched"].head(top)
        if len(missing):
            lines.append("")
            lines.append("Top unmatched (share of a mean sample):")
            for _, r in missing.iterrows():
                hint = (f"  -> {r['family_fallback_token']} with --family_fallback"
                        if r["family_fallback_token"] else "")
                if r["organelle"]:
                    hint = "  (organelle)"
                lines.append(f"  {r['mean_sample_share']:7.2%}  {_short(r['label'])}{hint}")
        return "\n".join(lines)


    def _depth_line(self) -> str:
        if self.depth is None:
            return "  read depth unknown: the input holds relative abundances, not counts"
        d = self.depth[self.depth > 0]
        if not len(d):
            return "  read depth: every sample is empty"
        low = int((d < self.shallow).sum())
        line = (f"  read depth: min {d.min():,.0f}, median {d.median():,.0f}, "
                f"max {d.max():,.0f} reads")
        if low:
            line += (f"; {low} sample(s) ({low / len(d):.0%}) under {self.shallow:,} "
                     "reads, where coverage and composition rest on few reads")
        return line


def _short(label: str, n: int = 60) -> str:
    return label if len(label) <= n else "..." + label[-(n - 3):]


def align_table(
    matrix: pd.DataFrame,
    vocab,
    *,
    rank: str = "genus",
    fallback_to_higher_rank: bool = True,
    family_fallback: bool = False,
    cap: str = "family",
    consolidate_first: bool = True,
    checkpoint: str = "",
    shallow: int = 1000,
) -> Alignment:
    """Align *matrix* (samples x taxa) to *vocab* and report what it reaches.

    *vocab* is the checkpoint's vocabulary (``tokenizer.get_vocab()``), and
    *rank* / *fallback_to_higher_rank* must match the tokenizer's, since they
    decide which segment of a label it reads. Labels the tokenizer already reads
    are never changed. *family_fallback* applies the nearest-ancestor fallback,
    capped at *cap*; whether or not it is applied, its effect is reported.

    When *matrix* holds read counts (whole numbers), each sample's depth after
    consolidation is reported too, and samples under *shallow* reads are
    counted, since a coverage figure on a handful of reads means little.
    """
    if cap not in RANK_TO_IDX:
        raise ValueError(f"cap must be one of {list(RANK_TO_IDX)}, got {cap!r}")
    raw = matrix.astype(float)

    def coverage_as_is(m):
        reached = pd.Series({c: _reads(str(c), vocab, rank, fallback_to_higher_rank)
                             is not None for c in m.columns})
        total = float(m.to_numpy().sum())
        pooled = float(m.loc[:, reached.to_numpy()].to_numpy().sum()) / total if total else 0.0
        return _shares(m, reached), pooled

    as_given, as_given_pooled = coverage_as_is(raw)
    what = None
    work = raw
    if consolidate_first:
        work, what = consolidate(raw)
    work.columns = [str(c) for c in work.columns]
    consolidated, consolidated_pooled = coverage_as_is(work)
    values = raw.to_numpy()
    counts = bool(values.size) and bool((values % 1 == 0).all()) and float(values.max()) > 1
    depth = work.sum(axis=1) if counts else None

    how: dict[str, str] = {}
    token: dict[str, str | None] = {}
    emitted: dict[str, str] = {}
    fallback: dict[str, tuple[str, str]] = {}
    organelles: list[str] = []
    for c in work.columns:
        given = _reads(c, vocab, rank, fallback_to_higher_rank)
        if given is not None:
            how[c], token[c], emitted[c] = "exact", given, c
            continue
        tok, kind = translate(c, vocab, rank=rank,
                              fallback_to_higher_rank=fallback_to_higher_rank)
        out = _emit(c, tok, rank, fallback_to_higher_rank) if tok else None
        if out is not None and _reads(out, vocab, rank, fallback_to_higher_rank) == tok:
            how[c] = "respelled" if kind in ("exact", "respelled") else "renamed"
            token[c], emitted[c] = tok, out
            continue
        how[c], token[c], emitted[c] = "unmatched", None, c
        if _ORGANELLE.search(c):
            organelles.append(c)
            continue
        found = _fallback(c, vocab, rank, fallback_to_higher_rank, cap)
        if found:
            fallback[c] = found
            if family_fallback:
                how[c] = "family_fallback"
                emitted[c], token[c] = found

    # Spellings of one lineage become one column; nothing else is summed.
    rewritten = {c: emitted[c] for c in work.columns if how[c] in ("respelled", "renamed")}
    readable = [c for c in work.columns if how[c] == "exact"]
    target = {c: c for c in work.columns}
    target.update(_merge_targets(rewritten, readable))
    if any(target[c] != c for c in work.columns):
        work = work.T.groupby(by=[target[c] for c in work.columns], sort=False).sum().T
        # Columns that kept their name keep their own entry; a rewritten label
        # takes the name it was emitted or merged under.
        old = (how, token, emitted, fallback)
        how, token, emitted, fallback = {}, {}, {}, {}
        for c in target:
            if target[c] == c:
                how[c], token[c], emitted[c] = old[0][c], old[1][c], old[2][c]
                if c in old[3]:
                    fallback[c] = old[3][c]
        for c, t in target.items():
            if t != c and t not in how:
                how[t], token[t], emitted[t] = old[0][c], old[1][c], t

    return Alignment(
        matrix=work, emitted=emitted, how=how, token=token, fallback=fallback,
        as_given=as_given, consolidated=consolidated, consolidation=what,
        as_given_pooled=as_given_pooled, consolidated_pooled=consolidated_pooled,
        depth=depth, shallow=shallow,
        organelles=organelles, family_fallback_applied=family_fallback, cap=cap,
        checkpoint=checkpoint,
    )


# ── CLI ──────────────────────────────────────────────────────────────────────

def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True,
                        help="Abundance matrix (.csv / .tsv), as for prepare-dataset.")
    parser.add_argument("--checkpoint", required=True,
                        help="Checkpoint whose vocabulary to align to: a Hub ID with an "
                             "optional @revision (outpost-bio/Waypoint-170m@eb7d871), "
                             "or a local directory.")
    parser.add_argument("--output", default=None,
                        help="Aligned dataset (.parquet). Also writes <stem>.coverage.tsv "
                             "(per sample) and <stem>.labels.tsv (per label). Required "
                             "unless --report_only.")
    parser.add_argument("--orientation", default="auto",
                        choices=["auto", "samples_as_rows", "taxa_as_rows"],
                        help="Matrix layout; see prepare-dataset.")
    parser.add_argument("--family_fallback", action="store_true",
                        help="Send labels that reach no token to their nearest ancestor "
                             "the vocabulary holds (at --fallback_cap or below). Lower "
                             "resolution, so off by default; the report shows what it "
                             "would add either way.")
    parser.add_argument("--fallback_cap", default="family",
                        choices=["genus", "family", "order", "class", "phylum", "kingdom"],
                        help="Highest rank the fallback may reach (default: family).")
    parser.add_argument("--no_consolidate", action="store_true",
                        help="Skip consolidation (restated parent rows, dialects, strains).")
    parser.add_argument("--report_only", action="store_true",
                        help="Print the coverage report and write nothing.")


def _load_vocab(checkpoint: str):
    """``(vocab, rank, fallback_to_higher_rank, name)`` for a checkpoint spec."""
    from waypoint_bio.tokenizer import load_tokenizer

    path, revision = checkpoint, None
    if not Path(checkpoint).exists() and "@" in checkpoint:
        path, revision = checkpoint.rsplit("@", 1)
    tok = load_tokenizer(path, revision=revision)
    rank = getattr(tok, "_rank", None)
    if rank is None:
        raise SystemExit(f"{checkpoint}: this tokenizer reads whole labels, not ranks; "
                         "align needs a rank-based (genus) tokenizer.")
    return (tok.get_vocab(), rank, bool(getattr(tok, "_fallback_to_higher_rank", True)),
            checkpoint)


def run(args: argparse.Namespace) -> None:
    from waypoint_bio.abundance_matrix import load_abundance_matrix

    if not args.report_only and not args.output:
        raise SystemExit("--output is required unless --report_only is given")
    if args.output and Path(args.output).suffix.lower() != ".parquet":
        raise SystemExit("--output must be a .parquet file")

    matrix = load_abundance_matrix(Path(args.input), orientation=args.orientation)
    # Sample sheets often carry metadata beside the taxa. A column with no rank
    # separator at all is not a lineage; counting it would understate coverage.
    # "Unassigned;__;__" is kept: those are reads, and they count as unmatched.
    numeric = matrix.apply(pd.to_numeric, errors="coerce")
    dropped = [c for c in numeric.columns
               if numeric[c].isna().all() or ("__" not in str(c) and ";" not in str(c))]
    if dropped:
        print(f"Ignoring {len(dropped)} column(s) that are not taxa: "
              f"{', '.join(map(str, dropped[:6]))}{' ...' if len(dropped) > 6 else ''}")
    matrix = numeric.drop(columns=dropped).fillna(0.0)
    print(f"Loaded {matrix.shape[0]} samples x {matrix.shape[1]} taxa from {args.input}")

    vocab, rank, fallback_to_higher_rank, name = _load_vocab(args.checkpoint)
    result = align_table(
        matrix, vocab, rank=rank, fallback_to_higher_rank=fallback_to_higher_rank,
        family_fallback=args.family_fallback, cap=args.fallback_cap,
        consolidate_first=not args.no_consolidate, checkpoint=name,
    )
    if result.consolidation is not None:
        print(f"Consolidating taxonomy ...\n  {result.consolidation.summary()}")
    print()
    print(result.summary())
    if args.report_only:
        return

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_waypoint_df().to_parquet(out)
    stem = out.with_suffix("")
    result.per_sample().to_csv(f"{stem}.coverage.tsv", sep="\t", float_format="%.6f")
    result.per_label().to_csv(f"{stem}.labels.tsv", sep="\t", index=False,
                              float_format="%.6f")
    print(f"\nWrote {out}, {stem}.coverage.tsv and {stem}.labels.tsv")
