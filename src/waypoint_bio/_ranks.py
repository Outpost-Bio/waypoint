"""
The rank vocabulary, free of heavy dependencies.

Split out of :mod:`waypoint_bio.tokenizer` so that reading and checking an input
does not require ``transformers`` and, through it, torch. The tokenizer re-exports
every name here, so ``from waypoint_bio.tokenizer import TAXON_RANK_PREFIXES``
keeps working; import from this module when all you need is the rank scheme.
"""

from __future__ import annotations

from typing import Literal

__all__ = [
    "PREFIX_LEN",
    "PREFIX_TO_RANK",
    "RANK_TO_IDX",
    "TAXON_RANK_ORDER",
    "TAXON_RANK_PREFIXES",
    "TaxonRankType",
    "extract_taxon_label",
]

TaxonRankType = Literal[
    "species", "genus", "family", "order", "class", "phylum", "kingdom"
]

TAXON_RANK_PREFIXES: dict[TaxonRankType, str] = {
    "species": "s__",
    "genus": "g__",
    "family": "f__",
    "order": "o__",
    "class": "c__",
    "phylum": "p__",
    "kingdom": "k__",
}

TAXON_RANK_ORDER: tuple[TaxonRankType, ...] = (
    "species",
    "genus",
    "family",
    "order",
    "class",
    "phylum",
    "kingdom",
)

PREFIX_TO_RANK = {v: k for k, v in TAXON_RANK_PREFIXES.items()}
RANK_TO_IDX = {r: i for i, r in enumerate(TAXON_RANK_ORDER)}
PREFIX_LEN = 3


def extract_taxon_label(
    taxon: str,
    rank: TaxonRankType,
    fallback_to_higher_rank: bool = False,
) -> str | None:
    """Extract a single rank label (e.g. 'g__Lactobacillus') from a full taxonomy string."""
    target_idx = RANK_TO_IDX[rank]
    fallback_seg: str | None = None
    fallback_idx = len(RANK_TO_IDX)
    for seg in taxon.strip().split(";"):
        seg = seg.strip()
        if len(seg) < PREFIX_LEN:
            continue
        r = PREFIX_TO_RANK.get(seg[:PREFIX_LEN])
        if r is None:
            continue
        rank_idx = RANK_TO_IDX[r]
        if rank_idx == target_idx:
            return seg
        if (
            fallback_to_higher_rank
            and rank_idx > target_idx
            and rank_idx < fallback_idx
        ):
            fallback_seg = seg
            fallback_idx = rank_idx
    return fallback_seg


