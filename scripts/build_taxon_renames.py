"""
build_taxon_renames.py — derive the shipped rename table from NCBI Taxonomy.

A vocabulary is fixed when a model is trained, and names move afterwards. A
profile labelled by a 2025 classifier says ``p__Bacillota`` where a corpus built
earlier says ``p__Firmicutes``; both are the same phylum, and a dict lookup
cannot know it. Resolving that is the one thing
:mod:`waypoint_bio.inputs` cannot do from arithmetic and string conventions
alone — it needs a table of what was renamed to what.

NCBI Taxonomy is the source because it is public domain, versioned, and already
records these as synonyms. The output ships in the wheel rather than being
fetched at run time, so checking an input needs no network and no cache.

Two things this gets right that a naive pass does not
----------------------------------------------------
**``firmicutes`` is not a synonym.** NCBI gives taxid 1239 the scientific name
``Bacillota`` and records ``firmicutes`` only as a *genbank common name*, unlike
every other renamed phylum (``Bacteroidetes``, ``Proteobacteria``,
``Actinobacteria``, ``Verrucomicrobia``, ``Fusobacteria`` are all proper
synonyms). Taking synonyms alone therefore misses the single most common rename
in GTDB-labelled data. Common names are admitted, but only those shaped like a
formal name — which is what keeps ``low G+C Gram-positive bacteria`` and
``clostridial firmicutes`` out.

**A name can belong to two ranks.** ``Actinobacteria`` is both the old phylum
name and a class name, so a table keyed on the name alone resolves
``p__Actinobacteria`` to a *class*. The key here is ``(rank, name)``, and
callers look up the rank their label actually carries.

Usage
-----
    python scripts/build_taxon_renames.py --taxdump taxdump.tar.gz
    python scripts/build_taxon_renames.py --taxdump taxdump.tar.gz --check
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import tarfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "src" / "waypoint_bio" / "data"
OUT_NAME = "taxon_renames.json.gz"

#: Ranks a taxonomy string can carry a label for. Below species the names are
#: strain designations, which no vocabulary of this shape tokenises.
RANKS = ("kingdom", "phylum", "class", "order", "family", "genus", "species")

#: NCBI maps its own rank vocabulary onto ours; "superkingdom"/"domain" is what
#: this package writes as k__.
_RANK_ALIASES = {"superkingdom": "kingdom", "domain": "kingdom"}

#: Name classes that carry a superseded formal name. The first three are
#: nomenclatural; "genbank common name" is included only because NCBI files
#: `firmicutes` there, and it is the reason _formal_looking exists.
_NAME_CLASSES = {"synonym", "equivalent name", "genbank synonym", "genbank common name"}

#: Prokaryote roots: Bacteria, Archaea. Eukaryotic synonyms are not wanted and
#: would treble the table.
_PROK_ROOTS = {"2", "2157"}

#: A formal taxon name is one word of letters, long enough not to be an
#: abbreviation. This is what separates `firmicutes` from `low G+C Gram-positive
#: bacteria` and `Bacillus/Clostridium group` in the common-name class. Applied
#: to the name as written, BEFORE any truncation -- truncating first would let
#: "low G+C Gram-positive bacteria" through on its first word.
_FORMAL = re.compile(r"^[A-Za-z][A-Za-z-]{3,}$")

#: A usable key: one capitalised word, or two at species rank. Rejects what
#: truncation would otherwise leave behind -- "Clostridium sp.", "Bacillota
#: corrig.", "Bacillus/Clostridium group".
#: The leading letter may be lower case: NCBI files common names that way
#: ("firmicutes"), and those have already been restricted to a single
#: alphabetic word by _formal_looking before they reach here.
_KEY_OK = re.compile(r"^[A-Za-z][a-z-]{2,}( [a-z][a-z-]{2,})?$")

#: A target must additionally be capitalised. A scientific name always is, and
#: requiring it drops NCBI's descriptive entries for unnamed organisms --
#: "candidate", "bacterium", "uncultured actinomycete", "marine alpha" -- which
#: survive the shape test but are not names anything could be translated to.
#: Keys cannot demand this, because NCBI stores common names lower case.
_TARGET_OK = re.compile(r"^[A-Z][a-z-]{2,}( [a-z][a-z-]{2,})?$")

#: Rename targets must be shaped like a token this package emits; see
#: _canonical_target.
#: Vernacular that passes _FORMAL but is not a taxon name.
_NOT_NAMES = {"bacteria", "archaea", "prokaryotes", "eubacteria", "unclassified"}


def _rows(lines):
    for line in lines:
        yield [f.strip() for f in line.rstrip("\n").rstrip("|").split("\t|")]


@contextmanager
def _member(tar_path: Path, name: str):
    """Stream one member of the tarball.

    A context manager rather than returning the handle: names.dmp is read twice
    and is ~250 MB, so the archive is opened and closed per pass instead of
    being held open or read into memory.
    """
    with tarfile.open(tar_path, "r:gz") as tf:
        fh = tf.extractfile(name)
        if fh is None:
            raise SystemExit(f"{name} not found in {tar_path}")
        yield (line.decode("utf-8", "replace") for line in fh)


def _formal_looking(name: str) -> bool:
    return bool(_FORMAL.match(name)) and name.lower() not in _NOT_NAMES


#: Status markers and nomenclatural notes NCBI carries inside the scientific
#: name itself. None of them is part of the name, and none appears in a lineage
#: string: SILVA and GTDB write `p__Abyssobacteria`, never
#: `p__Candidatus Abyssobacteria`. Left in, a third of the table's targets are
#: tokens no vocabulary could ever hold.
_CANDIDATUS = re.compile(r"^candidatus\s+", re.IGNORECASE)
_PARENTHETICAL = re.compile(r"\s*\([^)]*\)\s*$")
_NOM_NOTE = re.compile(r"\s+(?:nom\.|corrig\.|sensu|ex)\s.*$", re.IGNORECASE)


def _canonical_target(name: str, rank: str) -> str:
    """The current name as a vocabulary would spell it, or "" if unusable.

    Consolidated against what this package tokenises: one rank-prefixed word,
    or two at species. NCBI's scientific name can carry a status marker
    (``Candidatus Abyssobacteria``), a code note (``Allorhodoferax
    (SeqCode)``, ``Acetispirales (nom. nud.)``) or an authority, none of which
    appears in a lineage string. Those are stripped rather than dropped, since
    the name underneath is the one a classifier emits.
    """
    text = _PARENTHETICAL.sub("", str(name or "").strip())
    text = _CANDIDATUS.sub("", text)
    text = _NOM_NOTE.sub("", text).strip()
    tokens = text.split()
    out = " ".join(tokens[: 2 if rank == "species" else 1])
    return out if _TARGET_OK.match(out) else ""


def _canonical_key(name: str, rank: str) -> str:
    """The bare name, with nomenclatural authority dropped.

    NCBI stores a superseded name with its authority attached --
    ``Clostridium difficile (Hall and O'Toole 1935) Prevot 1938 (Approved Lists
    1980)`` -- so the bare binomial never appears and a literal lookup misses
    every name that carries one.

    Rather than parse authorities, this relies on the shape of a bacterial name:
    one word, or two at species rank. Everything after that is authority, strain
    designation or vernacular, and is dropped.
    """
    text = _CANDIDATUS.sub("", str(name or "").strip())
    tokens = text.split()
    key = " ".join(tokens[: 2 if rank == "species" else 1])
    return key if _KEY_OK.match(key) else ""


def build(taxdump: Path, log=print) -> dict:
    """Derive ``{rank: {old_name_lower: current_name}}`` from *taxdump*."""
    log("reading nodes.dmp (rank and parent per taxon) ...")
    rank: dict[str, str] = {}
    parent: dict[str, str] = {}
    with _member(taxdump, "nodes.dmp") as lines:
        for row in _rows(lines):
            if len(row) < 3:
                continue
            taxid, par, rk = row[0], row[1], row[2]
            parent[taxid] = par
            rk = _RANK_ALIASES.get(rk, rk)
            if rk in RANKS:
                rank[taxid] = rk
    log(f"  {len(rank):,} taxa at the ranks we model")

    prok: dict[str, bool] = {}

    def is_prokaryote(taxid: str) -> bool:
        seen, chain = 0, []
        while taxid in parent and seen < 60:
            if taxid in prok:
                answer = prok[taxid]
                break
            if taxid in _PROK_ROOTS:
                answer = True
                break
            if parent[taxid] == taxid:
                answer = False
                break
            chain.append(taxid)
            taxid = parent[taxid]
            seen += 1
        else:
            answer = False
        for t in chain:
            prok[t] = answer
        return answer

    log("reading names.dmp (scientific names, then superseded ones) ...")
    sciname: dict[str, str] = {}
    candidates: dict[tuple[str, str], set] = defaultdict(set)
    with _member(taxdump, "names.dmp") as lines:
        for row in _rows(lines):
            if len(row) < 4:
                continue
            taxid, name, cls = row[0], row[1], row[3]
            rk = rank.get(taxid)
            if rk is None:
                continue
            if cls == "scientific name":
                sciname[taxid] = name
                continue
            if cls not in _NAME_CLASSES:
                continue
            if cls == "genbank common name" and not _formal_looking(name):
                continue
            key = _canonical_key(name, rk)
            if not key:
                continue
            if not is_prokaryote(taxid):
                continue
            candidates[(rk, key.lower())].add(taxid)
    log(f"  {len(candidates):,} candidate superseded names")

    # A name that is itself a current scientific name at this rank has NOT been
    # superseded, whatever another taxon's synonym list says. NCBI records
    # "Bacillus" on Paenibacillus (split out of it in 1993) and "Leuconostoc" on
    # Weissella, and taking those at face value maps a living genus onto one of
    # its own split products -- the precise error this table is supposed to
    # avoid. Splits are not renames.
    # Matched on the scientific name EXACTLY, not on a truncation of it: NCBI
    # files plasmids and constructs at species rank, and "Clostridium difficile
    # shuttle vector pDSW1728" truncates to "Clostridium difficile", which would
    # block that genuine rename. Prokaryotes only, for the same reason.
    current_names: dict[str, set[str]] = defaultdict(set)
    for taxid, name in sciname.items():
        rk = rank.get(taxid)
        if rk and is_prokaryote(taxid):
            current_names[rk].add(name.strip().lower())

    table: dict[str, dict[str, str]] = defaultdict(dict)
    rejected_as_current = 0
    for (rk, old), taxids in candidates.items():
        if old in current_names.get(rk, ()):
            rejected_as_current += 1
            continue
        # A name can be a synonym of several taxa, and one of them may still
        # carry it as its own scientific name -- in which case it is not a
        # rename at all. Keep only targets that actually moved, preferring the
        # lowest taxid, which is the older and better-established entry.
        moved = []
        for t in sorted(taxids, key=int):
            target = _canonical_target(sciname.get(t, ""), rk)
            if target and target.lower() != old:
                moved.append(target)
        if moved:
            table[rk][old] = moved[0]

    total = sum(len(v) for v in table.values())
    log(f"  dropped {rejected_as_current:,} candidates that are still valid names "
        "at their rank (splits, not renames)")
    log(f"  {total:,} renames across {len(table)} ranks")
    for rk in RANKS:
        if rk in table:
            log(f"    {rk:8s} {len(table[rk]):,}")
    return {
        "schema": 1,
        "source": "NCBI Taxonomy (public domain)",
        "built_from": taxdump.name,
        "note": (
            "Keyed by (rank, lowercased superseded name) -> current scientific "
            "name. Rank-keyed because a name can belong to two ranks: "
            "'Actinobacteria' is both the old phylum and a class."
        ),
        "renames": {rk: table[rk] for rk in RANKS if rk in table},
    }


#: Guards live in ``tests/fixtures/rename_guards.yaml`` so the builder and the
#: test suite assert the same things. Read with a tiny parser rather than a yaml
#: dependency: the file is two lists of short rows and this script is run by
#: hand, not installed.
GUARDS = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "rename_guards.yaml"


def _load_guards(path: Path = GUARDS) -> tuple[list, list]:
    """``(expected, forbidden)`` from the fixture; empty if it is missing."""
    if not path.is_file():
        print(f"warning: no guard fixture at {path}; nothing will be verified")
        return [], []
    section, out = None, {"expected": [], "forbidden": []}
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith(":") and not stripped.startswith("-"):
            section = stripped[:-1]
            continue
        if stripped.startswith("- [") and section in out:
            row = [f.strip() for f in stripped[3:].rstrip("]").split(",")]
            out[section].append(tuple(row))
    return out["expected"], out["forbidden"]


EXPECTED, FORBIDDEN = _load_guards()


def verify(payload: dict, log=print) -> int:
    renames = payload["renames"]
    bad = 0
    for rk, old, expected in EXPECTED:
        got = renames.get(rk, {}).get(old)
        ok = got == expected
        bad += not ok
        log(f"  {'ok ' if ok else 'BAD'} {rk}/{old} -> {got!r}"
            + ("" if ok else f" (expected {expected!r})"))
    for rk, old in FORBIDDEN:
        if old in renames.get(rk, {}):
            bad += 1
            log(f"  BAD {rk}/{old} should not be a rename")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--taxdump", required=True,
                    help="NCBI taxdump.tar.gz "
                         "(ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz)")
    ap.add_argument("--check", action="store_true",
                    help="build and verify without writing")
    args = ap.parse_args(argv)

    payload = build(Path(args.taxdump))
    print("verifying the renames that matter:")
    bad = verify(payload)
    if bad:
        print(f"{bad} check(s) failed")
        return 1
    if args.check:
        print("checks pass; nothing written")
        return 0

    DEST.mkdir(parents=True, exist_ok=True)
    out = DEST / OUT_NAME
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, sort_keys=True, separators=(",", ":"))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
