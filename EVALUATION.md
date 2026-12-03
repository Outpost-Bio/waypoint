# Independent evaluation

An outside read of this repo, recorded here rather than sent as a message so
the findings age in public alongside the code. Written by an agent with no
prior context; it did **not** execute anything, so claims are about the code as
written. Strike what you disagree with.

## Independent evaluation — 2026-11-02

> First review, on `byo-input-resolution`. This is the portfolio's only
> published artifact, so the audit is weighted toward what a PyPI user or a
> preprint reader actually gets.

### What this is

A GPT-2-style transformer language model pretrained on microbiome taxonomic
abundance: taxa are tokens, a sample is a sequence ordered by abundance z-score.
18 py files / ~5,000 lines providing `waypoint pretrain|benchmark|finetune|embed|prepare-dataset`.
`waypoint-bio` 1.0.4 on PyPI, Apache-2.0 with a NOTICE, a bioRxiv preprint
(`README.md:7`), and gated HuggingFace models and datasets
(`outpost-bio/Waypoint-6m`, `outpost-bio/Atlas`, `outpost-bio/Compass`).
`origin` is the public `github.com/Outpost-Bio/waypoint.git`; `gitlab` is the
internal review mirror `outpost_bio/ml/waypoint-dev`. The working branch adds an
806-line input-resolution layer (`inputs.py`).

### Note on the name: this is not a fork of `~/Documents/waypoint`

The two share **zero commits** and are different products by different authors.
`waypoint` is microbiome-conditioned drug-metabolism prediction (jgardner@,
GitLab `data/waypoint`); this is a microbiome foundation model (neythen@,
published). Because the public GitHub repo is itself named `waypoint`, this
repo's `pyproject.toml:42-43` `Repository` URL is correct, not mis-pointed — and
`README.md` tells readers to `git clone .../waypoint.git`. Two unrelated
codebases answer to "Waypoint", one of them on PyPI and cited in a preprint.
`agentic-coscientist-design.md:6` tracks DLO-58 (program naming), so this is
known.

### What holds up

`inputs.py` is the best piece of reasoning in this cluster.
`_restatement_mask` (`:256-320`) treats restatement as a property of a **cell,
not a column**, with a worked two-sample table in the docstring showing why a
column-level verdict either keeps a double-count or deletes valid abundance —
and *which* rank counts as "below" is resolved per sample too, by requiring every
intervening row to be zero (`:302-311`), which also handles a branch that skips
a rank. `consolidate` (`:397-487`) spells out its five-step ordering and why
each step must come where it does: re-spell keeping `t__` first, because
dropping strain segments early makes a strain label identical to its species
label and then sums the two as "spellings of one lineage", a 3× error on
MetaPhlAn 4. `_children_by_parent` (`:226-242`) notes it replaced a quadratic
version that took 5.8s on 10,036 labels. `renames()` (`:496-530`) **warns loudly
and explains the consequence** rather than returning `{}` quietly, with the
comment saying that silence is "exactly the kind of silent failure this module
exists to remove"; the rename table is NCBI-derived, public domain, tracked
(`src/waypoint_bio/data/taxon_renames.json.gz`) and asserted present in both CI
jobs. `normalise_taxonomy` (`:137-204`) handles comma-joined lineages
specifically because they are "not merely unread" — the whole string stays one
segment whose leading `k__` *is* recognised, so it tokenises as a kingdom and is
never reported unreadable. 63 tests asserting exact values
(`restated_share == approx(200/300)`, `addressable_after_translation == approx(0.9)`,
`"66.7%" in text`), not that code ran.

**The docstring at `:60-92` records measured figures against
`Waypoint-170m`'s real 14,394-token vocabulary** — rank breakdown `g__` 8,717 /
`f__` 3,417 / … / `k__` 7, 216 missable spellings, 714 unnameable clade codes —
and the branch's last commit (`79d5253`) exists purely to add the caveat that
the +8.9% row measures a Greengenes exporter convention, not a taxonomy. The
shipped `examples/abundance_matrix.tsv` genuinely has the nested shape the
docstring claims, and `README.md:300`'s "6 samples, 11 lineages" is correct.

**CI is real, and it is the only pipeline in this portfolio that is.** Both
`.github/workflows/test.yml` and the `.gitlab-ci.yml` mirror run `pytest -q`
against 63 tests, install only `pandas`+`pytest` (the input layer is
deliberately transformers-free, so the job is fast and actually runs), then add
a second `installed` job that builds the wheel, installs it, asserts every
`tokenizer.__all__` name resolves, imports `dataset`/`embed`/`finetune`, and
asserts the rename table survived the wheel build. That last job exists because
the fast job never imports `tokenizer`, and the comment says so.

### Findings

| | | |
|---|---|---|
| **Unknown taxa are dropped silently, and a zero-match sample still yields an embedding** | L | `src/waypoint_bio/embed.py:62-66` — `tid = tokenizer._convert_token_to_id(str(taxon)); if tid == unk_id: continue`, with no count, no warning and no fraction reported. The `if token_ids:` guard at `:69` only skips the sort: a sample where **every** taxon missed still produces `seq = [BOS, EOS]` plus padding (`:77-80`) and is pooled into an embedding at `:159+` that is indistinguishable in the output parquet from a real one. This is the failure mode the whole `inputs.py` layer was built to describe, and the serving path reports none of it. Partial guard, honestly: `inputs.audit_coverage` measures exactly this, and `README.md:324-327` says plainly that `audit_coverage` and `translate_matrix` are "not applied automatically" — so the defect is not that translation is unwired, which is a documented choice. It is that a user who does not know to run `audit_coverage` first gets **no signal at all** from `embed`/`benchmark`/`finetune`, on a published package whose own docs state the 170m vocabulary is pre-2021 at phylum (`inputs.py:69-70`) and that 1.5% of its tokens are spellings a current classifier would miss. |
| **Every model, tokenizer and dataset is loaded with no `revision`, and four sites pass `trust_remote_code=True`** | L | `pretrain.py:120` `load_dataset("outpost-bio/Atlas", split="pretrain")`; `benchmark.py:204` `load_dataset("outpost-bio/Compass", …)`; `benchmark.py:290`, `embed.py:159`, `finetune.py:389` `AutoModel.from_pretrained(…, trust_remote_code=True)`; `tokenizer.py:199` `AutoTokenizer.from_pretrained(…, trust_remote_code=True)`; `dataset.py:386-390` `hf_hub_download(repo_id=…, filename="token_std_means.parquet")`. **Not one `revision=` argument anywhere.** Combined with `trust_remote_code=True`, a published package tells users to execute whatever code the model repo's default branch holds at download time — and a preprint's numbers cannot be reproduced, because the checkpoints and datasets they were produced against are not identified by revision. |
| **A failed download of `token_std_means.parquet` silently changes the token ordering the model sees** | L | `src/waypoint_bio/dataset.py:375-394`. `try_load_token_std_means` wraps `hf_hub_download` in `except Exception: return None` (`:393-394`), conflating "this checkpoint has no stats file" with "401 on a gated repo", "network blip" and "rate limit" — and the repos in question are explicitly gated (`README.md:5`). On `None`, `embed.py:70-75` and the benchmark path fall back from `_sort_by_zscore` to `_sort_by_abundance`, i.e. they feed the model a **differently ordered** sequence than the published checkpoints were pretrained on: `dataset.py:87-89` states that z-score ordering is "the schema … used by the published `outpost-bio/Waypoint-*` checkpoints", and `pretrain.py:154-185` confirms training computes and uses it. The only guard is a print — `embed.py:170` / `benchmark.py:444` "No token_std_means found; using descending abundance order" — one line in a long log, after which the run completes and writes numbers. |
| **A missing-value sentinel inside the z-score ordering, plus an unguarded division** | M | `src/waypoint_bio/dataset.py:91-103`. A token absent from the stats table is assigned `zscore = 0.0` (`:99`) and then sorted among real z-scores, so an unknown-variance taxon is placed as though its abundance were exactly average rather than flagged or kept at its abundance rank. And `zscore = (ra - mean) / std` at `:97` has no guard on `std == 0`: a zero-variance token yields `inf` (or `nan` for a zero numerator) and sorts to the **front** of the sequence, displacing real signal within the `--max_length 512` truncation. `_sort_by_zscore` is the only consumer and nothing validates the parquet's `std` column. |
| **Every runtime dependency is unpinned in a published package** | M | `pyproject.toml:23-38` — `torch`, `transformers`, `datasets`, `accelerate`, `peft`, `scikit-learn`, `pandas`, `pyarrow`, `numpy`, `plotly` and four more, with no lower bound and no upper bound; only `nbformat>=5.10.4` carries one. A `transformers` or `peft` major bump breaks `pip install waypoint-bio==1.0.4` for every user with no warning. Partial guard: `uv.lock` is committed and CI runs `uv lock --check`, so the *repo* is reproducible — but a PyPI consumer never sees the lock, and the lock is what keeps CI green while the published install floats. |
| **No tag for the published version, and `main` is five months behind the working branch** | M | `pyproject.toml:4` says `1.0.4` and PyPI has `1.0.4`; `git tag` is `v1.0.0`, `v1.0.1`, `v1.0.2` (2026-06-05, -06-05, -06-10). **There is no `1.0.4` tag and no `1.0.3` tag** — `1.0.4` was bumped inside `906960d` "Learning curve output (#5)", a feature PR rather than a release commit, which is why no tag followed, and `1.0.3` lives on the unmerged `origin/webinar` branch (`6b9ff16`). So the artifact on PyPI corresponds to no tag, the newest tag is two published releases and five months behind, and the 15-commit input-resolution layer — the part of this package most likely to change a user's numbers — is on `byo-input-resolution`, pushed only to the internal GitLab mirror, reachable from no tag and **not on the public GitHub default branch** that a PyPI user or preprint reader will find. |
| **`respell=False` quietly degrades restatement detection** | S | `src/waypoint_bio/inputs.py:397,421-434,448`. `_restatement_mask` walks parent→child by raw string prefix (`:294-305`), and whitespace and dialect normalisation happens in step 1 of `consolidate`. So with the default `respell=True` the mask sees `";"`-joined, stripped labels and is correct; pass `respell=False` and step 1 is skipped, so a matrix mixing `"k__Bacteria;p__Firmicutes"` with `"k__Bacteria; p__Firmicutes; c__Bacilli"` — the spacing the shipped example itself uses — no longer links parent to child, the nesting goes undetected, and `Consolidation.restated` comes back empty, reported as "nothing to fix" rather than "not checked". Honest mitigation: `respell=False` is reachable only from Python, both callers (`abundance_matrix.py:85`, `prepare_dataset.py:132`) use the default, and the CLI exposes no such flag. |

### Published-artifact audit: nothing that should not be public

Every tracked non-binary file was scanned for `hf_…`, `AKIA…`, `sk-…`,
`ghp_…`, `glpat-…`, `X-Amz-Signature`, PEM headers and bearer tokens: **zero
hits.** The webinar notebooks carry no tokens. `README.md:46-49` correctly
directs users to `huggingface-cli login` or `HF_TOKEN` rather than embedding
anything. `LICENSE.txt` and `NOTICE.txt` are present and consistent with the
Apache-2.0 classifier.

### Ledger

Tree clean, on `byo-input-resolution` tracking `gitlab/byo-input-resolution`,
**15 ahead / 0 behind** `origin/main` (`f45eee6`) — the entire input-resolution
layer. 2 local branches, 9 remote, **3 tags** (newest 2026-06-10). Five further
unmerged `origin` branches: `documentation`, `learning-curve-output`,
`su-feat-pip-installable-version`, `tidyup`, `webinar`. Both non-default
branches are pushed, so nothing is at risk of local-only loss. The asymmetry
that matters: the public GitHub `main` is what a PyPI user or preprint reader
finds, and it carries none of the 15 input-resolution commits.

### Cross-repo: the duplicated input-resolution work

`~/Documents/waypoint` is independently solving the same two problems — nested
and restated profile rows, and taxonomic dialect respelling — in
`waypoint/waypoint/inputs.py` (913 lines, `_restated_rows(profile, rtol=0.01)`,
`_drop_nested_rows`, `resolve_community`, `_unreachable_channels`), on a branch
with the **same name** as this one, with a `tests/test_inputs.py` of its own.
Measured rather than estimated: stripping comments and blanks and taking unique
sorted lines, 628 unique lines there against 571 here, **intersection 21
lines**, of which only **7 exceed 15 characters** and 5 of those are boilerplate
(`from __future__ import annotations`, the dataclass and Path imports,
`lines = [header]`, `notes: list[str] = []`). The two substantive shared lines
are the lineage-splitting idiom. So this is **independent reimplementation, not
a copy** — two authors who share no commits, independently discovering the same
two problems, independently choosing `rtol = 0.01`, and independently choosing
the same epsilon floor (`max(total * rtol, 1e-12)` there at `:815` versus
`(child_sum.abs() * rtol).clip(lower=1e-12)` here at `:314`).

Nothing should be merged: the purposes barely overlap (that module is drug
resolution with nesting as a sub-part, operating on `dict[str, float]`; this one
is taxonomy-matrix consolidation and vocabulary translation on a DataFrame) and
neither side can be deleted in favour of the other. But the **measurements** are
transferable and currently are not shared — this repo has the better-instrumented
version, per-cell and per-sample with a measured figure and a caveat about which
exporter convention it reflects, and `_restated_rows` there would benefit from
knowing restatement is a per-sample property.

One more collision worth recording: `README.md` benchmarks on "the
[Compass](https://huggingface.co/datasets/outpost-bio/Compass) suite of 8
downstream tasks", a public HuggingFace dataset — and `~/Documents/compass` is
an unrelated, unversioned local evaluation harness for the *other* Waypoint.
