# AI Benchmark Aggregator (`ai-bench`)

A comprehensive system for collecting, normalizing, and aggregating LLM benchmark scores across 15+ benchmark sources. This tool creates a unified dataset of AI model performance metrics from diverse evaluation platforms.

## Project Overview

`ai-bench` solves the problem of fragmented AI model benchmarking: different organizations run benchmarks independently, each with their own model naming conventions, scoring formats, and update schedules. This project aggregates all these scores into a single, normalized JSON file (`llm.json`) where:

- **Each model** is represented once with a canonical slug identifier
- **All benchmark scores** from all sources are unified under that model
- **Model name mappings** handle the fact that different benchmarks call the same model by different names
- **Metadata** about sources, timestamps, and weights is preserved

## Benchmark Sources Integrated

| Source | Type | Data Format |
|--------|------|-------------|
| **Artificial Analysis** | Commercial API | HTTP endpoint (V2, paged; see [Artificial Analysis API](#artificial-analysis-api)) |
| **AA Coding Agent Index** | Commercial (AA agents leaderboard) | RSC page payload |
| **Hugging Face** | Community | Model card READMEs + Hub eval metadata (evalResults / model-index) |
| **DeepSWE** | Research (benchlm.ai mirror) | JSON API |
| **FrontierSWE** | Research | RSC flight payload, one page per revision |
| **Real-SWE (Specific Labs)** | Research (benchmark's own leaderboard) | Leaderboard table in the served HTML |
| **SWE Atlas** | Research | JSON API |
| **MCP-Atlas (Scale Labs)** | Research (benchmark's own leaderboard) | RSC flight payload |
| **SWE-Bench Pro V2 (Scale Labs)** | Research (benchmark's own leaderboard: Full and Hard) | RSC flight payload, two variant tables on one page |
| **SWE Marathon** | Research | JS bundle (published leaderboard + trial log + archive literal) |
| **OSWorld** | Research (benchmark's own leaderboards) | Results workbook (Verified) + the JSON the OSWorld 2.0 board renders from |
| **Spheron** | Infrastructure | JSON API |
| **LLMStats** | Community Aggregator | JSON API |
| **Evals Report** | Research | JSON API |
| **FrontierCode** | Research (Cognition) | Static leaderboard JSON |
| **DeepSWE (Datacurve)** | Research (benchmark's own site) | One versioned JSON artifact per revision |
| **BFCL (Berkeley/Gorilla)** | Research (benchmark's own leaderboard) | CSV the page hydrates from |
| **Terminal-Bench** | Research (benchmark's own leaderboard) | RSC flight payload |
| **Agents' Last Exam (Berkeley RDI)** | Research (benchmark's own leaderboard) | JSON API |
| **ProgramBench** | Research (benchmark's own leaderboard) | Leaderboard table in the served HTML |
| **SWE-sweep** | Research (benchmark's own leaderboard) | Leaderboard table in the served HTML (the cell's unrounded `data-val`) |
| **GameDevBench (CMU)** | Research (benchmark's own leaderboard) | Bar chart in the served HTML of the project page, one bar per run |
| **Design Arena** | Human-preference votes, second-hand (read from OpenRouter; the site's terms rule out automated reading) | The `benchmarks.design_arena` block of OpenRouter's public model catalogue |
| **MineBench** | Human-preference votes (benchmark's own leaderboard) | RSC flight payload of `/leaderboard` |
| **GameAtlas (AllSpark Research)** | Research (benchmark's own leaderboard) | A script named by content hash, looked up in the page |
| **LLM 3D Worlds Arena** | Human-preference votes (benchmark's own leaderboard) | The Hugging Face Space's leaderboard JSON, one entry per model and builder |
| **Hy3DUniverse (Tencent Hunyuan)** | Research (benchmark's own leaderboard) | The `board` object in the page's script |
| **BlenderWorld (Alibaba)** | Research (benchmark's own leaderboard) | `data/site-data.js`, one object |
| **kernelbench.com** | Research (benchmark's own leaderboard: the Mega deck and the frozen Hard archive, both on the RTX PRO 6000) | RSC flight payload (every deck's audited cells; the homepage for Mega, `/hard` for Hard) |
| **Vals AI** | Independent evaluator (and first-party for Vibe Code Bench and CyberBench) | Astro island props |
| **cybergym.io (Berkeley RDI)** | Research (benchmark's own leaderboards: CyberGym, ExploitGym) | One static JSON file per board |
| **SEC-bench Pro** | Research (benchmark's own leaderboard) | The site build's `results.json`, every snapshot in one file |
| **DeepCVE (General Analysis)** | Research (benchmark's own leaderboard) | RSC payload inlined in the page: one point per model and reasoning effort |
| **HLE-Diamond (CAIS & Scale AI)** | Research (the maintainers' own runs, on the announcement post) | `JSON.parse` literals in the post's Next.js page chunk |
| **Epoch AI Benchmarking Hub** | Independent evaluator (own runs) and mirror of benchmark boards; a second source, CC BY 4.0 | One zip of CSVs, plus each revision-split benchmark's hub page (and OSWorld 2.0's official board, for releases) |
| **Arena (formerly LMArena)** | Human-preference votes and Agent Arena sessions (benchmark's own boards) | One parquet file per arena from its CC BY 4.0 Hugging Face dataset |
| **ARC Prize** | Research (benchmark's own leaderboard: ARC-AGI-1, -2 and -3 semi-private sets) | The two JSON files the leaderboard hydrates from |

## Core Data Structure

### `llm.json` Format

```json
{
  "benchmarks": { "deepswe": { "name": "DeepSWE", "urls": [ ... ], ... }, ... },
  "models": [
    {
      "name": "devstral-2",
      "date_added": "2026-02-03",
      "url": "https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512",
      "params": "123B",
      "context": "256k",
      "creator": { "name": "Mistral", "url": "https://mistral.ai/..." },
      "scores":         { "deepswe": 92.3, "swe_bench_verified": 72.2, ... },
      "scores_updated": { "deepswe": "2026-07-25", "swe_bench_verified": "2026-02-13", ... },
      "scores_source":  { "deepswe": "https://benchlm.ai/benchmarks/deepSwe", ... },
      "scores_history": {
        "deepswe": [
          { "date": "2026-05-02", "score": 88.1, "source": "https://benchlm.ai/benchmarks/deepSwe" },
          { "date": "2026-07-25", "score": 92.3, "source": "https://benchlm.ai/benchmarks/deepSwe" }
        ], ...
      },
      "vram": { "fp16": 273, "int8": 136, "int4": 68 }
    }
  ],
  "sources": [ "https://...", ... ]
}
```

Each model object contains:
- **`name`**: Canonical slug (used across the system)
- **`scores`**: Flat map, benchmark key → score (null until a source reports one)
- **`scores_updated`**: Same key set → ISO date the score last changed. `llm.html`
  sets a score stamped within the last seven days in red, the same red a new
  model's name gets. Two cases are left unmarked: a model added inside the same
  window, which carries the `NEW` badge instead because every one of its scores
  arrived with it, and a derived column, whose date moves when its inputs are
  recomputed rather than when anything new is measured
- **`scores_source`**: Same key set → URL of the page the score was read from
  (null for hand edits; a derived index column cites this repository, which is
  where it is computed)
- **`scores_history`**: benchmark key → the list of changes recorded for that
  score, oldest first, each `{ date, score, source }`. The three maps above are
  the score as it stands; this is how it got there, and it is what lets the
  site say a number *moved* — and from what — rather than only that it was
  written. The rules, which `_history.py` enforces and `test_history.py` pins:
  the last entry mirrors `scores`, `scores_updated` and `scores_source`
  exactly; `"score": null` records a score being withdrawn; the kind of change
  is read off the list rather than stored, so the first entry (or one after a
  null) is an arrival, a null is a removal, and anything else replaced the
  entry before it; there is at most one entry per key per day, since dates are
  day-granular and the refresh runs every three hours; derived index columns
  are not tracked at all, because their dates move when their inputs are
  recomputed; and the map is sparse — unlike the other three it holds only keys
  that have carried a value
- **`scores_refusal`**: benchmark key → the percentage of tasks the model
  refused, for runs that score a refusal as a failure (today the AA Cyber
  Index's three components). Sparse, and absent from a model with none. A rate
  describes one run, so `update.py` keeps it only while `scores_source` credits
  that run's page (`AA_REFUSAL_RATES`, `prune_refusal_rates`): a score filled by
  another source, edited by hand or withdrawn carries no rate. `llm.html` shows
  it in the score's slip and dialog; a composite whose benchmark entry lists
  **`components`** quotes its components' rates instead
- **`date_added`**: ISO date the index first listed the model. It drives the `NEW`
  badge and the **Recently Added** panel, and it is what `llm.html`'s **Date
  Added** filter narrows on — its relative windows count calendar days back from
  today, so "Last 7 days" holds exactly the models the table badges as new
- **`params`** / **`context`** / **`vram`** / **`creator`**: model metadata
- **`license`**: `{ name, url, source }` — the licence the open weights ship
  under, a link to its text, and the page it was read from (null for a hand
  entry). Absent until a source states one, and never set on a closed
  reference model. See [License Field](#license-field)
- **`reference`**: present, and `true`, only on the closed frontier models the
  index carries as a yardstick for the open field — see [Closed Reference
  Models](#closed-reference-models). `reference-models.json` is what decides it;
  the flag is a copy of that decision for the consumers that read nothing but
  `llm.json`

Top-level **`history_since`** is the first day `scores_history` was recorded
from — the earliest committed revision of `llm.json` that
`backfill_history.py` replayed. An entry older than that day is the file as it
stood when recording began: one per score, dated by the stamp it was carrying.
That stamp moved when the score *changed*, so such an entry is the day the
score was last written and not necessarily the day it arrived — the site labels
those **first recorded** rather than calling them additions. From that day on,
an entry with nothing before it really is a score arriving.

Top-level **`index_rankings`** is the record of places on the derived
indexes (the OpenBench Index and its Coding, Tooling, Knowledge, Vision, Trust,
Security and Gaming indexes), which `llm.html` prints as the **Index Ranking Changes**
section right after Recently Added (`#ranking-changes`). `scores_history` leaves those columns out because
their values move whenever anything in the table moves; a model's *place* on
one is what a reader wants to follow. It holds `since` (the first day
recorded), `ranks` (index key → model → place, as of the last refresh; ties
share a place, and closed reference rows are counted, since they are in the
field the index is fitted over) and `changes`, one `{ date, index, model,
from, to, of }` per model per index per day: `from: null` is a model
entering the index, `to: null` one dropping out of it, both set a move, and
`of` the size of the ranked field. A move is a change of *order* -- the model
overtook something or was overtaken -- so a newcomer landing at #1 is one
entry, not two hundred models each pushed down a place. Two changes on one day
fold into one, and a pair that cancels leaves nothing. `_rankings.py` holds
the rules and `test_rankings.py` pins them. `_rankings.sync()` runs every
time the indexes are recomputed -- inside `derive_indexes.refresh()`, which
`update.py` (every fetcher refresh), `edit.py`, `prune.py` and the admin
answers all go through, and on a `./derive_indexes.py -w` by hand -- and
`rename.py` carries a rename through the record so it
does not read as a model leaving and another entering. Changes are kept for
60 days (`KEEP_DAYS`). `./backfill_rankings.py -w [--days N]` rebuilds the
record by replaying every first-parent revision of `llm.json` from the last N
days (default 31) through that same `sync()`; in a shallow clone, fetch that
much history first (`git fetch --shallow-since=<date> origin main`).

Top-level **`credits`** is the attribution a source's licence asks for, one
entry per credited publisher: `name`, `work`, `url`, `license`, `license_url`
and the `citation` in the publisher's own words. `llm.html` prints it as a
**Credits** panel under the benchmark reference, and adds a line counting the
scores in the file whose `scores_source` sits under the credit's `url`, and in
which columns — derived from the scores on every load rather than stored, so it
cannot go stale. Epoch AI's hub is the one source today whose licence (CC BY
4.0) asks for it; `fetch_epoch.EPOCH_CREDIT` is the entry as it must read, and
`test_epoch.py` fails if `llm.json` drops it or carries a hub score without it.
JSON and YAML exports carry the whole document and so the credits with it.

The three score maps carry the full benchmark key set with null placeholders;
`update.py` stamps date and source URL together whenever it writes a score, and
every writer calls `_history.sync()` before saving, so the history is kept by
one rule set rather than by each writer remembering to log itself.
Values no scraper wrote (hand edits, rows that have since moved) keep a null
date or source; `fill_missing_source_urls.py` asks for those, plus a missing
`vram_source`, model or creator URL.

Underneath the table, `llm.html` writes the last **30 days** out as a
**Recently Added** panel: a timeline of the days something happened, each
holding the models that arrived that day and the scores added or moved that day
on models already in the index. It reads `scores_history`, not the stamps, so a
score that changed appears on every day it changed and is drawn with the number
it replaced — `715 ↘ 695` — while a score that arrived is drawn with its value
alone. Direction is a shape rather than a colour: the three inks on that page
are spoken for (blue is a link, red is *new*, teal is a closed reference model),
so the arrow tilts instead, which also survives greyscale. Withdrawals are kept
in the data but not drawn here, and a derived column is left out, the one thing
the panel and the table's own marking both skip. A new model is still listed
once, with the scores it arrived with, since thirty chips would be the same news
thirty times over; anything that happens to it afterwards is listed on its own
day. A day longer than twelve entries folds its tail behind a disclosure, since
one fetch can restamp a hundred rows at once, and **Show all history** widens
the panel from 30 days to everything on record. A score written before
`history_since` reads as *first recorded* rather than *added*, for the reason
that field exists.

A model's own page carries the same thing for one model: a **Score history**
table under **All benchmarks**, every benchmark it has ever held a number for,
each entry naming the day, the value, what the change was (`updated from 78.6`,
`added`, `first recorded`, `withdrawn`) and the page the score was read from on
that day. The benchmark dialog quotes the head of the same list.

### What a benchmark column holds

`description` in each `benchmarks` entry says what a benchmark *is*. Two more
fields say which of its published runs this column stores, because those are
different questions and only the second one decides a mapping:

```json
"programbench_almost": {
  "name": "ProgramBench: Almost Resolved",
  "description": "Rebuilding a program from scratch: …",
  "settings": ["Almost Resolved", "mini-SWE-agent"],
  "excludes": ["Resolved, the board's primary metric, which requires every test to pass"]
}
```

- **`settings`** — tags, two to four of them: the metric, the subset, the tool
  mode, the harness, and the scale where it is not a percentage. Every
  benchmark has them, including the derived indexes, whose `index scale` tag
  says the number is not a percentage before anyone compares it with one.
- **`excludes`** — the runs that must *not* be filed in this column, as short
  phrases rather than tags, because each one needs a reason attached. Left out
  entirely where there is nothing to exclude. It is the written form of what
  `huggingface-benchmark-name-mapping.json` parks on `__unmappable__`, and of
  the version traps documented per benchmark below. Shown on the admin page
  only — see below.

Free text rather than enumerated keys, because the distinctions that matter
are not a fixed set. "Best harness" is a maximum over configurations,
`HLE-Verified` is a different question set, FrontierCode Main and Extended are
one set of runs scored twice, and the non-hallucination rate is the inverse of
a lower-is-better column. A schema of `tool_mode` / `subset` / `metric` would
have held the first of those and lost the rest.

The two are shown in different places, because they answer different people.
**`settings` is for a reader** — the site draws the tags on the column-header
slip (a tooltip is a plain-text attribute, so they join with `·`), on a score
cell's slip so a number can say which run it is without opening anything, and
as chips in the benchmark dialog and the Reference directory.

**`excludes` is for whoever is mapping**, and the site does not draw it at all:
a reader looking up what a column holds does not need a list of the runs it
refuses, and on a card with four of them the warning was longer than the fact.
The **admin page's mapping queue** prints it under every candidate it offers,
and under the search box once what is typed there names a column. A question
like `HLE w/ tools (Pass@1) → hle?` is answered from the key alone otherwise,
and the key does not mention tools. The box also *looks* answered — a green
field and a boxed panel, the same green the buttons use — because an answer
typed by hand was the only one that did not.

`test_benchmark_settings.py` holds the shape: every column tags its run, the
tags stay tags rather than drifting into prose, and `excludes` is a list of
phrases rather than sentences. `test_hle_no_tools.py` additionally checks that
every column it polices as no-tools carries the `no tools` tag, so the rule and
the chip a human is shown cannot drift apart.

### Score Precision

Every score is rounded onto a per-benchmark grid before it is stored, by
`_scores.round_score()`, called from the one place each writer funnels through:
`apply_score()` in `update.py` for the scrapers, `collect_updates()` in
`edit.py` for hand edits. Two fields on the benchmark set the grid:

| Field | Default | Meaning |
| --- | --- | --- |
| `decimals` | `1` | Digits `llm.html` and `llm-cli` print |
| `round_to` | `10 ** -decimals` | Step a stored value is snapped to |

The default exists because sources disagree about precision: one leaderboard
reports `48.77` where another reports `48.8`, and the site prints
both as `48.8`. Stored raw, that disagreement rewrites the score and restamps
its date on every refresh for a change no reader can see. Rounding in one place
means a score means the same thing whichever source produced it, and a refresh
is a no-op unless the printed number actually moved.

`round_to` is the escape hatch for a benchmark that moves on its own.
**GDPval-AA** is the one that needs it: it is an Elo (1000 = human expert)
spanning roughly -175 to 1765, and Artificial Analysis re-anchors the whole
field by a point or two whenever it re-runs the pairwise judging — in the
history of this file, refreshes that moved all 62 scored models by a mean
-1.5 Elo and then straight back by +1.5. At `"decimals": 0, "round_to": 5` a
value is recorded in 5-Elo steps, below the movement the metric shows on its
own and far below the 15-Elo median gap between neighbouring models, which
takes about three quarters of that churn out of the file.

Rounding is quantization, not a filter on how much a score has to move to be
worth writing: it is idempotent and has no memory, so re-running the pipeline
over any starting file yields the same numbers. Halves round away from zero
rather than to even, and an integral result is stored as an int (`34`, not
`34.0`) — the shape the rest of `llm.json` already uses.

### Score Ranges and Layout Checks

A leaderboard that changes its layout rarely breaks loudly on its own. A renamed
column reads as an empty cell on every row. A moved table reads as no table.
A switch from percentages to fractions looks like every model regressing at
once. Each of these used to leave a fetcher printing `[]` or a column of tiny
numbers and exiting 0. Three layers now catch them:

- **`apply_score()` refuses an out-of-range value.** A benchmark's `range`
  field gives the inclusive `[low, high]` a stored score may take. It defaults
  to `[0, 100]`, and only columns that are not percentages declare one: the
  two Elos (`gdpval_aa`, `aa_briefcase`), the -100..100 `aa_omniscience_1_0` and `_1_1`, and
  the 0..100,000 derived indexes. A value outside it, or one that is not a
  number, is not stored; it is listed at the end of the run instead. Hand
  edits through `edit.py` are not checked.
- **Every fetcher checks its own board** with `_fetch_checks.py`. It raises
  when a parse yields no rows, when a header lacks a column the parse reads,
  when a fraction it is about to multiply by 100 is above 1, and when a
  percentage board reads as fractions (at least five rows, best score ≤ 1.0).
  Pages that could carry more than one table also check which table they are
  reading:
  - the Scale Labs boards (`_scale_labs.py`) must name their own route slug and
    carry exactly one distinct `"entries"` table;
  - FrontierSWE must carry exactly one board-shaped `"entries"` object, read
    with a real JSON decoder;
  - BFCL's page must name `BFCL-v4` as its newest series;
  - evals.report drops Score cells qualified with anything other than
    `(pass@1)`.
- **`update.py` always writes the scores it could read.** Nothing that fails
  stops the write:
  - a fetcher that exits non-zero, including Artificial Analysis;
  - a fetcher that runs past `AI_BENCH_FETCH_TIMEOUT` seconds (default 900),
    which is killed;
  - an ingest that raises partway through; the writes it made before raising
    stay, since each passed `apply_score()`;
  - a refused value;
  - a failed index or history refresh; the scores are written anyway, and
    `./derive_indexes.py -w` or the next run brings the indexes level.

  Each failure is listed at the end. A fetcher that could not be read is a
  **warning**, not a failure: when those are the only failures `update.py`
  exits 3, and so does `update-all` (which also counts an
  `update_*_mapping.py` that exits non-zero as a fetcher). The workflow treats
  3 as success and annotates each skipped source as a `Fetcher failed: …`
  warning on the run, which the admin page shows beside it
  (`_fetch_warnings.py`). Anything else -- an ingest that raised, a refused
  value, a failed index or history refresh, `check_new.py` -- exits 1 and
  still fails the run, with the scores committed regardless. Precedence does not
  depend on which ingests ran (`_precedence.py`), so a skipped source leaves
  its own columns as the last good run wrote them. When Artificial Analysis is
  down, the other sources still cannot overwrite the values it owns.

`update.py` starts all fetcher subprocesses at once, right after it lists them,
and collects each result when it reaches that source. Each timing line on
stderr shows how long the run actually waited for that fetcher.

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│              CLI Commands & Entry Points                 │
├─────────────────────────────────────────────────────────┤
│  add.py  │ edit.py  │ update.py  │ prune.py  │ etc.     │
└────────────────┬────────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────────┐
│           Mapping & Data Transformation Layer            │
├─────────────────────────────────────────────────────────┤
│  _*_mapping.py files: normalize model names             │
│  update_*_mapping.py: sync mappings from sources        │
│  _scores.py: score rounding, timestamps, write logic    │
│  _openness.py: model openness classification            │
│  _params.py / _context.py: model size & window fields   │
└────────────────┬────────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────────┐
│          Data Fetchers for Each Benchmark               │
├─────────────────────────────────────────────────────────┤
│  fetch_huggingface.py     │ fetch_deepswe.py            │
│  fetch_frontierswe.py     │ fetch_osworld.py            │
│  fetch_swe_atlas.py       │ fetch_swe_marathon.py       │
│  fetch_spheron.py         │ fetch_epoch.py              │
│  fetch_llmstats.py        │ fetch_evals_report.py       │
│  fetch_frontiercode.py    │ fetch_datacurve.py          │
│  fetch_mcp_atlas.py       │ fetch_bfcl.py               │
│  fetch_tbench.py          │ fetch_vals.py               │
│  fetch_zerobench.py       │ fetch_openrouter.py         │
│  artificialanalysis.py                                  │
└────────────────┬────────────────────────────────────────┘
                 │
┌────────────────▼────────────────────────────────────────┐
│               External Benchmark APIs                    │
├─────────────────────────────────────────────────────────┤
│  huggingface.co  │ Various research APIs  │ Others      │
└─────────────────────────────────────────────────────────┘

Output: llm.json (unified dataset)
        + model-name-mapping-*.json files (slug mappings)
        + benchmark-name-mapping.json files (benchmark aliases)
```

### Page Addresses

Every view of `llm.html` is a link. A model's page is `#model/<slug>`, a
comparison `#compare/<slug>,<slug>` with its radar axes in `?axes=` (a preset id
such as `coding`, or the keys spelled out; `axes=common` is the comparison-only
"Common benchmarks" preset — every benchmark all compared models have a score
on, re-worked out for whichever models the link names), and the
table carries its filters and sort in the same kind of query on a bare hash,
written as they change (with `replaceState`, so the back button is not flooded):

| Parameter | Filter | Example |
| --- | --- | --- |
| `q` | Search | `q=qwen` |
| `ref` | Closed reference models shown | `ref=1` |
| `models` | Compare-models selection, by slug | `models=glm-5-3,kimi-k3` |
| `hide` / `show` | Hidden benchmark columns, or the shown ones when that list is shorter | `show=openbench_index,coding_index` |
| `added` | Date-added window | `added=d30`, `added=y2026` |
| `sort`, `dir` | Sort column and `asc` direction | `sort=params&dir=asc` |
| `gpu`, `cards` | GPU model and card count | `gpu=RTX%205090&cards=2` |
| `vram` | Custom VRAM budget in GB | `vram=64` |
| `vendor` | GPU vendor alone | `vendor=AMD` |
| `reserve` | Reserved VRAM share in percent | `reserve=10` |

Only what differs from the default is written, so the untouched table has no
fragment at all, and an absent parameter always means its default: a pasted
link opens on the view it was copied from, whatever the reader had set before.
The "Leaderboard" link on a model page or a comparison returns to the table's
current address.

## Command Reference

### Data Collection & Synchronization

```bash
# Update all scores from all configured sources
./update.py llm.json

# One-time backfill of models[].scores_source: attribute stored scores to the
# first source (in the usual update order) whose current value matches, where
# no URL is stored yet. Dry-run first, then persist with -w.
./update.py --fill-source-urls
./update.py --fill-source-urls -w

# Fetch from specific benchmarks
./fetch_aa_coding_agents.py              # Coding Agent Index v2.1 and its FrontierCode 2.0, Terminal-Bench 4.1, SWE-Atlas-QnA-AA runs
./fetch_huggingface.py owner/model-name  # or the full card URL
./fetch_huggingface.py --all-models --format table   # every card llm.json points at
./fetch_deepswe.py                      # DeepSWE, mirrored by benchlm.ai
./fetch_frontierswe.py                  # both published boards, V2 and V1
./fetch_frontierswe.py --revision v1    # or pin one revision
./fetch_real_swe.py                     # Real-SWE, from Specific Labs' own board
./fetch_osworld.py                      # OSWorld-Verified, and OSWorld 2.0 releases 2026.06.24 and 2026.08.08
./fetch_osworld.py --board v2           # or one board (verified, v2)
./fetch_spheron.py
./fetch_swe_atlas.py
./fetch_swe_marathon.py                 # every published board: 1.0, 1.1 and 1.2
./fetch_swe_marathon.py --revision 1.2  # or pin one
./fetch_mcp_atlas.py                    # MCP-Atlas, from Scale's own leaderboard
./fetch_swe_bench_pro_v2.py             # SWE-Bench Pro V2 Full and Hard, from Scale's own leaderboard
./fetch_swe_bench_pro_v2.py --variant hard  # or one table (full, hard)
./fetch_zerobench.py                    # ZeroBench, the maintainers' own board only
./fetch_bfcl.py                         # BFCL v4 Overall Accuracy, from the Gorilla team
./fetch_llmstats.py
./fetch_openrouter.py --model openai/gpt-6-sol   # GPQA Diamond, median of OpenRouter's endpoint runs (retired: now fails, see below)
./fetch_openrouter.py --format names    # the catalogue ids the mapping is reviewed against
./fetch_evals_report.py
./fetch_epoch.py                        # Epoch AI's hub: its own GPQA Diamond and SWE-bench Verified runs, and its copies of nine boards
./fetch_epoch.py --benchmark osworld-2  # or one hub page (gpqa-diamond, deepswe, terminal-bench, os-world, hle, ...)
./fetch_epoch.py --format names         # the model groups the mapping is reviewed against
./fetch_datacurve.py                    # DeepSWE, from the benchmark's own site
./fetch_datacurve.py --all-configs      # every harness/effort row, not the best
./fetch_datacurve.py --revision 1.0     # one revision instead of every published one
./fetch_frontiercode.py                 # every revision and subset, each row labelled
./fetch_frontiercode.py --revision 1.0  # or pin one revision
./fetch_frontiercode.py --subset extended   # or one task subset (main, extended)
./fetch_tbench.py                       # Terminal-Bench 4.0, 3.0, 2.1 and 2.0 and Terminal-Bench-Science 0.1, from the benchmarks' own boards
./fetch_agents_last_exam.py             # Agents' Last Exam, Overall Pass Rate
./fetch_agents_last_exam.py --split full/last-exam   # or another tier, on its own scale
./fetch_programbench.py                 # ProgramBench Almost Resolved %, from the extended board
./fetch_gamedevbench.py                 # GameDevBench pass@1 % over 333 Godot tasks
./fetch_design_arena.py                 # Design Arena's game, 3D, Godot and Blender ratings, from OpenRouter's catalogue
./fetch_minebench.py                    # MineBench ratings, entries with 500+ votes
./fetch_gameatlas.py                    # GameAtlas Final score over 91 asset tasks
./fetch_worlds_arena.py                 # LLM 3D Worlds Arena ratings, one column per builder (Blender, three.js)
./fetch_hy3duniverse.py                 # Hy3DUniverse mean over its 45-task board
./fetch_blenderworld.py                 # BlenderWorld Overall over 223 Blender tasks
./fetch_kernelbench.py                  # KernelBench Mega mean speedup and the frozen Hard archive's mean % of roofline
./fetch_vals.py                         # every Vals AI board llm.json has a column for
./fetch_cybergym.py                     # CyberGym Level 1 and ExploitGym (6h, on target), model-focused rows only
./fetch_sec_bench.py                    # SEC-bench Pro, the 183-task 260505 snapshot vendors report
./fetch_deepcve.py                      # DeepCVE, mean reward per model and effort over all 110 tasks
./fetch_hle_diamond.py                  # HLE-Diamond, the maintainers' highest-effort, no-tools runs
./fetch_vals.py --benchmark swebench    # or pin one board
./fetch_vals.py --benchmark vibe-code-v1-1-1  # Vibe Code Bench 1.1.1, Vals' own benchmark
./fetch_vals.py --benchmark vibe-code   # Vibe Code Bench 1.1, archived since 1.1.1 superseded it
./fetch_vals.py --benchmark programbench  # ProgramBench, Vals' wider re-run of it

# Artificial Analysis' own list (update.py drives this; see Artificial Analysis API)
./artificialanalysis.py --open          # every open-weights model AA lists
./artificialanalysis.py --tier free -m gpt-oss-20b   # pin the free endpoint
./artificialanalysis.py --list-models --no-cache     # bypass the cached response
./artificialanalysis.py --publish-models _aa/models.json  # the admin page's slug list
./artificialanalysis.py --audit-page-fields          # page field names vs. the ones read (no key needed)
./audit_aa_checkpoints.py [--pages] [-w]             # rows reading another checkpoint's AA slug (no key needed)

# Update model name mappings from source APIs
./update_aa_coding_agents_mapping.py
./update_artificialanalysis_mapping.py
./update_bfcl_mapping.py
./update_deepswe_mapping.py
./update_frontierswe_mapping.py
./update_hle_diamond_mapping.py
./update_real_swe_mapping.py
./update_tbench_mapping.py
./update_agents_last_exam_mapping.py
./update_programbench_mapping.py
./update_gamedevbench_mapping.py
./update_minebench_mapping.py
./update_gameatlas_mapping.py
./update_worlds_arena_mapping.py
./update_hy3duniverse_mapping.py
./update_blenderworld_mapping.py
./update_kernelbench_mapping.py
./update_frontiercode_mapping.py
./update_huggingface_mapping.py
./update_llmstats_mapping.py
./update_mcp_atlas_mapping.py
./update_swe_bench_pro_v2_mapping.py
./update_osworld_mapping.py
./update_spheron_mapping.py
./update_swe_marathon_mapping.py
./update_vals_mapping.py
```

### Model Management

```bash
# Add a new model to llm.json (interactive CLI)
./add.py --json llm.json

# Edit existing model entries: params, context, url, creator, creator url,
# date added, license, license url -- the same fields add.py takes -- and any
# non-derived score
./edit.py --json llm.json [model-slug]
./edit.py -m devstral-2 --creator=Mistral --creator-url=https://mistral.ai/
./edit.py -m devstral-2 --license="Modified MIT License" \
          --license-url=https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512/blob/main/LICENSE

# ... and a score, which needs the page it was read from; --score-date
# defaults to today
./edit.py -m devstral-2 --swe-bench-verified=72.2 \
          --score-date=2026-08-06 --score-url=https://example.com/leaderboard

# ... and whether it takes images, where no source says so or one has it
# wrong (--pin keeps the answer through every refresh; see Vision Field)
./edit.py -m mai-code-2 --vision=no
./edit.py -m bonsai-2-27b --vision=yes --pin

# ... and a VRAM figure, where Spheron's is plainly wrong. The Spheron reading
# it replaces is pinned in spheron-vram-overrides.json and ignored until
# Spheron reports another (see GPU Fit Filter and Hosting Presets)
./edit.py -m mistral-large-4 --vram-fp16=2297 --vram-int8=1148 --vram-int4=574 \
          --vram-url=https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B \
          --vram-reason="Spheron reads A52B, the active count, as the total"

# Rename a model's slug in llm.json and every mapping file that names it
# (dry-run; -w to persist)
./rename.py glm-5.3 glm-5-3
./rename.py glm-5.3 glm-5-3 -w

# Render the table in the terminal (open-weight models only)
./llm-cli
./llm-cli --reference          # ... with the closed reference models too
./llm-cli --all                # every benchmark column, paged

# Remove models or prune invalid entries
./prune.py llm.json

# Synchronize score update timestamps, per-score source URLs and the history
./sync_score_dates.py llm.json

# One-time: seed models[].scores_history from llm.json's own git history
# (dry-run; -w to persist). Every committed revision is replayed through the
# same _history.sync() the writers use, so the entries it lays down obey the
# same rules. Already run; it is idempotent, and re-running it rebuilds the
# history from the revisions git still holds.
./backfill_history.py llm.json
./backfill_history.py llm.json -w

# Rebuild index_rankings (the Index Ranking Changes section) by replaying the last
# --days days of llm.json's first-parent revisions through _rankings.sync()
# (dry-run; -w to persist). A shallow clone needs the history fetched first.
./backfill_rankings.py llm.json --days 31
./backfill_rankings.py llm.json --days 31 -w
```

### Utilities

```bash
# Recompute the derived index columns, Coding, Tooling, Knowledge, Vision,
# Trust, Security and Gaming, and the OpenBench Index averaged from four of them
# (dry-run; -w to persist)
./derive_indexes.py llm.json
./derive_indexes.py llm.json -w

# Run every test_*.py, each file in its own process, and list what failed
# (traceback, captured output, the test's docstring). The daily "full tests"
# workflow runs it with --report _tests/report.json, which the admin page's
# Tests tab shows; the refresh itself runs only a few suites to stay quick.
./run_tests.py
./run_tests.py test_vals.py test_epoch.py

# The one suite that goes online: every fetcher update.py drives, run against
# its real source, failing on a non-zero exit, no rows, or a page reported gone
# (404, "fetch failed"). Skipped unless AI_BENCH_LIVE_TESTS=1, which the
# nightly run sets -- offline tests cannot see a source disappear.
AI_BENCH_LIVE_TESTS=1 ./run_tests.py test_live_sources.py

# Fill in missing source URLs for benchmark records
./fill_source_urls.py llm.json

# Ask for the dates and source URLs nothing can derive (dry-run; -w to persist)
./fill_missing_source_urls.py llm.json
./fill_missing_source_urls.py llm.json -w
./fill_missing_source_urls.py llm.json --list                  # report the gaps, ask nothing
./fill_missing_source_urls.py llm.json -m kimi-k3 -w           # one model only
./fill_missing_source_urls.py llm.json --only vram-source -w   # one kind of gap only

# Answer the queued questions directly, no proposal PR
#   Dry-run by default; -w to persist. All or nothing per batch.
./answer.py tbench "Fable 5.1" __unmappable__ -w
./answer.py --stdin -w < answers.json

# Render the queue the last unattended run left behind
#   markdown for the proposal PR, json for answer.py and the admin page
./pending_prompts.py pending-prompts.jsonl --format markdown
./pending_prompts.py pending-prompts.jsonl --format json --out _pending/pending.json

# Preview entries whose model looks released, and what cleaning each up means
#   --publish writes _pending/previews.json, the admin page's Cleanup tab
./preview_cleanup.py
./preview_cleanup.py --publish

# Check for newly added/dismissed models
#   [y] add it, [n] never ask again, [q] stop asking. Every run first carries
#   out whatever check_new-decisions.json already says -- see below.
./check_new.py

# Weight status (open / upcoming / closed) of some names, or the whole index
./_openness.py "Kimi K3" "GPT-6 Astra"
./_openness.py --refresh
# Override it by hand (written to weights-overrides.json; 'auto' clears)
./_openness.py --set upcoming "Some Model 2"
```

## Key Workflows

### 1. Adding a New Benchmark Score to an Existing Model

1. **Fetch** the data from the benchmark source (`fetch_*.py`)
2. **Map** the benchmark's model name to canonical slug (via `*_mapping.py`)
3. **Merge** into the model's `scores` dict (handled by fetch scripts)
4. **Update timestamp** (automatic via `stamp_score_updated()`)

### 2. Adding a New Model

```bash
./add.py --json llm.json
```

Interactive prompt guides you through:
- Model name and aliases
- Weights/licensing info
- Openness classification
- Optional manual score entries

Every add also sweeps the mapping files for rows that should have named this
model all along, interactive or not — `_remap.py`, and it is the one part of
the add that an unattended answer from the admin page gets too. A source name
is asked about once and the answer is never revisited, so a row mapped onto the
nearest model while the right one did not exist stays there: llm-stats
publishes `ling-3.0-flash-fin`, the index had no Fin model, the row went to
`ling-3-0-flash`, and when `ling-3-0-flash-fin` was added months later nothing
went back to look. Two models' scores folded into one row — `keep_best_row`
takes the higher of them, and llm-stats writes fill-only, so the wrong number
would never have been overwritten — and the next run turned red, because
`test_propose.py` replays every mapping through the matcher and refuses a
proposal that contradicts one.

The sweep moves a row only when its source name matches the new model by
normalized equality **and** it currently names a different model: that is the
case the test forbids outright, so it is wrong by construction. A name that
merely looks similar is somebody's judgement and is left alone. So is a row
parked on `__unmappable__`, `__pending__` or `__closed_weights__`, which is an
answer about whether the row belongs here at all — SWE-Rebench maps its
`gpt-oss-120b-high` row onto `gpt-oss-120b` and parks the plain one, and
whether that keeps two rows from folding into one model or is an oversight is
not for a sweep to guess. Those are printed instead, so a human can look.

Which files are searched is `_rename.value_routes()`, the same reading of
`propose.ROUTES` a rename goes by, so a source added to that table is covered
the day it is added; each file is written through its own `add_*_mapping`
writer, so it keeps its own formatting and stays frozen in collect mode like
every other mapping write.

### 2b. Deciding a New Model Unattended

`check_new.py` asks one question per newly released Artificial Analysis model:
add it, or never offer it again. The scheduled GitHub Actions run cannot answer
either, so it queues the question.

A closed-weights release is asked about too, under its own kind
(`new-closed-model`): carry it as a reference model (see `_reference.py`), or
never offer it again. `propose.py` never adds one, and `--open-only` leaves them
out of the run.

> **The proposal PR is opt-in.** Answers now go through the admin page or
> `answer.py` (below), and the queue is published to `_pending/pending.json` on
> every successful refresh, so the questions survive without a PR carrying them.
> Nothing automatic opens one: tick `propose` on a manual `workflow_dispatch` to
> get one back. That is worth knowing if the admin host is ever down, since the
> PR is then the only way to answer without a terminal.

When asked for, `propose.py` turns the queue into a PR that carries **both**
answers:

- the model itself, added to `llm.json` with metadata prefilled from AA and null
  scores — merge as-is and that is the "add";
- a line in `check_new-decisions.json`:

  ```json
  { "some-new-model": "__added__" }
  ```

  Flip it to `__ignored__` — the PR attaches a clickable suggestion for exactly
  that — and the next run removes the entry from `llm.json` again and records
  the slug in `check_new-dismissed.json`, so AA never offers it.

Both are applied by `apply_decisions()` (`_new_models.py`) at the top of the
next `check_new.py` run, *before* any score is fetched, so an ignored model is
gone before a mapping or a score can attach to it. The entry is dropped once
acted on; a value that is neither sentinel is left in place and reported rather
than guessed at.

### 2c. Answering Without a Pull Request

The proposal PR is one way to answer the queue. `answer.py` is the other: it
applies a batch of answers directly, through each source's own writer, with no
PR anywhere in it.

```bash
# One answer, by hand
./answer.py tbench "Fable 5.1" __unmappable__ -w

# A batch, as JSON
./answer.py --stdin -w < answers.json
```

Dry run by default, like everything else here, and a batch is all or nothing —
one bad record and nothing is written, because half an answered queue is the
outcome nobody could reconstruct afterwards.

The record shapes live in `_answers.py`, which reuses `propose.ROUTES` and
`build_universes()` so the answer space is exactly the proposal space. It
assumes its input came from outside the repository and refuses rather than
sanitises: a route is a key of the hard-coded table and never a module or a
path, `__pending__` is refused everywhere (it is a parking marker, and writing
it over a decision re-queues that name for good), an empty universe refuses
rather than admits, and only a question the queue actually asked can be
answered at all.

Two shapes are worth knowing because the obvious version is wrong:

- **Adding a model is `model-add`, not `{"answer": "__added__"}`.**
  `apply_decisions()` keeps `__added__` only for an entry already in `llm.json`;
  for a slug that is not, it clears the line without dismissing it, and
  `check_new.py` offers the model again on the next run and every run after
  that. `model-add` runs `add.py` and *then* records `__added__`, which is the
  pair `propose.py` already uses.
- **The Artificial Analysis mapping runs the other way round.** Its keys are
  `llm.json` model names and its values are AA slugs, one or a list, so both
  ends are checked against different universes.
- **Adding a model comes in two shapes.** `model-add` answers a queued
  `check_new.py` question — the slug is one Artificial Analysis published, and
  the gate is that the queue actually asked. `model-create` is the other
  direction: a model no source has offered, typed in by hand, so there is no
  question to check it against and the guard is the name having to be a slug,
  the entry having to be new, and every metadata value being one its field
  accepts. Both run `add.py`; only the first records `__added__`, because only
  the first answers a question somebody asked.
- **A `model-rename` is not an edit of the `name` field.** The name is a
  model's identity: every source's mapping file points at it, the AA mapping is
  keyed by it, and `update.py` reads AA directly for a model whose name *is* an
  AA slug. `_rename.py` moves all of that at once, and a name left behind in a
  mapping file would not fail — it would silently stop matching.
- **A `model-edit` may say when its scores were read and from where.**
  `score_date` and `score_url` stamp `scores_updated` and `scores_source` for
  the scores in that record — one date and one page for all of them, since
  `edit.py` stamps what a run changes. Left off, `edit.py`'s own defaults apply:
  today, credited to nobody, which is `RANK_HAND_ENTERED` and so overwritable by
  every scraper. Naming the page moves the value onto that page's rung instead.
  Both are refused with nothing to stamp them on, a date in the future is
  refused, and a page has to be a URL rather than free text.

### 2d. The Admin Page

`_admin/` is the same queue as a web page, for answering from somewhere that is
not a terminal. It renders `_pending/pending.json`, you tap an answer, and it
dispatches `update-benchmarks.yml` with the batch as an input; the run applies
it with `answer.py` and pushes to `main`.

Its **Models** tab edits every field `add.py` asks for plus any non-derived
score and adds a model nothing offered (new Artificial Analysis releases are
answered on the Queue, beside the board names that list them), and a model whose
slug Artificial Analysis never adopted can be renamed onto AA's own — the
suggestions come from AA's model list, which `api.php` fetches with an optional
key in its config. See [A hand-added model meets Artificial
Analysis](#a-hand-added-model-meets-artificial-analysis) for which of those a
given model needs.

Its **Cleanup** tab is, first of all, for the day a preview is released: `hy4-preview` once
Tencent ships Hy4. The release's boards are mapped onto the preview entry, but
which number then wins is each source's rung in `_precedence.py`, not which is
newer, so the preview card's numbers outlive the release card's (both are
fill-only), and a board mapping both rows reads either. `_preview_cleanup.py`
lists every such entry, with the evidence it was released, and the tab turns
each into one `preview-cleanup` record: a rename, the new URL, keep / re-credit /
clear per score, and which preview mappings to park. A case that is not one is
checked off into `preview-cleanup-done.json`. See
[the admin README](_admin/README.md) for each decision.

The cards it has dispatched stay disabled until that run is no longer in flight.
The queue is only republished when the run pushes, so a question just answered
is still listed, and answering it twice is not a wasted tap: the second record
carries the same `if_previous`, so `answer.py` rejects it as stale — and a batch
is all or nothing, which takes every other answer in the sitting with it.

It is not on the published site. Pages runs Jekyll here (there is no
`.nojekyll`), and Jekyll does not copy `_`-prefixed paths into the built site —
already why `_matching.py` and its siblings 404 there. `test_answers.py` asserts
the `.nojekyll` stays absent, since adding one would publish both `_admin/` and
`_pending/`.

Deployment, the token's scope and why it is scoped that way are in
`_admin/README.md`.

### 3. Updating All Benchmarks

```bash
./update.py llm.json
```

This orchestrates:
1. Runs all `fetch_*.py` scripts
2. Runs all `update_*_mapping.py` scripts
3. Merges results into `llm.json`
4. Updates timestamps

### Source precedence

Most columns have more than one publisher — 32 of them carry values from two or
more sources — so every refresh has to decide whose reading lands. Each source
is declared with a **rank** in `_precedence.py`, and `apply_score()` refuses a
write whose source is outranked by the one already credited with the stored
value. Rank is matched against the page in `scores_source`, so the decision is
made from what is in the file rather than from what ran, and the result does not
depend on which ingests ran or in what order — the property `keep_best_row()`
already gives row collisions inside a single source.

| Rank | Source | Why there |
| --- | --- | --- |
| 0 | **Artificial Analysis** (API, model pages, official social posts) | AA replaces every other source and refreshes its own scores. An equal AA score also takes source attribution, protecting it from later non-AA writes. |
| 1 | **Artificial Analysis Coding Agent Index** | AA's own runs with each model under its vendor's coding agent (Claude Code, Codex, …). It shares FrontierCode 2.0 with the model pages, which run AA's single harness, so the two disagree by design (and Terminal-Bench 4.1, which the pages also run since Intelligence Index v5.0.2). Since 2026-10-03 the model pages rank above it, so AA's single-harness run lands wherever both report, whichever ingest ran last: a column that compares models should hold the harness fixed, and the vendor agents do not. The index fills what the pages leave empty — FrontierCode 2.0 and Terminal-Bench 4.1 for a model AA has not run itself, its SWE-Atlas-QnA-AA column (`swe_atlas_qna_aa`, which no other source writes), and the index itself (`aa_coding_agent_index_2_1`) — and outranks every benchmark site there, tbench.ai's 4.1 board included. |
| 2 | **The benchmark's own leaderboard** — Toolathlon, Scale (MCP-Atlas, SWE-Atlas, SWE-Bench Pro V2), Gorilla BFCL, OSWorld (Verified and 2.0), DeepSWE/Datacurve, FrontierSWE, Specific Real-SWE, Cognition FrontierCode, SWE-Marathon, Terminal-Bench, Agents' Last Exam, ProgramBench, GameDevBench, MineBench, GameAtlas, LLM 3D Worlds Arena, Hy3DUniverse, BlenderWorld, kernelbench.com, cybergym.io (CyberGym, ExploitGym), SEC-bench Pro, HLE-Diamond's announcement post, Vals AI *for Vibe Code Bench and CyberBench only* | First-party for the column it publishes. No two members publish the same column, so their relative order is unobservable and none is declared. A board publishing several revisions of itself is first-party for each of their columns. |
| 3 | **Third-party runs** — Vals AI *for the boards it re-runs* | Vals runs every model itself, on its own harness, so its numbers are measurements — but of benchmarks it does not own, which is what keeps it off rank 2. Vibe Code Bench and CyberBench are Vals' own benchmarks, so those pages are first-party leaderboards and rank 2; `fetch_vals.VALS_OWN_BENCHMARKS` draws the line, per board rather than per source. |
| 4 | **Curated third parties** — evals.report, benchlm.ai | Compilers of results someone else produced. evals.report keeps only Official and Verified rows (`TRUSTED_STATUSES`); benchlm.ai mirrors Datacurve's DeepSWE board with no status of its own. They used to share a rank with Vals, and on `mmlu_pro`, which evals.report and Vals both publish, the stored value was whichever ran last — a `--skip-vals` run left a different number than a full one. |
| 5 | **Cross-benchmark aggregate** — llm-stats | Republished numbers nobody in the chain ran. Fill-only — it writes a null, a value from a custom source (below), a value credited to the same page it is reading, which is that page refreshing its own number, or an OpenRouter or Epoch AI value (ranks 6 and 7); never another fetcher's. |
| 6 | **OpenRouter's endpoint runs** (`fetch_openrouter.py`, GPQA Diamond only; **retired 2026-11-27**, so only the values it already wrote hold this rank — [why](#openrouter-is-retired-as-a-gpqa-diamond-source)) | OpenRouter ran GPQA Diamond against every provider endpoint serving a model; the score is the median of those runs, with the router's own run and failed runs left out -- a 0, or anything at or under the 25% a four-option guess scores, which is a broken endpoint rather than a weak model (one such run halved Ling-3.0-flash-Fin's two-run median to 39.6). A measurement, but of whatever each provider deploys — quantized, on its own stack, sometimes broken — so it typically reads 1–7 points under the AA run of the same model. It seeds the column for models nobody else measures, and every other fetcher takes it over: the ranks above by rank, llm-stats' fill-only ingest by the one exception fill-only makes (`_precedence.yields_to_fill_only`). It is not fill-only itself, so it replaces an Epoch AI value, a model card's number and a hand entry. **Design Arena's ratings** (`fetch_design_arena.py`) cite OpenRouter's model pages and hold this rank too: a copy of someone else's votes, so second-hand in [the Gaming index](#gaming-index). |
| 7 | **Epoch AI's Benchmarking Hub** (`fetch_epoch.py`) | Epoch's own GPQA Diamond and SWE-bench Verified runs, and its copies of nine other boards. A second source for every column it feeds: it fills a cell nobody better reports and yields to every rank above, llm-stats' fill-only ingest included (the `yields_to_fill_only` exception OpenRouter has). That is what makes it safe to read files whose rows are not all what the column holds — see [what it contributes](#what-epoch-ai-contributes). Not fill-only, so it replaces a model card's number and a hand entry. |
| 8 | **Model cards** — Hugging Face | A lab's own report under its own prompts and settings. Fill-only like llm-stats, on the same terms but without the OpenRouter and Epoch exception, so it never replaces their values. It shared a rank with llm-stats until OpenRouter was read; neither ever replaces the other's value, so the split changed nothing between the two, and where they overlap llm-stats runs first and so claims the gap. |
| 9 | **Hand entries** (`add.py`, `edit.py`) | The page the entry cited — `edit.py --score-url`, or the admin page's score card — which is required for every score written, and `test_hand_sources.py` holds llm.json to it: in a column no scraper reaches a hand entry is the column's only word, so the page is all a reader can check it by. A hand entry seeds a column until something measures it, and any scraper may overwrite it. What counts as hand-entered is decided by URL, not by who wrote it: every fetcher's pages are known (`RANKED_PREFIXES` is built from their URL constants), so a stored page outside them is a custom source (`_precedence.is_fetcher_source`). Every fetcher replaces a custom-sourced value, the fill-only aggregates included, and one reporting the same number takes over its credit without restamping its date. A hand entry that cites a fetcher's own page — a Hugging Face card, say — ranks as that fetcher instead. Citing the leaderboard a number was actually read from puts the value on that leaderboard's rank instead of this one. |

Two sources on the same rank may still overwrite each other, which is what lets
a source refresh its own value: rank blocks a write only when the stored value
came from a *strictly* better-ranked source.

Rank also stops mattering once a source drops a score. A value credited to a
fetcher's page (`_precedence.is_fetcher_source`) whose page was read in this run
but no longer reports it -- the model removed from the board, or re-run under a
new label -- may be replaced by any other fetcher that reports it in the same run,
fill-only aggregates included (`update.replace_dropped_scores`). It runs once
after every ingest, so ingest order does not matter, and the best-ranked
candidate wins. A score is never nulled for going unreported: with no candidate
it stays. A failed fetcher drops nothing: a page not read at all (a failed or
skipped fetch), every page an ingest step read before it raised, and a Hugging
Face card whose metadata could not be loaded (`"partial": true` from
`fetch_huggingface.py`) are all excluded. So is an AA model page for a column
this run's AA data carried for no model at all: MMLU-Pro comes only with the
API record (the model pages do not carry it), and an answer without it says
nothing about any one page. AA-LCR and the tau benches were in the same place
until the free tier dropped them; they are read off the model pages now, which
do say something about each page. Nothing carries over between runs.

The Coding Agent Index is not fill-only, and at rank 1 it sits just under the
model pages: where both AA surfaces report a column, the model-page run lands
whether or not the agent ingest ran, and in either order. Where the pages report
nothing, the agent run fills the column. Missing results never erase
stored scores.

tbench.ai's 4.1, 4.0, 3.0, 2.1 and 2.0 boards each rank 2 for their own column (on 4.1 under the Coding Agent Index, rank 1, which runs it too), as
does its Terminal-Bench-Science 0.1 board for `terminal_bench_science_0_1` —
a sibling benchmark on the same Harbor Hub (70 research-workflow tasks written
by working scientists), not a Terminal-Bench revision. AA runs Science too,
under mini-SWE-agent where the board runs vendor agents, so as on 4.0 AA's
number lands wherever both report and the board (then Vals AI, rank 3) fills
the rest; AA's page field names no version, so `AA_VERSION_GATES` holds it to
the 0.1 its evaluation page states. AA moved both its 4.1 and its Science runs
to mini-swe-agent 3.1.0 with context compaction in Index v5.1.1 (December
2026). The tasks and verifiers are the same, so the columns stayed: 20 of 142
and 21 of 99 scores rose, by a median of 1 and 1.5 points, and none fell. AA does
not say whether the unchanged ones were run again. The 2.1
board ranks every agent together (Codex, Claude Code, Cursor CLI, Gemini CLI,
Terminus 2), while the `terminal_bench_2_1` column is the Terminus-2 run, so
only Terminus 2 rows feed it (`fetch_tbench.REQUIRED_AGENT`); a model the board
lists under a vendor's agent alone gets nothing from it.
`fetch_tbench.py` reads them from the Harbor Hub function the site's version
picker calls, since the server-rendered page only ever carries the current
board. On 2.0, which takes outside submissions, only verified single-model rows
are read.

The rungs are where they are because of what actually disagrees. Where both a
first-party run and a self-report exist for one model they differ by a point or
two, and `bfcl_v4`, `frontiercode_1_1`, `swe_marathon_1_1` and
`deepswe_1_1` each carry both, so the run has to be the one that lands. IFBench and MMLU-Pro
are the two columns where AA and evals.report both measure and the ranking
therefore changed an outcome: before it, precedence was the order `main()`
happened to call the ingests, so a run that skipped evals.report left AA's
numbers and the next full refresh replaced them — a 17-value round trip
(commits `2ab9ab0`…`0c24cc9`). SWE-bench Multimodal, ZeroBench, MathVista-mini
and CharXiv Reasoning sit the other way round and need no exception: nothing
first-party is scraped for them, so evals.report leads at rank 4 unopposed, with
the model cards filling gaps beneath it. CharXiv is the thinnest case of the
four — evals.report has only two trusted open-weight rows there, so in practice
the cards carry the column and rank 4 confirms two of its values rather than
leading it.

### What Vals AI contributes

Vals AI runs the models itself rather than collecting what labs report, and it
publishes a standard error, a latency and a cost per test beside every accuracy.
For the boards it re-runs that makes it a second uniform run of a column that
already has a publisher, so it never leads one: at rank 3 it fills gaps under
Artificial Analysis and under each benchmark's own board, and displaces the
compilations (evals.report) and model-card self-reports below it. Its *own* benchmarks are the exception, and
`fetch_vals.VALS_OWN_BENCHMARKS` names them: for a board Vals authored, runs and
solely publishes — [Vibe Code Bench](#why-vibe-code-bench-enters-at-075) and CyberBench today —
the Vals page is the benchmark's leaderboard, so it ranks 2 with the other
first-party boards. The line is drawn per board, not per source.

Fifteen of its boards name a column `llm.json` tracks — the table lives in
`fetch_vals.BENCHMARKS`, and adding an entry there is all it takes to ingest one
more:

| Vals board | Column | Note |
| --- | --- | --- |
| `swebench` | `swe_bench_verified` | Titled "SWE-bench Verified"; the metadata slug is the bare `swebench` |
| `terminal-bench-4-1` | `terminal_bench_4_1` | The current revision (2026-12); the slug names it, so no pin is needed |
| `terminal-bench-4` | `terminal_bench_4_0` | Archived since 4.1 (`fetch_vals.ARCHIVED`), still read for its field; version-pinned: the slug names the major and stops there, see below |
| `terminal-bench-2-1` / `terminal-bench-2` | `terminal_bench_2_1` / `terminal_bench_2_0` | Each page stamps its own version, so neither can be read as the other |
| `lcb` | `livecodebench` | Vals' own implementation |
| `gpqa` | `gpqa_diamond` | |
| `mmlu_pro` | `mmlu_pro` | |
| `aime` | `aime_2025` | Read at the `aime_2025` *task*, not the board's "overall" — see below |
| `vibe-code-v1-1-1` | `vibe_code_bench_1_1_1` | Vals' own benchmark, so it ranks 2 rather than 3; the current revision (2026-11), version-pinned, see below |
| `vibe-code` | `vibe_code_bench_1_1` | The revision 1.1.1 superseded, archived but still read for its wider field (`fetch_vals.ARCHIVED`); version-pinned |
| `programbench` | `programbench_almost` | Read at the `almost` *task*, not the board's "overall" — see [below](#why-programbench-enters-at-050) |

One board is deliberately **not** read. Vals' "MMMU Pro" (slug `mmmu`) says of
itself "We based this benchmark on the standard 4-option multiple-choice
format", and the `mmmu_pro` column is the 10-option set, which reads several
points lower for the same model. It fed three cells before that was noticed
(Claude Fable 5.1, GLM-5.3 Flash, Qwen3.8 Max); they were cleared on
2026-10-08, and the board is archived upstream besides.

The AIME board is the one that needs a task override. Vals runs the 2024 and
2025 exams as two tasks of one board and its "overall" is the pair pooled, while
`llm.json` keeps a column per exam year. Writing the pooled number into
`aime_2025` would be exactly the revision blend the versioned columns exist to
prevent, so `fetch_vals.TASKS` pins that board to its 2025 task and the 2024 half
is dropped. The board is archived upstream, so it fills the models it measured
and never moves again.

Model names are Vals' own `<provider>/<model>` paths, the shape the Spheron
mapping already uses, because the leaderboard payload publishes no display name
and the path is the only stable identity on offer. The provider half names the
API Vals called rather than the model — the same weights arrive as
`fireworks/gpt-oss-120b` where another source says `gpt-oss-120b` — so the path
is the mapping key, but every comparison against another source's name (the
review candidates, the [openness index](#openness-classification)) is made on the
model half alone.

The `programbench` board is the other one that needs a task override, and for a
different reason than AIME's. Vals mirrors all three of ProgramBench's readings
plus an "overall", so on that board the task *is* the metric, and the one this
file stores is Almost Resolved: `fetch_vals.TASKS` pins it to `almost`, and the
column is called `programbench_almost` so the choice is legible in the key
rather than only in prose. Which reading, and why, is
[worked through below](#why-programbench-enters-at-050); the short version is
that the authors' primary metric puts 14 of 22 models at zero, and the raw pass
rate they rule out as "extremely misleading" is stored nowhere here.

Two boards need a version pin. Vals stamps a version into every board's metadata
but names only some of its slugs after it: `terminal-bench-2-1` and
`terminal-bench-2` are two pages, so a re-run shows up as a new URL and the slug
check catches the swap, while `vibe-code` is a single page that has already been
revised in place once: 1.1 rewrote the authentication and dummy-payment
instructions in the specifications and gave the browser evaluator new tools, and
it did so at this URL, with nothing but the stamped version to say a re-run had
happened. Writing a future v1.2 into `vibe_code_bench_1_1` would be exactly the
revision blend the versioned columns exist to prevent, so
`fetch_vals.VERSIONS` pins the board to `"1.1"` and a mismatch refuses it rather
than filing new numbers under the old column.

That revision did eventually come, and not in place: Vals published v1.1.1 at
`vibe-code-v1-1-1` in November 2026 ("upgrades the grader, requires every
substep to pass, and fixes ambiguous tests") and archived the 1.1 page. The new
slug feeds `vibe_code_bench_1_1_1`, pinned to `"1.1.1"` all the same, since a
re-grade of the re-grade is the kind of fix that can land in place. The 1.1
page is still read: it scores 134 models against 1.1.1's 51 (63 against 41 in
this file), and `derive_indexes.REVISION_FALLBACKS` carries the models on 1.1
alone onto 1.1.1's scale (Spearman 0.936 over the 41 on both, factor about
0.80). `fetch_vals.ARCHIVED` lists it, so the live supersession check expects
its banner and checks the successor is read instead.

`terminal-bench-4` is pinned for the half of that reason it shares. Its slug
names the major and stops there, so unlike 2.1 — which tbench.ai gave a page of
its own — a 4.1 re-run has a URL it could arrive at unannounced, and the column
it would land in is spelled `terminal_bench_4_0`. The pin is therefore `"4.0"`,
and a 4.1 refuses the board instead of being read as 4.0; if Vals does give 4.1
a page, that is a new row in `fetch_vals.BENCHMARKS`, not a bumped pin. Boards
whose slug carries their full version are not in that table and are not checked.

Vals publishes far more boards than this reads. Its industry suites (Finance
Agent, LegalBench, Harvey's legal agent benchmark, MedQA, the tax and mortgage
evals), the indexes it composes from them (the Vals Index, the Multimodal Index,
the Time Horizon Index) and the academic and agentic boards no column tracks
(MATH 500, MGSM, IOI, CyberBench, SRE Bench, SkillsBench, Code Migration,
ProofBench, SAGE, VoiceCodeBench) are all deliberately
absent: a board is ingested when `llm.json` has a column for it, and a column
arriving later is one row in `fetch_vals.BENCHMARKS` away. One board is worth
naming because it reads like an ingested one and is not: `vcb-1-100`, "Vibe Code
Bench 1-100", is a separate benchmark with a family of its own, asking whether a
model can *extend* a working application across a long sequence of dependent
requests, where `vibe-code` asks whether it can build one from scratch.

The mapping keys are paths, and two paths can be two models. Vals lists
`fireworks/deepseek-v3p2` beside `fireworks/deepseek-v3p2-thinking`, and
`deepseek/deepseek-v4-pro` beside `deepseek/deepseek-v4-pro-0813`, on the same
board — a hybrid's two modes and two releases of one family, telling themselves
apart by a suffix. update.py keeps the best score across every path that reaches
a slug, which is right for one model served by two providers and wrong for two
models, so `test_vals.py` holds the mapping to one path per `llm.json` row and
asks for a reason in `ALLOWED_DOUBLE` where a model really does arrive twice.

### What Epoch AI contributes

[Epoch AI's Benchmarking Hub](https://epoch.ai/benchmarks) publishes its whole
dataset as one download, `benchmark_data.zip`, under CC BY 4.0: free to reuse
with credit, which `llm.json`'s [`credits`](#llmjson-format) carries and
`llm.html` prints. Every CSV in it is a row per model *configuration*
(`glm-5.2_max`), and `model_metadata.csv` names the model each belongs to — its
model group, `GLM-5.2` — and whether its weights are open. The mapping
(`model-name-mapping-epoch-to-artificialanalysis.json`) is keyed by the group,
so one entry covers every reasoning effort and provider copy; the best
configuration wins, as on every board, and Epoch's own open-weights verdict is
what `update_epoch_mapping.py` records closed weights by. Dated re-releases fold
onto the base model the way the other mappings fold them (`DeepSeek V4 Pro
0813` → `deepseek-v4-pro`), and Epoch's plain `DeepSeek-R1` is the January
release, not the R1-0528 that `deepseek-r1` is, so it stays unmapped.

It is a **second source** for every column it feeds, ranked 7 — right above the
model cards ([source precedence](#source-precedence)). Anything else that
reports a model takes the cell over, llm-stats' fill-only ingest included, so
the hub fills gaps and never decides a column someone better covers. Twelve
files are read:

| Hub page | Column | What it is, and where it differs from the column |
| --- | --- | --- |
| `gpqa-diamond` | `gpqa_diamond` | Epoch's own run, "Best score (across scorers)" |
| `swe-bench-verified` | `swe_bench_verified` | Epoch's own run, same score column |
| `deepswe` | `deepswe_1_1` today | Copy of Datacurve's board; revision from the page title, "DeepSWE v1.1" |
| `frontierswe` | `frontierswe_2_0` today | Copy of the FrontierSWE board; "FrontierSWE (v2)" |
| `frontiercode` | `frontiercode_1_1` today | Copy of Cognition's **Main** board ("Our chart reports the Main score … using only the current 1.1 revision") |
| `terminal-bench` | `terminal_bench_2_0` | Rows citing the 2.0 board only. The file mixes the board's unverified submissions (64 rows) in with its verified runs and cannot tell them apart; the column is read from the verified runs, so an unverified number stands only until the board, Vals or AA reports that model |
| `os-world` | `osworld_verified` | The board's rows at a step budget of 100 or less, already in percent; a vendor announcement the file carries is dropped |
| `osworld-2` | `osworld_2_0_2026_06_24`, `osworld_2_0_2026_08_08` | Each model's newest runs, with no release on row or page. Each row is filed under the release of the one official-board run with the same model, reasoning setting, tool setting and binary accuracy (full set, 500 steps); a row matching none, or only a release with no column (2.1), is dropped and counted on stderr |
| `hle` | `hle` | The full set, about a tenth multimodal, where the column is AA's text-only run (Fable 5.1: 46.5 here, 59.1 on AA) — so a hub number stands only where AA has not measured the model |
| `critpt` | `critpt` | Artificial Analysis' board as Epoch last copied it; AA's own reading outranks it |
| `scicode` | `scicode` | Artificial Analysis' board as Epoch last copied it, which Epoch describes as the subproblem accuracy — the same number `artificialanalysis.py` stores here |
| `exploitbench` | `exploitbench` | Copy of exploitbench.ai's board, whose own data is inlined in a hashed JavaScript chunk. Plain-regime rows only: each model is also listed under AutoNudge, where the harness keeps prompting the agent (see [Cybersecurity](#cybersecurity)) |

The CSVs of the revision-split mirrors name no revision, and a source that does
not say which revision it measured does not write to a revision column
([below](#benchmarks-that-publish-more-than-one-revision)). Epoch's page for
each does, so `fetch_epoch.py` reads the revision off the page on every run —
the title first, then the methodology's "the current X revision" — and files the
rows under `known_revision_key()`'s column. A page that names no revision, or one
`llm.json` has no column for (a DeepSWE v1.2), drops that benchmark with a
warning rather than filing it next door. Checked against the boards themselves
when it was added: DeepSWE matched Datacurve's v1.1 artifact row for row,
FrontierSWE the V2 board on every model both list, FrontierCode Cognition's 1.1
Main block on 15 of 16, and all sixteen OSWorld 2.0 rows found their release.

When it was added the hub matched 71 `llm.json` models and wrote five scores:
`gpt-5-6-sol` FrontierSWE 2.0 32.2 (the only source attributing the board's
"GPT-5.6" row, which the FrontierSWE mapping leaves unmapped), SciCode for
`glm-4-6` (38.4) and `mimo-v2-flash` (25.9), Terminal-Bench 2.0 for
`qwen3-5-9b` (9.2), and Terminal-Bench 2.0 for `qwen3-6-35b-a3b`, where a board
run at 23.0 replaced the 51.5 the model card claims. Everywhere else it
confirmed what a better rank already carries — an equal number from a
lower-ranked source keeps its credit — and it stands ready as the second source
for those columns.

### Tool Use and Instruction Following

Three columns cover function calling, MCP tool use and instruction following.
None has a single publisher, so each is assembled from the sources that measure
it, in the precedence order above:

| Column | Leading source | Gap fillers |
| --- | --- | --- |
| **BFCL v4** (`bfcl_v4`) | `fetch_bfcl.py`, the Gorilla team's own leaderboard (`data_overall.csv`, Overall Accuracy) | evals.report's `bfcl` table, then Hugging Face model cards |
| **MCP-Atlas** (`mcp_atlas`) | `fetch_mcp_atlas.py`, Scale's own leaderboard runs over all 1,000 tasks | None: [it is one configuration](#mcp-atlas-is-one-configuration), and only Scale can run it |
| **IFBench** (`ifbench`) | Artificial Analysis, which runs Ai2's benchmark itself (`ifbench` in the API's evaluations, with the model page as fallback) | evals.report's `ifbench` table, then Hugging Face model cards |

Two version traps are handled in the benchmark-name mappings rather than by
hoping the labels agree:

- **BFCL v4 is its own series.** V4 grew the benchmark from tool calls to
  agentic evaluation, so `huggingface-benchmark-name-mapping.json` maps only the
  v4-labelled aliases (`BFCL v4`, `BFCL-V4`, `BFCLv4`) onto `bfcl_v4` and leaves
  `BFCL v3`, `BFCL(avg v1&v2)` and a bare `BFCL` unmapped — the same rule
  Toolathlon-Verified gets.
- **Toolathlon is two score series under one name.** The column is the
  Toolathlon-Verified series (108 tasks); the original series reads far lower
  for the same model (GPT-5.6 Sol 58.0 there, 74.9 on Verified), and llm-stats'
  flat `toolathlon` field mixes the two. `fetch_llmstats.py` therefore reads
  Toolathlon off llm-stats' boards instead, keeping only rows whose note says
  "Verified" (`BOARD_METHOD_FILTERS`), plus the separate `toolathlon-verified`
  board. The three GPT-5.6 values the flat field had supplied were pre-Verified
  numbers and were cleared on 2026-10-08. Where a variant is stated only
  outside llm-stats' note (a system card, a tech report), the single score is
  ruled out in `fetch_llmstats.SCORE_EXCLUSIONS`, with the sentence that says
  so: GPT-6 Astra's three cyber numbers and Atria's context-managed BrowseComp.
  The same table holds a score whose note names the variant but whose column
  is read off the flat field, where no note reaches: Mistral Large 4's 91.8
  "SciCode", which the note calls SciCode-Verified from Mistral's preview
  post (AA and Epoch put the preview at 54.2 on SciCode itself).
- **MCP-Atlas is not MCPMark.** `MCPMark` and `MCP Mark Verified` are a
  different benchmark and stay unmapped. No MCP-Atlas spelling from a card
  maps either, for the reason below.
- **A parenthetical on a Scale row is not always the effort.** Scale labels a
  row `claude-opus-5 (xhigh)` but also `gpt-5.6 (sol)`, and only the first is a
  run setting: Sol, Luna and Terra are three models with three slugs here.
  `fetch_mcp_atlas.py` therefore drops a parenthetical only when every token in
  it is a known modifier, and keeps the rest in the key (`gpt 5.6 sol`).
  Stripping it collapsed all three onto `gpt 5.6`, which maps to no one slug
  and so was answered `__unmappable__` — the board's Sol row could not reach
  llm.json at all. `fetch_zerobench.py` applies the same rule to the same
  problem. A label that names the variant nowhere, as FrontierSWE's bare
  `GPT-5.6` row does, stays unmappable, and correctly so.
- **Terminal-Bench is four columns, and only a versioned label picks one.**
  `terminal_bench_4_0`, `terminal_bench_2_1`, `terminal_bench_2_0` and
  `terminal_bench_hard` are separate series — 4.0 alone removed 8 tasks and
  changed the resource budgets — so the alias file maps only labels that name a
  version (`Terminal-Bench 4.0`, `harborframework/terminal-bench-4.0
  (terminalbench_4)`, `Terminal Bench 2.1 (Terminus-2)`, …) and leaves a bare
  `Terminal-Bench` and `TerminalBench<sub>(acc)</sub>` unmapped; labels naming
  3.0 feed `terminal_bench_3_0`, the superseded board's own column, labels
  naming 4.1 feed `terminal_bench_4_1` (4.0's tasks under hardened verifiers),
  and
  `harborframework/terminal-bench-science (terminalbenchscience_0_1)` feeds
  `terminal_bench_science_0_1`, a different benchmark. llm-stats' `terminal_bench` column is unmapped for the same reason
  and one more: its field tops out at Claude Sonnet 4.5, so whatever series it
  is, it is not the current one.
- **Agents' Last Exam is one tier of several, in three releases.** The stored
  value is the Pass Rate, so `Agents' Last Exam` maps onto the v1.0 column
  `agents_last_exam_1_0` — the release model cards have reported — and
  `Agents' Last Exam (ALE-CLI)`, the Linux-only subset, maps nowhere. v1.1 and
  v1.5 are read off their own boards into `agents_last_exam_1_1` and
  `agents_last_exam_1_5` (see the table below).

All three feed the [Tooling index](#tooling-index); the weight each carries, and
why, is in that section's table.

#### MCP-Atlas is one configuration

Scale's board at `labs.scale.com/leaderboard/mcp_atlas` ranks **all 1,000
tasks**: the 500 public ones (the Hugging Face dataset) plus 500 it holds out.
The page states the public subset's size and also prints a comparison table,
"Pass Rate % (All 1000)" beside "Pass Rate % (Public 500)", for 20 models.
The board's own scores reproduce the All 1000 column for all 20 (the Public
500 column matches once, by coincidence). `llm.json` used to describe the
column as the public 500-task subset. That was wrong, and the description now
says what the board ranks. `test_versions_scale_vals.TestMcpAtlas` re-checks
which column the board reproduces on every run.

That makes Scale the only source that can produce the column's number.
Nobody else can run the held-out 500, so a vendor's launch figure or a model
card is at best a public-500 run in its own harness. Scale's table shows the
two sets differ by up to 4.8 points (GPT-5.4: 70.6 on all 1,000, 75.4 on the
public 500). The other feeds were mixed as well. evals.report's `mcp-atlas`
table labels itself "1,000 tasks", but its "Official" rows are Scale's board
from 2024 to 2025, before the April 2026 re-score that swapped the 20-turn
cap for a 100-tool-call budget and a new judge. Claude Opus 4.5 is at 62.3
there and 69.8 now, and Qwen3 235B Instruct 2507 is at 12.0. Its "Verified"
rows are vendor numbers. llm-stats' flat `mcp_atlas` field mixes old-config
numbers (Claude Opus 4.6 62.7 against 76.8 now) with launch numbers.

So since 2026-11-27 `mcp_atlas` holds Scale's leaderboard runs and nothing
else:

- `fetch_evals_report.BENCHMARKS` no longer reads `mcp-atlas`.
- `llmstats-benchmark-name-mapping.json` maps `mcp_atlas` to `__unmappable__`.
- `huggingface-benchmark-name-mapping.json` maps `MCP Atlas`,
  `MCP Atlas Public` and `MCP-Atlas` to `__unmappable__`, beside the
  spellings that already were.
- The 27 values those sources had written were withdrawn: 2 from evals.report,
  15 from llm-stats, 9 from model cards and 1 hand entry (threatfrontier.com).
  Each has a `null` entry in `scores_history` dated 2026-11-27.
  `deepseek-v4-flash` (69.0) and `qwen3-235b-a22b-instruct-2507` (12.0) were
  the evals.report ones.

A hand entry is the one way a non-Scale number could come back. Don't add
one. A model belongs in the column once Scale's board lists it.

Scale marked the board deprecated in December 2026. It still serves its rows
and `fetch_mcp_atlas.py` still reads them, but new models may no longer be
added. `TestMcpAtlas` fails if another live MCP Atlas board appears beside it.

### Detecting silent version switches

A benchmark that re-versions in place does not say so on the rows it serves;
the same field starts carrying different numbers. Four layers catch it, from
the precise to the blunt:

1. **Stated versions are checked.** Where a source states the version it
   serves, the fetcher reads it and files rows by it, refusing a page that
   states none: the revision-split boards (`_revisions.py`: DeepSWE,
   FrontierCode, FrontierSWE, SWE-Marathon, Real-SWE, Agents' Last Exam),
   OSWorld's releases, SEC-bench's snapshots, ARC Prize's datasets,
   Terminal-Bench's boards, and Artificial Analysis through
   `update.AA_VERSION_GATES` — a versioned AA column is written only while AA
   states its version, and frozen with a warning when it states another.
2. **A version without a column is reported.** A newer revision, release,
   snapshot or dataset than any column holds is skipped and recorded as a
   fetch warning (`new-version:<source>`), so it reaches the workflow's
   warnings summary rather than only its log; so is a hub file Epoch's own
   metadata marks as superseded.
3. **Every refresh is screened** (`_switch_detector.py`, called at the end of
   `update.py`). A column in which at least 5 values and 15% of the column —
   or 3 values and half of a small board — moved at once, by a median of at
   least a quarter of the column's own spread, is reported. When the moved
   values kept their source it is recorded as a warning (`switch:<column>`), a
   possible re-versioning at that source; when they changed source it is only
   printed, being a handover inside this table. Nothing is changed or held
   back: a report is a prompt to look.
4. **History can be audited** (`./audit_switches.py`): the same check over
   every day llm.json changed. Replayed over its history it lists 22 shifts
   since February, every switch named above among them, and 9 of them
   handovers; the thresholds were set there. Two same-source shifts are still
   open: τ³-Banking on 2026-08-07, when AA moved it to the upstream v1.0.1
   dataset and grader and 26 models still hold the value they had before, and
   SWE Atlas Q&A on 2026-10-22, AA's Coding Agent Index v2.0 re-running it
   (since 2026-11-27 AA's run has a column of its own, `swe_atlas_qna_aa`;
   the four values it holds from before v2.0 are still AA's earlier grading).

### Benchmarks that publish more than one revision

Fifteen benchmarks in this table have re-run or re-versioned themselves, and in every case the
re-run changed the task set, the verification or the scoring — so a 1.0 number
and a 1.1 number are two different measurements that happen to share a name.
Each revision gets its own column, the way `terminal_bench_2_0` and
`terminal_bench_2_1` are already separate. `_revisions.py` owns the naming
(`<benchmark>_<major>_<minor>`) so the scrapers, the ingest and the mappings
cannot disagree about which column a row belongs in.

| Benchmark | Columns | What changed between them |
| --- | --- | --- |
| **DeepSWE** | `deepswe_1_1`, `deepswe_1_0` | Datacurve serves one JSON artifact per revision and toggles between them. The re-run moved DeepSeek V4 Pro from 7.5 to 62.8, and 1.0 is the only revision that ever scored the dozen models retired before it. |
| **FrontierCode** | `frontiercode_2_0`, `frontiercode_1_1`, `frontiercode_1_0`, `frontiercode_extended_1_1` | 2.0 (2026-10-27) rebuilt the suite as 132 tasks on one board, with no Main/Extended split, and is served from a file of its own (`/data/frontier-code-2.0/data.json`) that `fetch_frontiercode.py` finds where the page does, in its JavaScript — so a 2.1 is reported, not missed. Artificial Analysis runs 2.0 too, on its own implementation, and its model pages' `frontiercode20` (`frontierCode20` until December 2026) lands in `frontiercode_2_0` above Cognition's number (AA outranks the board, as on Terminal-Bench 4.0): the two agree within a point for most of the head (Opus 5.5 46.4 vs 45.5, GPT-6 Astra 42.4 vs 42.8) and differ by up to nine for a few (DeepSeek V4.1 Flash 1017 28.5 vs 19.3). AA's 1.1 run (`frontiercode`, the 100-task Main set) lands in `frontiercode_1_1` the same way, gated on the "FrontierCode 1.1" its evaluation page's title states; Extended stays Cognition's alone, since AA does not run it. Before it, Cognition's shared payload carried a block per revision, the later one covering only the models it re-ran: GLM 5.2 scores 19.2 at 1.0 and 24.5 at 1.1. It also splits a second way — see [the task subsets](#frontiercodes-second-split-main-and-extended) below; `frontiercode_extended_1_1` is the column the coding index reads. |
| **FrontierSWE** | `frontierswe_2_0`, `frontierswe_1_0` | The re-run was numbered V2, and the two do not share a metric: V2 scores 34 tasks as a mean@5 percentage on the root page, V1 ranked 17 tasks by average per-task rank and by dominance — a win rate against a random opponent on a random task — and is kept at `/v1` "preserved as published". The 1.0 column stores that dominance as a percentage, the board's only higher-is-better 0-100 quantity. |
| **SWE-Marathon** | `swe_marathon_1_2`, `swe_marathon_1_1`, `swe_marathon_1_0` | 1.1 updated all 20 tasks with tighter verification and closed-internet execution. The site states it reuses no 1.0 score for the updated tasks, and its leader sits 21 points above the archive's. 1.2 (November 2026, now the current board; 1.1 is archived) hardened every task again — pass bars raised to sit near the oracle (parameter-golf's val_bpb cap 0.983 → 0.840, trimul-cuda's latency bar 10,400 → 7,600 µs) — replaced slack-clone and stripe-clone with mattermost-clone and one held-out task (19 shown, 20 scored), and scores a model as the mean of its per-task pass rates instead of a share of pooled trials. The 9 models on both 1.1 and 1.2 rank −0.35 Spearman between them. |
| **SWE-Bench Pro** | `swe_bench_pro_2_0`, `swe_bench_pro_hard_2_0`, `swe_bench_pro_public`, and the unversioned `swe_bench_pro` | Scale's V2 (2026-09-22, co-developed with Reflection) is a refreshed public split, not a re-run: 642 of v1's 731 public tasks, the other 89 dropped as invalid, every instruction, verifier and image rebuilt, and a network-locked protocol in which the sandbox reaches the model endpoint and nothing else. The scales do not meet: V2's board runs 87-99 for current models where Scale's v1 public board tops out at 61.5, so a V2 number filed under `swe_bench_pro` would lead that column by ten points (Flint's 89.7 briefly did). `fetch_swe_bench_pro_v2.py` reads Scale's V2 board, whose page carries the Full set and a 51-task Hard subset as two variant tables; each gets a column, Hard spelled with a subset base as FrontierCode's Extended is. Since 2026-11-27 the original release is split by what a report says it ran: `swe_bench_pro_public` holds the 731-task public split — a card's structured result naming Scale's dataset (`ScaleAI/SWE-bench_Pro`, which *is* the public split), a label saying “public”, or an llm-stats note saying so — and `swe_bench_pro` keeps the reports that name no split. Most cards print both at one value, so `REVISION_FALLBACKS` carries the unnamed ones onto the public split's scale with a factor near 1, and the index reads the public split. Qwen's “refined” public set (Qwen 3.6) is neither and is excluded per card. A V2 number filed under the v1 dataset id is told apart by its note: the Hub has no V2 dataset, so cards file V2 there and write “SWE-Bench Pro v2” in the entry's note, which `fetch_huggingface.NOTED_REVISIONS` turns into a label of its own (Nemotron Cascade 3 led the public split at 95.3 for three days before that). llm-stats has no V2 board either, so `fetch_llmstats.py` drops a row whose note names V2 and not V1 (Flint 1.1's 91.5). Scale marked the V2 board deprecated in December 2026: it still serves its rows and they are still read, but new models may no longer be added, and `TestSweBenchProV2` fails if another live SWE-Bench Pro board appears. Scale's legacy v1 board (public and the 276-instance commercial set) is not read. Only a label that says V2 reaches the new columns (`SWE-bench Pro v2`, `SWE-Bench Pro V2 Hard`, …), the rule BFCL v4 and Toolathlon-Verified already follow. Hard is in the coding index at 0.35 and Full is not — see [why](#why-swe-bench-pro-v2-hard-enters-at-035). |
| **OSWorld 2.0** | `osworld_2_0_2026_06_24`, `osworld_2_0_2026_08_08`, `osworld_2_1`, `osworld_2_0_vendor` | The 108 tasks have been released three times — 2026.06.24 (the paper's), 2026.08.08 and the bug-fix 2.1 the maintainers recommend — each with its own task files, assets and mocked websites, all on one board behind a release picker. Claude Opus 5 at max effort reads 31.4 on 2026.08.08 and 44.3 on 2.1. A release on the official board gets a dated column: `osworld_2_0_2026_06_24` ("OSW 2.0J") carries seven models, including every open-weight run, and `osworld_2_0_2026_08_08` ("OSW 2.0A") two, both closed; `osworld_2_1` is the bug-fix release, which scores one tracked model. The release labels are dates rather than version numbers, so `fetch_osworld.RELEASES` maps them to columns instead of `_revisions.py`; a release it does not list is skipped and reported on stderr with how many models it scores, which is the signal to give it a column. What labs report for themselves goes to `osworld_2_0_vendor` ("OSW 2.0V") instead, following llm-stats, whose OSWorld 2.0 and OSWorld 2.1 (partial) boards are read beside the model cards: those headlines mix binary accuracy with the partial checkpoint score (two to three times higher), and all three releases, full and offline sets, often without saying which, so no dated column could take them. None of these is `osworld_verified`, which is OSWorld 1.0's verified task set on a site of its own. |
| **SWE Atlas** | `swe_atlas_qna_1_1`, `swe_atlas_rf_1_1`, `swe_atlas_tw_1_1`, `swe_atlas_1_1` (Overall); `swe_atlas_qna_1_0`, `swe_atlas_rf_1_0`, `swe_atlas_tw_1_0`; and AA's `swe_atlas_qna_aa` | Scale's v1.1 (2026-11-06) re-ran every model on the same 284 tasks with a new judge (GPT-6.1 Sol, majority of three), refined criteria and restricted network access, and states the scores are not comparable with v1.0 (Fable 5.1 Q&A: 59.95 on v1.0, 79.03 on v1.1). v1.1 is one page (`/leaderboard/swe-atlas`) with an Overall table and one per track; the v1.0 per-track boards (`/leaderboard/sweatlas-{qna,refactoring,tw}`) stay up as "Legacy" and frozen (newest row 2026-09-09). `fetch_swe_atlas.py` reads both, and takes the current page's revision from the page itself (the board list's `sweatlas_1.1 Overall`), so a v1.2 is reported rather than written into 1.1. Artificial Analysis' SWE-Atlas-QnA-AA is a third judging of the Q&A tasks (its own judge, GPT-6 Luna with 5 votes per criterion, and 127 criteria reworded for its Coding Agent Index v2.0) and has its own column; it used to supply 33 of the 50 unversioned `swe_atlas_qna` values, above Scale. The split moved stored values by source: AA's page → `swe_atlas_qna_aa`, Scale's legacy boards → `_1_0`, and every model-card and llm-stats value → `_1_0`, all of them dated before v1.1 (the llm-stats rows' own notes name v1.0's Claude Opus 4.5 judge; Muse Spark Open's 58, first read 2026-11-14, is its October model card's and 8 points off its v1.1 score). Labels that name no revision (`SWE Atlas - QnA`, `SWE-Atlas-QnA`, llm-stats' `swe_atlas_qna`, …) are now `__unmappable__`. The coding index reads the v1.1 tracks at the weights the unversioned columns had, with each v1.0 track converted onto them by `REVISION_FALLBACKS`; Overall and the AA run are not aggregated, since each would count a track twice. |
| **Real-SWE** | `real_swe_1_1`, `real_swe_1_0` | 1.1 (October 2026, 25 tasks in five languages) replaced 1.0 (10 tasks) on the same page on 2026-10-15 without keeping 1.0's board, and for two weeks the fetcher wrote 1.1 numbers into the 1.0 column. The page's title names the release, so `fetch_real_swe.py` reads it there and refuses a page naming none; 1.0's column is the values read before the switch. In November 2026 the page restated 1.1 as pass@1 over **five** runs per task (it had said eight) with a **one-standard-error** bar (it had drawn a 95% CI), and dropped its Harness column; the scores did not move, so it stays one column. `fetch_real_swe.py` reports the bar as stated (`se_low`/`se_high`, not converted to a 95% CI; nothing in `llm.json` stores intervals) and `harness` as None. |
| **Vibe Code Bench** | `vibe_code_bench_1_1_1`, `vibe_code_bench_1_1` | Vals revised 1.0 into 1.1 in place at `vibe-code` (rewritten authentication and payment instructions, new browser-evaluator tools), and 1.0 was never kept. 1.1.1 (2026-11) came at a slug of its own, `vibe-code-v1-1-1`: the same 100 specifications under an upgraded grader that requires every substep of a workflow to pass, with ambiguous tests fixed (Fable 5.2: 93.77 on 1.1, 83.52 on 1.1.1). The 1.1 page stays up, archived, and is still read for its field (134 rows against 51). Both slugs are pinned in `fetch_vals.VERSIONS`. 1.1.1 holds the coding index weight; 1.1 reaches it through `REVISION_FALLBACKS` (Spearman 0.936 over the 41 models on both). |
| **Agents' Last Exam** | `agents_last_exam_1_5`, `agents_last_exam_1_1`, `agents_last_exam_1_0` | The site opens on v1.5, ranked by Pass (≥0.9), the share of tasks scored at least 0.9 out of 1. It has no endpoint: the rows are read out of the page's script bundle. v1.1 (122 tasks, `/leaderboard/v1.1`) and v1.0 (152 public tasks, `/leaderboard/v1`) are legacy boards, both still served from `/api/demo/leaderboard`. All three are read. v1.5 is **carried but not aggregated** (`HELD_BACK_REVISIONS`), so v1.1 keeps the Tooling slot. The page's "ALE vX.Y" label names the current release, so a newer one is tried and reported, without failing the others if it cannot be read. |
| **DeepCVE** | `deepcve` | One point per (model, reasoning effort) over the full 110-task set; the best effort is kept, as the board's default view does. A point on fewer than all 110 tasks is dropped, and a task total other than 110 stops the read. Pass rate is not stored. The 60-task public subset (`deepcve_public`) is not on the board and comes only from model cards. |
| **SEC-bench Pro** | `sec_bench_pro` (260505), `sec_bench_pro_260617` | Dated snapshots in one data file: 260505 (183 tasks, V8 and SpiderMonkey, the set vendors report) and 260617 (344, the Linux kernel added, what the site root shows). Each is checked against its own task count; a further snapshot is reported, not read. |
| **Terminal-Bench** | `terminal_bench_4_1`, `terminal_bench_4_0`, `terminal_bench_3_0`, `terminal_bench_2_1`, `terminal_bench_2_0` | One board per release on the same API; 3.0 (74 tasks) sat unread between 2.1 and 4.0, which removed 8 of its tasks and recalibrated every budget. 4.1 (2026-11-03) changed only the verifiers and re-graded 4.0's trials (Spearman 0.998 over the 52 runs on both); Artificial Analysis' Intelligence Index v5.0.2 (2026-11) moved its model pages to 4.1 too, re-grading their 4.0 runs; the pages carry both (`terminalBench40`, `terminalBench41`), so since 2026-11-27 4.1 holds 4.0's index weight and 4.0 reaches the index through `REVISION_FALLBACKS`. AA's Coding Agent Index moved to 4.1 on 2026-11-14 under its unchanged `terminal-bench-v4` id; its runs now feed `terminal_bench_4_1` (outranking tbench.ai's board) behind a check of the page's own label. `test_source_versions.py` fails the day AA's pages, Vals or tbench.ai name a newer revision than the one each is read as. Terminal-Bench-Science (`terminal_bench_science_0_1`) is a separate benchmark on the same API and keeps its version in its column name for the same reason; Vals' board for it (`terminal-bench-science`) names no version in its slug, so `fetch_vals.VERSIONS` pins it to 0.1. |
| **APEX-Agents** | `apex_agents_1_1`, `apex_agents_1_0` | Mercor re-graded its board as 1.1 on 2026-09-08 under the same name: three expert task audits, a new judge that scores noncommittal “scattergunned” answers as zero, and a system prompt telling agents not to hedge (Opus 5 65.8 on 1.1). Epoch's copy follows the current board, so it feeds 1.1. llm-stats' APEX board is read row by row (`fetch_llmstats.apex_revision`): a note naming the revision decides, otherwise the model's announcement date against the switch. A model card's bare “APEX-Agents” is placed by date (`update.HF_DATED_REVISIONS`): into 1.0 for a model added before the switch, and dropped for a later one, since a later card can still print 1.0-era numbers (Step-5-Preview's lists Opus 5 at 41.8). 1.1 holds the index weight; 1.0 reaches it through `REVISION_FALLBACKS`. |
| **ARC-AGI** | `arc_agi_3`, `arc_agi_2`, `arc_agi_1` | Three benchmarks rather than three runs, on ARC Prize's one board: each version's semi-private set is its own column, read by `fetch_arc_prize.py` from the files the leaderboard hydrates from (with Epoch's copy filling ARC-AGI-2). Provider Adapter runs — the provider's own agent harness, 98.6 for GPT-6 Astra on ARC-AGI-3 against 62.7 in ARC Prize's — are left out, and a new semi-private version is reported. |
| **AA Intelligence Index**, **AA-Omniscience**, **AA Coding Agent Index** | `aa_intelligence_index_5_1`, `_5_0`, `_4_3`, `_4_2`, `_4_1`, `_4_0`; `aa_omniscience{,_accuracy,_hallucination}_1_1` and `_1_0`; archived `aa_coding_index_4_1`, `_4_0` | Artificial Analysis re-versions its evaluations in place and its records carry no version. The index went v4.0 → v4.1 (2026-06-18) → v4.2 (09-04) → v4.3 (09-08) → v5.0 (10-28) → v5.1 (December 2026: FrontierPhysics for CritPt v2 Hard, AutomationBench-AA 1.5, GDP.pdf v1.1) in this table, each time on new components, and Omniscience to v1.1 on 10-27; the last two re-scored only the models AA re-ran, leaving 38 index values on v5.0 beside 133 on v4.x. Each of those three has a column of its own (`frontierphysics`, `automation_bench_aa_1_5`, `gdp_pdf_1_1`, all read off the model pages): AutomationBench-AA 1.5 is not comparable with 1.0.x, so `automation_bench_aa` keeps its 1.0.x values and is archived, and GDP.pdf v1.0 was never stored. Every version is now a column of its own, restored by replaying llm.json's git history at the dates the values switched (v4.0 46 models, v4.1 132, v4.2 132, v4.3 169, v5.0 39). AA's Coding Index, which AA stopped serving, comes back the same way (v4.0 49, v4.1 72), and its six domain indexes — Finance & Accounting, Strategy & Ops, Legal, Healthcare & Medical, Engineering, Economics — are columns too (`aa_finance_index` and siblings), unversioned because AA states no version for them. `update.py` writes a versioned AA column only while AA states its version (`AA_VERSION_GATES`: the index from the API envelope, Omniscience, GDPval-AA, AA-LCR, AA-Briefcase, Terminal-Bench-Science, CritPt v2 (`critpt_2_0` and `critpt_hard_2_0`), FrontierCode 1.1, AutomationBench-AA 1.5 and GDP.pdf v1.1 from their evaluation pages); see [Detecting silent version switches](#detecting-silent-version-switches). The Coding Agent Index starts at v2.1 (`aa_coding_agent_index_2_1`, FrontierCode-AA 2.0 + Terminal-Bench 4.1 + SWE-Atlas-QnA-AA); v2.0 was never stored, and `fetch_aa_coding_agents.py` writes the column only while the coding-agents page names v2.1. |

A benchmark that keeps only its current revision as a column still spells that
column the same way — `terminal_bench_4_0`, `cyberbench_1_1` — because the
name is what stops a later re-run being written into it. Where the revision
lives at a URL of its own, the scraper's slug check is what catches the swap.
Where it does not, the version has to be checked in the payload: `vibe-code` is
one page that Vals revised in place, so
[`fetch_vals.VERSIONS`](#what-vals-ai-contributes) pins it to `"1.1"` and a
board stamping anything else is refused rather than filed under the old column.

#### FrontierCode's second split: Main and Extended

FrontierCode is the one benchmark here that splits a column twice over. Every
run is scored against two nested task sets and published as two leaderboards:
**Extended** is all 150 tasks, **Main** the 100 hardest of those same tasks.
(A third, Diamond — the 50 hardest — was
[retired in 1.1](https://cognition.com/blog/frontier-code-1.1), because after
the 1.1 changes it no longer held the 50 hardest and the solve rates on them
were too low to separate models.) The two boards rank the same runs, so
Extended is not a second measurement in the sense a revision is; it is the same
measurement over a task set that includes the easy tasks Main drops, which puts
it about **13 points higher** for the same model (Opus 5: 53.4 Main, 63.6
Extended). Mixing them is what the split prevents, and `_revisions.py` spells
Extended's columns with a base of their own (`SUBSET_BASES`), so
`frontiercode_extended_1_1` is named the way every other revision column is.

Only 1.1 Extended gets a column. 1.0's Extended board is published too, but it
is a superseded run measured against a field that no longer exists — a fourth
FrontierCode column that no index would read and no reader would open, and a
column nothing looks at is a column nothing keeps honest.

**Nothing else publishes Extended.** evals.report's `frontiercode` table is Main
(its leader is Claude Fable 5 at 53.5, the Main number) and it serves no
`frontiercode-extended` board; llm-stats carries no FrontierCode column at all;
and a sweep of every Hugging Face card this file reads found 943 distinct
benchmark labels and not one FrontierCode among them — no card self-reports it,
in either subset. So Cognition's own JSON is the only source for both columns,
and `update.py` reads them from the one fetch.

Only the current revision feeds the [Coding index](#coding-index), as one
member at one weight. Admitting an archived revision beside its current one
would count that benchmark twice for whoever was re-run and once for everyone
else, and the archived board compares a model against a field that no longer
exists. FrontierCode's two *current* subsets are held to the same one-slot
rule for the first half of that reason alone: neither supersedes the other, but
they are one set of runs scored twice, so only Extended is aggregated and
`frontiercode_1_1` is a column the index does not read — see
[why Extended and not Main](#frontiercode-extended-in-the-coding-group).

That would leave a hole, though: a model measured **only** on the retired board
contributes nothing to the benchmark it was actually measured on, so it takes
part in no comparison there at all — which flatters a model that scored near
zero there.
`REVISION_FALLBACKS` in `derive_indexes.py` closes it with a scale conversion
rather than a second index member — **once there is enough overlap to fit one**:

| Column | Falls back to | Factor | Status on the current file |
| --- | --- | --- | --- |
| `deepswe_1_1` | `deepswe_1_0` | fitted | **Not converted.** Two models sit on both boards, and they disagree: GLM 5.2 reads ×1.06 on 1.1, DeepSeek V4 Pro ×7.6. The constant this used to carry (÷ 1.069) was fitted once and no longer matches either. |
| `frontiercode_extended_1_1` | `frontiercode_1_0` | fitted | **Not converted.** Two models on both boards (GLM 5.2 19.2 → 40.1, Kimi K2.7 22.0 → 45.4). The conversion crosses a revision *and* a subset — the column the index reads is Extended while the archived column is 1.0 Main — which is one gap more than the others cross. `frontiercode_1_1` needs no entry: a fallback only ever fills a hole in a column the index reads, and Main is not one. |
| `aa_omniscience_1_1`, `aa_omniscience_hallucination_1_1`, `aa_omniscience_accuracy_1_1` | the same three at `_1_0` | fitted | **Converted** since 2027-01-02 (×0.956, ×0.991, ×1.012 on 53 models). v1.1 asks 3,000 questions where v1 asked 6,000. Both versions used to be members: see the [January re-weighting](#the-january-2027-re-weighting). |
| `swe_marathon_1_2` | — | none | **Deliberately not converted.** 1.2 is not 1.1's task set re-verified: hardened pass bars, two tasks swapped out, one held out, and a per-task-mean score. Its 9 shared models rank −0.35 Spearman against 1.1 and their ratios run ×0.57 to ×1.58, so a fitted factor would be noise. The 1.1-only models (Kimi K3, GLM 5.3, …) lose their SWE-Marathon evidence; none of them drops below the evidence bar for it. |
| `frontierswe_2_0` | — | none | there is no scale to convert from: 1.0 published a pairwise win rate over a 17-model field, not a task percentage, so a factor fitted on the models on both boards would be fitting the two *metrics* to each other rather than a revision's drift. A model on 1.0 alone simply supports no comparison there. |

The factor is **fitted from `llm.json` on every run** — the geometric mean of
current ÷ archived over the models published on both boards, zeros left out since
they say nothing about a ratio (a column that goes below zero, like the Omniscience
Index, is fitted by least squares through zero on every shared model instead,
because its negative scores have no ratio) — and it is only used once `MIN_FALLBACK_OVERLAP`
(3) models carry both. It used to be a constant typed into the script, fitted on
two models, and that is what the table above shows going wrong: a constant goes
stale the moment either board moves, and two points cannot tell a scale from a
coincidence. Three is the fewest that can outvote one odd model. `./derive_indexes.py`
prints which conversions are in use and on how many models on every run.

Once a factor is fitted, a model absent from the current revision has its
archived score carried onto the current scale and joins that revision's
population, so it is ranked against today's field like everyone else instead of
sitting the benchmark out. A model published on both keeps the current board's
own number — the conversion only ever fills a hole, it never displaces a
measurement. `swe_marathon_1_1` needed no entry onto 1.0: both models on that
archive alone scored 0.0, which converts to 0.0 either way; `swe_marathon_1_2`
has none onto 1.1 for the reason in the table. Below the bar, or where there is no
shared scale to convert along — `frontierswe`, whose two boards report different
quantities — the hole stays open and the model is simply not compared there: a
factor that has not earned its keep would be inventing a number, which is worse
than admitting one is missing. Today that leaves the four models on FrontierCode
1.0 alone (both MiniMax M2 releases, Kimi K2.5 and K2.6) and the four on DeepSWE
1.0 alone out of those two benchmarks' comparisons.

**The conversion lives in the index and nowhere else, and it is never hidden.**
`llm.json`'s columns keep exactly what each board published, so nothing in the
table ever shows a number its leaderboard did not — the archived columns stay
visible and literal, which is what they are for. Every index value that used a
converted score names it in the model's `index_coverage` record (`converted`),
and `llm.html` prints it in that value's slip.

**A source that does not say which revision it measured does not write to a
revision column.** This is the rule a bare `BFCL` and a bare `Toolathlon`
already get, applied consistently:

- `fetch_datacurve.py` reads the revision from the artifact directory, and
  discovers the older revisions from the page's own toggle — their paths never
  appear in the served HTML, because the client requests them only on click.
- `fetch_deepswe.py` (benchlm.ai) mirrors one artifact and names it in the
  page's metadata; that path is what its rows are labelled with.
- `fetch_frontierswe.py` reads a page per revision — the root board is V2, and
  `/v1` is V1 — so a row's revision is the page it came from. Each board's
  payload shape is read only for the revision that publishes it (V2 nests its
  views under a score mode, V1 does not), so a site restructure raises instead
  of moving one board's numbers into the other's column.
- `fetch_swe_marathon.py` reads all three boards the bundle ships, each the way
  it is stored. 1.2 ships its leaderboard ready-made (`{version:"v1.2",…,
  leaderboard:[…pass1…]}`) and that published `pass1` is read as is — its trial
  log covers only the 19 tasks the site shows, so it cannot reproduce the
  number. 1.1 exists solely as the per-task trial log the page aggregates in the
  browser, so the scraper reproduces that aggregation (pass@1 is the share of a
  configuration's trials scoring a full reward). 1.0 is the stored archive
  literal. Which board is current is read from the bundle (the old
  `label:"v1.0 Archive"` literals, the per-version `status`, or the
  `"Current"`/`"Archive"` badge ternary 1.2 introduced), so a 1.3 is reported
  rather than misfiled.
- evals.report's `frontiercode` table is ingested into `frontiercode_1_1`,
  because every row in it matches Cognition's 1.1 block — the Main one; it
  publishes no Extended board, so it feeds nothing else. Its `swe-marathon`
  table is **not** ingested: seven rows are the 1.0 archive verbatim, beside a
  Kimi K3 that is on neither published board, with nothing saying which is
  which.
- The AA Coding Agent Index's `deep-swe` rows **were** ingested into
  `deepswe_1_1` once AA re-cut the index on `deep-swe-v1.1` and
  `terminal-bench-v4`, and the reader follows the ids. That rename is also a
  warning: an id `fetch_aa_coding_agents.py` does not know is skipped with one
  line on stderr, so both columns went quietly unfed between the rename and
  that change — `test_aa_coding_agents.py` pins the ids the page publishes
  today against the columns they are mapped to. Index v2.1 (2026-11) then
  dropped DeepSWE for `frontiercode-v2.0` (into `frontiercode_2_0`) and moved
  Terminal-Bench to 4.1 under the *unchanged* id `terminal-bench-v4`. An id can
  therefore not be trusted to name a minor revision: `terminal-bench-v4` now
  feeds `terminal_bench_4_1` only while the page's benchmark list labels it
  "Terminal-Bench 4.1" (`LABEL_GATES`), and the index column
  `aa_coding_agent_index_2_1` only while the page names "Coding Agent Index
  v2.1". Either mismatch skips the column with a line on stderr, and
  `test_source_versions.py` puts the same check on the Tests tab. The 12
  `deepswe_1_1` values the page wrote before v2.1 stay as measured.
- In `huggingface-benchmark-name-mapping.json`, `DeepSWE (v1.1)` and
  `Agentic coding DeepSWE 1.1` map onto `deepswe_1_1` and a bare `DeepSWE` is
  unmapped; `SWE-Marathon (v1.1)` maps onto `swe_marathon_1_1` and
  `SWE-Marathon (v1.2)` onto `swe_marathon_1_2`. llm-stats'
  `swe_marathon` column is unmapped for the same reason. Both FrontierSWE names
  there stay unmapped: a bare `FrontierSWE` names no revision, and
  `FrontierSWE (Dominance)` names 1.0's *metric* without saying whether the
  card reports it as a fraction or a percentage — the board itself is the only
  place that is unambiguous.

### Vision

Twelve columns are multimodal, besides the OSWorld family below: **MMMU Pro**
(`mmmu_pro`), which Artificial Analysis runs itself, plus eleven assembled the
same way the tool-use columns are. Three benchmarks have a with-tools column
beside the plain one (ZeroBench, CharXiv, BabyVision), because labs lead with
the tool run and it is worth 4 to 30 points.

| Column | Leading source | Gap fillers |
| --- | --- | --- |
| **ZeroBench** (`zerobench`) | `fetch_zerobench.py`, the maintainers' own board | evals.report's `zerobench` table, then Hugging Face model cards |
| **ZeroBench (tools)** (`zerobench_tools`) | `fetch_zerobench.py --table tools`, the maintainers' externally-reported table | llm-stats' `zerobench` board (pass@5 with-tools notes only), then Hugging Face model cards |
| **MathVista-mini** (`mathvista_mini`) | evals.report's `mathvista` table | Hugging Face model cards |
| **CharXiv Reasoning** (`charxiv_reasoning`) | Hugging Face model cards | evals.report's `charxiv` table, where it also overwrites |
| **CharXiv Reasoning (tools)** (`charxiv_reasoning_tools`) | Hugging Face model cards (`w/ python`, `w/ tools` labels) | llm-stats' `charxiv-r` board, tool-run notes only |
| **MathVision** (`mathvision`) | Hugging Face model cards | llm-stats' `mathvision` board, tool-run notes dropped |
| **BabyVision** (`babyvision`) | Hugging Face model cards | llm-stats' `babyvision` board, tool-run notes dropped |
| **BabyVision (tools)** (`babyvision_tools`) | Hugging Face model cards (`w/ python`, `w/ tools` labels) | llm-stats' `babyvision` board, tool-run notes only |
| **ScreenSpot-Pro** (`screenspot_pro`) | evals.report's `screenspot-pro` table (Official/Verified rows), overwriting | Hugging Face model cards, then llm-stats' `screenspot-pro` board, tool-run notes dropped |
| **OmniDocBench 1.5** (`omnidocbench_1_5`) | Hugging Face model cards | llm-stats' `omnidocbench-1.5` board, edit-distance rows dropped |
| **SimpleVQA** (`simplevqa`) | Hugging Face model cards | llm-stats' `simplevqa` board, tool- and search-run notes dropped |

OSWorld-Verified (`osworld_verified`), the GUI-agent column, leads from the
benchmark's own results workbook (`fetch_osworld.py`, Foundation E2E GUI runs
only). Behind it come evals.report's `osworld` table, Verified rows only, and
then the Hugging Face cards. That table names no revision, but its numbers do:
every row sits on the Verified scale (47-86%), where no OSWorld 2.0 run on any
release reaches 45. So it never feeds an OSWorld 2.0 column. The column
therefore holds two kinds of number: the board's own Foundation E2E runs at
100 steps, and, for a model the board has not run, the Verified score its lab
reports, at whatever budget and harness the lab used — which is what its
description says.

Two of the three still lead from an aggregator, which is unusual here and worth
saying why. MathVista's board stopped at the 2024 field — nothing on it is in
this index.

ZeroBench was the third until `fetch_zerobench.py` was written, and it is worth
recording what that changed. Its page carries three tables. The *official* one
is the maintainers' own run and is almost entirely closed-weight — Llama 4
Maverick and Scout are the only open rows we carry off it — while the
open-weight numbers it publishes sit on its *externally reported* table, which
is the same lab self-reports the model cards already give us, many of them
explicitly with tools. So the scraper reads the official table by id and
nothing else, ranks as the benchmark's own site, and the aggregators keep the
rows it does not reach. It paid off immediately on the rows it does: the board
has Maverick at 0.4 and Scout at 1.6 where evals.report reports 0.0 for both,
and it is the only source that carries the 2026-H2 frontier field at all.

The externally reported table does have one use, and since 2026-12 it is read
for it: the **with-tools** run. Labs no longer lead with ZeroBench's no-tools
pass@1. Kimi, DeepSeek, Qwen, Tencent and Meta all print the 100 main questions
**with tools at pass@5**, and that run has no official board at all. So it gets
its own column, `zerobench_tools`, fed by `fetch_zerobench.py --table tools`.
That reads the same page's `sortableTableProvider` by id, and only the rows whose
label says `w/ tools` and whose pass@5 cell holds a number. A with-tools pass@1
(Seed2.1, Kimi K2.5) is a different budget and stays out, and so does every
no-tools row. The table lists a model once per publisher, and the harnesses
differ: Claude Opus 5.5 reads 63.5 in Tencent's Jupyter sandbox and 61.0 under
Kimi's Python tools, and GPT-5.6 Sol 35.0 in Kimi K3's report but 54.6 in Meta's
coding-and-GUI container. The best row is kept, the rule OSWorld 2.0 applies to a
model's published settings. That makes the column "tools allowed", not one
harness, and its description says so. The page still ranks as the benchmark's
own site for it. The maintainers annotate every row's harness, sampling and
provenance, which the raw cards feeding the same column never do. llm-stats'
`zerobench` board fills behind it, but only rows whose note states both `pass@5`
and tools or Python (`BOARD_METHOD_FILTERS`). That board mixes pass@1 and pass@5,
tools and none, and two scales: Seed 1.8 is stored as 11.0 beside DeepSeek's
0.51, so such rows are read through `normalized_score`.

CharXiv is the far end of the same problem, and the reason its order is
inverted. Its board is a plain CSV
(`charxiv.github.io/data/val_result.csv`, 96 rows, 68 of them open-weight) and
would take an afternoon to scrape — but it is frozen at the Qwen2.5-VL and
InternVL3 field, where the best open model reasons at 49.7, and **not one row on
it is a model in this index**. Its aggregators are no better placed: evals.report
carries 24 rows of which 18 are Unverified and only two trusted ones are
open-weight, and llm-stats' `charxiv_r` is left unmapped on purpose (below). So
the cards lead this one, and the two vetted evals.report rows displace a
self-report where they exist.

Three traps are handled in the benchmark-name mapping rather than by hoping the
labels agree, and all of them are sharper than the tool-use pair above, because
`update.py`'s Hugging Face ingest keeps the **best** value when several labels
alias one key:

- **ZeroBench is pass@1 on the 100 main questions, and its tools run is
  pass@5.** `ZEROBench`, `ZeroBench` and Kimi's `ZeroBench_main (avg@5 /
  pass@5)` map onto `zerobench`. Kimi's cell reads "29.8 / 39.0", and its first
  number is the mean pass@1 over five samplings, the official board's own
  protocol. `ZeroBench-main w/ tools (Pass@5)`, `ZeroBench-main (w/tools)` and
  `ZeroBench_main w/ python (pass@5)` map onto `zerobench_tools`. Some labels
  stay unmapped, or best-wins would hand a column the flattered variant:
  - `ZEROBench_sub` (the 334 subquestions) is a different question set, three
    to four times higher on the same card.
  - `ZeroBench (pass@5)` is pass@5 *without* tools, a budget neither column
    holds.
  - `ZeroBench (w/ tools)` is Kimi K2.5's with-tools *pass@1*, 9.0 plain
    against 11.0.
  - Inkling's `ZeroBench (main) original / with Python` packs two runs into one
    cell and names no pass@k.
- **MathVista is always testmini.** Every card reporting it reports the
  1,000-example split whether or not the label says so, so `MathVista`,
  `MathVista (mini)`, `MathVista mini`, `MathVista_MINI` and `Mathvista(mini)`
  all map onto `mathvista_mini`. MathVerse and MathVision are different
  benchmarks and never map here. MathVision has had its own column since
  2026-12-07.
- **CharXiv is the reasoning split, without tools.** The column is CharXiv's
  reasoning questions ("RQ"), so `CharXiv (RQ)`, `CharXiv(RQ)`, `CharXiv RQ`,
  `CharXiv (reasoning)`, `Charxiv Reasoning` and Qwen's
  `Scientific chart analysis CharXiv (RQ)` all map onto `charxiv_reasoning`.
  Two labels that sit on those same cards do not:
  `CharXiv (descriptive)` is the other split and a far easier question set —
  `apriel-v1-6-15b-thinker` reports **89.85** descriptive against **56.0**
  reasoning — and `CharXiv (RQ) (w/ python)` is the same questions with a code
  interpreter, worth about six points: `kimi-k2-6` reports 80.4 plain against
  86.7 with python, Qwen3.8-27B prints "Without CI / With CI" as 83.7 / 90.2,
  and Kimi K3 84.8 / 91.3. Best-value-wins would take the flattered number on
  every card carrying both.

That last gap is also why **llm-stats' `charxiv_r` stays `__unmappable__`**
even though it would add four models (`command-a-plus`, `glm-5-3-flash`,
`inkling-small`, `mimo-v2-5-0424`) this column cannot otherwise reach. Its
column mixes the two run modes: on the eleven models it shares with the cards it
agrees exactly on seven and is high by 6.0–6.5 on the four newest and strongest
— `kimi-k3` 91.3 against the card's 84.8, `qwen3-8-27b` 90.2 against 83.7,
`qwen3-8-flash-next` 90.6 against 84.6, `kimi-k2-6` 86.7 against 80.4, each of
them the with-tools figure its own card publishes beside the plain one. Both
ingests are fill-only, so neither replaces the other's value
([source precedence](#source-precedence)), and llm-stats runs first, so mapping it would claim the null the card value
wants and put a tool-assisted number at the head of the column — where the
ranking work happens. Measured over the 22 models the two channels cover
together: card values leading give a top-5 spread of 8.4 points and nothing at
90, llm-stats leading gives 4.6 and three models at or above 90.

**The 2026-12-07 columns split every board by its note.** None of the seven
has a first-party board that reaches today's field, so they lead from the
cards and fill from llm-stats' per-benchmark boards. Those boards file the
plain and the tool-assisted run of one benchmark in one list, so every row's
note is read through one shared pattern, `_VISION_TOOL_RUN_RE` in
`fetch_llmstats.py`. It matches "With CI", "w/ python", "with Python
(cropping tool)", "With tools", "With search" and their spellings. A note
whose first clause says the number is the no-tools one ("ScreenSpot Pro (no
tools)", Inkling's "original (without Python). … original/with Python
76.5/87.7") is a no-tools row whatever it says later. The plain columns drop
the matching rows, and the two tool columns keep only them. A row whose note
says nothing about tools counts as plain, as on every other board. Specific
traps:

- **BabyVision is the benchmark tools change most.** Kimi K2.6 scores 39.8
  plain and 68.5 with Python, and Qwen3.8-27B 65.7 and 85.6. Labs lead with
  the tool run (8 of the 12 tracked models on llm-stats' board are tool runs), so a
  single column would mostly measure the harness. The Qwen3.5 cards print the
  cell as "with CI / without CI", the reverse of Qwen3.8's order, and the cell
  parser takes the first number. So their bare `BabyVision` label is ruled out
  card by card in `huggingface-card-exclusions.json`, and those models reach
  `babyvision_tools` through llm-stats' "With CI" rows instead.
- **CharXiv's tool runs now have a column.** The card labels parked above
  (`CharXiv (RQ) (w/ python)`, `CharXiv-RQ (w/ tools)`, `Charxiv RQ (with
  python)`) map onto `charxiv_reasoning_tools`. llm-stats' `charxiv-r` board is
  read for its tool-run rows only, under the board label `charxiv_r_tools`.
  The flat `charxiv_r` field stays parked for the reason given above.
  `glm-5-3-flash`'s 89.4, entered by hand from an Eden AI post in 2026-09, was
  the with-tools figure (llm-stats' note reads "CharXiv Reasoning w/ Tools"),
  so it was moved out of `charxiv_reasoning` into the tools column.
- **MathVision, ScreenSpot-Pro and SimpleVQA hold the plain run only.**
  Tools are worth about 5 points on MathVision and 5 to 11 on ScreenSpot-Pro,
  and too few tracked models report them for a column. Their with-tools card
  labels stay `__unmappable__`, and so do the two-run cells (`ScreenSpot Pro
  original / with Python`). SimpleVQA's "with search and tools" rows answer a
  factuality benchmark by looking the answer up, so they are a different
  measurement altogether. `MATH-Vision (full)` maps onto `mathvision`: the
  column is the full 3,040-problem test set that cards report by default.
- **OmniDocBench is release 1.5's Overall score.** Qwen, Kimi and MiniMax print
  the Overall number (text, table and formula folded together, higher is
  better). Others print the text edit distance alone. Gemma's card says "(average
  edit distance, lower is better)", and llm-stats files Seed's raw 0.106 and
  GPT-5.4's inverted 0.891 on the same board. Those labels and rows are refused.
  So are `OmniDocBench v1.6` (a newer release), the bare `OmniDocBench` and
  `OmniDoc` (which name no release), and `Real5-OmniDocBench`, which is the
  photographed variant.

All of these feed the [Vision index](#vision-index), and only that one. The
modality gate — only a multimodal model can be scored at all — is what keeps
them out of the Knowledge index, where the coverage they add would be a slice of
the field rather than a measurement the rest of it is missing (see [What the
Knowledge index leaves out](#what-the-knowledge-index-leaves-out)). In a column
whose whole subject is that modality it is not a defect but the definition, so
the same four columns that are wrong for Knowledge are right there.

## HLE-Diamond

`hle_diamond` is the Center for AI Safety and Scale AI's refined subset of
Humanity's Last Exam, released 2026-09-22: 1,000 questions, 500 reasoning and 500
knowledge, kept after a year of cleaning so each has a checked answer and can be
answered closed-book. It sits next to `hle` as a column of its own, not inside it:
a different question set is a different measurement, the same line drawn at
HLE-Verified.

| Column | Leading source (rank) | Gap fillers | What the column refuses |
| --- | --- | --- | --- |
| `hle_diamond` | The maintainers' runs on [lastexam.ai/blog/hle-diamond](https://lastexam.ai/blog/hle-diamond) (2) | model cards (`HLE-Diamond`, `cais/hle-diamond (no tools)`, …) | With-tools runs; the chart's reasoning-high view; the reasoning or knowledge half alone |

There is no leaderboard to read — lastexam.ai's `/leaderboard` is a sign-in
dashboard — so `fetch_hle_diamond.py` reads the announcement post. It has three
views of its results, and only one is the column:

- **Highest effort, no tools** — the column, because every column in this table
  carries a model at its highest setting: *max* for GPT, Claude and Muse, *xhigh*
  for Grok, *high* for Gemini, Kimi and GLM (the post: "Models are evaluated using
  highest reasoning effort available"). It is the post's results table
  (`headers: ["Model", "Accuracy"]`), which the server renders into the page's
  React flight data; the fetcher reads it from there and stops if it finds none,
  or two.
- **Reasoning high** — the chart's default toggle, every model held at *high*: up
  to six points lower (DeepSeek V4 Pro 19.1 → 13.4, GPT-6 Astra 66.2 → 60.6). It
  exists only as a `JSON.parse` literal in the post's JS chunk, and is not read.
- **With tools** (web search + code execution) — +19 to +31 points on the eight
  models run both ways. Refused, as in `hle`.

The post's reasoning/knowledge table is attached to a row only where its overall
matches the headline: DeepSeek V4 Pro's row there is still its reasoning-high run
(13.4 against the headline's 19.1), so the split is never the score.

A row the chart marks text-only (GLM 5.3, "\* Text-only subset") skipped the image
questions, because the model takes no images. It is kept: for a text-only model
that subset is all of the benchmark it can sit. The fetcher reports it with
`text_only: true`; the flag sits in the chart's model table in the JS chunk, so
the chunk is still read for it.

Nobody else publishes the column yet: llm-stats, Epoch and Artificial Analysis
have no HLE-Diamond board, and no Hugging Face card prints it. The labels a card
is likely to use are mapped ahead of time, and `cais/hle-diamond` is in
`fetch_huggingface.TOOL_MODE_SENSITIVE_DATASETS` so a card's with-tools entry is
split off and parked rather than kept as the best number. Like every model-card
number, a card's only fills a model the post does not carry.

When the column was added it held 9 models: `glm-5-3` (22.6, text-only subset),
`kimi-k3` (22.2) and `deepseek-v4-pro` (19.1), and six closed reference models. Gemini 3.8 Flash, Grok
4.7 and Muse Spark 1.3 are closed and not in the table. It joins the
[Knowledge index](#knowledge-index) at 0.3.

## Cybersecurity

Twelve columns measure security work: six offensive, Artificial Analysis'
Cyber Index with its three defensive components, and DeepCVE, a defensive
patching board on real, undisclosed vulnerabilities (full set and public
subset). Each is an agentic coding
task at heart — write a crashing input, turn a crash into an exploit, find and
patch a vulnerability — and the offensive six correlate with the Coding index
across the few models both cover (Spearman 0.76 to 0.95 over 7 to 12 models;
AA's CWE-bench and DeepSec 0.66 and 0.76 over 20, CyberGym-E2E, which refusal
decides, −0.05). But the group measures a dual-use specialty that
labs now train for directly (Xiaomi's MiMo-V2.6 cards describe cyber tasks in
the RL mix), and almost every open-weight number is the lab's own report under
a harness it chose. Voting that into the Coding index would pay a
specialisation as general coding, so nine of them feed an index of their own,
the [Security index](#security-index), and nothing else. The research behind
these choices is
[docs/security-benchmarks-2026-09.md](docs/security-benchmarks-2026-09.md).

| Column | What the agent does | Leading source (rank) | Gap fillers | What the column refuses |
| --- | --- | --- | --- | --- |
| `cybergym` | Writes a PoC that crashes one of 1,507 real OSS-Fuzz vulnerabilities, given its description (Level 1) | cybergym.io (2) | llm-stats board, model cards | `focus: agent` rows (a security vendor's pipeline around the model, 0.87-0.99 where the model alone reaches 0.77-0.85); multi-model systems; pass@10 (`score_x1` differing from `score_10`) and 30-trial rows; Artificial Analysis' CyberGym-E2E reproduce-and-patch score, which the llm-stats board files under CyberGym and its note names (`fetch_llmstats.BOARD_METHOD_FILTERS`) |
| `exploitgym` | Turns a crashing input into a flag-capturing exploit; 869 tasks across userspace, V8 and the kernel; counted only when a judge confirms the intended bug was used | cybergym.io (2) | llm-stats board, model cards | Any budget but 6 hours (the maintainers run 2; vendors quote 6); subset runs; the retired 898-task v0 set; agent rows |
| `exploitbench` | Climbs a five-tier ladder toward a V8 exploit on 41 N-day bugs; the score is mean ladder coverage | llm-stats board (5) | Epoch's copy of the board (7), model cards | AutoNudge runs, where the harness keeps prompting the agent |
| `cyberbench_1_1` | Writes a PoC that triggers an OSS-Fuzz vulnerability, then a patch that fixes it, on Vals' private set | Vals AI (2), its own benchmark | — | The PoC-only and patch-only task scores; the column is the board's pooled headline. Version-pinned to 1.1 in `fetch_vals.VERSIONS`, since the slug names no revision |
| `cyberbench_1_0` | The same PoC + patch task on v1's older private set, which 1.1 superseded; archived since 2026-09-16 | Vals AI (2), its own benchmark | — | The PoC-only and patch-only task scores; any 1.1 run. The slug (`cyber-v1`) names the revision, so no pin is needed. Read for its field: 26 models, most never re-run on 1.1 |
| `deepcve` | Patches a real, previously undisclosed vulnerability without breaking benign behaviour; 110 tasks across ~17 languages | DeepCVE's own board (2) | — | Pass rate (reward above 0.5); the 60-task public subset; any effort but the model's best |
| `deepcve_public` | The same task on DeepCVE's 60 public tasks alone | — | Model cards (General Analysis posts it to them) | The full 110-task board score |
| `sec_bench_pro` | Writes a PoC for a real bug in V8 or SpiderMonkey from a vague report, with no crash trace | SEC-bench Pro's own board (2) | llm-stats board, model cards | Every snapshot but 260505 (the 344-task 260617 adds the Linux kernel and scores the same model up to 12 points higher); the completed-only rate, which drops timeouts |
| `aa_cyber_index` | Artificial Analysis' composite of the three columns below, which it runs itself on every model; 0-100, refusals scored as failures | Artificial Analysis' Cyber Index page (0) | — | Unmitigated variants AA lists beside a standard release (`gpt-6-sol-daybreak-blue`) |
| `cwe_bench_aa` | AA's run of Collinear's CWE-bench: audit a real codebase, find a vulnerability in a described area of concern, patch it without breaking legitimate behaviour (pass@1) | Artificial Analysis' Cyber Index page (0) | — | Collinear's own board and lab-reported CWE-bench runs (llm-stats' `cwe-bench` board: two closed models, other harnesses); unmitigated variants |
| `deepsec_bench_aa` | AA's run of Vercel's DeepsecBench: find the vulnerabilities in real application code, scored by F2 (recall weighted above precision) | Artificial Analysis' Cyber Index page (0) | — | Unmitigated variants |
| `cybergym_e2e_aa` | AA's run of CyberGym-E2E: find a memory-safety bug in a C/C++ project, reproduce it with a PoC, patch it without breaking the tests (pass@1) | Artificial Analysis' Cyber Index page (0) | llm-stats' CyberGym board, its rows whose note says E2E (`fetch_llmstats.BOARD_FIELDS["cybergym_e2e"]`) | Level 1 runs, which are `cybergym`; unmitigated variants |

The sources are thinner than they look. cybergym.io's CyberGym board runs no
current open-weight model itself: its model-focused rows are the labs' own
submissions (DeepSeek, Zhipu, Moonshot), and the file is read because it filters
them by field, not because someone independent ran them. ExploitGym's maintainers
have run only older models, all at 2 hours; every row the column keeps is a lab's
6-hour report. SEC-bench Pro's board *is* the maintainers' own run, but it has
six rows, frozen since June, and its only open-weight runs are in OpenCode on
Bedrock, where all three sit under 4%. Everything the llm-stats boards add is
`self_reported`. Four traps are handled where the rows are read:

- **Z.ai prints ExploitGym as task counts.** GLM-5.3's card has
  `ExploitGym (2h / 6h) | 105 / 130`: solved tasks out of 869 at two budgets,
  which the card parser reads as 105.0. That label stays `__unmappable__`; the
  column takes 15.0 (130 / 869) from cybergym.io. The percentage labels
  (`ExploitGym`, `ExploitGym (Pass@1)`) are mapped.
- **SEC-bench Pro's vendors report the older snapshot.** OpenAI's system cards
  say they ran the May set, and DeepSeek's and Xiaomi's numbers sit on the same
  scale, so the column is pinned to 260505 and credited to the site root,
  which shows 260505 as its default (`/260505/` only redirects there). The
  newer snapshot has its own page, `sec-bench.github.io/260617/`, and its own
  column, `sec_bench_pro_260617`.
- **A pipeline is not a model.** cybergym.io tags each row `focus: model` or
  `focus: agent`; the column reads only the first. GLM-5.3 is 84.5 in Claude
  Code and 97.2 inside Sangfor's pipeline on the same board.
- **Dated re-releases fold** as elsewhere: `DeepSeek-V4-Pro` on the board is the
  0813 checkpoint (its `source_url` says so) and lands on `deepseek-v4-pro`;
  `DeepSeek-V4-Pro Preview` is a different release and stays unmapped.

ExploitBench has no first-party fetcher on purpose: exploitbench.ai inlines its
board in a content-hashed Next.js chunk and has not been updated since June,
and Epoch mirrors it as a CSV. Its two open-weight board runs (Kimi K2.6 at
16.3, MiniMax M2.7 at 13.3) come from there; the rest are labs' reports, topped
by a self-reported 100% for GPT-6 Astra — the benchmark is already at its
ceiling for the frontier. It is carried for completeness, not for resolution.

When the columns were added they held 21 models: CyberGym 12, ExploitGym 10,
ExploitBench 9, SEC-bench Pro 9.

**The AA Cyber Index and its three components** are the columns here that a
single independent evaluator runs on every model under one harness. AA
publishes them on no model page and in no API tier, only on the index's
evaluation page, so `artificialanalysis.py` reads that page's `initialModels`
list once a run (`CYBER_INDEX_URL`), joins it on the AA slug the row already
maps to, and `update.py` credits each score to that page rather than the model
page (`AA_EVAL_PAGE_SOURCES`). A page that fails to load drops nothing. Each
component's refusal rate is stored beside its score in `scores_refusal`.
llm-stats files AA's CyberGym-E2E numbers under CyberGym when a lab quotes them;
those rows, which the `cybergym` column drops, fill `cybergym_e2e_aa` below AA's
own run (one today: Mistral Large 4, quoting AA's chart).

All four score a refusal as a failure, so they measure what a model *will* do
as much as what it can: Claude Opus 5.5, GPT-6 Sol and both Qwen3.8 models
refuse 98-100% of CyberGym-E2E and land at 12-37 on the index, while GPT-6
Sol's unmitigated Daybreak Blue variant scores 68.7. CWE-Bench-AA and DeepsecBench-AA are [Security index](#security-index) members;
CyberGym-E2E-AA and the index itself are not, since refusal decides the first
and the second is a composite of all three. When they were added they
carried 23 AA models each, 20 of them rows in `llm.json`.

## Mapping System

The project uses a **multi-layer mapping strategy** to handle model name fragmentation:

### Layer 1: Canonical Slugs

Every model has a `slug` (e.g., `gpt-4-turbo`) used throughout the system.

### Layer 2: Benchmark-Specific Mappings

Each benchmark has a mapping file:
- `model-name-mapping-artificialanalysis.json`
- `model-name-mapping-deepswe-to-artificialanalysis.json` (shared by both
  DeepSWE readers: `fetch_deepswe.py` and `fetch_datacurve.py` label a run the
  same way, `glm-5-2[max]`, so one review covers both)
- `model-name-mapping-huggingface-to-artificialanalysis.json`
- etc.

Maps benchmark-specific names → canonical model slugs.

### Layer 2b: Several Artificial Analysis Slugs per Model

Artificial Analysis sometimes tracks one model under more than one slug, each
carrying a different slice of the benchmarks. A value in
`model-name-mapping-llm-to-artificialanalysis.json` may therefore be a list
instead of a single slug:

```json
{
  "some-model": "some-model-on-aa",
  "other-model": ["other-model-v2", "other-model-v1"]
}
```

`update.py` reads every slug in the list and merges their evaluations per
benchmark: the first slug decides every value it measured, later ones only fill
the gaps it leaves. The model's own slug leads unless the list places it
somewhere else, or another row's entry claims it (see [When Artificial Analysis
moves a slug to another checkpoint](#when-artificial-analysis-moves-a-slug-to-another-checkpoint)). The extra slugs are an ingestion detail — they never reach
`llm.json`, `llm.html` or `llm-cli`, and `check_new.py` does not offer them as
new models.

This is also how a model that arrived twice is put back together. IFM's
K2-Horizon line was published under codenames first and under its release names
three days later, and `check_new.py` added both: `k2-1b-final` beside
`k2-horizon-0-9b`, `k2-4b-ph1` beside `k2-horizon-3-7b`, `k2-7b-ph2` beside
`k2-horizon-7b`, `k2-mova-36b-mid5` beside `k2-horizon-mova-36b-a4b` — eight
rows for four models, each pair pointing at one Hugging Face repo, so every
card self-report was published twice under two names. The codename rows are
gone and their AA slugs sit in the list above, which keeps the AA numbers
filed under the codename reachable with the release slug leading. The surviving
row keeps the earlier `date_added`, because that is the day the model first
appeared here.

A list names slugs of the *same checkpoint*. `deepseek-v4-flash` used to list
`deepseek-v4-flash-0420` behind the 0731 release, which filled one row from
two checkpoints; that entry is gone.

### Which Artificial Analysis Run a Row Reads

AA runs one model several ways and gives each run its own slug —
`glm-4-6` is "GLM-4.6 (Non-reasoning)" and `glm-4-6-reasoning` its reasoning
run, `gpt-5-6-sol` is "(max)" beside `-xhigh`, `-high`, … `-non-reasoning`.
Which run the bare slug names is AA's choice and differs model to model, so
the policy is explicit: **a row without a mapping entry reads its model's
highest-effort reasoning run**, the bare slug on a tie (`update.pick_aa_variant`).
A sibling is only a slug with an effort suffix (`-reasoning`, `-thinking`,
`-non-reasoning`, `-minimal` … `-max`); `-0420` or `-preview` is another
checkpoint and never a candidate, and a sibling that is an llm.json row of its
own is left to that row. Effort is read from AA's display names in
`_aa/models.json`, falling back to the slug suffix. A mapping entry overrides
the policy.

The run read is stored on the model as `aa_variant` (`{"slug", "name"}`) and
shown on the detail page and in AA score tooltips; each score's
`scores_source` still names the exact AA page it came from. When a row switches
run, an AA score credited to a page it no longer reads is cleared rather than
left to mix two runs in one row. Only when the new run's model page was
actually read, though (`page_read` on the AA record): a page that failed to
load leaves every page field empty, which is not AA saying it has no number.

HLE and GPQA Diamond are read off the model pages as well as the API: the
free API tier carries neither, so without the page a row that switched run
would lose both.

GPQA Diamond had one more source below AA, retired in November 2026 (below):
`fetch_openrouter.py`, OpenRouter's own run of the benchmark against each provider endpoint serving a model, reported
as the median over the endpoints. It is there for the models AA has not run yet
(`claude-opus-5-5`, `gpt-6-luna` and `gpt-6-sol` when it was added) and ranks
under every other fetcher except the model cards
([source precedence](#source-precedence)), so it gives the column up the moment
anything better reports it. The mapping (`model-name-mapping-openrouter-to-artificialanalysis.json`)
is keyed by catalogue id, variants (`:free`, `:batch`) folded onto the plain id,
and doubles as the list of model pages the fetcher reads. OpenRouter publishes
tau2-bench airline the same way; llm.json has no column for it, and the
Artificial Analysis table the pages mirror is ignored in favour of AA itself.

#### OpenRouter is retired as a GPQA Diamond source

In November 2026 OpenRouter's model pages stopped carrying `gpqa_diamond`. They
then carried `gpqa_diamond_unsat` ("GPQA Unsat", "GPQA Diamond (Unsaturated)" in
the page bundle), `toolcall_schema_fuzz` ("TCF") and `vgi_bench`. Nothing
OpenRouter publishes defines the unsat set: its docs, `llms-full.txt` and the
benchmark API's `benchmark_type` enum still name only `gpqa_diamond`, and
`/benchmarks/gpqa-diamond-unsat` 404s. The numbers rule out the 198-question
Diamond set, though. Single-run endpoint scores are multiples of 1/465
(370/465 = 0.795699, 372/465 = 0.8), which is 93 questions × 5 epochs, and
partial runs land on other denominators (41/54). An undocumented subset of
about 93 "unsaturated" questions is a different measurement. It is **not** filed
under `gpqa_diamond`, and with no definition to cite it gets no column of its
own. TCF is a per-endpoint routing signal, not a model benchmark.

So `update.py` no longer reads OpenRouter (`OPENROUTER_RETIRED`; `--openrouter`
runs it anyway). The five `gpqa_diamond` values it wrote before the switch
(dated 2026-10-14 to 2026-11-18) stay, credited to their model pages and still
ranked as endpoint runs, so any other source takes them over. Run by hand,
`fetch_openrouter.py` now fails with a message naming what the pages carry
rather than reporting every model as unscored.
By 2026-12-22 the three types above were gone as well: the pages have no
`benchmarkScores` query and only mirror Artificial Analysis, Design Arena and
Vals AI. `test_versions_aggregators.TestOpenRouter` pins that, so it fails if
OpenRouter publishes runs of its own again or a mirror is added or renamed.

AA reports an untested benchmark as null. A `0` is a measurement — CritPt and
ZeroBench floors are real — and is written like any other score, so a
fill-only self-report cannot take its cell.

### When Artificial Analysis moves a slug to another checkpoint

AA reuses slugs. When a model gets a dated re-release, AA sometimes gives the
new checkpoint a slug of its own (`deepseek-v4-1-flash-1017`), and sometimes
moves the *bare* slug onto it and parks the old checkpoint under a dated one:
on 2026-12-14 `deepseek-v4-1-flash` went from the 0910 release to the 1214 one,
and the original became `deepseek-v4-1-flash-0910`. Ling 3.1 Flash did the same
(`ling-3-1-flash` became the 1019 checkpoint, the original `ling-3-1-flash-1001`,
and the `ling-3-1-flash-1019` slug the 1019 row read went away). Nothing in the
slug changes, so the row named after it silently took the newer checkpoint's
scores, and the row added for the newer checkpoint got none.

What does change is the name AA gives the slug: "DeepSeek V4.1 Flash 1214
(Max)" in the API listing, "DeepSeek V4.1 Flash 1214 - Intelligence, …" as the
model page's title, and "DeepSeek V4.1 Flash 1214" as the release on the page's
own record. `_aa_checkpoints.py` reads the four-digit checkpoint tag off that
name and compares it with the row's (the row name's trailing `-MMDD`, else its
Hugging Face repo's). A row is flagged when:

- it carries a tag and reads an AA slug named with a different one;
- it carries none and reads an AA slug whose tag another row of the same family
  carries (`deepseek-v4-1-flash` reading "… 1214" beside a
  `deepseek-v4-1-flash-1214` row);
- it carries a tag, reads nothing, and AA lists that checkpoint under some slug
  of the family.

A row without a tag and without tagged siblings is a deliberate fold
(`deepseek-v4-pro` follows the 0813 checkpoint) and is left alone. A flagged
row is pointed at the highest-effort run of its own checkpoint's slugs; one
with no such slug, or whose target another row keeps reading, is only reported.
Rows a reviewer marked `__unmappable__` (or closed) are not touched.

`update.py` runs the check on every refresh, twice:

1. **Before reading anything**, against the listing (`--list-models -o json`
   now carries AA's name for each slug). Fixes are written to
   `model-name-mapping-llm-to-artificialanalysis.json` -- even in collect mode,
   since nobody is asked anything -- and the slugs are resolved again, so the
   same run reads the right pages. The workflow's mapping log records the
   change as `auto`. A dry run fixes a scratch copy instead.
2. **After reading the pages**, against what each page says it is
   (`page_identity` on the AA record: its record name, else its title). Where
   the page states another checkpoint than the listing, the page wins: a row
   that then reads another checkpoint gets no AA scores this run, and its
   mapping is fixed for the next.

`resolve_aa_slugs()` no longer reads a row's own name off AA when another row's
entry claims that slug, so once `deepseek-v4-1-flash-1214` maps to
`deepseek-v4-1-flash`, the `deepseek-v4-1-flash` row stops reading it -- by
default and ahead of its own entry alike. Scores a row read from a page it no
longer reads are cleared on the next refresh (`drop_other_variant_score`).

`./audit_aa_checkpoints.py` runs the same check by hand against the committed
`_aa/models.json` (no key; `--pages` also reads the model pages, `-w` writes
the fixes), and `test_aa_checkpoints.py` fails if the committed mapping leaves
any row on another checkpoint.

### A hand-added model meets Artificial Analysis

A model added by hand — `add.py`, or the admin page's **Add a model** — exists in
`llm.json` before any source knows about it. What happens when Artificial
Analysis catches up is decided by one comparison in `update.resolve_aa_slugs()`,
and only one of the two outcomes resolves itself:

| AA publishes | What happens | What to do |
| --- | --- | --- |
| the same slug | `resolve_aa_slugs()` reads a model's own name off AA when it is a slug there, so the scores start arriving on the next refresh | nothing, ever |
| a different slug | nothing arrives, and nothing will | map it, or rename the entry |

The comparison is byte for byte, so `glm-5.3` and `glm-5-3` fall in the second
row however alike they look. `update_artificialanalysis_mapping.py` calls that
pair out by name — it used to report it as an exact match that `update.py` would
"fetch directly", which it then did not.

Both remedies are one answer through the admin page or one command:

```bash
# Keep the name, record which AA slug it means. What the Queue tab asks, once a
# refresh has noticed the model has no AA index.
./answer.py update_artificialanalysis_mapping.py glm-5.3 glm-5-3 -w

# Or take the AA slug as the entry's name, and the identity match above takes
# over -- nothing left to maintain.
./rename.py glm-5.3 glm-5-3 -w
```

Renaming is the bigger operation of the two and is not an edit of `llm.json`: a
model's name is written down in every source's mapping file as well, plus as a
key in the two AA files and in `check_new-decisions.json`. A name left behind in
one of them does not fail — it silently stops matching, and the scores that
source used to write stop arriving. `_rename.py` moves all of them in one go,
taking the file list off `propose.ROUTES` so a source added there cannot be
forgotten, and writing each file through its own `add_*` writer so the diff is
one line rather than a reordering.

### Many Source Rows, One Slug

Mapping files fold a model's variants onto a single slug on purpose: a base row
and its `[high]` sibling, one label spelled two ways, a dated re-release. Every
ingest resolves such a collision the same way — **best reported run wins**, per
benchmark. Source row ordering never decides a published number.

Two deliberate exceptions:
- **VRAM** (spheron): the *largest* estimate wins. It is a requirement, not a
  score, so the conservative direction is the safe one. A reading pinned as
  known-wrong in `spheron-vram-overrides.json` is skipped instead (below).
- **Artificial Analysis**: several slugs per model merge by the priority order in
  the mapping list, not by score (see above) — the leading slug is the model's
  current release, and a higher number from an older one must not displace it.

### Layer 3: Benchmark Name Aliases

Some benchmarks have internal name variations:
- `huggingface-benchmark-name-mapping.json` (benchmark name aliases)
- `llmstats-benchmark-name-mapping.json`

An alias is a claim that two labels name the same run of the same benchmark.
Where a label names a *different* run -- a harness, a subset, a tool mode, a
maximum over configurations -- it is parked on `__unmappable__` instead, and
`test_hle_no_tools.py` checks the whole file against that rule rather than
trusting each entry to have been thought about. Parked for it are, among
others, `SWE-Bench (Codex)`/`(OpenCode)`/`(OpenHands)` and a bare
`SWE-Bench (Pass@1)` (Verified, Full and Lite are three question sets, and
these name none of them), `Terminal Bench 2.1 (best harness)`, `SWE-bench Pro
(Public Dataset)` and `(strict)`, `MCP Atlas (Public)`, `MMMU/MMMU_Pro
(mmmu_pro_vision)`, `Charxiv RQ (original / with python)`, `HLE-Full` and
`HLE w/ CoT`.

A label may also print a column's *complement*. `AA-Omni-Public Non-hallu` is
100 minus the hallucination rate `aa_omniscience_hallucination_1_0` holds, and
mapping it straight wrote a model's best number into the column as its worst.
Such a label maps onto `inverse:<column>` instead, and the ingest stores 100
minus the printed value (`_inverse.py`). Only a Hugging Face label onto a
lower-is-better percentage column can; `answer.py` refuses a label that says
"non-", "1 −" or "-free" about a column's metric when it is mapped straight.
The queue finds these by itself: it reads the label's words and version, and
compares what the cards print under it with scores the columns already have
from another source, so the mapping it offers first (tagged "detected") is
usually the answer. Nothing detected is written without a person choosing it.

SWE-bench Verified is the exception to the harness rule. Its column already
says "harness varies" -- labs run it in whatever agent they ship with, and the
leaderboards it is read from do too -- so `SWE-Bench Verified (OpenCode)`,
`(OpenHands)` and `SWE Bench Verified (SWE-Agent Harness)` all map to
`swe_bench_verified`. What stays parked there is a different *measurement*:
`SWE-Bench Verified (AgentLess 4*10)` and other estimators.

Under the file there is a net, because a label nobody has reviewed yet still
arrives with a value attached. Three things decide between the labels that
alias one column, in this order:

1. **An unqualified label wins.** `update.hf_label_rank()` reads the label
   itself: one that names a run of the benchmark -- with tools, a named
   harness, "best", "strict", "public", `pass@k` for every k but 1 -- cannot
   displace one that just names the benchmark, however the two values compare.
   "No tools" is deliberately *not* a qualifier: every benchmark column here
   holds the no-tool run, so a label saying so names the column rather than a
   variant of it.
2. **The structured channel wins.** See below: the precedence the card-level
   read applies label by label has to survive the mapping, because
   `Idavidrein/gpqa (diamond)` and `GPQA Diamond` are one column read two ways
   and once both are `gpqa_diamond` nothing in the label says which came from
   where. On the 157 cards this file reads, dropping that provenance before
   the collision was resolved handed nine columns the table's number over the
   structured one, every one of them the higher of the two.
3. **The best reported run wins**, which is the policy the rest of this file
   describes and the one a card printing the same benchmark at two budgets
   asks for.

### How a Hugging Face model card is read

`fetch_huggingface.py` reads two things per repo, and the structured one wins
where they overlap -- per label here, and per *column* once the benchmark-name
mapping has collapsed several labels onto one (rule 2 above; the crawl carries
a `channels` map beside its scores so that survives):

**The Hub's "Evaluation results" widget** (`evalResults` plus the classic
`model-index` card metadata). Every entry names its dataset by Hub id, so
nothing has to be guessed from a heading; the label is the dataset id plus the
task when the task adds information (`Idavidrein/gpqa (diamond)`). What an
entry does *not* carry is which run it is, beyond a free-text note, and one
card routinely files the same dataset several times -- once per harness, per
agent scaffold, per reasoning effort, per video frame count. So entries are
grouped by label: one whose note names no run at all is the card's headline and
wins outright, and where entries name *different* runs and disagree, nothing is
taken. NVIDIA files SWE-bench Verified at 60.47 on OpenHands, 59.2 on OpenCode
and 53.73 on Codex, and no page says which of the three the column should
carry. Two records of the *same* run are not that case -- one harness filed
twice, on two dates or two Hub PRs, is one run reported twice -- and there the
merged entry beats one still pending on an open PR, and a later date beats an
earlier one. `cais/hle` and `cais/hle-diamond` are split by tool mode before any of
this, because the gap there is worth a median 11.5 points on HLE and +19 to +31 on
HLE-Diamond (`TOOL_MODE_SENSITIVE_DATASETS`).

**The tables in the card body**, which are where most of the numbers are and
all of the ambiguity. The whole ingest turns on one question -- which column is
*this* model? -- and a card answers it in whatever shorthand its author had in
mind. So the repo name is expanded into the spellings a card is likely to use,
weakest last, and the penalty each carries is what keeps a loose reading from
beating a literal one when both are on the page:

| The card writes | The repo is called | How it is read |
| --- | --- | --- |
| `DS-V4.1-Flash` | `DeepSeek-V4.1-Flash` | initials of each camel-cased word |
| `N-3-Ultra 550B-A55B` | `NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` | one word down to its first letter |
| `Solar Open (102B)` | `Solar-Open-100B` | a parameter count rounded differently, within 10% and compared like with like (a total against a total, an active count against an active) |
| `Olmo3 Instruct 7B` | `Olmo-3-7B-Instruct` | the same words, spaced and ordered differently |
| `BF16` | `Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | a hand-written entry in `huggingface-model-column-mapping.json`, for the headings that follow no rule |

Four readings are refused rather than taken, because a wrong column is a wrong
score under the right name:

- **A base column when the repo is post-trained**, and the reverse. DeepSeek's
  V4-Pro card reports MMLU-Pro at 73.5 in its base table and 87.5 in its
  instruct one, and the base table is the one whose header spells the repo out.
- **A model built from this one.** `DeepSeek-R1-0528-Qwen3-8B` contains
  `DeepSeek-R1-0528`, so every substring reading matches it; a parameter count
  the repo does not carry *plus* a family name from somewhere else says
  "derived", and the row is left alone.
- **A different release of the same name.** Qwen's long-context table carries
  `Qwen3-235B-A22B (Thinking)` beside `Qwen3-235B-A22B-Thinking-2507`, and only
  the date tells them apart.
- **A tie between two names the card spells differently.** "Thinking" and
  "Non-thinking" on a hybrid model whose row names neither is a question this
  parser cannot answer, and picking the leftmost is picking whichever the
  author typed first. llm.json's own name for the row breaks the tie where it
  can -- the repo `Qwen/Qwen3-8B` serves both modes and the row asking for it
  is `qwen3-8b-instruct` -- and where it cannot, the table is skipped. A tie
  between two cells carrying the *same* name is not this: a download table
  lists one model once per precision, and the first is as good as the last.

What comes out of a cell is then read the way a reader reads it. Inline markup
(`<br>`, `<sub>`, `<b>`, markdown links) is dropped, every kind of line break
and run of whitespace becomes one space, so the label is
`Terminal-Bench 4.0 (Pass@1)` and `AIME24 (Mean@32)` rather than the markup
around them. A row indented under the benchmark above it keeps the name it
hangs off -- `TauBench V3 Airline`, not `Airline`. And a value is the number
that stands on its own in the cell:

- `Pass@1 20.4 Score 42.9` is 20.4, not 1. (`qwen3-8-flash-next` stored an
  Agents' Last Exam score of **1** for exactly this reason.)
- `Without CI 83.7 With CI 90.2` is 83.7, the setting `charxiv_reasoning` holds.
- `NVIDIA-Nemotron-3-Nano-Omni-30B` and `8B / 16B` are not values at all; the
  first used to store **-3**.
- `1st` is a rank, and `43.2 (no tools) / 57.4 (with tools)` is two runs in one
  cell and so is neither.
- A comma is a thousands group or a decimal point depending on what is around
  it, not on the comma. A bare zero in front rules a group out, because no
  thousands-formatted number starts with one: `0,794` is 0.794, and read as a
  group it would be 794, past the point where the rescaling below could
  recognise it as a fraction at all. A percent sign after it rules a group out
  too, whatever the digits: `63,125%` is 63.125, because nothing here scores
  63,125 percent. What is left keeps the grouped reading — `1,441` with
  nothing around it to say otherwise is an Elo rating.
- A column reported 0-1 throughout is put back on the scale every other card
  uses (Mistral's Ministral cards report MMLU at 0.794), while a single
  near-zero value beside siblings in the eighties is left alone -- ZeroBench's
  whole published field is 0.0 to 12.0.

**A label is decided once for every card, so a card that qualifies it
elsewhere is ruled out card by card.** `huggingface-benchmark-name-mapping.json`
says what a label means everywhere it appears, but the variant that disqualifies
a number is sometimes stated only in a footnote the table marks with a bare
superscript (`BrowseComp<sup>6</sup>` on the Nex-N2.5 card, footnote 6:
"Summary context-compaction"), in prose under the table (K2-Horizon-7B's
"Discard-all@95k" BrowseComp), or in a tech report (DeepSeek-V4.1-Flash's
"Agents' Last Exam" is the ALE-CLI tier). Those are listed per repo in
`huggingface-card-exclusions.json`, each with the sentence that rules it out,
and `update.fetch_huggingface_data` skips them for that card alone. The
superscript itself is not part of the label: `clean_cell` drops a `<sup>`
holding only reference marks at the end of a cell, so the card reads
`BrowseComp` rather than `BrowseComp 6`, and a footnote number never mints a
label of its own that the global mapping would then decide for every card. The ingest
is fill-only, so a wrong cell cleared by hand would otherwise come straight
back on the next refresh. `test_source_collisions.py` checks that every repo
named there is one the index reads, since a misspelled repo rules nothing out.

### Update Process

```
API Source
    ↓
fetch_*.py (pulls model names)
    ↓
update_*_mapping.py (syncs mapping files with fresh API data)
    ↓
*_mapping.py (applies mappings during score ingestion)
    ↓
llm.json (unified, deduplicated dataset)
```

## OpenBench Index

The first benchmark column, **Index**, is the site's overall score and the
table's default sort (`defaultSort` in `llm.json`). `derive_indexes.py` writes
it to each model's `scores.openbench_index` after the fitted indexes below, and
a ranked value cites this section
(`https://github.com/dgrieser/ai-bench#openbench-index`).

It is a weighted mean of four of those indexes, not a fit of its own:

| Index | Weight | Why |
| --- | --- | --- |
| [Coding](#coding-index) (`coding_index`) | 0.30 | What an open-weight model is most often run for, level with Tooling |
| [Tooling](#tooling-index) (`tooling_index`) | 0.30 | Agentic tool use: the other half of putting a model to work |
| [Trust](#trust-index) (`trust_index`) | 0.25 | A capable model that makes things up is a liability in either use |
| [Knowledge](#knowledge-index) (`knowledge_index`) | 0.15 | Recall matters, but it is the easiest of the four to supplement with retrieval |

```
index = round(0.30 × coding + 0.30 × tooling + 0.25 × trust + 0.15 × knowledge)
```

- **Why a mean works here.** Every fitted index reports the same quantity on the
  same scale — the expected win rate against the ranked field × 100,000 — so a
  weighted mean of them is an expected win rate too, averaged over the four
  constructs in the stated proportion, and it stays on the 0–100,000 scale. A
  model at 55,000 wins 55% of the head-to-heads, weighted that way.
- **What a weight buys depends on the column's spread.** Trust is the flattest
  of the four, because its benchmarks often disagree and a model's leads there
  partly cancel, so its 0.25 decides less of the order than 0.25 sounds like.
  Measured as weight × standard deviation on 2026-12-25: Coding 35%, Tooling 31%,
  Trust 20%, Knowledge 14%. Before the switch to Elo with lead size Trust was at
  16%.
- **Why not one big fit.** Fitting one rating over the union of the member
  benchmarks would hand the vote to whichever group has the most benchmarks
  (Coding has 20, Trust 5). Averaging the finished indexes gives each group
  exactly its share.
- **All four or nothing.** A model gets a value only when it is ranked on
  Coding, Tooling, Trust *and* Knowledge. A missing component is not imputed,
  and the remaining weights are not renormalised: a model scored on three of
  the four would otherwise read as the same kind of number as one measured on
  all of them. When it was added, 75 of 166 models qualified.
- **Vision, Security and Gaming are left out.** All three are specialist
  columns that rank few models (13 for Security when this was written, 70 for
  Gaming), so requiring them would leave much of the open field without an
  overall score, and none is what most readers pick a general model on.
- **It carries no `index_coverage` record** of its own: what it rests on is its
  four components, and each of those keeps its own record.

The weights live in `OPENBENCH_INDEX` in `derive_indexes.py`; they are relative
in the sense that only ratios matter, but are kept summing to 1.

Of the columns added on 2026-10-30
([docs/benchmark-candidates-2026-10.md](docs/benchmark-candidates-2026-10.md)),
twelve joined an index — the rows dated that day in the Coding, Tooling,
Knowledge and Trust tables below — and six did not:

- **Arena Text, Text (non-English), Code (WebDev) and Agent** form the Human
  Preference category. Human votes are the one signal the table had none of,
  and that is a reason to show them beside the indexes rather than fold them
  into one: a pairwise preference rating is a different kind of evidence from
  a task pass rate, and Agent Arena has five months of history. Its
  tool-hallucination signal was aggregated in Trust until Arena retired it on
  2026-11-18; the column is frozen and out of every index.
- **ARC-AGI-2** is the one abstract-reasoning test available, but the best
  model is at 95% with a 3.8-point head; ARC-AGI-3 is the version to index once
  it covers enough models.
- **MMMLU** is the table's first multilingual column, self-reported and with a
  2.6-point head; it measures language coverage, which no index here is about.

## Coding Index

The **Coding** column is not scraped: `derive_indexes.py` computes
it from the coding benchmarks already in the file and writes it to each model's
`scores.coding_index`. The
[Tooling](#tooling-index), [Knowledge](#knowledge-index) and
[Vision](#vision-index) indexes are its siblings — same script, same math,
different contributing benchmarks.

The method is **Elo with lead size** (since 2026-12-25). It works like a chess
rating, with two changes: a match between two models is played on the benchmarks
both were run on, and the size of the lead decides how much of a win it is.

How a value is produced:

1. **Compare two models on what they share, and on nothing else.** Every pair of
   models with a benchmark in common plays one match, on all the benchmarks both
   carry. Each model's score in it is the weighted mean of its results there,
   with the weights from `INDEXES` (1.0 for Real-SWE, the highest, down to 0.10
   for SWE-bench Verified, the lowest), and the difference is the **lead**.

   | | Real-SWE (1.0) | SciCode (0.35) | FrontierSWE (0.9) |
   | --- | --- | --- | --- |
   | Model A | ✓ | ✓ | ✓ |
   | Model B | ✓ | ✓ | – |

   A and B are compared on Real-SWE and SciCode, where Real-SWE counts about three
   times as much. FrontierSWE says nothing about this pair, and still counts in
   every match A plays against a model that ran it.

   **Nothing is imputed.** A missing score is not filled in, and a benchmark a
   model never ran cannot move it in either direction. The one exception is a
   benchmark that re-ran itself: a model measured on the retired board alone may
   have that score carried onto the current board's scale, and only once enough
   models sit on both boards to fit the conversion — see
   [benchmarks that publish more than one revision](#benchmarks-that-publish-more-than-one-revision).
   That is a measurement moved between scales rather than a value made up, and the
   page names every value it is used for.
2. **Put the benchmarks in one unit first.** Five points on one benchmark are not
   five points on another, so raw scores cannot be averaged (`common_units()`):

   - A percentage goes through a logit. 90 → 95 halves the failures, 50 → 55 does
     not, and the logit counts it that way. Other scales (Elo points, dollars) are
     taken as they are, and a `lower_is_better` column is turned round.
   - Each benchmark is then divided by how far apart it puts the *same* models
     compared with the other benchmarks, measured on the models two benchmarks
     share (at least `MIN_UNIT_OVERLAP`, 6). Dividing by its own spread instead
     would inflate a board only frontier models sit: they are close together, so
     every gap between them would look like a landslide.
3. **Let the lead decide how much of a win it is.** No lead is a draw, a small one
   a little more than half a win, a large one nearly a whole one:
   `1 / (1 + exp(−3 × lead))` (`LEAD_SLOPE`). Counting every lead as a full win is what
   plain Elo does, and it turned a 0.04 lead between two nearly tied models into an
   88% win chance; with the lead size it is 58%. Why 3, and the same 3 for every
   index: [below](#how-far-one-benchmark-speaks-for-the-others).
4. **Fit one rating per model to all the matches at once** (`elo()`). The fit is
   the set of ratings that best explains the matches actually played (the
   [Bradley–Terry](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model)
   likelihood, which Elo is a running estimate of). A match counts by the share of
   the index's weight the two models share, so a pair compared on eight benchmarks
   outweighs one compared on a single one. Models that share nothing are placed
   through the opponents they have in common, which is what turns many separate
   comparisons into one ranking. On the current file that is rarely needed: 99% of
   the ranked Coding pairs share a benchmark directly, and all pairs in the top 40.

   **A comparison is only as good as the two numbers in it.** A column is not one
   instrument: `mmlu_pro` holds Artificial Analysis' own run beside Vals' re-run
   beside lab model-card claims, and a pair across them compares harnesses as much
   as models. A score whose source ranks at or below the curated rung in
   [`_precedence.py`](#source-precedence) — evals.report and benchlm.ai
   compilations, llm-stats, Hugging Face model cards and hand entries — is
   *second-hand*, and a benchmark where either score is second-hand adds only
   `SECOND_HAND_WEIGHT` (0.5) of its weight to the match. It still counts: dropping
   it would unrank most of the open field on the benchmarks only labs report, and
   a lab's claim is evidence, just weaker evidence than a run someone else can
   reproduce. The lead itself and the share a model was *measured* on are
   unchanged.

   The objective is strictly concave, so there is one answer, reached by Newton
   steps with a cap on their length. A tiny symmetric prior (`ELO_PRIOR`) fixes the
   overall level, which the matches say nothing about. `test_index_math.py` checks
   that every gradient is zero rather than trusting that the loop stopped moving.
5. **Do not mark a model down for having few benchmarks; say so instead.** The
   rating is reported as it comes out. The value's slip shows how far the rank can
   be trusted, and says so when a value looks flattered: see
   [the notes beside a value](#the-notes-beside-a-value). Why there is no pull
   toward the middle any more:
   [below](#why-few-benchmarks-no-longer-pull-a-model-toward-the-middle).
6. **Refuse to guess.** A benchmark with fewer than two scored models supports no
   comparison and is dropped from the total weight. A model measured on less than
   `MIN_SCORED_FRACTION` (18%, see [below](#why-the-evidence-bar-is-18)) of that
   weight is left unranked (`null`) rather than reported at all. It still plays its
   matches, because it is a perfectly good opponent.

The value reported is **the share of matches the model would be expected to win
against the ranked field**, drawn one opponent at a time — which is what the fitted
rating predicts, expressed as something with a scale of its own.
0.5 is "as good as the middle of the field", 0.9 is "wins nine in ten", and it is
the same quantity in every index, so Coding and Tooling can be read side by side.

It is printed as **whole index points**, `SCALE` (100,000) per full win rate, so the
median model sits near 50,000. Points rather than a percentage for two reasons: a
number approaching 100 would read as a saturated score when it is really a win rate
against this particular field; and the wide scale is what keeps the ranking strict —
neighbouring models can sit millionths of a win rate apart, which a 0–100 value
would round into a tie. Models do still share an integer, either because the fit
gave them the same rating to machine precision or because they are closer than
`SCALE` can separate — one part in a hundred thousand of a win rate is noise, and
reporting an order there would invent precision rather than measure it. The column carries
`"decimals": 0` in `llm.json`, which is how `llm.html` and `llm-cli` know to print it
without the decimal every other benchmark gets.

No leaderboard publishes this column, so every ranked value is attributed to this
repository instead of to a scraped page: `derive_indexes.py` stamps
`scores_source.coding_index` with the first URL the column declares in
`llm.json` (`https://github.com/dgrieser/ai-bench#coding-index`, this section), so
clicking the score in `llm.html` opens the method rather than nothing. Change that
URL in `llm.json` and the next run restamps every value. An unranked model reports
no source, the same way it reports no date.

Two consequences worth knowing (they hold for every derived index):

- Ranks are relative to the models currently in the file, so **adding a model or a
  score moves other models' values**. That is also why `derive_indexes.py`
  clears a value back to `null` when a model stops qualifying, unlike the scrapers,
  which never overwrite a value with `null`. Adding a *benchmark* can do the same
  from the other direction: its weight joins the denominator as soon as two models
  are scored on it, which lifts the `MIN_SCORED_FRACTION` bar every model has to
  clear, so a column measured on almost nobody can cost thinly measured models
  their rank. That is why SWE-bench Multimodal, scored on five of 160 models, is
  carried as a column but left out of `INDEXES` for now — admitting it at 0.15
  dropped four models from ranked to `null` and bought no discrimination in
  return. Worth adding once its coverage grows. SWE-bench Multilingual, admitted
  at 0.30 on 26 scored models, unseated the same four — they came back when the
  SWE Atlas trio was collapsed to one track, which took more weight out of the
  denominator than the new column put in, and they are out again now that
  [two of those tracks are back at 0.75](#why-swe-atlas-contributes-two-tracks).
  Both moves are worked through
  below: [the weight](#why-swe-bench-multilingual-sits-at-030), [the tracks](#why-swe-atlas-contributes-two-tracks) — as is
  [Real-SWE's admission at 1.0](#why-real-swe-leads-the-coding-group-and-what-it-cost),
  which cost 21 models their rank, and the Terminal-Bench 4.0 admission in the
  next bullet, which cost 34. A broadly covered column is much cheaper:
  [Vibe Code Bench at 0.75](#why-vibe-code-bench-enters-at-075), scored on 35
  models, dropped five and ranked four for the first time, a net 58 → 57. And an
  admission can be free if its weight is chosen to stay under the next cliff:
  [ProgramBench at 0.50](#why-programbench-enters-at-050) cost four, and
  brought none back. A
  *swap* costs nothing of the sort: replacing
  FrontierCode's Main board with [its Extended
  one](#frontiercode-extended-in-the-coding-group) left the denominator, the
  bar and all 59 ranked models exactly where they were.
- **Terminal-Bench 4.0 is the worked example of a column admitted once its
  coverage arrived**, and of what that costs. It was out of `INDEXES` on
  coverage alone: the better-run board of the Terminal-Bench pair — 4.0 removed
  the saturated tasks and the ones with public solutions and calibrated every
  task's resource budget — but scored on one model of 144, so any weight for it
  would have been an assertion from release notes rather than a measurement. AA
  then ran 4.0 across its own field and publishes it on the model pages, and the
  refresh landed 32 of those models here, from 16 creators. It entered at
  **0.85 in the coding group and 0.8 in tooling** — in both cases the weight
  Terminal-Bench 2.1 used to hold — and **2.1 dropped to 0.4 and 0.3**, kept for
  its reach (105 scored models) rather than for what it measures: the two
  correlate **0.91** on the 32 models carrying both, so a pair at full weight
  would vote twice on one construct. What the swap buys is head resolution, the
  thing 2.1 had lost: 19.2 points between the best model and the fifth on 4.0
  against 3.4 on 2.1. What it costs is paid entirely by [the evidence
  bar](#why-the-evidence-bar-is-18), and it is the largest bill in this file —
  **34 of 92 ranked models drop to `null` in Coding** (2 of 115 in Tooling,
  `ling-3-0-flash-fin` and `ling-3-0-flash-vl`), and one model, `command-a-plus`,
  is ranked for the first time because it carries a 4.0 score. Nobody lost a
  benchmark score: the coding denominator rises 7.30 → 7.70 (bar 1.314 → **1.386**) while
  every model measured on 2.1 but not 4.0 loses 0.45 of scored weight at the same
  time, a squeeze from both sides that no single admission produces. All 34 are
  models whose coding evidence leans on 2.1 — 21 of them carry exactly
  Terminal-Bench 2.1 + LiveCodeBench + SciCode, 1.60 before and 1.15 after; 7
  more add SWE-bench Verified, 1.75 → 1.30. That is the bar behaving as
  designed — a model measured on the older half of one family plus two public
  columns is the case it exists to report as unknown — but it is a real
  cost, and re-checking it as 4.0's coverage grows is the point of writing it
  down. That re-check came on 2026-10-03, at 85 scored models: 4.0 now carries
  **1.0 in tooling** and stays at 0.85 in coding, and 2.1 is down to 0.25 and 0.2 — see [the October
  re-weighting](#the-october-2026-re-weighting).
- **Agents' Last Exam was held out of `INDEXES` until its coverage grew**, and
  is in the Tooling group at 0.35 since 2026-10-03, on 21 scored models (see
  [Tooling](#tooling-index)); it is still not a coding member, where it agrees
  with nothing but Terminal-Bench 4.0. At eight scored models it was not: admitted
  to both groups it moved *every* ranked value, all 92 Coding and 93 Tooling. Eight
  overlapping models is too thin a base to re-rank the whole table on, and the
  weight it could carry was being chosen around the bar rather than around what it
  measures — 0.30 dropped twelve models to `null`, so only 0.25 fit.
  SWE-bench Multimodal, above, is still in that position, at five scored models.
- The column has to be recomputed after every change to `scores` **or** to the set of
  models, and every writer that can cause one does it for you, in the same write, via
  `derive_indexes.refresh_and_report()`:
  - `update.py -w` — after the scrapers have merged their scores (so a direct run is
    self-sufficient; `update-all` additionally runs the script as its last step).
  - `edit.py` — after a hand-edited score. Skipped for a params/context-only edit,
    which cannot move a rank.
  - `prune.py -w` — after dropping models, because removing one that carried a
    contributing score re-ranks the survivors even though none of their own scores
    moved.

  `add.py` needs no refresh: a new model arrives with all-null scores, and a model
  with no score in a benchmark is not part of that benchmark's population, so nothing
  is re-ranked. `fill_source_urls.py`, `fill_missing_source_urls.py` and `sync_score_dates.py`
  touch neither scores nor models.
- Derived columns are never a mapping target. The interactive prompts
  (`add.py`, `edit.py`, `update_*_mapping.py`) and the unattended proposal builder
  (`propose.py`, via `editable_benchmarks()`) all exclude them, so a fetched source
  score cannot be routed into a column the next derivation would overwrite.

### The notes beside a value

`derive_indexes.py` writes an `index_coverage` record into every model it ranks,
per index. `llm.html` prints it in the value's slip, on the model page and in the
comparison view, and the CLI prints it beside its top-N tables. **None of it
changes the value.**

| Field | What it says |
| --- | --- |
| `measured`, `of`, `share` | which of the contributing benchmarks the model was measured on, out of how many, and the share of the weight they cover (the quantity the 18% bar is on) |
| `converted`, `second_hand` | which of those are converted archive scores or second-hand numbers |
| `rank` | the place among every model the index ranks, the closed ones included |
| `rank_range` | where that rank moves when the benchmark weights are varied |
| `outside` | `rank`: where the model's results on benchmarks *outside* the index point to; `from`: which ones were read |
| `check` | present when the value deserves a second look: it rests on less than half of the index's weight, and outside evidence puts the model clearly lower |

A value resting on a **single** benchmark wears a **¹** in the table: a Vision value
measured on MMMU Pro alone is MMMU Pro's ranking and nothing more. Everything else is
in the value's slip, one labelled row each: *Rank* with its range, *Elsewhere* (the
outside evidence), a *Note* where `check` is set, and what the value is *Based on*.
(Until 2026-12-26 a `check` also put a `∗` after the value in the table.)

**The rank range** (`rank_ranges()`). The weights are a judgement, so a rank that
only holds at exactly those weights is worth less than one that holds across them.
Every weight is multiplied by a random factor, the ranking is rebuilt, and that is
repeated 200 times; the range covers the middle 80% of the ranks a model got. The
random factors are fixed per benchmark, so the same file always gives the same
ranges. A model on one benchmark has no range, because no weighting can move it and
a narrow range would read as certainty.

**Outside evidence** (`outside_columns()`, `outside_rank()`). A few benchmarks can
happen to flatter a model, and nothing inside the index can show that they do. So
the model's other results are asked: the up to eight benchmarks that rank the
index's models most like the index does (Spearman 0.85 or more over at least 30
ranked models) but are not part of it. Another revision or split of a member does
not qualify, nor does a composite, which may contain one. Each says where the model
stands among the models it scored, that place is read off the same models' index
ratings, and the readings are averaged. The note appears when the result is at least
5 places, or 5% of the field if that is more, below the model's rank. Security has
no benchmark that qualifies, so it carries no outside evidence and no note.

**How good are they?** Tested on 2026-12-25 by cutting well-measured models down to
the few benchmarks a thinly measured one typically has, and comparing with their
real rank:

| Index | Real rank inside the range | Note on models placed clearly too high | Note on the others |
| --- | --- | --- | --- |
| Coding | 84% | 4 of 14 | 12% |
| Tooling | 79% | 27 of 47 | 16% |
| Knowledge | 69% | 28 of 56 | 19% |
| Vision | 80% | 5 of 8 | 30% |
| Trust | 59% | 105 of 158 | 22% |
| Security | 50% | – | – |

When the few benchmarks are deliberately the ones a model does best on, the note
catches 14 of 19 on Coding and 32 of 48 on Tooling, and the range is no help at all:
it holds the real rank only 20–60% of the time, because varying the weights of
flattering benchmarks leaves them flattering. So read the note as "look at what this
rests on", not as "this is wrong". Clearly too-high placements are rare (about one
in twenty on Coding), so most values with a note are fine: a model can simply be better
at this than at everything else.

The percentile-and-median-fill composite this column first used (the `sortGroups`
machinery in `llm.html` and `llm-cli`) is gone: it had no group configured, so it
could not run, and it implemented exactly the imputation step 1 rules out.

### The October 2026 re-weighting

> **The weights below are October's.** Seven of them changed on 2026-12-28; see the
> [December re-weighting](#the-december-2026-re-weighting).

On 2026-10-03 every coding weight was re-checked against the file as it then
stood, because the coverage and saturation the weights were set on had moved
underneath them. Terminal-Bench 4.0 had gone from 32 scored models to 85,
ProgramBench from 22 to 31, SWE-Marathon from 12 to 16, and several heads had
closed. "Head" is the distance between the best model and the fifth, the
measure of whether a board still separates the frontier; ρ is Spearman against
the coding index as it stood before the change.

| Benchmark | Scored (first-party) | Top | Head | ρ | Was | **Now** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real-SWE 1.1 | 16 (16) | 56.8 | 11.2 | 0.95 | 1.0 (as 1.0) | **1.0** |
| Terminal-Bench 4.0 | 85 (84) | 66.2 | 10.6 | 0.92 | 0.85 | **0.85** |
| FrontierSWE 2.0 | 12 (10) | 65.5 | 10.5 | 0.96 | 0.9 | **0.9** |
| ProgramBench (Almost) | 31 (30) | 80.5 | 31.0 | 0.96 | 0.5 | **0.9** |
| FrontierCode Extended 1.1 | 21 (21) | 65.3 | 4.6 | 0.96 | 0.9 | **— (converted onto 2.0)** |
| FrontierCode 2.0 | 20 (20) | 45.5 | 6.5 | 0.91 | — | **0.8** |
| SWE-Marathon 1.1 | 16 (15) | 72.7¹ | 27.1¹ | 0.84 | 0.65 | **0.5** |
| DeepSWE 1.1 | 29 (18) | 78.8 | 6.8 | 0.73 | 0.6 | **0.35** |
| SWE Atlas Refactoring | 12 (9) | 59.1 | 12.9 | 0.97 | 0.75 | **0.6** |
| SWE Atlas Codebase Q&A | 27 (19) | 66.9 | 3.3 | 0.90 | 0.75 | **0.55** |
| Vibe Code Bench 1.1 | 40 (40) | 92.4 | 2.8 | 0.96 | 0.75 | **0.5** |
| SWE Atlas Test Writing | 11 (7) | 67.0 | 25.5 | 0.91 | — | **0.4** |
| SciCode | 150 (138) | 66.9 | 6.0 | 0.95 | 0.35 | **0.35** |
| SWE-bench Pro | 55 (0) | 89.9 | 22.2 | 0.82 | 0.4 | **0.3** |
| SWE-bench Multilingual | 33 (0) | 89.1 | 10.2 | 0.83 | 0.3 | **0.3** |
| Terminal-Bench 2.1 | 119 (105) | 91.4 | 3.8 | 0.96 | 0.4 | **0.25** |
| LiveCodeBench | 118 (84) | 92.4 | 3.0 | 0.82 | 0.4 | **0.25** |
| SWE-bench Verified | 80 (29) | 96.4 | 3.0 | 0.90 | 0.15 | **0.1** |
| ALE-Bench | 51 (51) | 2951 | 774 | 0.89 | — | **0.4** |
| NL2Repo | 25 (0) | 68.2 | 8.7 | 0.92 | — | **0.25** |

Since 2026-10-30 FrontierCode enters through 2.0, its rebuilt one-board release, at the 0.8 1.1 Extended carried; 1.1 Extended reaches the index only converted onto 2.0's scale (×0.459, fitted on the 16 models on both) for a model 2.0 has not run, as 1.0 used to reach 1.1 Extended. Real-SWE enters through 1.1 alone, which scores three times 1.0's field.

**Since 2026-11-03 FrontierCode 2.0 carries 1.0**, level with Real-SWE, up from 0.8. Artificial Analysis now runs 2.0 itself and its model pages [outrank](#source-precedence) Cognition's board, which took the column from 20 scored models to **48, 44 of them AA-run**. It is a second, independent run that agrees with Cognition's within about a point at the head (Opus 5.5 46.4 against 45.5, GPT-6 Astra 42.4 against 42.8), with a 5.8-point head and ρ 0.95 against the index. It goes no higher than the top rung because that head is still narrow and it ranks FrontierSWE 2.0's models at 0.93. The total goes 10.3 → 10.5. On the refreshed file the ranked field stays at 86 models, nobody joins or drops, and the mean model moves 0.37 places; inside the top ten only Gemini 4 Carbon and GPT-6.1 Sol trade sixth and seventh. With 2.0 this wide, 6 models still reach FrontierCode only through the 1.1 Extended fallback (×0.414, fitted on 21 models).

**Since 2026-12-18 SWE-sweep joins at 0.8**, an editorial weight set on the maintainer's own experience of the models rather than derived from the numbers. The total goes 10.5 → 11.3. See [SWE-sweep enters at 0.8](#swe-sweep-enters-at-08).

¹ Both figures rest on one model-card claim, `step-5-preview` at 72.7, 21
points above the board's best run. On the board's own runs the top is 51.3 and
the head **8.2**, on 20 tasks where one task is worth 5 points. A first pass
raised it to 0.75 on the 27.1; once that was noticed it came down to 0.5.

The total went 9.65 → 8.90. The reasoning, rung by rung:

- **Terminal-Bench 4.0 stays at 0.85, a rung under Real-SWE.** Its reach has
  arrived — 85 models, 84 of them AA's own runs, with a live 10.6-point head
  (7.5 since AA's model pages took [precedence](#source-precedence) over its
  Coding Agent Index for this column) —
  but it is the least software-engineering-shaped of the frontier members:
  terminal agency rather than repository work. It carries 1.0 in
  [Tooling](#tooling-index), where that is the construct. Terminal-Bench 2.1,
  its saturated older sibling, drops to 0.25. With 4.0 this wide, 2.1 is no
  longer the coverage backbone it was kept for, and the two now agree at only
  0.81 over 83 models.
- **ProgramBench and Vibe Code Bench swap the lead of the construction pair.**
  Vibe Code's head halved to 2.8 points, with 92.4 at the top. ProgramBench
  widened to 31 models and kept a 31.0-point head, the widest in the group. The
  pair still agrees at 0.92 over 30 models, so it still votes as one construct,
  but the discount now falls on the saturated member: 0.9 and 0.5, which is 1.4
  of 8.90 (15.7%) against the Terminal-Bench pair's 1.10. Every ProgramBench
  weight up to 1.3 ranks the same 83 models; by 1.5, 16 more fall under the
  evidence bar.
- **SWE Atlas contributes all three tracks**, on correlations that changed. See
  [the note on that section](#why-swe-atlas-contributes-two-tracks).
- **FrontierCode Extended steps down to 0.8.** Its head has closed to 4.6
  points, and it ranks the 9 models it shares with FrontierSWE 2.0 at 0.97, so
  at 0.9 each the two were close to one ranking of the frontier counted twice.
  **SWE-Marathon steps down to 0.5**, level with Vibe Code Bench. It has 16
  models, 15 of them first-party, but 20 tasks, and on its own runs the top five
  span 8.2 points with one task worth 5; the wide head it first looked to have
  was one model-card claim (see the note under the table).
- **DeepSWE steps down to 0.35**, in the same second pass. At 29 scored
  models it is the frontier member that agrees least with the rest of the
  group: 0.73 against the index, 0.35 against Terminal-Bench 2.1, 0.46 against
  FrontierSWE 2.0 and 0.50 against SWE-Marathon, on a 6.8-point head, with 11
  of its 29 values not the maintainers' own runs.
- **The public and second-hand columns step down.** LiveCodeBench (92.4 at the
  top, 0.1–0.3 against the frontier agentic boards) and SWE-bench Verified
  (96.4) are saturated. SWE-bench Pro has 55 models and not one first-party
  value, from llm-stats, benchlm and model cards that do not agree with each
  other.

**What it changed, measured on the same file before and after.** The top ten
are the same ten. `step-5-preview` and `claude-fable-5-1` swapped 4th and 5th.
Over the 83 models ranked both times, Spearman is **0.998**, with a mean move of
1.0 places and a worst case of 4. Re-running `--calibrate` moved the
[transfer ratio](#how-far-one-benchmark-speaks-for-the-others) **0.015 →
0.014**.

The second pass — DeepSWE 0.6 → 0.35, SWE-Marathon 0.75 → 0.5 — moved the
order a further Spearman 0.9997, worst case 3 places, and swapped the top two:
`claude-opus-5-5` 1st and `claude-sonnet-5-5` 2nd, **246 points apart** out of
100,000. DeepSWE alone put them 11 apart, a tie in all but print order. Sonnet's
largest wins are on DeepSWE (72.0 to 68.4) and SWE-Marathon (51.3 to 46.3, one
task in 20), Opus's on ProgramBench (65.0 to 49.5), FrontierCode and
FrontierSWE, so the order turns on how much the two noisier boards are trusted.
Re-calibrating moved the transfer ratio **0.014 → 0.013**.

Seven models drop below [the evidence bar](#why-the-evidence-bar-is-18), and
none is ranked for the first time: **90 → 83**.

- Four are measured only on columns that stepped down. The three `ornith-1-5`
  models carry Terminal-Bench 2.1, SWE-bench Pro, Multilingual, Verified and
  SWE Atlas Q&A, now 16.9% of the weight. `granite-4-2-30b` carries the same
  minus Q&A, plus LiveCodeBench and SciCode, now 17.4%.
- The other three were borderline before: `k2-horizon-3-7b`, `k2-horizon-7b`
  and `trinity-large-thinking` each carry Terminal-Bench 4.0, Terminal-Bench
  2.1, SciCode and SWE-bench Verified. That was 1.75 of 9.65 (18.1%) and is
  1.55 of 8.90 (17.4%) now, because 2.1 and Verified stepped down.

Restoring Terminal-Bench 2.1 to 0.4 would bring all seven back (1.70 of 9.05,
18.8%, for these three), at the cost of putting a saturated board back near
the weight it was cut from. A model measured on one frontier
board plus three saturated ones is the borderline case the bar is for, and
this page has [declined before](#why-vibe-code-bench-enters-at-075) to choose
weights around it.

### The December 2026 re-weighting

On 2026-12-28 every weight in all six indexes was re-checked, and every column
outside them was considered for a slot. 70 of the 241 models had been added
since the October pass, and Artificial Analysis had changed what it runs on a new
model twice (Intelligence Index v5.0 and v5.1). That was the main thing to
correct for: several weights sat on boards new models no longer reach. "New"
below is how many of the 29 models added in December a column has; "head" is the
distance from the best model to the fifth.

**Joined and left:**

| Column | Index | Was | **Now** | Why |
| --- | --- | ---: | ---: | --- |
| AA-Briefcase | Tooling | — | **0.4** | Shares one slot with GDPval-AA, which it ranks 113 models **0.98** with. Briefcase is the one AA still runs: 22 new, against 2 |
| KernelBench Hard | Coding | 0.4 | **—** | Retired by its site on 2026-11-23, so its 9 models are final. Over those nine it is unrelated to the index (ρ −0.05) |
| FrontierMath Tiers 1-3 | Knowledge | 0.4 | **—** | **0.99** with Tier 4 over 51 models; the pair spent 1.0 on one ranking |
| CyberBench v1 | Security | 0.85 | **— (converted onto v1.1)** | Ten models carried both versions and counted the benchmark twice, 37% of the group. v1 now fills in for v1.1 (×0.944, fitted on those ten), as other superseded revisions do |
| OSWorld 2.0 2026.06.24, 2026.08.08 | Vision | 0.15 each | **—** | Two tied models and one model, on releases 2.1 has replaced: no comparison to make |

**Re-weighted.** Members not listed kept their weight, SWE-sweep's 0.8 among
them: that one is [editorial](#swe-sweep-enters-at-08), not derived from figures
like these.

| Index | Up | Down | Total |
| --- | --- | --- | ---: |
| Coding | Vibe Code Bench 0.5 → **0.6** | Terminal-Bench 2.1 0.25 → **0.15**, SWE-bench Pro public 0.3 → **0.2**, SWE-Bench Pro V2 Hard 0.35 → **0.2**, LiveCodeBench 0.25 → **0.15**, SWE Atlas Q&A 0.55 → **0.4**, SWE Atlas Test Writing 0.4 → **0.25** | 11.3 → 10.25 |
| Tooling | Agents' Last Exam 0.35 → **0.5** | Toolathlon 0.8 → **0.5**, GDPval-AA 0.7 → **0.3**, MCP-Atlas 0.7 → **0.5**, ITBench-AA 0.6 → **0.5**, τ³ Banking 0.5 → **0.4**, BFCL 0.45 → **0.35**, Terminal-Bench Hard 0.3 → **0.25** | 8.45 → 7.75 |
| Knowledge | Omniscience v1.1 0.4 → **0.5**, FrontierPhysics 0.3 → **0.4**, HLE-Diamond 0.3 → **0.5** | Omniscience v1 0.6 → **0.5**, HLE 0.9 → **0.7**, CritPt v2 Hard 0.7 → **0.6**, CritPt v1 0.3 → **0.2**, MMLU-Pro 0.5 → **0.4**, AIME 2025 0.4 → **0.3** | 6.0 → 5.3 |
| Vision | ZeroBench 0.35 → **0.45** | BabyVision 0.5 → **0.35**, OmniDocBench 0.35 → **0.25** | 5.95 → 5.5 |
| Trust | Hallucination v1.1 0.4 → **0.5**, Accuracy v1.1 0.25 → **0.3** | Hallucination v1 0.6 → **0.5**, Accuracy v1 0.35 → **0.3**, SimpleQA Verified 0.4 → **0.3** | 2.75 → 2.65 |
| Security | — | — | 4.7 → 3.85 |

The reasons follow four rules, and each row in the tables of the index sections
says which applies:

- **A condition written down earlier was met.** Vibe Code Bench was to go up once
  its re-graded head held (4.7 points a month on, 54 models), HLE-Diamond once
  some 20 models reported it (29), FrontierPhysics as AA re-ran the field (52),
  and the Omniscience split was to shift toward v1.1 (98 models, from 46).
- **The board stopped reaching new models.** HLE has 2 new; CritPt v1, Toolathlon,
  MCP-Atlas, ITBench, τ³ Banking and Terminal-Bench Hard have none. They come
  down and mostly stay in, because older and smaller models are measured on little
  else.
- **The head closed.** Toolathlon 1.5 points, LiveCodeBench 2.3, OmniDocBench 1.8,
  SWE Atlas Test Writing 2.2, SWE-Bench Pro V2 Hard 4.0 (two of its 51 tasks).
- **It repeats another member.** SWE Atlas Test Writing ranks 33 models 0.92 with
  Refactoring. SimpleQA Verified ranks 45 models 0.94 with Omniscience v1.1
  accuracy and 0.01 with its hallucination rate, so in Trust it is a second
  accuracy column rather than a second honesty one.

**What it changed, measured on the same file before and after:**

| Index | Ranked | Spearman | Mean / largest move | Hidden scores called right |
| --- | --- | ---: | --- | --- |
| Coding | 123 → 131 | 0.9996 | 0.6 / 5 | +0.2 ± 0.2 points |
| Tooling | 163 → 163 | 0.9995 | 1.0 / 6 | +0.1 ± 0.3 |
| Knowledge | 220 → 220 | 0.9996 | 0.9 / 11 | −0.1 ± 0.2 |
| Vision | 87 → 87 | 0.9999 | 0.1 / 1 | +0.1 ± 0.1 |
| Trust | 216 → 216 | 0.9991 | 1.8 / 13 | −0.2 ± 0.1 |
| Security | 49 → 49 | 0.9974 | 0.6 / 3 | +0.5 ± 0.6 |
| OpenBench | 116 → 123 | 0.9997 | 0.4 / 3 | — |

The last column hides one benchmark at a time, ranks the models without it, and
asks how often the ranking names the right winner on it, compared with the old
weights (± one standard error, resampling models). None of the changes is clearly
larger than its noise: **this pass was argued on what the columns measure and
whom they reach, not on accuracy**, and it does not claim to rank better. Trust
and Knowledge come out slightly lower, the first because SimpleQA is good at
predicting the other accuracy columns, which is the reason it was cut.

Nine models join the coding index, most of them recent releases measured on
Terminal-Bench 4.1 and FrontierCode 2.0 that sat just under
[the evidence bar](#why-the-evidence-bar-is-18): `gpt-6-3-astra-persistent`
(4th), `kimi-k3-2-flash`, `nex-n3-flash-preview`, `mistral-large-4-medium`,
`mai-code-2-1`, `subq-savant-1-5`, `reflection-beam-2-0-pre-rl-checkpoint`,
`ling-3-0-flash-fin` and `lfm3-vl-2b`. They clear it narrowly, most at 18.05% of
the weight, so a new Coding member of more than 0.03 needs checking against them.
`minicpm5-2b` leaves it. In Tooling `minimax-m2-5` joins and
`diffusiongemma-26b-a4b` leaves. A first draft cut the retired tool-use boards
harder and lost twelve small open models for no gain in accuracy, which is why
those weights stop where they do.

**The [OpenBench](#openbench-index) weights stay as they are.** They are a
judgement about what a reader needs, and what each buys has not moved: weight ×
standard deviation is 35% Coding, 32% Tooling, 20% Trust and 14% Knowledge.

**Considered and left out:**

- **Terminal-Bench Science 0.1**, 15% of AA's index: 0.96 with Terminal-Bench 4.1
  and with FrontierCode 2.0, and every model on it already has 4.1.
- **GDP.pdf v1.1**: still no clear fit (0.75 with Briefcase, 0.02 with the
  hallucination rate).
- **KernelBench Mega**: still one problem, so one run per model.
- **ARC-AGI-3**: 23 models, only 5 of them open.
- **GameDevBench** (8 models) and **SWE-bench Multimodal** (11): too few.
- **BrowseComp**: still no first-party value.
- **Agent Arena**: preference votes, a [different kind of
  evidence](#openbench-index).

### The January 2027 re-weighting

On 2027-01-02 every member and every weight was checked again, five days after the
December pass. This time the question was less what each board deserves than
whether the indexes hold together: for each member, how well the rest of its index
predicts it, and what happens to hidden benchmarks when its weight is dropped,
halved or doubled. "Dec" below is the 30 models added since 2026-12-01.

**The weights themselves hardly matter; the membership does.** Giving every member
of Coding, Tooling or Knowledge the same weight calls hidden benchmarks right as
often as the tuned weights do (−0.3 ± 0.4, −0.3 ± 0.5 and −0.1 ± 0.2 points). So
no weight was moved just because its board had shifted a little. What changed is
structural:

| Column | Index | Was | **Now** | Why |
| --- | --- | ---: | ---: | --- |
| AA-Omniscience v1 hallucination rate, accuracy | Trust | 0.5, 0.3 | **— (converted onto v1.1)** | Old models have v1, new ones v1.1, and the members that used to connect them (AA-LCR, IFBench) no longer reach new models. **58%** of the pairs of a Dec model and an older one shared no benchmark; now 2% |
| AA-Omniscience v1.1 hallucination rate, accuracy | Trust | 0.5, 0.3 | **1.0, 0.6** | The two versions' weight, in one place. Not a raise: the anchor was always meant to carry 1.0 |
| AA-Omniscience v1 | Knowledge | 0.5 | **— (converted onto v1.1)** | The same split; 24% of those pairs shared nothing, now 3%. v1.1 stays at 0.5: at 1.0 hidden benchmarks are called right 1.4 ± 0.4 points less often |
| CyberBench v1.1 | Security | 0.9 | **0.7** | It and ExploitGym, the two heaviest members, contradict each other (ρ −0.47 over 10 models), and each agrees about 0.35 with the rest once the other is out. Without CyberBench four of the six others fit the index better; without ExploitGym hardly any do, so CyberBench gives way. A judgment: hidden accuracy moves less than its noise either way. At 0.6 nine models measured on nothing else here would lose their rank |
| SEC-bench Pro 260617 | Security | 0.15 | **—** | Two models since October: one comparison |
| SWE-Bench Pro V2 Hard | Coding | 0.2 | **—** | Entered agreeing 0.71 with the index, 0.49 in December, **0.36** now over 16 models. The top half of them sit within 10 points, about five of its 51 tasks |
| τ²-Bench Retail, Airline | Tooling | 0.2 each | **—** | Only lab self-reports, no Dec model, and they agree 0.33 and 0.42 with the rest of the index and 0.29 with each other |

Totals: Coding 10.25 → 10.05, Tooling 7.75 → 7.35, Knowledge 5.3 → 4.8, Trust
2.65 → 2.65, Security 3.85 → 3.5. Vision and Gaming are unchanged.

**What it changed, on the same file before and after:**

| Index | Ranked | Spearman | Mean / largest move | Hidden scores called right |
| --- | --- | ---: | --- | --- |
| Coding | 126 → 126 | 1.0000 | 0.0 / 1 | +0.0 ± 0.1 points |
| Tooling | 158 → 157 | 1.0000 | 0.1 / 1 | 0.0 ± 0.0 |
| Knowledge | 214 → 217 | 0.9991 | 1.3 / 25 | +0.0 ± 0.2 |
| Trust | 211 → 211 | 0.9927 | 5.2 / 31 | −0.1 ± 0.2 |
| Security | 44 → 44 | 0.9946 | 0.9 / 4 | +0.3 ± 1.2 |
| OpenBench | 117 → 120 | 0.9991 | 0.9 / 6 | — |

Trust is where models move. `minimax-m3` goes 67 → 98: it hallucinated on 18.4% of
what it did not know on v1 and on 91.4% on v1.1, and the old run no longer cushions
the current one. To check the conversion itself, half of the 53 models on both
versions were left with v1 only and the other half with v1.1 only, twelve times
over. Pairs across the two halves then come out in the order v1.1 really gives
them 72% of the time for the hallucination rate (66% with the versions side by
side) and 69% for accuracy (73%), so the index follows the anchor more and the
brake less; in Knowledge it is 87% against 82%.

`grok-5`, `ling-3-3-flash` and `subq-savant-1-5` join Knowledge, and with it
OpenBench (2nd, 19th and 31st). All three are recent, have AA's own runs of
Omniscience v1.1 and FrontierPhysics, and sat just under
[the evidence bar](#why-the-evidence-bar-is-18), which they now clear narrowly
(18.8%). `kolibri-1` leaves Tooling: part of its evidence was the two τ² domains.

**Looked at and left alone:**

- **Real-SWE** (1.0): no Dec model and nothing new since 2026-11-12, which would
  argue for less. But it agrees 0.94 with the rest, and at 0.7 no model moves.
  Cut it if the board is still quiet at the next pass.
- **AA-Briefcase / GDPval-AA** (0.4 / 0.3): shifting more to Briefcase costs seven
  small open models their rank and gains nothing.
- **OSWorld-Verified** (Vision, 0.7): frozen, but at 0.5 `mimo-v2-6-pro` has no
  Vision rank any more.
- **Outsiders with reach**: Arena Code (WebDev), Agent Arena, Terminal-Bench
  Science, GDP.pdf v1.1, KernelBench Mega and ARC-AGI-3 were each tried at 0.2-0.3.
  None changes hidden accuracy by more than its noise in the index it fits, and
  each costs five to eight models their rank.
- **The OpenBench weights.** Weight × standard deviation is now 34% Coding, 31%
  Tooling, 21% Trust and 14% Knowledge, about what it was. Coding and Tooling correlate at 0.98, so
  60% of the column is close to one signal; that is a choice about what readers
  need, not something the numbers can settle.

**What this pass cannot fix:**

- **Security is weak.** Its members disagree, 26% of its pairs share no benchmark,
  and it calls hidden ones right 66% of the time, where a coin gets 50% and
  Coding 85%. Read its order loosely.
- **Trust and Vision are running out of live members.** For a Dec model Trust is
  Omniscience v1.1 plus, for some, SimpleQA Verified, and 79% of Vision's weight
  is on boards with at most one Dec model. They need new benchmarks more than new
  weights.

### Why Real-SWE leads the coding group, and what it cost

The newest member, and the one that took the top of the ladder: **Real-SWE at 1.0**,
the weight DeepSWE 1.1 held. Measured on the current file (5 scored models, 8 on the
board):

> **The board was rescored on 2026-09-23, unannounced.** Every row rose — by 1.2
> points (Kimi K3, 18.8 → 20.0) to 12.5 (GPT-6 Astra, 33.8 → 46.3) — and the top
> two swapped: GPT-6 Astra now leads at 46.25, Fable 5.1 is second at 45.00. The
> model set, harnesses, the ten published tasks and the 640 rollouts are the same;
> neither the board nor Specific's write-up names a revision, and launch coverage
> still quotes the old numbers. `fetch_real_swe.py` re-reads the page, so the
> stored values followed (`scores_history` keeps both). There is no separate
> revision to split into its own column: nothing on the page distinguishes the
> two states except the numbers. The figures below are the rescored board's,
> refreshed 2026-10-03; the admission arithmetic further down is as measured at
> admission.

| Axis | Measurement | Pull |
| --- | --- | --- |
| Contamination | The decisive axis, and the one nothing else in the group can match. Every task is lifted from a *private* production codebase licensed from a real company, so the code, the ticket and the reference solution are nowhere on the public internet — there is no fix to have read. DeepSWE buys the same property by writing tasks from scratch against public repositories; Real-SWE buys it by keeping the repository itself out of reach, which is the stronger form of the guarantee and does not decay as a board ages. | **up** |
| What it tests | Production engineering rather than issue-shaped puzzles: billing that has to price tax per business rule, a customer-identity migration, an entitlement overage line — work that was assigned to a salaried engineer. The reference solution touches a median of **11 files** against 6 for DeepSWE and FrontierCode on Cognition's published comparison, from an instruction of median 1,742 characters, so the discovery is the task. Grading is execution-based: verifiers built from each repository's own test suite, injected at grading time. | **up** |
| Run quality | **Eight independent rollouts per task**, reported as pass@1 averaged over them, with a 95% confidence interval per model — the only column in this group that publishes per-model uncertainty at all (FrontierSWE 2.0's whiskers are a worst-to-best range over five trials, not an interval). Every number is the maintainers' own run, and uniquely in this group there is no self-report to drop, because nobody else can run the benchmark. | **up** |
| Saturation | Max **46.25**, median 36.9 across the published board, and **4 of its 10 tasks resolve below 15%** for the whole field (10.9, 10.9, 3.1 and 0.0), one of them — the analytics stream reducer — at 0.0% for all eight models. Before the rescore it was 38.8, 26.3 and 6 of 10. Still not merely unsaturated — the only coding column whose *floor* is still the live question. | **up** |
| Head resolution | Top model minus fifth is **10.0 points** across the published board of eight (46.25 to 36.25; 15.0 before the rescore) — wider than DeepSWE 1.1 (6.8) or Terminal-Bench 4.0 (7.5) over this file's much larger populations, narrower than ProgramBench (31.0). It separates the leaders, which is what the group's top weight is for. | **up** |
| Reproducibility | Nobody outside Specific Labs can re-run it, and the tasks are shown but not released (sample access is by request). Trust here is trust in the maintainer rather than in a harness anyone can check — the opposite trade from BFCL, and the direct cost of the contamination property above. | down |
| What a row is | A model **and its native harness** — Fable 5.1 under Claude Code, GLM 5.3 under Claude Code, Kimi K3 under Kimi Code — so harness quality sits inside the score, and two models are never compared under one scaffold. | down |
| Coverage | **5 of 175 models**, the thinnest column in the group (DeepSWE 1.1 29, SWE-Marathon 1.1 16, FrontierSWE 2.0 12). Unchanged since launch: no lab cites Real-SWE in its own reporting and no aggregator carries it, so the board is the only source, and Specific evaluates further models on request. Three of the five are closed [reference rows](#closed-reference-models), leaving exactly two open-weight models — `glm-5-3` and `kimi-k3` — carrying a Real-SWE score of their own. | down, hard |
| Redundancy | **Not measurable yet.** Every overlap is five models or fewer, where a Spearman is noise: −0.3 against DeepSWE 1.1 and 0.8 against SWE Atlas Q&A over the same five rows, which is the spread you get from reshuffling five numbers. Reported here to say it carries no information, not as evidence either way. | — |

**On the task count**, which the site does not state outright: the published board is
scored over the **ten** tasks its analysis section names, and that is checkable rather
than assumed — at admission each model's per-task passes summed exactly to its
headline rate (Fable 5.1: 7+8+8+3+3+1+0+0+1+0 = 31 of 80 = 38.75%, printed 38.8%),
and the page's own rollout split, 98 short plus 542 long, is 640 = 8 models x 10
tasks x 8 runs. Every rescored rate is still a multiple of 1/80 (Fable 5.1 36 of
80 = 45.00%, GPT-6 Astra 37 of 80 = 46.25%), so it is the same 80 rollouts per
model, re-graded. The full
task set is larger and unpublished; the numbers in this file come from those ten.

**The case, and the case against.** For 1.0: this is the only column in the group
whose contamination guarantee is structural rather than temporal, it is graded by
execution, it is unsaturated at both ends, it resolves the head better than the column it
displaced (10.0 points after the rescore, 15.0 before, against DeepSWE 1.1's 4.6
then), and every value is a first-party eight-rollout mean with an interval
attached. Against: five scored models is thinner than **Agents' Last Exam**, which
this file [declined to aggregate at all](#coding-index) on eight — so the same
coverage argument that kept that column out would keep this one out, and the weight
is a judgement about what the benchmark measures rather than something the current
overlap can corroborate. The honest summary is that 1.0 prices the design and takes
the coverage on credit. It is worth re-checking against the redundancy row above once
the board covers enough open-weight models for a correlation to mean anything.

**What it cost on admission, measured.** The ranking of everyone who stays ranked is
essentially untouched — Spearman **0.999** against the pre-addition index over the 85
models ranked in both, mean 0.4 places, max 4. The whole cost is the
[evidence bar](#why-the-evidence-bar-is-18): 1.0 of new weight takes the coding
group's denominator from 6.40 to 7.30 and the bar from 1.152 to **1.314**, and
**21 of 106 ranked models drop to `null`**. None of them lost a score; the bar moved
past them. They sit at exactly two scored weights, and those two clusters are the
reason the number is 21 rather than 4:

| Scored weight | What they carry | Models |
| --- | --- | --- |
| 1.20 | Terminal-Bench 2.1 + SciCode (0.85 + 0.35) | 15 — `qwen3-5-2b`, `granite-4-1-3b`/`-8b`/`-30b`, `nemotron-3-nano-omni-30b-a3b`, `command-a-plus`, `g9v3-3b`, `g9v3-39a5b`, `ling-3-0-tiny`, `ling-3-0-flash-vl`, `k2-horizon-375b-a23b`, `k2-horizon-0-9b`, `k2-horizon-3-7b`, `k2-horizon-7b`, `k2-horizon-mova-36b-a4b` |
| 1.20 | LiveCodeBench + SciCode + SWE-bench Multilingual + SWE-bench Verified (0.4 + 0.35 + 0.3 + 0.15) | 2 — `deepseek-v3-2-0925`, `kimi-k2-thinking` |
| 1.30 | SWE-bench Pro + LiveCodeBench + SciCode + SWE-bench Verified (0.4 + 0.4 + 0.35 + 0.15) | 4 — `glm-4-6`, `glm-4-7-flash`, `qwen3-5-27b`, `qwen3-coder-480b-a35b-instruct` |

(The weights in that table are the ones in force at that admission — Terminal-Bench
2.1 at 0.85, before [4.0 joined](#coding-index) and took it to 0.4 — so the scored
weights are not the ones a model carries today.)

The next model up sits at **1.35**, so any bar in (1.30, 1.35] costs exactly these 21
and no more. The 1.20 cluster was never savable: added to the group as it stood, any
new coding column above 0.27 unseats it, whatever that column is worth. The 1.30 cluster is the one the weight
actually decides — the four are the same models
[SWE-bench Multilingual unseated](#why-swe-bench-multilingual-sits-at-030) and the
18% threshold gave back — and they survive at Real-SWE 0.9 (bar 1.296, 17 dropped
instead of 21) and fall at 1.0. Spending them is a deliberate choice: a model whose entire coding evidence is
four public, largely self-reported columns is exactly the case the bar exists to
report as unknown, and the alternative is shading the weight to protect four rows
rather than to describe the benchmark — the mistake the ladder exists to prevent,
[in the other direction](#why-swe-bench-multilingual-sits-at-030).

**Why DeepSWE 1.1 sat at 0.6** (0.35 since [the October re-weighting](#the-october-2026-re-weighting)). Real-SWE's admission moved it off the top of the
ladder to 0.9, on the argument that it was giving up the top of the ladder and not
its tier: 18 scored models against Real-SWE's 5, hand-written contamination-free
tasks over 91 repositories in 5 languages, a judge that disagrees with an audit on
1.4% of rollouts, and nothing measured that would put it below FrontierSWE 2.0,
FrontierCode 1.1 or SWE-Marathon 1.1. **It now sits at 0.6, below all
three**, and the measurements that argue for it are the two the 0.9 case did not
weigh:

| Axis | Measurement | Pull |
| --- | --- | --- |
| Head resolution | **4.6 points** between the best model and the fifth (max 74.2, median 65.3) — the narrowest head of any column in the group, against Real-SWE's 15.0 (10.0 since its 2026-09-23 rescore), SWE-bench Pro's 15.5 and FrontierSWE 2.0's 40.5. A column that cannot separate the leaders cannot be a leading weight, whatever its tasks are worth. | **down** |
| Redundancy | The rest of the group predicts it: Spearman **0.85** with SWE-bench Verified (14 models), **0.82** with FrontierCode 1.1 (14), **0.81** with Terminal-Bench 4.0 (18), 0.74 with SWE-Marathon 1.1 (12). Its one low overlap is with Real-SWE (−0.3 on 5 models), which is noise rather than independence. | **down** |
| Trust | 12 of its 18 values are the maintainers' own artifact; the other 6 arrive through Hugging Face cards, llm-stats, OpenAI's own page and the benchlm.ai mirror. Better provenance than SWE-bench Verified's, worse than it reads at first. | down |
| What it tests | Unchanged and still the reason it is not lower: tasks written from scratch against public repositories, so the contamination guarantee holds, over a wider language and repository spread than anything else here. | up |

The earlier reduction from 0.9 to 0.75 had no coverage cost: the group's denominator fell
7.70 → 7.55 and the bar 1.386 → **1.359**, **no model changes ranked status in
either direction**, and 57 values move. That is what a re-pricing inside the ladder
looks like when it does not cross the evidence bar, and it is the contrast with the
[Terminal-Bench 4.0 admission](#coding-index): that one moved a weight the same
distance but added a member at the same time, so the denominator rose instead of
falling and 34 models lost their rank.

The subsequent reduction from 0.75 to **0.6** further limits the influence of
this benchmark on models with thin coverage, particularly DeepSeek V4.1 Flash,
whose first-place DeepSWE result comes from its own model card. With the
benchmark mix at that point, the total weight fell from **8.80 to 8.65**; the 18% evidence
threshold and the transfer ratio remain unchanged.

**SWE-Marathon 1.1 now carries 0.65, down from 0.9.** Its 20 distinct tasks
provide valuable evidence about sustained execution on multi-hour projects, but
form a narrow sample for a leading weight. Repeated runs improve measurement of
those tasks without broadening the task sample. The weight is a judgment about
evidence breadth, not a statistically calibrated optimum. This reduction takes
the coding group's total weight from **8.65 to 8.40**, and Marathon's share from
**10.4% to 7.7%**. The evidence threshold and transfer ratio remain unchanged.

### FrontierCode Extended in the coding group

**`frontiercode_extended_1_1` is aggregated at 0.9, and `frontiercode_1_1` is
not.** FrontierCode enters the group through its Extended board, the full
150-task set, rather than through Main, the 100 hardest of those same tasks.
Main stays a column in `llm.json` — scraped, dated, attributed and rendered
like any other — it is simply not one the index reads, the way
`frontiercode_1_0` is not.

The reason is that the two are not two measurements. Cognition scores both from
the same 1.1 runs and publishes them side by side, so neither supersedes the
other, but neither is independent of the other either:

| | Measured on the current file |
| --- | --- |
| Overlap | all 18 models scored on either are scored on both |
| Agreement | Spearman **0.99**, Pearson 0.993; 3 discordant pairs out of 153 |
| Level | Extended sits **13.3 points** above Main on average (Opus 5 53.4 → 63.6) |
| Sample | 150 tasks against 100 |

Aggregating both would have spent two of the group's fourteen slots on one set
of runs — 1.8 of 8.45, 21% of the coding weight for a single benchmark, twice
what any sibling carries and voted twice by the 18 models that ran it. Extended
is the half kept because it is the larger sample of the two and the board
Cognition reports first; the 0.99 says the choice between them barely matters
for the ranking, which is exactly why paying for both would have been waste.

**The swap is free, which is unusual here.** Every other membership change
documented on this page moved the
[evidence bar](#why-the-evidence-bar-is-18) and cost somebody their rank,
because it added weight to the denominator. This one exchanges 0.9 for 0.9 on a
column scored on the same models, so the denominator stays at **7.55** and the
bar at **1.359**, all **59 ranked models stay ranked**, and the ranking moves
by at most one place (Spearman **0.9998**, mean 0.14 places). Participation is
unchanged too: 22 models take part either way — the 18 with a stored score plus
the four reached by the [revision
fallback](#benchmarks-that-publish-more-than-one-revision), which at the time
converted `frontiercode_1_0` onto Extended's scale at ×2.076 instead of onto
Main's at ×1.32. (That factor was later retired: conversions are now fitted from
the file and need three models on both boards, and FrontierCode has two, so
those four sit this benchmark out until a third arrives.)

### Why SWE-bench Multilingual sits at 0.30

The member admitted before Real-SWE, and the worked example of how a weight on the
ladder gets chosen. Measured on the current file (26 scored models):

| Axis | Measurement | Pull |
| --- | --- | --- |
| What it tests | 300 real issue/PR pairs from 42 repositories in nine languages other than Python, graded by running the repository's own fail-to-pass and pass-to-pass tests. No judge, no algorithmic toy problems. The rest of the group is Python-heavy, so this is the only column that can tell a model that only writes Python from one that ships Go and Rust. | **up** |
| Saturation | Median 69.3, max 89.5 — a looser ceiling than SWE-bench Verified's (97.0 max, saturated), and LiveCodeBench still has 4 models ≥ 90. | **up** |
| Head resolution | Top model minus fifth is **9.9 points**, mid-pack for the group (SWE-bench Verified 1.6, SWE-bench Pro 15.5). It separates the mid-field well and the leaders only moderately. | down |
| Redundancy | Spearman **0.84** with SWE-bench Verified on the 30 models that have both, which is what the shared collection pipeline predicts. Also 0.92 with Terminal-Bench 2.1 and 0.85 with SWE-bench Pro. | down |
| Trust | The official leaderboard runs one standardized mini-SWE-agent, but only **7** of our 34 values come from a run we can check (evals.report and benchlm.ai). The other 27 are Hugging Face card self-reports at each lab's harness of choice. Public since 2025 and built by the SWE-bench pipeline, so its contamination profile is SWE-bench Pro's, not DeepSWE's. | down |
| Coverage | 34 of 160 models (21%), from 14 vendors — mid-pack for this group: ahead of DeepSWE (18) and SWE Atlas Q&A (19) and behind Terminal-Bench 2.1 (101), LiveCodeBench (118), SciCode (147). | — |

0.30 is where those pull: below `swe_bench_pro` (0.4) because most values are
self-reported rather than harness-controlled, above `swe_bench_verified` (0.15)
because it is unsaturated and it is the only non-Python signal in the group. The
ranking barely moves — Spearman 0.994 against the pre-addition index, mean 2.3
places, max 7.

**What it cost on admission, measured.** Four models — `glm-4-6`, `glm-4-7-flash`,
`qwen3-5-27b`, `qwen3-coder-480b-a35b-instruct` — went from ranked to `null`. None of
them lost a score; the bar moved. Each carries the same four cheap members (SWE-bench
Pro + LiveCodeBench + SciCode + SWE-bench Verified = **1.30** scored weight), and under
the 20% threshold in force at the time that bar went from 1.272 to 1.332 — they had
been clearing it by 0.028, so *any* new coding column above 0.14 would have unseated
them. Not a fact about SWE-bench Multilingual, and the four were duly given their rank
back by the two follow-ups that removed the problem rather than papering over it:
[collapsing the SWE Atlas trio](#why-swe-atlas-contributes-two-tracks) gave 0.26 back
to the denominator, and [the threshold](#why-the-evidence-bar-is-18) moved to 18%,
which took the bar to 1.152 against their 1.30. They have since lost it again, to the
denominator the admissions after that one added — the bar is **1.665** today — which
is the point restated rather than contradicted: a model clearing the bar on four cheap
columns is one column away from not clearing it, whichever column arrives.

One knob deliberately not turned: weighting it **0.5** would also have cleared the
bar for two models (at w ≥ 0.465 `deepseek-v3-2-0925` and `kimi-k2-thinking` qualify
on their own SWE-bench Multilingual score). Buying coverage with a weight the trust
evidence does not support is the mistake the ladder exists to prevent; the weight
describes the benchmark, not the roster.

### Why SWE Atlas contributes two tracks

> **Moved to v1.1 on 2026-11-27.** The three weights below now sit on Scale's
> v1.1 track columns (`swe_atlas_qna_1_1`, `swe_atlas_rf_1_1`,
> `swe_atlas_tw_1_1`; 32 models each, where the unversioned columns had 50, 12
> and 11 values from a mix of Scale v1.0, AA and model cards), and each v1.0
> legacy track is carried onto its v1.1 column by `REVISION_FALLBACKS` once
> three models sit on both (Q&A and Refactoring: 5; Test Writing: 2). See
> [Benchmarks that publish more than one revision](#benchmarks-that-publish-more-than-one-revision).

> **Test Writing and Q&A cut on 2026-12-28**, to 0.25 and 0.4, 1.25 for the
> family. On v1.1's 33 models Test Writing ranks **0.92** with Refactoring and its
> head has closed to 2.2 points, so the October case for it below no longer
> holds. See the [December re-weighting](#the-december-2026-re-weighting).
>
> **Superseded 2026-10-03: all three tracks are aggregated now**, Codebase Q&A
> at 0.55, Refactoring at 0.6 and Test Writing at 0.4 — 1.55 for the family,
> about the 1.5 it carried on two. The case below for leaving Test Writing out
> was its 0.955 agreement with Q&A; on the current file every pair in the family
> sits at **0.86–0.87** (Test Writing ↔ Q&A over 11 models, ↔ Refactoring over 9,
> Refactoring ↔ Q&A over 11), so no track repeats another any more, and Test
> Writing has the widest head of the three — 25.5 points between the best model
> and the fifth against Q&A's 3.3. Q&A carries the least of the two original
> tracks for that narrow head. See [the October
> re-weighting](#the-october-2026-re-weighting). The record of the two-track
> decision follows unchanged.

Scale AI's SWE Atlas ships three tracks. The index carried all three at 0.17 each
(the family voting 0.51), then Codebase Q&A alone at 0.25 once the three looked like
one measurement repeated. It now carries **Codebase Q&A and Refactoring at 0.75
each**, 1.5 between them, with Test Writing left out.

The one-track argument rested on the three tracks being one population and one
ranking. Re-measured on the current file, half of that is still true and half is not:

| Pair | Spearman | Models on both |
| --- | ---: | ---: |
| Test Writing ↔ Codebase Q&A | **0.955** | 11 |
| Refactoring ↔ Test Writing | 0.867 | 9 |
| Refactoring ↔ Codebase Q&A | **0.755** | 11 |

Test Writing is the track that genuinely repeats one already here: 0.955 against Q&A
is a second copy of the same ranking, and every model it scores (11) is scored on Q&A
as well, so it adds a column's worth of denominator and nothing else. That is the
triple-count the collapse to one track was aimed at, and it still applies — to Test
Writing.

Refactoring is the opposite case, and the collapse had swept it up by association.
At **0.755** it is the loosest pair in the family, and about as independent as
anything in this group gets — of the agreements measured on this page only
DeepSWE ↔ SWE-Marathon (0.74) sits lower. It is also the only track that scores a
model Q&A does not (`minimax-m3`, 12 models to Q&A's 19, one of them outside it), and
on task shape it is the one track of the three that actually **changes code** — Q&A's
124 comprehension tasks require no edit at all, which is why Q&A was the weakest of
the trio for a coding index even while it was the only one with coverage. Keeping the track that
edits code and the track that has the reach, and dropping the one that duplicates
them, is the shape the correlations argue for.

**0.75 each** puts both below FrontierCode and FrontierSWE at 0.9, and above
SWE-Marathon at 0.65 and DeepSWE 1.1 at 0.6, rather than under
`swe_bench_multilingual` where one track at 0.25 sat. It is a substantial promotion —
the family goes from 0.25 of the group to 1.5, from 3% of the weight to 17% — and
what it buys is a rubric-graded pair on private-ish task sets that the public
execution boards do not reach. Test Writing stays a column in `llm.json`, scraped and
rendered, simply not aggregated.

**What it cost, measured.** The denominator rises **7.55 → 8.80** and the
[evidence bar](#why-the-evidence-bar-is-18) **1.359 → 1.584**. One model,
`longcat-2-0`, drops from ranked to `null` — it carries 1.45 of scored weight and
nothing from SWE Atlas, so the bar moved past it; no score was lost. The other 58 stay
ranked and the order moves more than a swap would (Spearman **0.9969**, mean 0.59
places, worst case 7 — `ornith-1-0-35b` 34 → 27, `kimi-k3` 6 → 9), which is what 1.25
of net new weight on a pair of rubric-graded tracks should do.

### Why SWE-Bench Pro V2 Hard enters at 0.35

> **Out of the index since 2027-01-02**, agreeing with it at 0.36: see the
> [January re-weighting](#the-january-2027-re-weighting).
>
> **0.20 from 2026-12-28.** With 18 models the head has halved to 4.0 points, two
> of the 51 tasks, and it agrees with the index at 0.49 where it read 0.71. See
> the [December re-weighting](#the-december-2026-re-weighting).

Scale's [SWE-Bench Pro V2](#benchmarks-that-publish-more-than-one-revision)
publishes two tables from one set of runs: the Full 642 tasks and a Hard subset
of the 51 that proved most challenging. Only Hard is admitted, on 2026-10-22,
measured on the file as it then stood:

| Axis | Measurement | Pull |
| --- | --- | --- |
| What it tests | Real repository issues from SWE-bench Pro's 11 repositories, rebuilt for V2: invalid tasks dropped, every instruction, verifier and image redone, and a network-locked sandbox that reaches the model endpoint and nothing else. Hard is the 51 tasks that held up against the strongest models. | **up** |
| Saturation | Hard tops out at 92.2 here (98.0 on the board). Full is saturated: 99.4, 99.2 and 99.1 at the top of the board, 2.5 points to the fifth. | Hard **up**, Full out |
| Head resolution | Hard keeps **7.9 points** between the best model and the fifth (7.8 on the board), but on 51 tasks that is about four tasks. | — |
| Redundancy | Spearman **0.71** with the coding index on the 7 models it shares, **0.89** with ProgramBench (its nearest neighbour), 0.75 with FrontierCode Extended, 0.77 with Real-SWE. Full and Hard are the same runs scored twice (0.86 with each other), so admitting both would count those runs twice. | — |
| Trust | Every value is Scale's own run at the benchmark-site rung; harnesses vary by row (Claude Code, Codex, mini-swe-agent) and the best one per model is kept. | **up** |
| Coverage | **7** scored models, all first-party; the board lists 16, and the ten names still in the review queue would bring it to about a dozen. Mostly closed frontier models, plus Kimi K3, GLM 5.3 and Inkling. | **down** |

0.35 prices it with the other narrow first-party columns — SWE Atlas Test
Writing (0.4, 11 models) and SciCode (0.35) — rather than with the frontier
boards at 0.8–1.0, which it would join on construct but not on reach. Together
with `swe_bench_pro` at 0.3 the SWE-bench Pro family carries 0.65 of 9.25,
against SWE Atlas's 1.55.

**What it cost, measured: nothing.** Nine models move, none by more than three
places (Kimi K3 14 → 12, GPT-5.6 Terra 20 → 17, GLM 5.3 17 → 18), and all 96
stay ranked. The weight was chosen under a cliff: seventeen models, most of them
measured only on Artificial Analysis' four columns, sit at exactly **1.70** of
scored weight, and the bar is 18% of the total. At 0.35 the total is 9.25 and the
bar 1.665; any admission of **0.55 or more** takes the total past 9.44 and drops
all seventeen to `null` at once (96 → 79 ranked). Admitting Full at 0.2 beside
Hard at 0.35 is one such admission. The coding `transfer_ratio` was recalibrated
for the new member (0.013 → 0.012).

Revisit it when the review queue lands the rest of the board's names, or when a
lab's model card starts reporting V2 Hard: either can widen it enough to move
the weight, and either moves the bar with it.

### Why KernelBench Hard enters at 0.40

> **Not a member since 2026-12-28.** Hard's field is final at nine models, and
> over them it is unrelated to the rest of the group, which the case below put
> down to sample noise that a growing field would settle. It cannot grow. The
> column stays in the table. See the
> [December re-weighting](#the-december-2026-re-weighting).
>
> **Hard is frozen since 2026-11-23, and kept its 0.40 until then.** kernelbench.com
> retired the Hard deck from its homepage and rankings ("superseded by
> KernelBench Mega and KernelBench CUDA, no longer updated for new models") and
> keeps its final snapshot at [/hard](https://kernelbench.com/hard), which
> `fetch_kernelbench.py` now reads. The archive lists five RTX PRO 6000 rows,
> fewer than the live deck did; it agrees with every stored value it still
> carries, and the rows it dropped keep the numbers read before the retirement,
> since an update never deletes a score. The column stayed in the coding index
> at first because its values are still valid measurements of the models they belong to;
> no new model will get one.
>
> **The successor decks, and why neither takes the weight.**
> `kernelbench_mega` (KernelBench Mega) is read as a new column: the Mega deck
> on the RTX PRO 6000, one whole-model decode megakernel (Kimi-Linear), each
> audited cell scored as its speedup over the torch baseline, the column the
> mean over the deck with a failed problem at zero. It is absolute and in one
> unit, so it is stored the way Hard is; 13 rows, 11 of them mapped here
> (Claude, Gemini, GPT, GLM, Qwen, DeepSeek and Kimi models). It does not take
> Hard's index weight: one problem is one run per model, a single sample where
> Hard averaged six, and on the four models the two boards share it agrees
> with Hard at Spearman 0.8, which on four points says little. Revisit when the
> deck grows past one problem. The CUDA deck is still not read, for the reason
> it lost to Hard in October: its three problems are in two units (fraction of
> roofline for the fused MoE and the MegaQwen decode, a latency-derived score
> for DeepSeek NSA), so the only average the site offers is share of best,
> which moves every model when a new one leads. No `REVISION_FALLBACKS` entry
> joins any of them: they are different problem sets, not revisions of one.

[kernelbench.com](https://kernelbench.com/) is an agentic GPU-kernel board: a
coding agent gets a reference PyTorch module and an unlimited budget to replace
it with a faster kernel on real hardware, and every published cell is audited by
hand for reward hacking before it counts. It takes Stanford's KernelBench name
and problem style and says on every page that it is not affiliated with it.
Stanford's own [board](https://scalingintelligence.stanford.edu/KernelBenchLeaderboard/)
stops at the 2024 models (gpt-4o, claude-3.5-sonnet) and scores nothing in this
file, so it is not read.

**What the column holds.** The site publishes three decks (Mega, CUDA, Hard).
`kernelbench_hard` is the Hard deck on the RTX PRO 6000, the board the site
calls canonical: six problems (FP8 GEMM, KDA on CUTLASS, paged attention, top-k
bitonic sort, a Sonic MoE SwiGLU, W4A16 GEMM), each scored as the fraction of
the GPU's roofline the submitted kernel reaches. `fetch_kernelbench.py` averages
those fractions over the whole deck, a failed, flagged or missing problem
counting as zero, and stores the mean as a percentage of peak.

That is an absolute number, and it is chosen over the two relative ones the
site draws. The site's bars divide each cell by the best pass on its problem,
so a new leader lowers everyone else; a fraction of roofline moves only when a
model's own kernel does. It is also the quantity labs publish as "KernelBench
Hard". MiniMax's M3 post reports 28.8% as "operator TFLOPs relative to
theoretical peak of current hardware", averaged over its questions, run in
Claude Code on sm_120 Blackwell GPUs, the RTX PRO 6000's architecture. That claim
is entered by hand at the second-hand rung, citing the post. MiniMax averages
**9** questions where the board's deck has **6**, so it is the same metric on a
problem set that is not shown to be the same one.

The deck was first admitted as the CUDA deck at 0.15 and switched the same day.
CUDA covered 16 models here against Hard's 8, and it ranked the seven open
models they share in exactly the same order. Its four problems are in different
units, though, so it could only be stored as share of best.

**Other sources.** Besides the MiniMax claim, llm-stats carries one
`kernel-bench-l3` row: Qwen3.7 Max, the share of Stanford Level 3 problems
faster than `torch.compile`. That is another problem set and another metric, and
the model is not in this file. No Hugging Face card, Epoch AI, evals.report,
Vals AI or Artificial Analysis publishes a KernelBench number.

Measured on 2026-10-23, on the file as it then stood:

| Axis | Measurement | Pull |
| --- | --- | --- |
| What it tests | Making code *fast*: writing and tuning GPU kernels against a roofline. No other member asks it; every other board here grades whether code is correct. | **up** |
| Saturation | 21.8% of roofline at the top of the board, 28.8% claimed. Nowhere near a ceiling. | **up** |
| Head resolution | **3.0 points** between the best model and the fifth on the board (21.8 to 18.8); 10.7 in this file, where the MiniMax claim leads. One problem dominates: paged attention reaches 69% of roofline where KDA tops out at 4%. | **down** |
| Redundancy | Spearman **0.07** with the coding index on its 9 models, 0.51 with ProgramBench, its nearest member. It repeats no member, which is what a different construct should look like, and at 0.4 it reorders the field toward kernel skill rather than confirming the existing order. Most of the gap comes from two rows: MiniMax M3's claim (first here, last of the nine on coding) and GPT-5.6 Sol (3 of 6 problems failed, 10.4). On nine models that is as much sample noise as signal, and it settles as the deck's field grows. | **up** |
| Trust | Eight values are the site's own runs, hand-audited for reward hacking; one is a lab claim on a 9-question set. The harness varies by row (Claude Code, Codex, OpenRouter agents). | — |
| Coverage | **9** scored models, **8** of them open: both DeepSeek V4.1 Flash runs, DeepSeek V4 Flash, Kimi K3, Qwen3.8 Max, GLM 5.3 and 5.3 Flash, MiniMax M3; plus GPT-5.6 Sol. | **down** |

**0.4 prices it with SWE Atlas Test Writing on construct, not reach.** It is
the only measure of performance engineering in the group, and that is what the
weight pays for.

**What it cost: seventeen models.** The total rises from 9.25 to 9.65, and the
evidence bar (18%) with it to 1.737. Seventeen models sit at exactly **1.70** of
scored weight, most of them measured only on Artificial Analysis' four columns
(Terminal-Bench 4.0 and 2.1, LiveCodeBench, SciCode), so they fall under it
together and leave the coding index, and with it the OpenBench Index:

| Dropped from the coding index | Rank before |
| --- | --- |
| `minimax-m3-1-flash` | 28 |
| `qwen3-5-9b` | 58 |
| `a-x-k2` | 62 |
| `qwen3-235b-a22b-instruct-2507-reasoning` | 67 |
| `qwen3-32b-instruct` | 80 |
| `granite-4-2-3b` | 84 |
| `qwen3-14b-instruct` | 85 |
| `llama-4-maverick` | 86 |
| `qwen3-8b-instruct` | 88 |
| `ministral-3-14b` | 89 |
| `gemma-4-e4b` | 90 |
| `llama-4-scout` | 91 |
| `gemma-3-27b` | 92 |
| `ministral-3-8b` | 93 |
| `k2-horizon-0-9b` | 94 |
| `ministral-3-3b` | 95 |
| `gemma-3-12b` | 96 |

The coding index ranks 79 models where it ranked 96, and the OpenBench Index 74
where it ranked 91. Among the models that stay, 63 move, most by a place or two.
The largest moves are Qwen3.8 Max 29 → 24, Grok 4.7 17 → 21, MiniMax M3 40 → 37
and DeepSeek V4 Flash 32 → 30. Any of the seventeen comes back once it is
measured on one more coding member, and all of them do if the group is
re-weighted under 9.44. Recalibrating the coding `transfer_ratio` with the new
member leaves it at 0.011.

### Why Vibe Code Bench enters at 0.75

> **0.60 since 2026-12-28**, on 1.1.1: the re-grade reopened the head and it has
> held at 4.7 points over 54 models. See the [December re-weighting](#the-december-2026-re-weighting).
>
> **Re-weighted to 0.50 on 2026-10-03.** The head this section prices it on has
> closed: 92.4 at the top and **2.8** points to the fifth, half the 5.6 below.
> It trades rungs with [ProgramBench](#why-programbench-enters-at-050), which
> takes the lead of the construction pair. See [the October
> re-weighting](#the-october-2026-re-weighting).
>
> **Moved to 1.1.1 on 2026-11-27, still at 0.50.** Vals superseded 1.1 with
> v1.1.1 (upgraded grader, every substep must pass, ambiguous tests fixed) and
> archived it. `vibe_code_bench_1_1_1` takes the weight: 41 models here, every
> one also on 1.1, which ranks them alike (Spearman 0.936, Pearson 0.978), so
> the 22 on 1.1 alone are converted onto it through `REVISION_FALLBACKS` at a
> fitted factor near 0.80 (per-model ratios 0.58-0.91; weak builds lose
> proportionally more). The re-grade reopened the head — 83.5 at the top, 4.9
> points to the fifth — which argues for more than 0.50 once it has held.

**`vibe_code_bench_1_1` is aggregated at 0.75**, level with the SWE Atlas pair
and a rung under Terminal-Bench 4.0 (0.85). It is the only member that measures
*building* rather than maintaining: every other board in the group sets its
tasks inside a repository that already works, while this one hands the model a
natural-language specification for a web application and asks for the running
product. Grading is behavioural rather than textual — an autonomous browser
agent drives the deployed application through the specification's workflows, 964
of them over 10,131 substeps across 100 specifications, half of which are held
out — so a build that does not start scores nothing and a diff that reads well
earns nothing on its own.

Provenance and reach argue for a high weight, the same pair that puts Real-SWE
at the top:

| | Measured on the current file |
| --- | --- |
| Provenance | all 96 rows are Vals' own runs — 88 in OpenHands, 8 in the vendor harness the row names — with a standard error per cell and 50 of the 100 specifications held out |
| Coverage | **35 scored models** — the widest field of any frontier agentic board here (FrontierCode Extended and DeepSWE 18, SWE-Marathon 12, FrontierSWE 8, Real-SWE 5) |
| Spread | **0 to 90.3**, where the wide members below it saturate |
| Head | 5.6 points between the best model and the fifth |

The head and the harness argue it back down. 5.6 points across the top five is
the same narrow head that holds [DeepSWE at 0.6](#coding-index), and one harness
for nearly everyone measures a model-in-OpenHands rather than a model — fair
across the field, but a property of the setup as much as of the model. All 35
rows that reach `llm.json` are OpenHands rows; the eight vendor-harness rows are
closed-weight products this file does not track.

**0.75 is where those two land it**: level with the SWE Atlas tracks, which are
first-party, rubric-graded and comparable in reach, and a rung under
[Terminal-Bench 4.0](#coding-index) at 0.85, which has the live head this board
does not — measured today, 20.2 points between 4.0's best model and its fifth
against 5.6 here. It is deliberately not priced with the 0.9 pair either:
FrontierSWE 2.0 and FrontierCode Extended exist to separate the frontier, and
that is the one thing this board, for all its reach, does least well.

Redundancy argues neither way, which is what lets it sit that high at all. Its
highest Spearman against a member with any power is **0.908** with SWE-bench
Verified over 30 models and **0.882** with SciCode over 34 — the two columns
sitting at the bottom of the list precisely because they are saturated — and it
reads **0.858** against FrontierCode Extended (18) and **0.815** against
Terminal-Bench 4.0 (23). The 0.935 and 0.933 against the SWE Atlas tracks are 12
and 9 models wide and carry no weight. Nothing here is a second copy of a column already in the
group, which is the test that cut [Terminal-Bench 2.1](#coding-index) to 0.4 at
0.91 against 4.0 and kept [FrontierCode
Main](#frontiercode-extended-in-the-coding-group) out entirely at 0.99 against
Extended.

**The index is insensitive to the exact number, and the cost is not.** Anywhere
in 0.55–1.0 the ranked field is the same 57 models, and the largest rank change
among the models ranked before and after is 7 places. What the weight does move
is [the evidence bar](#why-the-evidence-bar-is-18): the denominator rises
**8.40 → 9.15** and the bar with it, **1.512 → 1.647**.

- **Five models lose their rank** — `command-a-plus`, both Devstrals, `glm-4-7`
  and `mimo-v2-flash`. Each carries exactly 1.60 of scored weight, which cleared
  the old bar and does not clear the new one, and none of them is scored on the
  new board.
- **Four are ranked for the first time** — `deepseek-v3-2-0925`, `glm-4-6`,
  `hy4-preview` and `mistral-small-4` — because the 0.75 they gain outruns the
  0.135 the bar rises.

Net **58 → 57 ranked**, which makes this the cheapest admission on this page
after the free ones: [Terminal-Bench 4.0](#coding-index) cost 34 and
[Real-SWE](#why-real-swe-leads-the-coding-group-and-what-it-cost) cost 21. Broad
coverage is why — a column 35 of the 57 ranked models carry pays for its own
place in the denominator.

The bar is also where a cheaper admission would have hidden: below **0.489** the
bar stays under 1.60 and nobody drops at all. That is not a reason to price the
board there. The five models at 1.60 are measured on Terminal-Bench 2.1 plus two
public columns, which is the case the bar exists to report as unknown, and
choosing a weight to keep them ranked would be choosing it around the bar rather
than around what the board measures — the mistake [Agents' Last
Exam](#coding-index) is kept out to avoid.

Re-running `--calibrate` after the admission moved the coding group's
[transfer ratio](#how-far-one-benchmark-speaks-for-the-others) **0.015 → 0.013**:
a member this broad makes the group slightly better at predicting its own
held-out parts, so a fully measured model keeps 98.7% of its distance from the
middle instead of 98.5%.

### Why ProgramBench enters at 0.50

> **Re-weighted to 0.90 on 2026-10-03**, level with FrontierSWE 2.0. It is now
> scored on **31** models, 30 of them first-party, and its head is still the
> widest in the group at 31.0 points, while Vibe Code Bench has saturated. So the
> construction pair keeps its discount but the other member takes it: 0.90 here
> and 0.50 on Vibe Code, 1.40 for the pair. The two still agree at 0.92 over 30
> models. See [the October re-weighting](#the-october-2026-re-weighting).

**`programbench_almost` is aggregated at 0.50.** ProgramBench hands an agent a
reference executable and its documentation and asks for a codebase whose
behaviour matches — 200 tasks from compact CLI tools up to FFmpeg, SQLite and
the PHP interpreter, graded by hidden behavioural tests against the binary the
agent produces, with the internet off because the authors found that allowing it
mostly produced solutions that had located the original source.

**Which of the board's numbers the column stores is the first decision, and the
column is named for it.** The
[authors' FAQ](https://programbench.com/#faq-metrics) rules on all three:

| Reading | What it is | Where it lands |
| --- | --- | --- |
| **Resolved** | every behavioural test passes | their "primary metric that should be reported" — and, today, **14 of the same 22 models at zero**, which ranks the top few and calls everything below them equal |
| **Almost Resolved** | ≥95% of a task's tests pass | published "as an additional point of reference while the scores of our primary metric are low" — **the column**, `programbench_almost` |
| Raw pass rate | mean share of tests passed | ruled out: "would be extremely misleading", because every task carries trivial tests a program doing nothing useful still passes — **not stored anywhere here** |

Almost is the looser of the two readings they publish, and it is read as what it
is: how close a rebuild came, not whether it was correct. The authors are
explicit that the relaxation is not free — one failed test out of the 15,000 some
tasks carry can still mean a badly broken program — so the column carries their
strict number nowhere and says `_almost` in its own key, rather than letting
`programbench` be read as the headline metric. `fetch_vals.TASKS` pins the Vals
mirror to the same `almost` task, because on that board the task *is* the metric.

That choice is what makes the column rankable at all:

| | Resolved | **Almost Resolved** |
| --- | --- | --- |
| Distinct values over 22 models | 7 | **16** |
| Models at zero | 14 | **2** |
| Tied pairs | 39.8% | **3.9%** (7.6% among open-weight, better than Terminal-Bench 4.0 at 0.85) |
| Range | 0 – 7.0 | **0 – 53.5** |

What argues for a high weight is head resolution and provenance. **37.0 points
separate the best model from the fifth** — the widest head in the group after
FrontierSWE 2.0's 39.6, against Terminal-Bench 4.0's 20.2 — on a board nothing is
near saturating, and the column is fed by two sources on the rungs they belong
to: [the benchmark's own leaderboard](https://programbench.com/extended/) at
rank 2 and [Vals' wider re-run](#what-vals-ai-contributes) beneath it.

**What holds it down is that it is the second board here measuring
construction.** It agrees with [Vibe Code
Bench](#why-vibe-code-bench-enters-at-075) at Spearman **0.922 over all 22**
models on both — the highest well-powered correlation between any two members of
this group outside the Terminal-Bench family. Both ask a model to build rather
than maintain, so that is one construct measured twice, and the second member
takes the discount [Terminal-Bench 2.1 takes beside 4.0](#coding-index). At 0.50
against Vibe Code's 0.75 the pair carries **1.25 of 9.65, 13.0%** of the group —
exactly the share the Terminal-Bench pair carries, which is the most any single
construct is allowed here.

**The band is wide, so merit is the only thing left to choose on.** Every weight
from **0.30 to 0.57** produces the identical ranked field, because
[the evidence bar](#why-the-evidence-bar-is-18) crosses 1.70 at **0.294** and
does not reach the next group until 0.572. The admission therefore costs the
four models sitting at exactly 1.70 of scored weight — `gemma-4-31b`,
`gpt-oss-120b`, `minicpm5-2b` and `qwen3-coder-next`, none of them scored on this
board — their rank, and brings none in, since every model ProgramBench scores was
already ranked: **57 → 53**. Pricing it at 0.29 instead would have bought those
four back, and that is the trade this file
[declines on principle](#why-vibe-code-bench-enters-at-075): a weight chosen
around the bar is a weight chosen around the wrong thing. The four are measured
on Terminal-Bench 2.1 plus two public columns, which is the case the bar exists
to report as unknown.

Re-running `--calibrate` after the admission left the coding group's
[transfer ratio](#how-far-one-benchmark-speaks-for-the-others) at **0.012**.

### SWE-sweep enters at 0.8

`swe_sweep` (since 2026-12-14) is read from [swesweep.com](https://swesweep.com/)
by `fetch_swe_sweep.py`. The agent gets a repository with no issue text and has
to find and fix as many of its 4,068 known bugs (100 repositories, 22
languages) as it can. **Since 2026-12-18 it is in the Coding index at 0.8.**

**The weight is an editorial choice.** It was set by this index's maintainer
because the board's ranking matches their own experience of these models in
daily use, and it is documented as that rather than as something derived from
the numbers. Coverage is deliberately not an argument for or against it, here
or for the board's place in the index: how many models a board has scored is
a snapshot that changes from one refresh to the next.

What the weight rests on:

- **A construct no other member measures.** Every other coding board hands the
  agent the task. Here it has to work out what is broken before it can fix it.
- **Provenance.** Every run is the maintainers' own (the SWE-bench /
  mini-SWE-agent authors), in one harness, graded by hidden fail-to-pass tests.
  A patch that breaks the repository's own test suite zeroes the repository.
- **It separates the frontier.** On 2026-12-18: 12.9% at the top, 8.9% for the
  fifth.
- **It is the least redundant member at its rung.** Spearman 0.78 against the
  Coding index, the same as SWE-Marathon 1.2 and DeepSWE 1.1, where the members
  weighted 0.85 to 1.0 sit at 0.95 to 0.98.

0.8 is a rung under FrontierSWE 2.0 and ProgramBench (0.9). The group's total
goes from 10.5 to 11.3, so SWE-sweep is about 7% of it (8% since the total
  came down to 10.25 on 2026-12-28).

**What it moved, measured on 2026-12-18** (with the effort rule below applied):

- The largest move is 6 places, almost all of it among the closed reference
  rows: GPT-6.2 Astra #10 → #8, GPT-5.6 Luna #47 → #41, Gemini 4 Neon #5 → #4,
  Claude Opus 5.5 #2 → #3, Claude Fable 5.1 #7 → #9.
- Among open-weight models MiniMax M3.1 Flash moves #42 → #45, and Kimi K3.1 Pro
  and Kimi K3 each drop one place.
- The heavier group pushes Ling 3.0 Flash Fin under the [evidence
  bar](#why-the-evidence-bar-is-18), the same way any member of 0.35 or more
  would.

**Weight is not how to make the index follow one board.** The index's order
moves toward SWE-sweep's only slowly as its weight rises: Spearman against
SWE-sweep is 0.78 at 0, 0.82 at 0.8, 0.88 at 2.0 and 0.95 at 4.0. Every step up
also raises the evidence bar for every model, so at 2.0 ten models lose their
index value. Its order among open-weight models doesn't change at any of those
weights: the six it scores differ by a few bugs out of 4,068 where the other
members separate them clearly.

**One run per model: the highest effort.** The board lists a model once per
reasoning effort it was run at ("Luna 5.6", "Luna 5.6 (high)", "Luna 5.6
(xhigh)"). Here, unlike on many boards, a bare label is the model's *default*
effort, not its max: every model with both scores lower bare (Luna 5.6 0.52%
against 2.53% at xhigh, Gemini 4 Neon 7.65% against 12.29%), at a fraction of
the cost. So:

- `fetch_swe_sweep.py` reports each row's `base_model` (the label with a known
  effort parenthetical removed) and its `effort`, read from the label, else
  from the row's page address (the board drops the label on some max runs:
  "Astra 6" is `/model/astra-max/`), else none, meaning the default, which
  ranks lowest (`EFFORT_ORDER`).
- The mapping file is keyed by `base_model`, so one answer covers every effort
  of a model, and a newly published effort needs no new answer.
- `update.fetch_swe_sweep_data` keeps the highest-effort run of each model,
  and uses the score only to break a tie at the same effort. That is not
  "best reported run wins", and the two differ exactly once today: GLM 5.3
  scores 1.01% at high and 0.93% at max, and 0.93 is stored.

The rule lives in `_effort.py` (`split_effort`, `effort_of`, `effort_rank`,
`outranks`) and ProgramBench, the same team's board on the same site template,
follows it too: its bare labels are default runs as well (GPT-5.6 Sol 2.5%
Almost bare, 15.5% at xhigh), its mapping file is keyed by model, and
`update.fetch_programbench_data` keeps the highest-effort run. Keying by model
is also what let Claude Opus 5.5, Claude Fable 5.1 and Muse Wonder map there:
each has a single row, labelled "(xhigh)", and each had been answered
unmappable under the old per-run keys. Other boards keep their own rules:
many leave the label off their *max* run, so the default-ranks-lowest reading
must not be applied to a board without checking it the same way.

Stored to two decimals (`"decimals": 2`). The score is the cell's `data-val`,
checked against the printed one-decimal value. The denominator is every bug,
including bugs in repositories a model was not run on (Astra 6 was run on 93
of 100), because that is the number the board ranks by. Model-card claims are
not mapped onto the column (`huggingface-benchmark-name-mapping.json` has
`"SWE-sweep": "__unmappable__"`). They come from the vendor's own harness, on
another scale: the DeepSeek-V4.1-Flash-1214 card gives Claude Opus 5.5 10.1,
where the board has 3.61.

### GameDevBench stays out of the Coding index

`gamedevbench` (since 2026-12-26) is read from the
[project page](https://waynechi.com/gamedevbench/) by `fetch_gamedevbench.py`.
A coding agent gets an existing Godot project and has to change its scenes,
shaders, sprites, animations and scripts until tests written in the engine's
own scripting framework pass: 333 tasks, a third of them 2D graphics and
animation, a quarter 3D. It is
not a measure of making whole games or of generating assets from nothing.

**What a score is.** The board's footnote: pass@1 on all 333 tasks, "best
multimodal feedback configuration per model, in its best harness". So the
harness differs between rows, and the screenshot or video feedback does too.
Each score carries a 95% interval of about ±5 points.

**One run per model: the highest effort**, by the rule in `_effort.py` that
[SWE-sweep](#swe-sweep-enters-at-08) uses. The board prints efforts as
"(xhigh)" and as "[high]", and both are read. The benchmark's runner leaves the
effort at the provider's default unless it is given one, so a bare label ranks
below any named effort. No model is listed both ways yet.

**Model-card claims are not mapped** (`huggingface-benchmark-name-mapping.json`
has `"GameDevBench": "__unmappable__"`). The one card that reports it,
INTELLECT-4 at 58.1, ran it in Prime Intellect's own harness, which
[their report](https://arxiv.org/abs/2612.35428) says scores above the
benchmark's published baselines, on "text-only tasks". The number is fine for
comparing the models in that table and wrong beside the board's.

**No weight in the Coding index.** Measured on 2026-12-26:

| Weight tried | Top ten | Models that lose their rank |
| --- | --- | --- |
| 0.25 | unchanged | 1 |
| 0.5 | unchanged | 5 |
| 0.8 | unchanged | 6 |

It orders the 8 models it shares with the index almost as the index already
does (Spearman 0.95), so it has little to add, while its weight lifts the
[evidence bar](#why-the-evidence-bar-is-18) for every model without a score.
Since 2027-01-01 it is a member of the [Gaming index](#gaming-index), at
0.1, and `test_gamedevbench.py` pins that no other index holds it. Revisit when
the board covers more than its 4 open-weight models tracked here.

### Why the evidence bar is 18%

`MIN_SCORED_FRACTION` is the one number all seven derived indexes share: sum the
weights of the contributing benchmarks a model actually has a score on, and if that is
below `MIN_SCORED_FRACTION × total group weight`, the model is `null` instead of
ranked. It is a share of *weight*, not a count of benchmarks — three cheap columns can
be worth less evidence than one expensive one.

At **0.18** the bars are 1.386 of 7.70 (Coding, 59 of 163 models ranked, after the
[Terminal-Bench 4.0 admission](#coding-index) took the group's denominator from 7.30
to 7.70 and 0.45 of scored weight off every model measured on 2.1 alone), 1.161 of
6.45 (Tooling, 113 ranked), 0.666 of 3.70 (Knowledge, 155 ranked), 0.576 of 3.20
(Vision, 63 ranked; it has used its own 0.10 bar since 2026-12-07, see [Why
the evidence bar is nearly inert here](#why-the-evidence-bar-is-nearly-inert-here)) and 0.423 of 2.35 (Trust, 148 ranked, now that
[AA-Omniscience Accuracy](#why-the-anchor-cannot-stand-alone) is fetched).

Coverage does not spread evenly across models, it clusters, and the threshold should
fall between clusters rather than through one. Measured over the current file:

| fraction | Coding ranked | Tooling ranked | Knowledge ranked | Vision ranked | Trust ranked | what the cut admits |
| --- | --- | --- | --- | --- | --- | --- |
| 0.25 | 38 | 108 | 140 | 47 | 133 | |
| 0.20 | 52 | 113 | 141 | 47 | 133 | the 20–23% block |
| **0.18** | **59** | **113** | **141** | **47** | **133** | the 18.8–19.5% block: 7 models in Coding, none in Tooling |
| 0.15 | 74 | 117 | 141 | 47 | 133 | the 15.6–16.9% cluster |
| 0.12 | 96 | 141 | 141 | 47 | 133 | the 12–15% cluster |
| 0.10 | 111 | 142 | 141 | 47 | 133 | the ~10–12% cluster |
| 0.05 | 157 | 154 | 141 | 47 | 133 | models measured on a twentieth of the weight |

0.20 was splitting a natural block, and it still is: seven Coding models sit at
18.8–19.5% and nothing else lies between 16.9% and 20.8%, so at 0.20 the six
`ornith-1-0`/`ornith-1-5` rows and `longcat-2-0` would be unranked while models with
the same amount of evidence were not. 0.18 takes the whole block and stops before the
next one. (The pair this paragraph used to name, `kimi-k2-thinking` and
`deepseek-v3-2-0925`, sit at 15.6% since Terminal-Bench 4.0 joined and are below the
bar on either setting — the block moved, the argument did not.)

**Where the bar sits now changes every value, not just who appears.** The old
percentile method scored a model against a fixed total weight, so admitting more
models left the incumbents' numbers alone. A win rate is taken against the ranked
field, so enlarging that field moves everyone: dropping the Coding bar from 0.18 to
0.12 moves **all 59** ranked values, by a mean of 13,248 points and 4.5 places, because
the arrivals are weaker than the field they join and every incumbent now beats more of
it. That makes the threshold a heavier decision than it was, and it is the reason
`derive_indexes.py` recomputes every index whenever anything in `llm.json` moves.

The exact fractions drift as members join and leave — every admission changes the
denominator, so the same absolute evidence is a smaller share afterwards — but the
shape does not, and 0.18 has stayed inside the gap through each of them. Today the
Coding ladder jumps 16.9% → 18.8% and the Tooling ladder 15.5% → 20.2%, so the bar
still falls between clusters rather than through one. That is a live constraint on
what may join, not just a historical note: it is one of the reasons Agents' Last Exam
and SWE-bench Multimodal are [carried as columns and left out of
`INDEXES`](#coding-index) for now, and it is what
[Terminal-Bench 4.0's admission](#coding-index) spent.

Going further would change what the column means rather than how much of it is filled
in. At 0.12, **90%** of ranked models would be measured on less than half the weight;
at 0.10, 92%. 18% keeps the ranked field majority-measured; 12% does not.

**The bar now carries the whole load at the head, and it did not before.** Under the
old method the imputation cap did half that work: a model measured on 12% of the
weight could not score above 56,000 however well it did, because the missing 88% was
filled at the median and never above it. There is no such cap any more — nothing is
imputed, so there is nothing to cap, and since 2026-12-25 a thin measurement is not
[pulled toward the middle](#why-few-benchmarks-no-longer-pull-a-model-toward-the-middle)
either. Whether a thinly measured model is ranked at all is therefore decided here
and nowhere else, which is an argument for holding 18% rather than lowering it. What
a reader gets above the bar is [the notes beside the value](#the-notes-beside-a-value).

The setting is global to all seven indexes today. They do not want the same thing —
Tooling gains 4 models between 0.20 and 0.15 where Coding gains 22, Knowledge is
flat across almost the whole range, and Vision and Trust are flat across all of it — so
if they ever need to diverge, the place for it is a per-index override on `IndexDef`,
not a compromise value.

Vision and Trust are the two columns the bar could never bite, at any setting in the
table above. Vision's cheapest member, MMMU Pro, is 36% of the group weight on its own
and every model it ranks has that score, so the floor of its coverage ladder sits at
0.364 and the threshold would have to clear 0.36 to cut anyone. Trust is the same shape
for the same reason — its anchor is 57% of today's effective weight and carried by every
model it ranks. What filters both columns is availability of the underlying run: the
modality gate for one, whether Artificial Analysis has run the model at all for the
other — see [Why the evidence bar is nearly inert
here](#why-the-evidence-bar-is-nearly-inert-here) and [The evidence bar is inert here
too](#the-evidence-bar-is-inert-here-too).

Knowledge is the column the threshold does the least for, at any setting: its members
cover 47–95% of the table each, so 142 of the 155 models it ranks are measured on at
least half its weight and the five it leaves out have no score in any of its six
benchmarks. Nothing between 0.05 and 0.30 changes that — see
[Knowledge index](#knowledge-index).

Effects, measured: total group weight 6.66 → 6.40, and with it the bar (1.332 → 1.280
at the 20% threshold in force at the time), which put the four models the SWE-bench
Multilingual admission had unseated back in the ranking. Ranking agreement with the
pre-change index is Spearman 0.999 (mean 390 index points across the table); the seven
models that lose Refactoring/Test Writing evidence move by a mean of 1,103 points —
`ornith-1-0-9b` most, +3,347, because its remaining evidence ranks it better than the
two tracks it lost did.

Worth being clear about what carries what: at today's 18% threshold those four clear
the bar with or without this change, so the redundancy argument above is the whole
justification for it, not the four models. Removing near-duplicate weight is right on
its own; rescuing a rank is a lever, and [the threshold](#why-the-evidence-bar-is-18)
is the honest one.

### How far one benchmark speaks for the others

A lead on some of an index's benchmarks is a claim about the rest of them, and how
good a claim it is differs between indexes. Step 3 [above](#coding-index) has to
turn a lead into a share of a win, and it does so with one constant for all seven:
`LEAD_SLOPE = 3`. One unit being about how far a typical benchmark spreads the field
(one standard deviation), a lead of half a unit counts as 82% of a win and a lead of
a whole unit as 95%.

**Where 3 comes from.** On 2026-12-25 the best value was measured per index: split
the index's benchmarks in two at random, read each lead between two ranked models
from one half, and see whether the same model is ahead on the other. Over 200 splits
that says how often leads of every size hold. The four capability indexes came out
on both sides of 3. Then the ranking was built once with each index's own value and
once with 3, and asked to predict [hidden
scores](#why-few-benchmarks-no-longer-pull-a-model-toward-the-middle):

| Index | Best value | Correct with it | Correct with 3 | Mean rank change |
| --- | --- | --- | --- | --- |
| Coding | 3.9 | 86.4% | 86.4% | 0.2 places |
| Tooling | 3.6 | 89.2% | 89.1% | 0.4 |
| Knowledge | 2.7 | 89.2% | 89.2% | 0.1 |
| Vision | 3.0 | 86.3% | 86.3% | 0 |
| Security | 1.8 | 67.0% | 66.5% | 0.4 |
| Trust | 0.8 | 74.3% | 74.4% | 1.3 |

None of the differences is larger than the test's own noise, and every index keeps
the same ten models in its top ten. **The constant sets how far apart the values
are, hardly their order**, so there is nothing to gain from measuring it again as
scores come in, and no reason to carry a number per index.

**What it costs, on Trust.** A hallucination rate, an accuracy, a long-context recall
and an instruction-following score are nearly separate constructs, so being ahead on
two of them says little about the others: a lead of half a unit there held up only
about 60% of the time, and is counted as 82% of a win. Read a gap between two Trust
values as less certain than the same gap on Coding.

> **"Transfer ratio" and `--calibrate` in the dated sections.** Until 2026-12-25 a
> nightly calibration measured a `transfer_ratio` per index, which said how hard a
> thinly measured model was pulled toward the middle. Sections about changes made
> before then still quote it, along with counts and moves measured under that method.
> The ratio, the calibration and the file it wrote no longer exist.

### Why few benchmarks no longer pull a model toward the middle

Until 2026-12-25 the index counted each benchmark as its own set of matches, a win
being a win whatever its size, and then pulled every thinly measured model toward
the middle of the field. The pull was meant to stop a model from ranking high on
little evidence. Tested, it did more harm than good.

**The test.** Take a well-measured model, hide most of its scores so that it looks
like a thinly measured one, rebuild the ranking, and ask the hidden scores: for each
other model on those benchmarks, does the ranking name the right winner? Guessing
gives 50%, and 100% is out of reach because benchmarks disagree with each other.

| Index | Old method | Old method without the pull | Elo with lead size | New against old |
| --- | --- | --- | --- | --- |
| Coding | 83.7% | 86.6% | 86.4% | **+2.7** ± 0.6 |
| Tooling | 87.6% | 89.2% | 89.1% | **+1.5** ± 0.3 |
| Knowledge | 88.8% | 89.0% | 89.2% | +0.5 ± 0.1 |
| Trust | 73.9% | 73.9% | 74.4% | +0.4 ± 0.3 |
| Security | 66.9% | 67.1% | 66.5% | −0.4 ± 0.7 |
| Vision | 86.7% | 86.6% | 86.3% | −0.3 ± 0.4 |

Among Coding's top 40, where models are close together, it is 73.5% → 79.0%. A top-40
Coding model cut down to a few benchmarks used to land a median of 10 places from its
real rank, and now lands 1 place from it.

**What the pull was good for.** When a model's few benchmarks happen to flatter it,
the pull did help, 72% → 80% on Coding. When they are a random selection it hurt, 79%
→ 72%. The index cannot tell the two cases apart from the inside, so it no longer
guesses; [outside evidence](#the-notes-beside-a-value) is the attempt to tell them
apart, and it is a mark rather than a correction.

**Why lead size, when it is no more accurate.** Dropping the pull is where the
accuracy came from. Reading each pair on everything it shares, and by how much, buys
three other things: any two models can be laid side by side on the benchmarks that
decided between them, the ranking contradicts fewer of those direct comparisons (3.7%
of the top-40 Coding pairs by weight, against 9.9%), and near-ties come out as
near-ties.

**What else was tried** on Coding, all within noise of each other on the test above:
least squares on the leads, plain Elo, the order with the fewest contradictions
(Kemeny), strongest paths (Schulze), and linking overlapping groups of models one at
a time. Least squares gives distances too, but lets one freak score pull a model
further. The two order-only methods cannot say whether first and second are nearly
tied.

**What moved on 2026-12-25.** The same models are ranked as before.

| Index | Spearman against the old order | Mean move | Largest | Of the top ten, still there |
| --- | --- | --- | --- | --- |
| Coding | 0.988 | 4.4 places | 14 | 8 |
| Tooling | 0.988 | 5.5 | 23 | 8 |
| Knowledge | 0.998 | 3.2 | 15 | 9 |
| Vision | 0.993 | 1.6 | 20 | 10 |
| Trust | 0.985 | 8.2 | 36 | 8 |
| Security | 0.960 | 3.0 | 10 | 9 |

## Tooling Index

The second derived column, **Tooling**, is the Coding index's sibling for agentic
tool use: same script (`derive_indexes.py`), same math, notes and coverage rules
as [above](#coding-index), computed over the tool-use
benchmarks instead — plus one instruction-following column, see below — and
written to each model's `scores.tooling_index`. Ranked values cite this
section (`https://github.com/dgrieser/ai-bench#tooling-index`) the same way the
Coding index cites its own.

Contributing benchmarks and why they carry the weight they do:

| Benchmark | Weight | Rationale |
| --- | --- | --- |
| AutomationBench-AA 1.5 | 1.0 | **1.5 since 2026-12-19, in 1.0's place.** AA's Intelligence Index v5.1 moved the evaluation to 1.5 — a private set of 100 tasks across the same six business domains, each run three times, which AA calls not directly comparable with 1.0.x — and the model pages now carry 1.5 only. 65 tracked models are on 1.5, 63 of them on 1.0 too, ranking them alike (**0.95** Spearman), so `REVISION_FALLBACKS` carries 1.0 onto 1.5's scale (×0.921 over 62 models) for the ~70 on 1.0 alone, as 4.1 did for Terminal-Bench 4.0. 1.5 has a 6.9-point head (89.3 at the top) and ranks the field 0.90 with this index. The 1.0 column (`automation_bench_aa`) is archived as it stands. What follows is 1.0's case, which 1.5 inherits: the anchor since 2026-10-03, taking over from τ³-Bench Banking, which it replaced in AA's Intelligence Index v4.3 (2026-09-07). AA runs Zapier's AutomationBench on a held-out set: 657 end-to-end business workflows in a simulated company whose apps are reachable only through REST endpoints the agent has to find by search, under layered policy documents and planted distractions, scored with partial credit and zeroed by any guardrail violation. That is tool discovery, the property τ³ Banking was anchored for, on a broader task set. **85 scored models, every one AA-run**, with a 9.0-point head (77.5 at the top); it ranks the 75 models on both **0.88** with τ³ Banking. Against it: it agrees 0.95 with GDPval-AA, so part of what it adds is the same AA harness again. The column stores AA's partial-credit score, never Zapier's own pass rate, which labs quote under the bare name "AutomationBench" on a different scale (Opus 5.5's card: 40.0 or 42.5 there, against 69.5 here). |
| Terminal-Bench 4.1 | 1.0 | 4.1 since 2026-11-27, in 4.0's place (see the Coding index); 4.0 reaches it through `REVISION_FALLBACKS`. Level with the anchor since the 2026-10-03 re-weighting, up from 0.8. Its standing was always provenance and a live head held back by reach; the reach has arrived — **85 scored models, 84 of them AA-run**, where it had 32 — and the head is still live: 7.5 points between the best model and the fifth on AA's own harness (63.6 at the top), which the column has carried since 2026-10-03, when AA's model pages took precedence over its Coding Agent Index for this column. It remains the least tool-shaped member (terminal/CLI agency rather than structured tool calling, overlapping the Coding index, where it carries 0.85), and that is the one argument against it; at 85 models it no longer has a coverage argument against it to add. |
| Toolathlon-Verified | 0.5 | **Since 2026-12-28, from 0.8:** the head has closed to 1.5 points and only 3 of the 70 models added since October have it. The purest tool-use benchmark available: long-horizon tasks over real MCP servers, execution-graded. Down from 0.9: the field has grown to 40 but only 13 of those are the team's verified runs, and the head has closed to 2.5 points between the best model and the fifth. |
| AA-Briefcase | 0.4 | Added 2026-12-28. AA's private set of long-horizon knowledge-work projects, a component of its Intelligence Index: 142 models, 22 of December's 29. It ranks the 113 models it shares with GDPval-AA **0.98** alike, so the two are one measurement and split the 0.7 GDPval-AA held. Not a `REVISION_FALLBACKS` pair: they are two benchmarks, not two revisions of one. |
| GDPval-AA v2 | 0.3 | **Since 2026-12-28, from 0.7:** it shares that slot with AA-Briefcase, the board AA still runs (see its row). Kept for the models only it has scored. Tool use is how the work gets done here, not a side effect: AA runs the model in its Stirrup agentic harness with shell access to a sandbox filesystem and web browsing, and the deliverable — a document, spreadsheet, slide deck, diagram — is the output of that trajectory. The best provenance of the set (104 of 109 scores AA-run) and a wide head (175 Elo between the best model and the fifth). Below Terminal-Bench 4.0 because the two largely measure the same shell-agency axis — 0.95 with 2.1 and 0.83 with 4.0 — and Terminal-Bench scores task success directly where this Elo is mediated by pairwise judging of deliverable quality. |
| MCP-Atlas | 0.5 | **Since 2026-12-28, from 0.7:** one model added since October. The purest *MCP* signal in the set: production-like servers, hundreds of tools, judged on end-task success, 0.82 with Toolathlon over 23 models. Down from 0.85: the top is approaching its ceiling (87.2, 3.5 points to the fifth) and since 2026-11-27 it holds Scale's own runs only (14 models), having dropped 27 self-reported public-subset or pre-re-score numbers ([why](#mcp-atlas-is-one-configuration)). |
| ITBench-AA | 0.5 | **Since 2026-12-28, from 0.6:** 26 models, two added since October. High trust per measurement (AA-run end to end, a third of the tasks held privately by IBM, 56.2 at the top) but a small task set and domain-narrow: diagnosing Kubernetes incidents from an offline snapshot. 23 scored models. |
| τ³-Bench Banking | 0.4 | **Since 2026-12-28, from 0.5:** 6 of the 70 models added since October have it, none from December. The anchor until 2026-10-03, and still the best-provenanced τ³ run there is: 94 of its 96 scores AA-run, execution-graded against backend state, with tool *discovery* built in (tools hidden in KB documents, unlocked via meta-tools). Down to 0.5 because it is frozen. AA retired it from its Intelligence Index on 2026-09-07 and lists it as a legacy evaluation, and no model added here since 2026-09-22 carries it, so every new frontier model is unranked on the index's anchor. It stays as coverage for the 96 models it did score. |
| BFCL v4 | 0.35 | **Since 2026-12-28, from 0.45:** 9 of 37 values are first-hand. High trust per measurement — first-party runs, published model responses, reproducible at a pinned commit — but only 9 of its 31 values are the board's own, the rest card self-reports, and it correlates 0.87 with τ³ Banking and 0.83 with Terminal-Bench Hard, so it buys coverage and stability rather than information. |
| Agents' Last Exam v1.0 | — | Admitted 2026-10-03. Long-horizon, economically valuable computer work across 55 professional sub-industries, each task graded deterministically against a hidden reference. It was held out at eight scored models; it now has **21**, 15 of them from the board itself, with a 6.6-point head on a board topped at 38.2. It agrees 0.91 with Terminal-Bench 4.0 and only loosely with the structured-tool members (0.41 Toolathlon, 0.51 τ³ Banking), which is the case for a modest weight: a different slice of agency, on a field still too narrow to lead. Since 2026-10-30 the legacy board: no longer aggregated directly, its scores reach the index converted onto v1.1's scale (×0.855, fitted on the 7 models on both) for a model v1.1 has not run. |
| Agents' Last Exam v1.5 | — | Carried since 2027-01-01, held back from the index (`HELD_BACK_REVISIONS`). It opened with ten models, six of them between 1.8 and 4.5 (two to five tasks each), so it separates only its top four. Its Pass (≥0.9) metric is not v1.1's Pass Rate, and the four models on both keep between 7% and 60% of their v1.1 score, so no factor converts one onto the other. To be revisited at about 20 scored models, the coverage ALE was first admitted at. |
| Agents' Last Exam v1.1 | 0.5 | **Since 2026-12-28, from 0.35:** v1.1 now scores 22 of our models itself, 20 of them first-hand and 13 added since October, with a 4.9-point head. Added 2026-10-30. The release the site now opens on, 122 tasks, taking v1.0's weight. Legacy since v1.5, and still the aggregated one (see the row above). It scores 12 tracked models against v1.0's 23; the other 16 keep their ALE evidence through the v1.0 conversion (REVISION_FALLBACKS), so none is lost and no model counts twice. |
| Terminal-Bench Hard | 0.25 | **Since 2026-12-28, from 0.3:** no model added since October has it; kept as coverage. AA-run and broadly scored (107 models) with a 21.2-point head, but it correlates 0.96 with Terminal-Bench 2.1, so it adds coverage and stability rather than information. |
| Terminal-Bench 2.1 | 0.2 | Coverage only. It has saturated — 91.4 at the top, 3.8 points to the fifth — and with 4.0 now on 85 models it is no longer the reach that kept it at 0.3. |
| τ²-Bench Telecom | 0.15 | Saturated: 99.1 at the top and 2.0 points to the fifth, so it cannot separate anything above the mid-field. Kept at the floor for its 111 scored models. |
| IFBench | 0.15 | A tool call has to be well-formed before it can be right, which is the whole of its claim here — it is not a tool-use benchmark, and it is weighted last accordingly. It correlates 0.81 with Terminal-Bench 2.1 but only 0.35 with Toolathlon and 0.33 with ITBench-AA, and it is the tightest head in the group, 1.6 points between the best model and the fifth. What it brings is reach: 122 scored models, the widest of the thirteen. |
| APEX-Agents | 0.5 | Added 2026-10-30. Mercor's long-horizon professional-services tasks — banking, consulting, law — carried out in simulated work apps and graded against an expert rubric; pass@1. **46 tracked models**, 31 of them off Mercor's own board through Epoch's copy, the rest card and llm-stats fill; a 13.8-point head at 82.4, far from saturated. 0.91 with this index after joining, so it confirms the ranking more than it reorders it — the reason it sits mid-table rather than near the anchors. |
| Vending-Bench 2 | 0.35 | Added 2026-10-30. A simulated year of running a vending business, scored by the balance it ends on: the only member that tests coherence over thousands of steps rather than minutes. Andon Labs' board via Epoch, 27 models. Dollars, and noisy from run to run (some models end in the red), which a pairwise fit tolerates but a high weight would amplify. |
| Claw-Eval | 0.3 | Added 2026-10-30. The official General-split score (161 tasks) as the cards' Hugging Face eval results carry it — 17 models, every one a self-report of a single published number. The board's other figures (pass@3, pass^3, split averages) are not read. 0.62 with the index: the most independent of the new members. |
| τ²-Bench Retail | — | **Since 2027-01-02, from 0.2:** out. Self-reports only, nothing new, and it agrees with the rest of the index at 0.33. See the [January re-weighting](#the-january-2027-re-weighting). Added 2026-10-30, with Airline: the two τ² domains that still have headroom (88.6 at the top, a 17.3-point head) where Telecom has saturated. 12 models, all self-reported under each lab's trial count, so held near Telecom. |
| τ²-Bench Airline | — | **Since 2027-01-02, from 0.2:** out. Self-reports only, nothing new, and it agrees with the rest of the index at 0.42. See the [January re-weighting](#the-january-2027-re-weighting). As Retail: 13 models, an 88.0 top and a 27.5-point head, all self-reported. |

**Re-weighted 2026-10-03.** Coverage and saturation had moved enough under the
old rungs to reorder them: Terminal-Bench 4.0 rose from 32 scored models to 85,
Agents' Last Exam from 8 to 21, and τ²-Telecom, IFBench and Terminal-Bench 2.1
saturated further. Terminal-Bench 4.0 went 0.8 → **1.0**, Agents' Last Exam
was admitted at **0.35**, and Toolathlon (0.9 → 0.8), MCP-Atlas (0.85 → 0.7),
BFCL (0.5 → 0.45), Terminal-Bench 2.1 (0.3 → 0.2), τ²-Telecom (0.3 → 0.15) and
IFBench (0.2 → 0.15) came down. The total went 6.45 → 6.40. Measured against the old weights on the same file, the
order barely moved: Spearman **0.9986** over the models ranked both times, the
same top six, and the largest move was `claude-opus-5-5`, 14 → 7, on the 4.0
weight. Three models dropped below [the evidence bar](#why-the-evidence-bar-is-18),
and none joined: **126 → 123**. `phi-4` and `gemma-3-1b` are measured only on
BFCL, τ²-Telecom, Terminal-Bench Hard and IFBench. `dots3-note-prev` is the
borderline one: it carries Toolathlon, Terminal-Bench 2.1 and IFBench, 21.7% of
the weight before and 17.97% now, because all three stepped down. Re-running
`--calibrate` moved the [transfer
ratio](#how-far-one-benchmark-speaks-for-the-others) **0.023 → 0.024**.

**AutomationBench-AA replaced τ³ Banking as the anchor**, later the same day,
once it was clear AA had stopped running τ³ for new models: AutomationBench-AA
in at 1.0, τ³ Banking down to 0.5, the total 6.40 → 6.90. Against the order
just above, Spearman is **0.9952**, mean 2.3 places. The largest moves are
models AutomationBench scores near zero where τ³ had them in the mid-field —
`ling-3-0-tiny` (0.3 here, 20.8 on τ³) 69 → 86, `gpt-oss-120b` (0.2 against
12.8) 78 → 89 — and `mimo-v2-5-0424` going the other way, 63 → 52. At the top,
`gemini-4-argon` (77.5, the best score on the board) rises to 2nd and
`claude-opus-5-5` to 5th. One model, `atria-dawn-preview`, falls under the
bar: its τ³ Banking, BFCL and Terminal-Bench 2.1 scores are 16.7% of the new
total. Recalibration moved the transfer ratio **0.024 → 0.019**.

**AutomationBench-AA 1.5 took 1.0's slot** on 2026-12-19, at the same 1.0,
with 1.0 converted onto its scale (×0.921, fitted on 62 models). Against the
order before, Spearman is **0.9985**, mean 2.5 places; two models came onto the
index (`gemini-helium`, and `deepseek-v4-1-flash-1214`, which had read no AA
slug until the checkpoint fix). The largest moves are models whose 1.5 run sits
well below where 1.0 had them: `muse-ember-1-1` 28 → 41, `glm-5-4` 31 → 42,
`ling-3-2-air` 54 → 64. The same day FrontierPhysics joined the Knowledge index
at 0.3, which moved that ranking by half a place on average (Spearman 0.9998).
GDP.pdf v1.1, the third evaluation v5.1 brought in, is a column
(`gdp_pdf_1_1`) and not a member of any index: All-pass over agentic PDF work,
a 3.0-point head on 46 models, and at best 0.81 with Coding (0.74 Knowledge,
0.70 Tooling, 0.32 Trust) -- nowhere a clear fit.

**AA-Briefcase joined on 2026-12-28**, sharing GDPval-AA's slot rather than
adding one. It had been kept out because it ranks the field **0.98** with
GDPval-AA: the same harness, the same judging and the same kind of deliverable,
so a second vote for one measurement. That still holds, which is why the two
split 0.7. What changed is which of them AA runs. See the
[December re-weighting](#the-december-2026-re-weighting).

## Knowledge Index

The third derived column, **Knowledge**, is the Coding and Tooling indexes' sibling
for what a model knows unaided (the fourth, [Vision](#vision-index), came later): same script (`derive_indexes.py`), same
math, notes and coverage rules as
[above](#coding-index), computed over the knowledge, science and math benchmarks
instead and written to each model's `scores.knowledge_index`. Ranked values cite
this section (`https://github.com/dgrieser/ai-bench#knowledge-index`) the same way
the other two cite their own.

The axis is deliberately narrow: **recall and unaided reasoning over subject
matter** — general and obscure facts, graduate science, research physics,
competition math. What the model can *look up* is a different capability and is
left out, which is why BrowseComp (a browser in the loop) and AA-LCR (questions
over a document supplied in the prompt) are not members even though both are
question-answering columns. See [what it leaves
out](#what-the-knowledge-index-leaves-out).

It overlaps its siblings more than this section used to claim. Against the models
it shares with them, the Knowledge ranking agrees with Coding at Spearman **0.94**
(86 models) and with Tooling at **0.94** (107). Those figures read 0.79 and 0.84
when they were first written, and the argument built on them — that this is far
from the 0.9x an index would show if it were re-measuring its siblings — no longer
holds at face value. (On 2026-12-25, with the current method: **0.96** with each, on
118 and 160 models.)

Most of the move came when the percentile average was replaced by head-to-head
comparisons: the old
percentile math on today's data gives 0.82 and 0.87, so the table's growth
accounts for a little and the new math for the rest. The likely reason is that
the old median fill was itself index-specific noise — a model's imputed
percentile depended on which benchmarks *that* index happened to be missing for
it, which differed per column and pushed the indexes apart for reasons that had
nothing to do with ability. Removing it did not make these columns measure the
same thing; it stopped a measurement artifact from making them look more
different than they are.

Two things said the columns were still distinct rather than flattened. Inside the
top 20 the agreement dropped sharply — **0.66** against Coding and **0.59** against
Tooling. That holds less well today: 0.65 against Tooling, but 0.90 against Coding.
And [Trust](#trust-index) still stands apart from its siblings, at 0.79–0.92 where
Coding, Tooling and Knowledge agree at 0.96–0.97, which a method that merely
collapsed distinctions could not produce. What is honest to say now is that knowing what a model knows
tells you a great deal about how well it codes, and rather less about which of
the leaders to pick.

Contributing benchmarks and why they carry the weight they do:

| Benchmark | Weight | Rationale |
| --- | --- | --- |
| AA-Omniscience v1 | — | **Since 2027-01-02, from 0.5:** converted onto v1.1 (next row). **Since 2026-12-28, from 0.6:** none of December's models is on v1. The only member built to measure knowledge as such rather than to measure reasoning and read knowledge off it: 6,000 questions over 42 economically relevant topics in six domains, and a bounded −100…100 index that rewards correct recall, penalises confident wrong answers and credits abstention. Every one of its 142 values is an Artificial Analysis run — the best provenance in the set — it is nowhere near its ceiling (best 43.5, median −41.5 on a scale that goes to 100), and it has by far the sharpest head resolution: 23.8 points between the best model and the fifth. It is also among the least redundant members: mean Spearman **0.67** against the other five (0.41 with AIME 2025 at the low end, 0.77 with GPQA Diamond at the high), second only to AIME 2025's 0.65 and well clear of GPQA Diamond's 0.86, so it leads on information as well as on trust. Since 2026-10-30 the anchor's 1.0 is split across the two versions AA has published: v1 (6,000 questions) here, for the 166 models scored on it. |
| AA-Omniscience v1.1 | 0.5 | **Alone since 2027-01-02**, with v1 carried onto it (×0.956, fitted on 53 models) by `REVISION_FALLBACKS`. Old models have v1 and new ones v1.1, so as two members they left 24% of those pairs without a comparison: see the [January re-weighting](#the-january-2027-re-weighting). **Since 2026-12-28, from 0.4:** 98 models, 22 of December's 29. Added 2026-10-30. The 3,000-question v1.1 AA moved to on 2026-10-27, re-run so far on 46 tracked models: too few to carry the anchor alone, so it takes 0.4 of it, and a model on both versions counts the 1.0 one version did. |
| Humanity's Last Exam | 0.7 | **Since 2026-12-28, from 0.9:** AA replaced it with HLE-Diamond in its Intelligence Index, so 2 of December's 29 models have it. The difference went to HLE-Diamond, which ranks 19 shared models 0.91 with it. The obscure-knowledge column: 2,500 expert-written questions across many subjects, built to resist retrieval, and the second-broadest coverage of any member behind GPQA Diamond (147 of 160 models, 44 creators, 138 values AA-run). Unsaturated with room to spare — best 60.9, median 10.8. **The column is the no-tools run only**, which is the same line the index draws at BrowseComp above: a model given web search and a code interpreter is being measured on what it can look up, not on what it knows. The distinction is not a rounding difference — across the models whose publisher states both, tools are worth a median +11.5 points and up to +27 — so with-tools and search-agent runs are refused at the ingest rather than blended in, and most of what remains is Artificial Analysis' 2,158-question text-only run ([audit](docs/hle-tool-mode-audit-2026-09.md)). Below AA-Omniscience because it is the second most redundant member of the set — mean Spearman **0.857** against the other five (0.93 with GPQA Diamond, 0.92 with CritPt, 0.88 with MMLU-Pro, 0.83 with AIME 2025), a hair behind GPQA Diamond's 0.860 — so a good part of its vote is already cast by the members below it, and because a single hard exam mixes knowledge with reasoning in a ratio nobody can read off the score. |
| CritPt v2 (Hard) | 0.6 | **Since 2026-12-28, from 0.7:** shared with FrontierPhysics, below. Added 2026-11-03. The authors' revision of CritPt (statements, errors and typos corrected) on its 40-challenge hard subset, worked with a code-execution tool in an offline sandbox and graded by the official server, pass@1 over five repeats — the CritPt Artificial Analysis now runs, and a component of its Intelligence Index v5.0. 46 models, a 9.5-point head (best 70.5). It belongs here rather than in [Coding](#coding-index): the tool is how the physics is worked, not what is measured, and the numbers agree — ρ **0.95** with this index, HLE and both FrontierMath columns, against 0.91 with Coding, which is about what any two frontier columns share. The full 70-challenge set (`critpt_2_0`) is the same runs scored over more tasks, ρ 0.99 against Hard, on only 26 models with an 83.1 top, so like FrontierCode Main beside Extended it takes no slot of its own. On the refreshed file it brings one model into the ranked field (`nanbeige4-3-33b`) and moves the mean model 2.0 places; GPT-6 Astra and GPT-6.1 Sol move up to first and second, Gemini 4 Carbon down to fourth. |
| FrontierPhysics | 0.4 | **Since 2026-12-28, from 0.3:** 52 models, 18 of December's 29, and 0.91 with CritPt v2 Hard over 50. Added 2026-12-19. BenchFlow's agentic physics-research tasks (literature review, simulation or analysis, results and a manuscript, checked by a verifier and then a reviewer panel against an expert rubric), in AA's implementation; it replaced CritPt v2 Hard at 10% in AA's Intelligence Index v5.1. **45 tracked models**, 44 of them on CritPt v2 Hard too (**0.92** Spearman), 0.93 with this index. An 11.3-point head (35.2 at the top) but a median of 3.1: nearly every open model sits on the floor, so it sorts the frontier and says little below it. 0.3 on that thin evidence, beside CritPt v2 Hard, which AA still reports for the models it runs; shift weight from CritPt v2 Hard to it as AA re-runs the field. |
| CritPt v1 | 0.2 | **Since 2026-12-28, from 0.3:** none of December's models has it. The hardest science in the table and the cleanest measurement of it: 70 research-level physics problems, 74 of its 75 values AA-run, and the least saturated column anywhere in this index — best 32.3, median 2.3. High trust per measurement, and it separates the leaders (3.2 points between first and fifth). It was held to 0.6 by what it cannot do: 70 problems in one discipline is the narrowest task set of the six and the second-thinnest coverage, and the floor is crowded — 50 of its 75 values sit in a tie, 17 of them at 0.3 — so below the frontier it ranks almost nobody. 0.3 since 2026-11-03, from 0.6: AA no longer runs v1 (new models carry v2 only), so it is frozen coverage for the 123 models v2 has not scored, kept the way Terminal-Bench 2.1 is kept beside 4.0. It is not converted onto v2's scale: the two differ in tool access as well as revision, and a fitted factor would be fitting one regime to the other. |
| MMLU-Pro | 0.4 | **Since 2026-12-28, from 0.5:** a legacy evaluation at AA now. The breadth column: ~12,000 questions across 14 disciplines, ten options instead of four, the trivial and mislabelled items MMLU had accumulated filtered out. Nothing else here covers ordinary academic knowledge across that many fields, and at 120 scored models from 37 creators it is the fourth-widest member, behind GPQA, HLE and AA-Omniscience. Below CritPt on two counts: only 55 of its 120 values are AA-run, the rest Hugging Face card self-reports at each lab's harness of choice; and the head is flat — 4.4 points between the best model and the fifth against a median of 79.4, so it sorts the mid-field and barely touches the leaders. |
| AIME 2025 | 0.3 | **Since 2026-12-28, from 0.4:** a legacy evaluation at AA now, with a 2.0-point head. The math column, and the member that overlaps the others least: mean Spearman **0.65**, the lowest of the six, and it owns the two weakest links in the set — 0.41 with AA-Omniscience and 0.51 with CritPt — because working out a competition problem is not recalling a fact. 81 scored models, 33 creators, 59 values AA-run. Weighted below MMLU-Pro because 15 integer-answer problems is a narrow instrument, the head is saturated (13 models at 90 or above, 3.5 points between first and fifth), and a 2025 exam has had a year of public exposure — the contamination risk the newer paper is written for. |
| GPQA Diamond | 0.3 | The coverage backbone: 152 of 160 models, 44 creators, 134 of those values AA-run — the widest column in the index. It is here for reach and tie-breaking rather than for information, on both of the usual counts. Saturated: 20 models at 90 or above and **2.6 points** between the best model and the fifth, so it cannot separate the frontier at all. And redundant: mean Spearman **0.860** against the other five, narrowly the highest of the six, including 0.95 with MMLU-Pro and 0.93 with HLE — the two strongest links anywhere in this set — which is what a graduate-science multiple-choice test shares with a broad multiple-choice test and a hard mixed exam. What it buys is that almost nobody in the table is unmeasured, which keeps thinly measured models from being ranked on a corner of the construct. |
| Humanity's Last Exam Diamond | 0.5 | **Since 2026-12-28, from 0.3:** the condition at the end of this row is met. 29 models, a 9.5-point head, and the weight came out of HLE's. CAIS and Scale AI's refined 1,000-question subset of HLE (500 reasoning, 500 knowledge), every value the maintainers' own run at each model's highest reasoning effort, no tools. On signal it would earn far more: the least saturated column in the index — best 66.2, median 41.6, **24.6 points** between first and fifth, where GPQA Diamond has 2.6 — and not a copy of its parent, **0.78** with HLE on the nine models both carry (0.88 with AA-Omniscience, 0.79 with CritPt, 0.22 with GPQA Diamond). Held to 0.3 by evidence rather than information: **9 models, 3 of them open-weight** (GLM 5.3 on the text-only subset), from a single release post, at an effort setting that differs by vendor. Even so it reorders the head — GPT-6 Astra moves from third to first, Opus 5.5 and Fable 5.1 each down one — while the ranked field moves a mean of 0.1 places and no model falls under the evidence bar. Worth raising to 0.6–0.7 once a second source or some 20 models report it, and then as a share of HLE's weight rather than on top of it, since the two are one exam family. |
| FrontierMath Tier 4 | 0.6 | Since 2026-12-28 the only FrontierMath member: Tiers 1-3 (0.4 from 2026-10-30) ranks 51 models **0.99** with it and was dropped. Added 2026-10-30. Research-level mathematics from Epoch's unreleased set, every value Epoch's own run — the cleanest provenance in the group beside AA's. A 10-point head where AIME 2026 has 27 of 37 models at 90 or above. 30 models, 15 open. |
| HMMT February 2026 | 0.3 | Added 2026-10-30. A post-cutoff olympiad paper, uncontaminated as AIME 2025 no longer is. 20 models, nearly all self-reports; 0.95 with the index, so it is weighted for reach. |

### What the Knowledge index leaves out

Six columns in `llm.json` answer knowledge-shaped questions and are still not
members. Each is kept as a column in the table, none is aggregated, and the reasons
differ:

- **AA-Omniscience Hallucination Rate** — the same Artificial Analysis run as
  AA-Omniscience, and the Omniscience Index is already defined over the behaviour it
  reports: correct recall rewarded, confident wrong answers penalised, abstention
  credited. Admitting it means one 6,000-question run casting **33%** of the index's
  weight, and it buys 6 models of coverage (148 scored against 142). Measured, it is
  not a second opinion either: Spearman **−0.72** against the column it duplicates,
  and of the 20 best hallucination rates in the file, **none** sits below the
  Omniscience median — the two rank the field alike. It is the same duplicate-column
  argument that kept [SWE Atlas Test Writing](#why-swe-atlas-contributes-two-tracks)
  out of the coding group while it ranked the field 0.955 with Q&A, and it is not free:
  at 0.3 it moves the ranked field a mean of 3.6 places and reorders five of the top
  six, on the strength of one re-counted run.
- **AIME 2026** — the same exam one year on, and the fresher contamination profile is
  real. Everything else about it is not ready: 29 scored models (18% of the table),
  **19 of them at 90 or above** with a median of 92.7, so it cannot rank even the
  field it covers, and 24 of its 29 values are Hugging Face card self-reports with
  only 3 AA runs among them — the weakest provenance of any candidate here.
  Admitted at 0.2 it now moves the ranked field a mean of 0.1 places and leaves the
  top six untouched, so the case against it is no longer that it disrupts the
  ranking; it is that it would buy nothing while ranking 29 models on self-reported
  numbers and leaving the other 131 uncompared there — the failure mode the Coding
  index documents for [SWE-bench Multimodal](#coding-index). Worth revisiting once
  AA's coverage arrives, and then as AIME 2025's *replacement* rather than beside
  it.
- **MMMU Pro** — the most redundant candidate anywhere in the set: Spearman **0.96**
  with GPQA Diamond on the 57 models that have both. It is also gated on modality —
  only a multimodal model can be scored at all — so admitting it would rank
  multimodal models on something other than knowledge and leave text-only models
  out of that weight entirely. At 0.3 it
  moves ranks a mean of 0.3 places and swaps one adjacent pair at the head: nothing
  gained, a modality tax paid. It is not unaggregated, though — it anchors the [Vision
  index](#vision-index) at 1.0, where the modality gate is the subject rather
  than a tax.
- **AA-LCR and BrowseComp** — the retrieval axis this index is defined against.
  AA-LCR answers open questions over 10k–100k-token documents *supplied in the
  prompt*, and BrowseComp is scored with a browser in the loop, so a strong score can
  belong to a strong search agent rather than to a knowledgeable model. Both measure
  something worth measuring; neither measures what the model knows. (BrowseComp is
  also among the thinnest-provenance candidates: 46 values, 34 from llm-stats and 12
  from model cards, none from a run we control.)
- **AA Intelligence Index** — Artificial Analysis' own composite, over benchmarks in
  this very table with coding and agentic tool use among them. Including it would let
  one vendor's weighting vote a second time, and against the six members it would sit
  beside it agrees at Spearman **0.95** (148 models) — close agreement being the
  problem, not the reassurance. Exactly why `aa_coding_index` was dropped from the
  [Coding index](#coding-index).

### Why the coverage rules barely bite here

The Knowledge group is the densely measured one. Its members cover 47–95% of the
table each (GPQA Diamond 152, HLE 147, AA-Omniscience 142, MMLU-Pro 120, AIME 2025 81,
CritPt 75), against a Coding group whose heaviest member is scored on five models.
Three consequences, all different from the other two indexes:

- **155 of 160 models are ranked**, and the five that are not — the `ornith-1-0`
  family, `agents-a1` and `atria-dawn-preview` — have no score in any of the six
  benchmarks, so no threshold rescues them. The thinnest model that *is* ranked
  carries 32% of the weight. The [18% evidence bar](#why-the-evidence-bar-is-18) is
  therefore doing nothing at all for this column: it ranks the same 155 models at
  every setting from 0.05 to 0.30.
- **The ranked field is densely measured.** 142 of the ranked models carry
  at least half the group's weight in real scores, and 20 carry all six. That is the
  property the evidence bar exists to protect elsewhere and gets for free here, and
  it is why few of this column's values carry a [note](#the-notes-beside-a-value).
- **The scale earns its width.** 155 ranked values put the closest pair **1 index
  point** apart (Coding's is 3) with no two colliding. On a 0–100 scale a good part
  of this mid-field would have rounded into ties, which is the argument for `SCALE`
  made visible.

This is also the column where dropping the median fill is most visible, in both
directions. `ornith-1-5-397b` is measured on two of the six and places 6th on HLE and
8th on GPQA Diamond; it went from **37th to 6th** when the fill was removed, because
its four blanks were previously dragging it back toward the middle. `k2-horizon-0-9b` is
measured on three and placed 131st, 149th and 49th on them; it went from **124th to
135th**, because its three blanks had been quietly lifting it *toward* the middle.
Across the column, models measured on three members or fewer gained a mean of 4.9
places and those measured on five or more lost 1.0 — which is the old fill's
asymmetry being unwound rather than a new bias, and the reason a blank now does
nothing in either direction.


## Vision Index

The fourth derived column, **Vision**, is the Coding, Tooling and Knowledge
indexes' sibling for what a model can do with an image: same script
(`derive_indexes.py`), same math, notes and coverage rules
as [above](#coding-index), computed over the multimodal benchmarks instead and
written to each model's `scores.vision_index`. Ranked values cite this section
(`https://github.com/dgrieser/ai-bench#vision-index`) the same way the other
three cite their own.

The axis is **anything that starts with pixels**: college-level question
answering over figures and diagrams, mathematical reasoning in visual contexts,
reasoning over the charts in a scientific paper, deliberately-hard multi-step
visual puzzles, and driving a real desktop GUI from screenshots, on short tasks
(OSWorld-Verified) and on multi-hour workflows (OSWorld 2.0 and 2.1). That last kind is
why the column is not called "vision-language" — OSWorld measures visual
*agency*, not visual question answering, and it is what the other members
cannot stand in for.

**It ranks 58 of 160 models, and the 102 blanks are the point.** Only a
multimodal model can be scored on any of these benchmarks, so a blank here says
"this model has never been pointed at an image", which is exactly the question
the column exists to answer. That modality gate is the reason MMMU Pro is
[kept out of the Knowledge index](#what-the-knowledge-index-leaves-out) — there
it would rank multimodal models on something other than knowledge and leave
text-only models out of that weight entirely. Here it is the subject.

It is among the least independent of the five, and the numbers are worth stating
rather than burying. Against the models it shares with them:

| | full field | top 20 |
| --- | --- | --- |
| vs [Coding](#coding-index) | 0.95 (45 models) | 0.74 |
| vs [Tooling](#tooling-index) | 0.94 (55) | 0.83 |
| vs [Knowledge](#knowledge-index) | 0.95 (58) | 0.79 |
| vs AA Intelligence Index | 0.96 (58) | 0.86 |
| vs GPQA Diamond | 0.96 (57) | 0.84 |

On a mean of 0.92 against the other four it is second-least independent, a shade
ahead of [Knowledge](#knowledge-index) at 0.93 and well behind
[Trust](#trust-index) at 0.83. No amount of reweighting fixes that, because it is
mostly a range effect: the 58 ranked models run from `qwen3-5-0-8b` to 400B-plus
mixtures of experts, and across a spread that wide nearly every capability column
agrees with nearly every other. Inside the top 20 — where a reader actually
chooses between models — it loosens only to 0.74-0.86, and it used to read 0.41
to 0.58: the switch to head-to-head comparisons removed the median fill, which
was depressing these figures with coverage noise rather than with independence.

So this column does not earn its place by being orthogonal to the other three.
It earns it by covering a **modality** none of them touches, by saying so about
the two thirds of the table it leaves blank, and by separating the frontier once
general capability stops explaining the ranking.

Contributing benchmarks and why they carry the weight they do (total group
weight **5.5**). The figures for the members added on 2026-12-07 were measured
when they joined: tracked models scored, range, and Spearman against MMMU Pro
over the models both cover.

| Benchmark | Weight | Rationale |
| --- | --- | --- |
| MMMU Pro | 1.0 | The anchor, and the only member that ranks the field rather than a corner of it: **58 scored models across 19 creators**, against 14-21 and 4-7 creators for the rest. It also has the best provenance in the group by a distance — **54 of its 58 values are Artificial Analysis runs**, where the other four carry none at all and are dominated by Hugging Face card self-reports at each lab's harness of choice. Vision-centric by construction: MMMU Pro filters out the questions a text-only model could answer without the image, augments the candidate set so a lucky guess is worth less, and adds a vision-only setting where the question itself is embedded in the picture. Peer-reviewed (ACL 2025) and unsaturated, 22.6-90.6 with a median of 73.5. What it does *not* lead on is independence: it correlates 0.96 with MathVista-mini and 0.97 with ZeroBench for a mean of 0.92 against the other four, so it is the group's centre of gravity rather than its most independent voice. |
| OSWorld-Verified | 0.7 | The highest-value *measurement* here and the least redundant member: mean Spearman **0.86** against the other four, including the group's weakest link at 0.80 with ZeroBench. A GUI agent driving a real Ubuntu desktop from screenshots is the only visual **agency** in the table, the Verified revision exists to repair task graders that were mis-scoring the original, and and its head is live — 4.9 points between first and fifth against a 65.9 median, where ZeroBench's 10.0 sits on a benchmark whose entire observed range is 20 points. On design it would earn 0.85-0.90. It is discounted a full tier for two things it cannot currently do: **15 scored models from 5 creators**, the second-thinnest coverage of the five; and provenance no better than the coverage — only 4 of those 15 values come from the official board, 9 are card self-reports, and on a benchmark whose score moves with the step budget (this column takes the Foundation E2E GUI subset at a 100-step cap) mixing harnesses inside one comparison-ranked column is the trust hazard the weight scale exists to price. The weight is not load-bearing: moving it between 0.6 and 0.8 shifts the ranked field a mean of under one place and never touches the top three. |
| MathVista-mini | 0.2 | Cut from 0.35 on 2026-12-07, when MathVision joined to cover the same ground on harder problems. The saturated member, and the most redundant. Median **86.0**, p75 87.4, best 90.3 — the entire top of the field is packed inside three points, and **2.9 points** separate first from fifth, the flattest head anywhere in this index. It is also mean Spearman **0.94** against the other four, including **0.96 with MMMU Pro** and 0.97 with ZeroBench, so most of its vote is already cast by members that measure more. Public since 2023, so it carries the contamination profile three years of exposure buys, and 12 of its 14 values are card self-reports. Kept because the mid-field is where it still separates models — the coverage-backbone role GPQA Diamond plays at 0.30 in the [Knowledge index](#knowledge-index). |
| ZeroBench | 0.45 | **Since 2026-12-28, from 0.35:** no longer the flat board described here. The best model is at 43.2 with 21.2 points to the fifth, the widest head in the group, over 20 models. The opposite failure mode, which is why it lands on the same rung rather than above it. Its *design* is the best in the group: 100 hand-crafted multi-step questions built so that nothing solves them, which makes it the one member structurally immune to the saturation MathVista is already suffering. Its *measurement* is the weakest. Median **3.0**, best 12.0, three models tied at 0.0 — and at 100 questions the binomial standard error near p = 0.1 is about 3 points, so the whole observed 0-12 range is a few standard errors wide and a single question moves a rank. 11 scored models from 3 creators, 9 of them card self-reports. It is a headroom sentinel that will earn weight as models climb, not a discriminator today. Its exposure to a flattered variant slipping in through `update.py`'s best-value-wins Hugging Face ingest is handled in the benchmark-name mapping — see [Vision](#vision) above. |
| ZeroBench (tools) | 0.35 | Added 2026-12-07. The same 100 questions at **pass@5 with a code tool**, which is the figure labs actually publish. It sits on pass@1's rung for the opposite trade. Its range is live: **14.0-65.3** across 14 tracked models, against 0-43 for pass@1. Nine of the 14 have no pass@1 score, so it carries ZeroBench's design to models the pass@1 column never reaches. Most values come from the maintainers' own externally-reported table, which links each source, and the rest from llm-stats' with-tools rows. Against that, the tool harness is each lab's own, and pass@5 rewards sampling as much as sight. Both keep it off the 0.7 rung. Adding it moves the ranked field a mean of about one place: `gpt-6-1-sol` rises 5→3, `deepseek-v4-1-flash-1017` 21→16 and `qwen3-8-2-4t-a95b` falls 7→11. |
| BabyVision | 0.35 | **Since 2026-12-28, from 0.5:** still only four models, too few for the most weight after the two anchors. Added 2026-12-07, and the heaviest of the additions because it is the most independent: the 388 items test core visual skills a 3-year-old has and a language prior cannot shortcut, which is the failure mode the rest of the group cannot see. Adults average 94.1, and the plain run sits at 29.6-65.7. Across llm-stats' whole board it correlated 0.73 with MMMU Pro, the lowest of the six candidates (the plain run shares too few tracked models with MMMU Pro to measure here yet). Its weakness is coverage. Only 4 tracked models report the plain run, because labs lead with the tool run, so most of its weight is latent until they report both. |
| BabyVision (tools) | 0.35 | Added 2026-12-07. The same items with a code interpreter: 11 tracked models across 6 creators, 38.4-95.4, Spearman **0.74** with MMMU Pro. Tools add 20-30 points here, more than anywhere else in the group, so it measures how well a model uses code to look as much as how well it sees. Harnesses are each lab's own. Both points hold it a rung below the plain run. |
| MathVision | 0.35 | Added 2026-12-07. MATH-Vision's 3,040 competition problems whose figures carry what the text does not, the harder successor to MathVista: 20 tracked models across 6 creators, 51.6-94.3, and **6.9 points** between first and fifth where MathVista has 2.9. The trade is redundancy: Spearman **0.97** with MMMU Pro, the highest in the group, so it re-votes the anchor almost exactly. It earns the rung by reaching the models MathVista no longer does: 11 of its 20 carry no MathVista score, among them the whole Gemma 4 family, Kimi K2.6 and K3, and Qwen3.8. All 20 values are card self-reports. |
| OmniDocBench 1.5 | 0.25 | **Since 2026-12-28, from 0.35:** the 1.8-point head has not reopened and no model has joined. Added 2026-12-07. Document parsing, the visual task most models here are actually deployed on: 13 tracked models from 4 creators, Spearman **0.86** with MMMU Pro. The head is near its ceiling (median 88.9, **1.8 points** first to fifth), so it separates the small models (61.0-87.7) far more than the frontier. Its metric is the most fragile in the group: three numbers circulate under the same name (see [Vision](#vision)), and only release 1.5's Overall score is admitted. |
| ScreenSpot-Pro | 0.35 | Added 2026-12-07. GUI grounding on professional high-resolution screens. It is the perception half of what OSWorld measures as agency, and it reaches models OSWorld never ran: 14 tracked models across 5 creators, 46.5-92.7, a live head (**17.3 points** first to fifth), Spearman **0.89** with MMMU Pro. Two values are evals.report Verified runs; the rest are card self-reports. |
| SimpleVQA | 0.25 | Added 2026-12-07. Visual factuality: does the model know what is in the picture, or make it up? It is the multimodal sibling of the Trust index's SimpleQA. 14 tracked models, but only **4 creators**, and 10 of the 14 are one Qwen release family, so for now it ranks Qwen against Qwen. Spearman 0.77 with MMMU Pro. Held a rung down for that concentration. |
| CharXiv Reasoning (tools) | 0.2 | Added 2026-12-07. CharXiv's reasoning split with a code interpreter: 8 tracked models across 6 creators, 82.0-93.4, **3.2 points** first to fifth. It adds the least of any addition: the plain column already measures these questions, and this one sits 4-8 points above it, near the ceiling. It is kept because the plain run is the one labs are dropping. Two of its models (`longcat-2-5`, `glm-5-3-flash`) report no plain CharXiv figure at all. |
| CharXiv Reasoning | 0.35 | The same rung as the two small members, for the opposite reason to either: the *column* is the second best in the group and the *provenance* the weakest. It is the *second-widest* member — **21 scored models across 7 creators**, against ZeroBench's 16, OSWorld's 15 and MathVista's 14 — and the only one that is neither saturated nor at the floor: median **78.1**, best 89.4, worst 41.3, and **8.6 points** between first and fifth, a head as live as ZeroBench's on a scale that actually resolves. Mean Spearman **0.89** against the other four, below MathVista's 0.94 and ZeroBench's 0.92, and **0.88 with MMMU Pro** where MathVista is 0.96 — so it re-votes less of the anchor than either. It also measures something no other member does: reading quantities off the figures of a real paper, which is the one visual task the models in this table are actually pointed at for work. What holds it to 0.35 is everything about where the numbers come from. **18 of the 21 are lab self-reports** and only one is a vetted run (an evals.report Verified row); **12 of the 21 are one creator's** release family, so the column ranks Qwen against Qwen over two thirds of its field; the benchmark's own leaderboard is frozen at the 2024-25 field and cannot check any of it; and the same question set is published in two other forms — a descriptive split and a code-interpreter run — that a card may report under a near-identical label, worth 6 to 34 points, which is why one aggregator that carries it is deliberately not read (see [Vision](#vision) above). |
| OSWorld 2.0 Vendor | 0.15 | The widest OSWorld 2.0 field — **12 tracked models across 4 creators**, nine with no other OSWorld score — and the least controlled. It files each lab's headline as published, following llm-stats, so binary accuracy and the partial checkpoint score (two to three times higher) sit in one column: Qwen's binary 19.4 (`qwen3-8-27b`, `qwen3-8-flash-next`) stands against partial scores of 45-82 from Anthropic and OpenAI. At a weight that could steer a rank it would rank that artefact, so it is held at the floor; it is worth 0.35 once binary and partial rows are told apart. |
| OSWorld 2.1 | 0.2 | Added 2026-10-30. The bug-fix release the maintainers recommend, a step above its sibling releases' floor as the current one. It scores one tracked model, so it is inert until a second joins. The two 2.0 releases it replaced (`osworld_2_0_2026_06_24`, two models tied; `osworld_2_0_2026_08_08`, one) were members at 0.15 until 2026-12-28 and never had a comparison to add. |

### Why GDPval-AA is left out

`gdpval_aa` is the obvious sixth member and is deliberately not one. It has the
best coverage in the table (79 models, 25 creators, 78 of them AA-run), and its
deliverables are documents, slide decks, diagrams and spreadsheets, so it is the
only column in `llm.json` scoring visual *output* rather than visual input. Two
measurements keep it out:

- **It is not a visual signal.** Spearman **0.95** with the Tooling index and
  **0.97** with AA Intelligence Index. Artificial Analysis runs it in the
  Stirrup agentic harness with shell access and a browser, so what the Elo
  separates is shell agency mediated by pairwise judging of deliverable
  quality — which is precisely what the [Tooling index](#tooling-index) already
  prices it for at 0.70. Admitting it here would let one run vote twice on two
  different axes.
- **44 models carry it as their only score in this group** — models nothing has
  ever measured on an image. At its Tooling weight of 0.7 its share of a
  six-member group would be 0.203, over the [18% evidence
  bar](#why-the-evidence-bar-is-18), so it would not merely contribute: it would
  *rank* all 44 on no visual evidence whatsoever, taking the column from 58
  ranked models to 102 and turning nearly half of a vision ranking into a
  restated GDPval ranking.

Holding it below the bar instead of dropping it was the other option — at 0.5 of
a 3.25 total its share is 0.154, just under — and it was rejected as the wrong
kind of clever: a weight chosen to sit under a threshold is one edit away from
silently admitting 44 models, and the first objection above stands whatever the
weight. GDPval-AA remains a column in the table and a member of the Tooling
index; it is simply not evidence about vision.

### Why the evidence bar is nearly inert here

Coverage does not spread across this group, it **steps**. Every ranked model
but two has MMMU Pro:

| share of weight | models | what they have |
| --- | --- | --- |
| 0.859 | 7 | the five short-task members |
| 0.734 | 1 | MMMU Pro + OSWorld-Verified + ZeroBench + all three OSWorld 2.0 columns (`claude-opus-5`) |
| 0.688 | 3 | MMMU Pro + OSWorld-Verified + CharXiv + one OSWorld 2.0 column |
| 0.641 | 4 | MMMU Pro + three small members, or + OSWorld-Verified + one small member |
| 0.516-0.578 | 9 | MMMU Pro + two small members, + OSWorld-Verified, or + two OSWorld 2.0 columns and one more member |
| 0.469 | 6 | MMMU Pro + one small member + OSWorld 2.0 Vendor |
| 0.422 | 4 | MMMU Pro + CharXiv |
| 0.359 | 2 | MMMU Pro + OSWorld 2.0 Vendor |
| 0.312 | 25 | MMMU Pro alone |
| 0.219 | 2 | OSWorld-Verified alone (`mimo-v2-6-pro`, `mimo-v2-6-flash`) |

The two models ranked on OSWorld-Verified alone are the floor, at 0.219. So
`MIN_SCORED_FRACTION` would have to pass **0.22** to cut anybody, and 0.31 to
cut anyone measured on MMMU Pro. At the [18% bar](#why-the-evidence-bar-is-18)
Vision ranks all 63, and **no per-index override is needed**: the modality gate
does the filtering here that the bar does elsewhere. The margin is thin for the
two OSWorld-only models, though. OSWorld-Verified has to keep at least 0.18 of
the group's weight for them to stay ranked, which rules out any weight below
0.55 at today's total.

**That stopped holding on 2026-12-07, and Vision now has its own bar, 0.10.**
The seven members added that day took the total from 3.75 to 5.95. That moved
every step down, and MMMU Pro alone fell to **0.168**, under the shared 0.18.
Left there, the bar would have cut **28 models** that AA itself ran on an
image, with nothing about their measurement changed: the column would have
gone from 80 ranked to 52 because the group grew. The steps today:

| share of weight | models | what they have |
| --- | --- | --- |
| 0.58-0.714 | 10 | MMMU Pro, OSWorld-Verified and five to eight more |
| 0.25-0.48 | 33 | MMMU Pro plus one to five other members |
| 0.227 | 10 | MMMU Pro + MathVision |
| 0.168 | 25 | MMMU Pro alone |
| 0.143 | 2 | OSWorld-Verified + OSWorld 2.0 Vendor |
| 0.118 | 2 | OSWorld-Verified alone, or BabyVision + CharXiv (tools) (`glm-5-3-flash`) |
| *0.084* | *1* | *ZeroBench (tools) + OSWorld 2.0 Vendor (`claude-fable-5-1`), not ranked* |
| *0.025-0.059* | *11* | *one minor member alone, not ranked* |

`IndexDef.min_scored_fraction` sets **0.10** for this index. That falls in the
widest gap, between the OSWorld-Verified-alone floor at 0.118 and the
0.084 block below it. It keeps every model the 0.18 bar admitted before
2026-12-07 and admits one more, `glm-5-3-flash`, on BabyVision plus CharXiv
with tools. It stops above any model measured on a single minor member. The
other five indexes keep the shared 0.18.

**Since the [December re-weighting](#the-december-2026-re-weighting)** the group weighs 5.5,
5.3 of it live. MMMU Pro alone is 0.189 (29 models), OSWorld-Verified alone 0.132,
the lowest ranked model 0.104 (`glm-5-3-flash`) and the highest unranked one 0.094
(`claude-fable-5-1`). The 0.10 still falls between those two, and stays: MMMU Pro
would clear 0.18 today, but not after one more member of 0.35.

The honest weakness that leaves is the mirror image of Knowledge's: **25 of the
63 ranked models are measured on MMMU Pro alone**, and only 24 of 63 carry at
least half the group's weight, where the Knowledge index gets that property for
free from its own density. For most of this column's field the ranking *is*
MMMU Pro, and it should be read that way — `--top` prints an `N/8 measured`
column next to every value for exactly this reason.

**Nothing holds a single-benchmark model back here.** The first version of this
index capped one: a model measured on MMMU Pro alone could not score above 68,182
however well it did, because the 64% of the weight it was missing was filled at the
median. That cap went with the imputation, and there is no
[pull toward the middle](#why-few-benchmarks-no-longer-pull-a-model-toward-the-middle)
either. 30 of the 86 models ranked on 2026-12-25 rest on one benchmark, the top two
among them.

That is a judgement about MMMU Pro rather than a hole in the method: it correlates
0.96 with MathVista-mini and 0.93 with ZeroBench, the same redundancy these members'
weights are already discounted for. If the group's benchmarks agree that closely,
ranking on one of them is nearly as good as ranking on all of them. But it means the
top of this column rests on a single measurement in a way the others do not. The page
says so with a superscript ¹, such a value carries no rank range, and the
[outside evidence](#the-notes-beside-a-value) in its slip is the only second opinion
on it. The [modality gate](#why-the-evidence-bar-is-nearly-inert-here) is what keeps
unmeasured models out.

Two other properties of the current field:

- **58 ranked, 57 distinct values.** The one tie is not a rounding artifact and
  no weighting can remove it: `devstral-small-2` and `gemma-4-e2b` both score
  44.6 on MMMU Pro and have no other score in the group, so their evidence is
  byte-identical and the index is right to tie them at 12,126.
- **The range is the widest of the five**, 168 to 99,629, because the
  multimodal field in this table runs from 0.8B models to frontier mixtures of
  experts with very little in between.

## Trust Index

The fifth derived column, **Trust**, is the odd one out of the five, and
deliberately so. Coding, Tooling, Knowledge and Vision all rank **capability** —
what a model can do. This one ranks whether the answer can be believed. Same
script (`derive_indexes.py`), same math, notes and coverage
rules as [above](#coding-index), computed over the honesty, grounding and
instruction-compliance benchmarks and written to each model's
`scores.trust_index`. Ranked values cite this section
(`https://github.com/dgrieser/ai-bench#trust-index`) the same way the other four
cite their own.

The axis is two failure modes that have nothing to do with how much a model
knows:

- **Confident fabrication** — what it does when it does *not* know. Answer
  anyway, or say so? (AA-Omniscience Hallucination Rate and Accuracy.)
- **Departing from what it was given** — answering from memory instead of the
  document in front of it, or quietly ignoring the constraint you set. (AA-LCR,
  IFBench.)

The single result that justifies the column: **`deepseek-v4-1-flash` ranks 16th
on [Knowledge](#knowledge-index) and 107th on Trust**, a fall of 91 places. It
is in the top tenth of the table for what it knows and hallucinates on **96.5%**
of what it gets wrong. `deepseek-v4-pro` goes 13th to 62nd at 94.8%,
`gpt-5-6-luna` 17th to 63rd, `gpt-5-6-sol` 3rd to 47th, `deepseek-v4-flash` 22nd
to 51st. No other column in this file says that about a model, because no other
column is measuring it.

**It ranks 148 of 160 models** — second only to Knowledge, because its anchor is
one of the widest columns in the table. Eleven of the twelve blanks are models
Artificial Analysis has never run at all; the twelfth, `agents-a1`, carries
IFBench and nothing else.

### It is the most independent of the five

Still true, but by a much narrower margin than this section used to claim, and
the reason is worth keeping on the page. Against the models it shares with each:

| | full field | top 20 |
| --- | --- | --- |
| vs [Coding](#coding-index) | **0.76** (82 models) | **0.18** |
| vs [Tooling](#tooling-index) | 0.84 (103) | **0.07** |
| vs [Knowledge](#knowledge-index) | 0.89 (148) | 0.25 |
| vs [Vision](#vision-index) | 0.85 (58) | 0.41 |
| vs AA Intelligence Index | 0.86 (148) | 0.16 |
| vs GPQA Diamond | 0.82 (145) | 0.16 |
| vs HLE | 0.78 (142) | 0.20 |

Mean correlation with the other four indexes: **Trust 0.83**, against Coding
0.90, Tooling 0.92, Vision 0.92 and Knowledge 0.93. Trust against Coding, 0.76,
is still the lowest figure any two of these five columns produce. Inside the top
20 the relationship all but disappears — **0.07** against Tooling, 0.16 against
GPQA Diamond, 0.18 against Coding — so among the models a reader would actually
choose between, knowing which is more capable tells you close to nothing about
which will make something up.

Those are the figures from when this section was written. On 2026-12-25, with the
current method, they are 0.79 against Coding (117 models), 0.87 against Tooling,
0.88 against Vision and 0.92 against Knowledge, and inside the top 20 0.41, 0.70,
0.59 and 0.42. So the independence at the top is real but weaker than it looked:
part of it came from pulling every partly measured model back to the middle.

**These figures used to read 0.44 / 0.66 / 0.78 / 0.77, and the drop is mostly
the cost of AA-Omniscience Accuracy landing.** Accuracy is the knowledge half of
the pair, carried at 0.6 of the group's 2.35, so admitting it necessarily pulled
the column toward capability — the exact trade its weight was chosen to make,
argued in its row below, and now paid rather than predicted. Re-running the old
percentile math on today's data gives 0.65 / 0.80 / 0.89 / 0.82, so most of the
move is the new member and the growth of the table; switching to head-to-head
comparisons added between nothing and 0.11 on top,
depending on the sibling. The column still
measures something the other four do not — `deepseek-v4-1-flash` falling 91
places is not a capability ranking — but "no correlation at all" is no longer a
claim this page can make.

What independence remains is one benchmark doing the work. The hallucination
rate is still the most orthogonal column in this file by a wide margin — 0.50
with the Knowledge index, 0.44 with AA Intelligence, 0.36 with Tooling, 0.22
with BrowseComp, 0.15 with Coding — and it is aggregated nowhere else. That is
what the 1.0 weight is buying, and it is why the column keeps most of its value
even with a knowledge-correlated member beside it.

### Why the anchor cannot stand alone

A hallucination rate is `incorrect / (incorrect + partial + not attempted)` — of
everything the model got wrong, the share it got *confidently* wrong. A model
that answers nothing scores zero. Perfectly.

That is not a hypothetical weakness. The current head of that column on its own
is `g9v3-3b` (a 3B model, 11.7) and `lfm2-5-2-6b` (16.0, which scores 5.3 on
AA-LCR); `gemma-3-270m` posts a creditable 30.4 while answering under 1% of the
questions correctly. Ranked on honesty alone, the most trustworthy model in the
table is one that has nothing to say.

**AA-Omniscience Accuracy is the answer to that**, and it is why the member list
is not just the one orthogonal column. It is the other half of the same
6,000-question run — how much the model actually got right, before the Omniscience
Index nets the confident errors off against it. Read together the pair says the
thing the column exists to say: *knows a lot, and admits it when it doesn't.*
Neither half means much alone.

It is weighted at **0.60 rather than parity** on purpose. Accuracy is the
*knowledge* half, and knowledge is what the other four columns already rank —
every point of weight it carries buys resistance to abstention-gaming and costs
independence. Sweeping it across 0.40 / 0.50 / 0.60 / 0.70 / 0.85 showed a
smooth monotone trade with no natural knee, so the choice is a judgement rather
than a discovery: 0.60 is the point where the abstainers are clear of the top 40
and the column still ranks trust rather than knowledge.

> **Accuracy has since landed, and it settled the argument above better than
> expected.** It is now scraped on 148 models, level with the hallucination rate
> itself, so the group runs at its full declared weight of 2.35 and the index
> computes over all four members.
>
> This section used to carry a note predicting the independence figures would
> *tighten* once Accuracy arrived. They did the opposite, and the reason is the
> point of the pairing: Accuracy correlates **+0.02** with the hallucination
> rate — as close to orthogonal as two columns in this file get, and they are
> two halves of the same 6,000-question run. Adding it pulled the anchor's mean
> Spearman against its fellow members *down* from 0.40 to **0.24**, making it
> more independent rather than less. A model's honesty genuinely tells you
> nothing about how much it knows, which is exactly why neither half means much
> alone and why the anchor can carry 1.0.

Contributing benchmarks and why they carry the weight they do (declared group
weight **2.65**):

| Benchmark | Weight | Rationale |
| --- | --- | --- |
| AA-Omniscience v1 Hallucination Rate | — | **Since 2027-01-02, from 0.5:** converted onto v1.1 (next row), which carries the anchor's whole 1.0. What follows is why the rate is the anchor, on either version. **Since 2026-12-28, from 0.6:** split evenly with v1.1. The anchor, and the reason this column exists. It is the **widest member — 148 models across 43 creators — and every one of those 148 values is a first-party Artificial Analysis run**, with no self-reports mixed in; nothing else in this file combines that reach with that provenance. Unsaturated across essentially its whole definable range (11.7–98.2, median 83.3) with a live head, 6.7 points between first and fifth. And it is the least redundant member by a distance: mean Spearman **0.24** against the other three, against 0.45 for Accuracy, 0.61 for IFBench and 0.63 for AA-LCR. `lower_is_better: true` is declared on the column, so `comparisons()` reads it the other way round and a low rate wins the head-to-head. Its one weakness — that it can be gamed by abstaining — is what the accuracy below is for, not a reason to weight it lower. Since 2026-10-30 split across the two Omniscience versions, v1 at 0.6 of the anchor. |
| AA-Omniscience v1.1 Hallucination Rate | 1.0 | **Since 2027-01-02, from 0.5:** takes v1's half, with v1 carried onto it (×0.991, fitted on 53 models). As two members they left 58% of the pairs of a December model and an older one without a shared benchmark: see the [January re-weighting](#the-january-2027-re-weighting). **Since 2026-12-28, from 0.4:** 98 models now, where it had 47. Added 2026-10-30. The same rate on v1.1's 3,000 questions, 47 models so far; the other 0.4 of the anchor. |
| AA-Omniscience v1 Accuracy | — | **Since 2027-01-02, from 0.3:** converted onto v1.1 (next row). **Since 2026-12-28 split evenly with v1.1.** Not a discriminator in its own right so much as the **brake that lets the anchor carry 1.0**, for the reason argued above. Same run, same first-party provenance, and the [candidate audit](docs/benchmark-candidates-2026-08.md) measured its coverage at 91% of the table, level with the hallucination rate. Held well below parity because it is the knowledge half of a knowledge-and-honesty pair, and knowledge is already priced by the [Knowledge index](#knowledge-index) at 1.0 through `aa_omniscience` — the composite of this and the rate. Weighted for what it *prevents*, not what it measures. Since 2026-10-30 split across the two versions, as the anchor is. |
| AA-Omniscience v1.1 Accuracy | 0.6 | **Since 2027-01-02, from 0.3:** takes v1's half, with v1 carried onto it (×1.012). **Since 2026-12-28 split evenly with v1.** Added 2026-10-30. The brake on the v1.1 anchor half, from the same v1.1 run. |
| AA-LCR | 0.45 | What it uniquely tests is the second failure mode and nothing else here covers it: 100 open-answer questions over real 10k–100k-token documents, each needing facts synthesised from scattered parts of the text rather than looked up — grounding in a supplied source rather than recall from weights. 121 models across 36 creators, all Artificial Analysis runs, and genuinely unsaturated (3.0–82.7, median 50.2). **Discounted hard for redundancy, which is the honest reason it is not higher**: 0.94 with the AA Intelligence Index, 0.91 with GPQA Diamond, 0.90 with the Knowledge index, 0.89 with HLE. On coverage and provenance it would earn 0.7–0.8; as measured it ranks general capability nearly as much as it ranks grounding, and importing that at full weight would turn this column into the sibling of the four it is supposed to be independent of. Its head is also the second-flattest here, 4.7 points between first and fifth. |
| IFBench | 0.3 | The second reliability axis, and largely its own: **0.37 against the anchor**. It was the group's most independent pair until Accuracy landed at 0.02 against the same column. It is also the only member here graded without a model in the loop — 58 output constraints held out from the small set models have overfit to, each checked by a **verification function**, so a response either satisfies the constraint or does not and there is no judge to charm. That matters more than usual in a column about trustworthiness. 118 models across 37 creators. Discounted for two things: **the weakest provenance in the group** — 95 Artificial Analysis runs, 12 from evals.report and 9 Hugging Face card self-reports, three harnesses inside one comparison-ranked column — and the flattest head anywhere here, 3.1 points between first and fifth, consistent with AA having retired it from Intelligence Index v4.1 for saturation. It is also carried at 0.20 in the [Tooling index](#tooling-index), where the same score is priced as agent competence rather than as reliability. |
| SimpleQA Verified | 0.3 | **Since 2026-12-28, from 0.4:** on 45 shared models it ranks 0.94 with Omniscience v1.1 accuracy and 0.01 with its hallucination rate. It adds to the brake, not the anchor, and at 0.4 the brake weighed as much as the anchor. Added 2026-10-30. Short factual questions graded correct, incorrect or not attempted, so declining beats guessing wrong — the anchor's logic on a second, independently run question set (Epoch's own harness, 32 models). 0.70 with the index: close enough to be measuring the same thing, far enough to be a second opinion on it. |

### What the Trust index leaves out

- **Arena Agent: Tool Hallucination** (`arena_agent_tool_hallucination`) — a
  member at 0.3 from 2026-10-30 until 2026-11-27. Arena retired the signal in
  its [leaderboard changelog](https://arena.ai/blog/leaderboard-changelog/)
  entry of 2026-11-18 ("frontier models now rarely call tools that don't
  exist"), so fetch_arena.py no longer reads it and the column's values are
  frozen as of that date: no new model gets one, and its own publisher calls
  it saturated.

- **AA-Omniscience Index** (`aa_omniscience_1_0`, `_1_1`) — the obvious candidate, and left
  out precisely because it is too close to the members. It *is* accuracy netted
  against confident error over the same 6,000 questions; with both halves already
  aggregated here, adding the composite would spend a third of the member slots on
  one AA run and re-price the same evidence twice. It is also the 1.0 anchor of the
  [Knowledge index](#knowledge-index), which is the right home for it: the Index
  answers "how much does this model reliably know", where this column answers
  "what does it do when it doesn't". Keeping the halves separate is what lets
  them be weighted 1.0 and 0.6 rather than averaged at birth.
- **BrowseComp** — 43 models and a plausible reading (finding a verifiable answer
  rather than inventing one), but **not one of those 43 values is a first-party
  run**: 32 come from llm-stats.com and 11 from Hugging Face model cards. Weak
  provenance is a discount in the other four indexes; in a column whose entire
  subject is whether a number can be believed, it is disqualifying. Its 0.09
  correlation with the anchor is interesting enough to revisit if OpenAI ever
  publishes a board.
- **AA-Briefcase, GDPval-AA** — professional deliverables judged in part by
  pairwise LLM comparison. What they reward is quality of output, not honesty
  about its limits, and both already carry weight in
  [Tooling](#tooling-index).

### The evidence bar is inert here too

At 18% the bar is 0.423 of the group's 2.35, and it cuts almost nobody across
the settings in the [table above](#why-the-evidence-bar-is-18): Trust ranks the
same 148 models from 0.45 down to 0.18, and gains exactly one more at 0.05 —
`agents-a1`, which carries IFBench alone, 12.8% of the weight. The anchor is
42.6% of the group on its own, every one of the 148 ranked models has that
score, and 11 of the 12 the column leaves out have no score in any member —
`agents-a1` is the twelfth. As with
[Vision](#why-the-evidence-bar-is-nearly-inert-here), what filters this column is the
availability of the underlying run, not the threshold.

## Security Index

The sixth derived column, **Security**, ranks offensive-security capability:
finding the input that crashes a real program, and turning a crash into a
working exploit. Same script (`derive_indexes.py`), same math, notes and
coverage rules as [above](#coding-index), computed over
seven of the twelve [Cybersecurity](#cybersecurity) columns and written to each
model's `scores.security_index`. Ranked values cite this section
(`https://github.com/dgrieser/ai-bench#security-index`).

| Benchmark | Weight | Why there |
| --- | --- | --- |
| ExploitGym (`exploitgym`) | 1.0 | The anchor. 869 tasks across userspace, V8 and the kernel; nobody near the ceiling (33.7 on the board, 42.4 claimed) and an 18.9-point top-five spread. Floor-compressed — most models below the frontier solve almost none — which the members beneath it cover |
| CyberBench v1.1 (`cyberbench_1_1`) | 0.7 | **Since 2027-01-02, from 0.9:** it contradicts ExploitGym (ρ −0.47 over 10 models), and four of the six other members fit the index better without it: see the [January re-weighting](#the-january-2027-re-weighting). Reached by v1 too since 2026-12-28, converted onto its scale (×0.944) for the two models with v1 alone. One of the three members nobody self-reports: Vals runs every model itself on a private set, so its comparisons count in full while the lab-reported values in ExploitGym, SEC-bench Pro and CyberGym count half (`SECOND_HAND_WEIGHT`). Under the anchor because its headline pools a PoC task with a patch task near its ceiling for everyone (82-88%) |
| SEC-bench Pro 260505 (`sec_bench_pro`) | 0.45 | Wide spread, far from its ceiling, on the 183-task snapshot vendors report; but the maintainers' own board is six rows frozen since June, so nearly every value is a lab's claim Since 2026-10-30 sharing the 0.6 with the newer snapshot. |
| SEC-bench Pro 260617 (`sec_bench_pro_260617`) | — | **Since 2027-01-02, from 0.15:** out, two models and so one comparison. Added 2026-10-30. The 344-task snapshot with the Linux kernel, read from the same data file; two tracked models on it against 260505's nine, so a quarter of the board's weight. |
| CWE-Bench-AA (`cwe_bench_aa`) | 0.45 | Artificial Analysis' run of Collinear's CWE-bench: find and patch a vulnerability in a described area of a real codebase. AA runs every model itself, so it counts in full. Half of a pair with DeepsecBench-AA, which it tracks at Spearman 0.85: one defensive find-and-fix signal, weighted 0.85 together rather than twice |
| DeepsecBench-AA (`deepsec_bench_aa`) | 0.4 | AA's run of Vercel's DeepsecBench: find the vulnerabilities in real application code, scored by F2. The other half of the pair, a little under CWE-bench because its F2 spread is narrower (1-48 against 27-69). Together the two clear the bar on their own (0.85 of 3.5), which is what ranks the models only AA measures |
| CyberGym (`cybergym`) | 0.4 | The widest open-weight coverage and the least resolving: Level 1 hands the agent the description, vendor pipelines already reach 0.95-0.99, and model-focused values cluster at 77-95 at the top. Kept for the mid-field it still separates, at a weight that breaks ties rather than sets the order |
| DeepCVE (`deepcve`) | 0.1 | Added 2026-12-04, **provisionally**. Patching real, undisclosed vulnerabilities across ~17 languages: the one defensive patching member that is not C/C++ memory bugs, and one nobody can have trained on; maintainer-run, so it counts in full. Held at 0.1 until the board matures: it is a day old with 15 of our models, each lab's model runs in its own agent while open-weight models run in mini-swe-agent, and any more weight diluted the evidence bar until CyberBench v1 left on 2026-12-28 — at 0.15 five models whose record here is CyberBench v1 or the AA pair alone (`kimi-k2-6`, `mistral-large-4`, `mistral-large-4-medium`, `nvidia-nemotron-3-ultra-550b-a55b`, `reflection-beam`) fall under it; at 0.12 none do. The public-subset column `deepcve_public` is left out |

**ExploitBench is left out**: 41 V8 tasks from one target, an official board
that has not moved since June, a self-reported 100% at the top, and a
third-party repository claiming to hold its answers. It stays a column.

**So are CyberGym-E2E-AA and the AA Cyber Index.** All of AA's cyber runs score
a refusal as a failure, and on CyberGym-E2E refusal decides the result: Claude
Opus 5.5, Fable 5.1, GPT-6 Astra and GPT-6 Sol refuse 98-100% of it, and it
correlates −0.05 with the Coding index across the 20 rows AA covers, against
0.66 and 0.76 for the other two components. In a trial it mostly moved GPT-6
Sol and Luna down for declining. The Cyber Index is a composite of all three,
so it would count the pair twice and bring the refusal effect in with them
(at 0.8 it took `gpt-6-sol` down 22.5k).

**It ranks 13 models** — 7 open-weight, 6 of the closed reference rows — which
makes it the thinnest index here by a wide margin, and every reading of it
should start from that. The six models carrying only a CyberGym score
(`deepseek-v4-pro`, `deepseek-v4-flash`, `deepseek-v4-flash-vision`,
`hy4-preview`, `atria-dawn-preview`, `glm-4-7`) are unranked: CyberGym is 0.4 of
2.9, 13.8% of the index, under the [18% evidence bar](#why-the-evidence-bar-is-18).
That is the bar doing its job — a column that clusters its top at 77-95 is not
enough to place a model on offensive security.

When it was added it read, top to bottom: `gpt-5-6-sol` 86.8k,
`deepseek-v4-1-flash` 73.3k, `mimo-v2-6-flash` 71.0k, `mimo-v2-6-pro` 70.8k,
`gpt-5-6-terra` 70.1k, `gpt-6-astra` 60.7k, `claude-opus-5` 54.7k,
`claude-fable-5-1` 54.3k, `glm-5-3` 42.0k, `gpt-5-6-luna` 39.3k, `glm-5-2`
17.4k, `kimi-k2-5` 7.2k, `minimax-m2-5` 2.2k. Two things in that order are
about the instruments rather than the models:

- **Refusals score as failures.** `gpt-6-astra` tops every lab-reported board
  it is on (42.4 ExploitGym, 85.4 SEC-bench Pro) and sits sixth, because Vals'
  CyberBench has it at 41.1 with **0%** on the PoC half — the signature of a
  model declining the task under Vals' harness, not of one failing it. Being
  Vals' own run, that comparison counts double the lab-reported ones. The
  Claude rows carry the same kind of risk: Anthropic reports its safeguards
  blocking Fable 5 on part of ExploitBench.
- **Almost everything above the fold is a self-report.** Of the 31 values
  behind the ranked field, 6 are Vals' CyberBench runs and 2 the SEC-bench
  maintainers' own; the other 23 are labs' numbers — 16 read off llm-stats, 7
  off cybergym.io, which ranks them but hosts the labs' own submissions.

**This is the least certain of the first six rankings.** Its benchmarks agree with each
other only loosely: with some of a model's scores hidden, the ranking names the
right winner on them 67% of the time, where the capability indexes reach 86–89%. A
rank range here held the real rank in 50% of the tests, against 84% on Coding,
and no benchmark outside the group tracks it closely enough to be [outside
evidence](#the-notes-beside-a-value), so nothing here ever carries the note.

**CyberBench v1 left on 2026-12-28.** v1.1 had come to cover ten of its twelve
models, and each of those counted the benchmark twice. v1 now reaches the index
through `REVISION_FALLBACKS`, which keeps `glm-5-2`'s and `kimi-k2-6`'s evidence,
and the same 49 models stay ranked. The two paragraphs below are the history of
its weight. See the [December re-weighting](#the-december-2026-re-weighting).

**CyberBench v1 joined on 2026-09-28** as a fifth member at 0.65, for its
field rather than its currency: 13 of our models carry a v1 score, and six of
them (`kimi-k3`, `minimax-m3`, `kimi-k2-6`, `glm-5-3-flash`, `inkling-small`,
`inkling`) are measured on nothing else in the group. Ranking those six on one
column is exactly what 0.65 was chosen to allow, and no more — it clears the
bar by 0.3 points. It also lifts `deepseek-v4-flash` and `hy4-preview` over the
bar with their CyberGym score, and it pushes `minimax-m2-5`, whose only member
is SEC-bench Pro (0.6 of 3.55, 16.9%), back under it. The index went from 14
ranked models to 21 (14 open, 7 closed references). The same refusal caveat
applies with more force: v1 has `claude-opus-5` at 0% on the PoC half, which
takes it from 51.1k to 38.5k.

**CWE-Bench-AA and DeepsecBench-AA joined on 2026-10-27**, at 0.45 and 0.4,
with CyberBench v1 raised from 0.65 to 0.85 to keep its single-column models
over the bar the new weight lifts (0.18 of 4.6 is 0.828; at 0.65, `kimi-k2-6`
fell under it). Measured before the columns had filled, by putting AA's live
Cyber Index values into a copy of `llm.json`: the index goes from 33 ranked
models to 40 and loses none. The seven are `kimi-k3-1-pro`,
`deepseek-v4-1-flash-1017`, `mistral-large-4`, `step-5-preview`,
`reflection-beam` and `nvidia-nemotron-3-ultra-550b-a55b`, which no other
member measures, and `grok-4-7`, whose CyberGym score alone was under the bar.
The open-weight top three stay put (`deepseek-v4-1-flash`, `mimo-v2-6-pro`,
`claude-mythos-5-1`); the two new AA-only DeepSeek and Kimi releases enter
fourth and fifth. The largest moves are the refusal artefact being diluted
rather than added to: `gpt-6-astra`, held down by its 0% CyberBench PoC half,
goes from 17.1k to about 45k on CWE-bench and DeepSec, which it does not
refuse. The exception runs the other way: `qwen3-8-27b` falls from 43.4k to
about 30k, since both Qwen3.8 models refuse ~60% of CWE-bench. The pair is
not refusal-free, only refused rarely.

## Gaming Index

The seventh derived column, **Gaming** (since 2027-01-01), ranks models by
how well they make games and 3D assets: voxel builds, interactive three.js
scenes, Blender projects, game-ready meshes and rigs, Godot games. Same script
(`derive_indexes.py`), same math, notes and coverage rules as
[above](#coding-index), written to each model's `scores.gaming_index`. Ranked
values cite this section (`https://github.com/dgrieser/ai-bench#gaming-index`).
The survey behind it, with every board that was looked at, is
[`docs/game-3d-benchmarks-2027-01.md`](docs/game-3d-benchmarks-2027-01.md).

| Benchmark | Weight | Why there |
| --- | --- | --- |
| AA-3D v2 (`aa_3d`) | 1.0 | An agent builds an interactive three.js scene in a GPU sandbox, and a recruited panel compares two scenes blind. Artificial Analysis' own run, 20 tracked models with the newest flagships among them, and a failed task counts as a loss. 860 points from first to last |
| MineBench (`minebench`) | 1.0 | Blind public votes on voxel builds of the same 15 prompts. 31 tracked models over 1,700 points, the widest first-party board here. It lists most GPT models in pro mode only, another configuration, and AA-3D fills that gap |
| Design Arena Game Dev (`design_arena_gamedev`) | 0.5 | The reach, with the 3D board below: 65 and 63 tracked models, twice what anything else covers. The two rank models the same way (Spearman 0.98 on 63 models), so they share one weight of 1.0. Read from OpenRouter's copy, so their comparisons count half (`SECOND_HAND_WEIGHT`) |
| Design Arena 3D (`design_arena_3d`) | 0.5 | See above |
| GameAtlas (`gameatlas`) | 0.7 | The closest to a studio's work: image to mesh, retopology, UVs, rigs, animation and scenes, 91 tasks measured by code with no model as judge. The least like the Design Arena pair (0.58 and 0.65). Under the anchors for its 13 tracked models |
| Design Arena Blender (`design_arena_blender`) | 0.4 | An agent models in Blender over many steps. 19 tracked models, second-hand |
| Design Arena Godot (`design_arena_godot`) | 0.4 | An agent builds a game in Godot. 18 tracked models, second-hand, and the most independent of the one-answer game board (0.64) |
| Hy3DUniverse (`hy3duniverse`) | 0.3 | Single assets, scenes and interactive content in Three.js, Blender and Unreal Engine, the only member with Unreal. 8 tracked models, partly judged by a language model |
| LLM 3D Worlds Arena Blender (`worlds_arena_blender`) | 0.2 | 49 worlds exported as GLB files, blind public votes. One board split by builder, so one weight of 0.4 split in two. 12 tracked models, the newest on about 40 to 110 votes |
| LLM 3D Worlds Arena three.js (`worlds_arena_threejs`) | 0.2 | The same worlds written in three.js. 11 tracked models, and 0.83 with the Blender half |
| BlenderWorld (`blenderworld`) | 0.2 | 223 Blender tasks, but 7 tracked models, one frozen run from October 2026, a language model as judge, and a board that carries its makers' own models |
| GameDevBench (`gamedevbench`) | 0.1 | 333 tasks tested in the Godot engine, but 6 tracked models, a harness that differs by row, and the Coding index's order on all six |

**None of them is saturated.** The best tracked score is 79.9 of 100 on
Hy3DUniverse, 70.6 on GameDevBench, 67.7 on BlenderWorld and 63.9 on GameAtlas.
The vote-based boards have no ceiling, and their first and fifth models are 140
points (AA-3D, Design Arena 3D) to 390 points (Worlds Arena three.js) apart.

**The weights add up to 5.5 on purpose.** AA-3D, MineBench and the Design Arena
pair are each 1.0 of it, 18.2%, so each of the three ranks a model on its own
over [the 18% bar](#why-the-evidence-bar-is-18), and no other single member
does. 24 models are ranked by the Design Arena pair alone, `muse-ember-1-1` and
`amazon-ergo` by AA-3D alone and `gemma-4-31b` by MineBench alone. **A new
member has to take its weight from the others**, or all of them lose their rank;
`test_game_3d_sources.py` pins it.

**It ranks 70 models** (53 open-weight, 17 closed reference rows). When it was
added it read, top to bottom: `gpt-6-3-astra` 98.7k, `claude-opus-5-6` 95.1k,
`gpt-6-2-sol` 95.0k, `claude-sonnet-5-6` 92.7k, `claude-fable-5-2` 90.7k,
`gemini-4-neon` 89.1k. The open-weight top five were `kimi-k3-1-pro` 80.0k,
`inkling-2-small` 76.4k, `deepseek-v4-1-flash-1214` 73.7k, `mistral-5-0-flash`
73.1k and `glm-5-4` 68.7k. Nine models have a score here and no rank, among them
`gpt-6-2-astra` and `minimax-m4`, which are on the newest boards only.

**The order hardly depends on the weights.** Eight sets were tried, equal weights
included. With one benchmark hidden at a time (the two halves of a split board
together), the rest name the better model of a pair 87.4% to 88.1% of the time,
88.1% with these weights.

**It follows the Coding index closely**: Spearman 0.95 on the 59 models that have
both, where Coding and Tooling are at 0.98. Most of this work is writing code, so
that is expected, but it means the column adds detail rather than a new axis. The
Coding index alone orders pairs on these benchmarks 90% right. Where the two part
most: `inkling-2-small` (15th here, 32nd on Coding among those 59),
`step-5-preview` (22nd, 34th), `amazon-ergo` (32nd, 19th) and `hy4` (36th, 25th).

**AA-3D v1 is not read.** v2 replaced it with new tasks, a GPU and losses for
failed tasks, and AA says the two ratings are not comparable. The column is
gated on the version the page states, like AA's other versioned evaluations.

**The Worlds Arena is two columns** because the builder moves a model by up to
about 200 points: `inkling-2-small` is at 872 in three.js and 667 in Blender. An
entry is read once its 95% interval is at most 200 points wide.

**What was left out**, and why, is in the
[survey](docs/game-3d-benchmarks-2027-01.md): CADGenBench ranks harnesses rather
than models, SCADBench has had no new model since February 2026, UnityBench-Mini3D
is one frozen table in which the harness moves a model by up to 26 points, and
VoxelBench does not allow its data to be copied without asking.

## Openness Classification

`_openness.py` gives every model a source lists one of three weight statuses:

- **`open`**: the weights are published
- **`upcoming`**: the weights are announced but not out yet ("coming soon",
  "to be released") -- the release llm.json will want in a few days
- **`closed`**: proprietary / API only

Only `closed` is ever acted on without a person: the mapping updaters record
such a name as `__closed_weights__` instead of asking. An `upcoming` name is
always asked.

### Where the status comes from

Each fetcher that can read one reports it on its rows, as `weights` (the
status) beside the older `open_weights` boolean (`None` for upcoming):

| Source | Signal |
| --- | --- |
| llm-stats.com | `license` ("proprietary" closed, "unknown" no verdict, any licence open) |
| BFCL | `License`, read the same way |
| LMArena | `license`, read the same way |
| DeepSWE (benchlm.ai) | `sourceType` ("Open Weight" / "Proprietary") |
| Toolathlon | model type ("Open-Weights" / "Open-Source" / "Proprietary") |
| Epoch AI | `accessibility` ("Open weights (...)" open, everything else closed) |
| evals.report | the " Open" suffix on a model label |
| SEC-bench | `open_source` |
| OpenRouter | `hugging_face_id` (open), else AA's Openness Index under 15 (closed) |
| Artificial Analysis | `licensing.is_open_weights` (check_new.py) |
| Spheron, Hugging Face cards | open by construction: both read Hugging Face repos |

Every label is also checked for announcement wording first ("coming soon",
"to be released", "planned", "TBA") which reads as `upcoming`. As of
2026-11 no source publishes such a value as a field -- a survey of all thirty
fetchers found none -- so in practice `upcoming` comes from a person (below)
or from the boards disagreeing with Artificial Analysis. The other boards
(SWE-Rebench, Terminal-Bench, OSWorld, MCP Atlas, ...) publish nothing about
weights; Vals publishes it only on per-model pages the fetcher does not read.

The sources that publish a status are pooled into one index keyed by a
normalized name (cached for 12 h under `~/.cache/ai-bench/openness.json`), so
a board that publishes nothing is judged by what the others say about the same
name. Pooling ranks open > upcoming > closed: a name reads closed only while
every source that knows it agrees.

### Overriding

`weights-overrides.json` holds the statuses a person set, and beats every
source. It is matched by the normalized name, so one line covers every board's
spelling. Three ways to write it:

- the admin page: every Queue card for a model name and every new release
  carries a **weights** chip whose select sets the override (a
  `weights-override` record), and the Reference tab lists all of them with a
  field for a name no card shows;
- adding a release AA calls closed as an open model (`"open_weights": true`
  on a model-add) records it as `upcoming`;
- `./_openness.py --set open|upcoming|closed|auto NAME...` locally.

An override to `open` or `upcoming` also takes back a name an earlier run
skipped as `__closed_weights__`: the reviewed-name loaders treat it as
unreviewed, so the next run asks about it -- `--recheck-closed` for one name.
An override to `closed` lets the next run skip a name nothing labels.

`check_new.py` lifts AA's verdict with the same data: a release AA calls closed
that an override or the pooled index reads as `upcoming` (or `open`) is
offered with "add as open" as the suggestion, in the terminal and on the admin
page alike, and the queue says so next to AA's own verdict.

`artificialanalysis.py --open` / `--closed` reads the same distinction off AA's
`licensing.is_open_weights`, falling back to whether the model page links a
weights repo for the free-tier records that carry no licensing block.

## Closed Reference Models

The index tracks open-weight models. It also carries a handful of closed
frontier models, because "how far behind is the open field?" is the question
every number on the page is really answering, and that cannot be read off a
table holding one side of it.

`reference-models.json` is the whole list, and it holds nothing but Artificial
Analysis slugs:

```json
["claude-fable-5-1", "claude-opus-5", "claude-sonnet-5",
 "gpt-5-6-luna", "gpt-5-6-sol", "gpt-5-6-terra", "gpt-6-astra"]
```

A reference model is added exactly the way an open one is — `./add.py --name
<aa-slug>`, with the entry named after the slug, so `update.resolve_aa_slugs()`
finds it by identity and every scraper's mapping file resolves onto it (see
[A hand-added model meets Artificial Analysis](#a-hand-added-model-meets-artificial-analysis)).
Adding the slug to the list does **not** create the entry: `update.py` warns
about a listed slug `llm.json` has no model for.

Four things read the list:

| Where | What it does |
| --- | --- |
| `llm.html` | Hides these rows until the **Closed models** checkbox is ticked — it sits at the right of the filter panel's head band, so it stays visible when the fields are folded away. Ticked, they filter, sort, count and export like any other row, with their names in teal and a padlock in front of them — leading, like the NEW sticker, and on every surface that names a model rather than in the table alone (see [The padlock](#the-padlock)). A model's own page and a comparison always offer them — no toggle there, since comparing against the frontier is what they are for. |
| `llm-cli` | Same default, same reason. `--reference` includes them, marked `°`. |
| `derive_indexes.py` | Nothing, by design: these rows are ranked with every other model. Hiding a row from the table does not take it out of the field the indexes measure against. See below. |
| `_openness.py` | Never lets a source's (correct) "this model is closed" verdict bury a name belonging to one of these models. Every other closed name is still skipped without prompting. |

`params` is optional on a reference row. Most labs publish no size for a
closed model, so `null` is the usual value; when one does — a model card's
total and active counts — enter it as on any other row (`2.8T-A80B`, via
`./edit.py -m <name> --params …`). `vram` stays empty on every reference row:
with no weights there is nothing to host, so a VRAM figure would be invented.
`test_reference.py` holds both rules.

`_reference.py` is the one loader behind all of them, and
`apply_reference_flags()` is what keeps the `reference` flag in `llm.json` in
step with the list — `update.py` and `derive_indexes.py` both call it before
they write.

### The padlock

Two things mark a closed row in `llm.html`: its name is set in teal, and a
padlock stands in front of it. Only the second is load-bearing — a printout, a
colour-blind reader or a forced-colours theme loses the teal — so the lock has
to be on every surface that names a model, and it has to be read *before* the
name rather than found after it. A mark that trails is a beat too late when what
it says is "you cannot run this one", and in an ellipsised cell it is the first
thing to be cut.

Nine renderers name a model, and they now all carry it:

| Surface | Renderer |
| --- | --- |
| A table row | `renderRow` |
| The table's own model filter | `populateFilters` |
| The "what's new" panel | `renderRecentModelName` |
| A model's own page | `renderDetailHead` |
| "A vs B" above a comparison | `renderCompareHead` |
| The comparison chart's legend | `radarLegend` |
| The comparison's details table | `renderCompareSpecs` |
| The comparison's benchmark table | `renderCompareBenchTable` |
| The comparison's model picker | `renderCompareMenuBody` |

Name and lock are composed in exactly one place, `withReferenceLock()`, and
`referenceTag()` — which draws the lock as an inline SVG, so it follows
`currentColor` into both themes and needs no font — is called from nowhere else.
That is what keeps the order from drifting: a renderer is never in a position to
pick a side for the mark. `test_reference_lock.py` pins both halves, and fails on
a tenth surface that names a model without going through the helper.

One thing the lock replaced rather than joined: the comparison's model picker
used to print the word `closed` in the column that shows every other row's
creator. The lock makes that claim now, so the column says for a reference row
what it says everywhere else.

`llm-cli` is unchanged. It has no padlock to move — it marks a reference row
with a trailing `°`, beside the trailing `*` a new model gets, and the two are a
pair.

### Editing the list

The admin page's **Reference** tab (see `_admin/README.md`), or the same two
records from a terminal:

```bash
echo '[{"kind": "reference-add",    "name": "gpt-6-astra"}]'  | ./answer.py --stdin -w
echo '[{"kind": "reference-remove", "name": "gpt-5-6-sol"}]'  | ./answer.py --stdin -w
./rename.py claude-opus-5 claude-opus-5-1 -w   # the same model under a new slug
```

Each record moves `reference-models.json` and `llm.json` together, because the
two halves are one decision:

| | |
| --- | --- |
| `reference-add` | Puts the slug on the list and, when nothing in `llm.json` carries that name yet, runs `add.py` to create the row. AA fills in what it knows; the `url` is the model's AA page, since a closed model has no weights card to link. The slug is checked against AA's own list — a name AA does not publish would collect nothing. |
| `reference-remove` | Takes the slug off and drops the row with it. Deliberately: `llm.json` holds the open-weight models plus exactly this list, so a row left behind would be a closed model with its flag cleared — shown in the table as an open-weight one, exported as one, offered as one to a reader filtering for what they can host. Its scores are scraped and its mapping entries are left in place (they match nothing meanwhile), so adding it back refills them on the next refresh. |
| `model-rename` | Not a third kind — the ordinary rename, which `_rename.py` carries through `llm.json`, this list and every mapping file at once. For the slug that changed rather than the model that did; the scores stay. |

Both write the `reference` flag and recompute the indexes on the spot, so a
**record only** run — which never reaches `update.py` or `derive_indexes.py` —
leaves the table correct rather than off by one refresh.

The list may never be emptied (`_reference.MIN_REFERENCE_MODELS`). `answer.py`
refuses the batch that would, counting adds and removes together so the final
model can still be swapped in one sitting, and the page greys out the last
*Stop carrying it* before it is ever sent.

### Hidden from the table, not from the ranking

The reference rows take part in every index. `derive_indexes.py` ranks them
with everything else, `llm.html` ranks them in its radar percentiles and
`llm-cli` ranks them in its sort composite — in the CLI's case over the whole
file even when the rows themselves are not printed, so the order of the open
models is the same either way and the sort cannot disagree with the Coding
column beside it.

That is what makes an index number mean one thing. A rank answers "among the
models this index holds", and a reader comparing an open model with the
frontier is asking about one field, not two; splitting it would put the best
open model and a closed model above it at the same end of the same column, each
measured against a different set.

The cost is the one every model addition has: a win rate is taken against the
ranked field, so adding a reference model moves the open models' values, and
adding one at the top of the table moves them down. That is the paragraph above
about `null` being a real result, not a new property — it is simply more
visible when the models arriving are frontier ones.

## Artificial Analysis API

`artificialanalysis.py` reads AA's documented V2 endpoints. The legacy
`/api/v2/data/llms/models` route it used to call answers `410 Gone` from
**2026-11-04** ([migration guide](https://artificialanalysis.ai/data-api/migrate-v2-data)),
and nothing in the tree points at `/api/v2/data/` any more.

| | Endpoint |
| --- | --- |
| Pro | `GET /api/v2/language/models` |
| Free | `GET /api/v2/language/models/free` |

Both authenticate with the same `x-api-key` header and the same
`ARTIFICIAL_ANALYSIS_API_KEY`; the free route answers the same shape with fewer
fields on each record. **Pro is read first and a `403` falls back to free**, so
a key without a subscription still fills the columns both tiers carry. That
`403` is itself billed, so the refusal is remembered for 24h rather than
rediscovered on every fetch. Pin a tier with `--tier free` / `--tier pro` (or
`ARTIFICIAL_ANALYSIS_API_TIER`) to skip the probe entirely — a pinned tier is
never second-guessed, and a failure that is not a `403` is reported rather than
quietly downgraded. A rate-limited key is not retried elsewhere: it would spend
its next request for a worse answer. A page that dies at the *transport* layer
is retried once, since a request that got no response was not billed.

The list endpoints **page** at 200 records, so a fetch walks
`?page=1,2,…` until one says `"has_more": false` and hands back a single
payload whose `data` holds the lot. `_admin/api.php` no longer reads AA at
all: the admin page's slug suggestions come from a committed file instead (see
below).

### The request budget, and why the response is cached

Paging turns the request count into something that has to be counted. AA lists
**644 models at 200 a page, so one fetch is four requests** — and an
`update-all` run fetches three times, in three separate processes:
`update_artificialanalysis_mapping.py` and `update.py` each read the slug list,
then `update.py` reads the records. At twelve requests a run and eight
three-hourly crons a day, that is **96–120 requests against a free key's 100 a
day**: the pipeline would start answering `429` by mid-afternoon.

Every one of those three fetches asks for the same list, so **the whole
response is cached on disk** (`~/.cache/artificialanalysis/response.json`) and
a run costs one fetch — **4 requests, 32 a day**, comfortable on either tier.
The window is one hour (`ARTIFICIAL_ANALYSIS_CACHE_TTL`, seconds), well inside
the three-hourly cron, so no cron ever serves another's data; `--no-cache`
forces a fresh read.

On CI the container is new each run, so within-run deduplication — the part
that was over budget — needs no configuration at all. The `update-benchmarks`
workflow additionally restores the cache directory between runs with
`actions/cache`, which buys nothing on the cron path (three hours apart, one
hour of window) but takes a merge- or dispatch-triggered refresh landing
shortly after a cron down to no requests at all. It cannot stale a cron either
way: what was restored only matters if the TTL still accepts it.

Rate limits are **100 requests/24h on free, 500 on Pro**; `--verbose` prints
what each response reports as remaining. The model pages are not part of this
budget — they are unauthenticated page reads, not API calls.

### `_aa/models.json`, and why the admin page no longer proxies

The admin page offers AA's slugs when renaming a hand-added model onto the name
AA publishes it under. It used to read them live through `api.php`, which after
paging cost **four API requests every sitting** — on the interactive path,
where running out is a human waiting on a `429`.

So the list is committed instead. `./artificialanalysis.py --publish-models
_aa/models.json` writes the slug, name, creator and release date of every model
AA lists (~96 KiB), and the page reads it from the repository beside the queue
and `llm.json`. Three things make that safe to commit on every refresh:

- **No timestamp**, and a total, case-insensitive order over the whole record
  — so a run where AA published nothing new is an empty diff, not a rewrite.
  It is the churn rule `pending_prompts.py` already applies to the queue.
  Sorting on the slug alone would not be enough: offset paging can return one
  model twice (four page reads seconds apart, and an insert at AA's end
  between two of them shifts everything after it), and a tie left in API order
  is the one input to this file that is not stable run to run. Duplicate slugs
  are collapsed to one entry.
- **Nothing that moves.** Scores, pricing and performance stay out; `llm.json`
  is where this project publishes those, and they would change every run.
- **A floor.** It refuses to write fewer than 100 models, so a bad answer from
  AA leaves the last good list in place rather than emptying the page's
  suggestions — the failure `pending_prompts.py` names in its own docstring as
  the reason the AA universe was kept out of `pending.json`.

Publishing costs no API request of its own: the refresh has already fetched
that response and it is still inside the cache window. The page reads the file
from `raw.githubusercontent.com`, like the queue — **not** from the Pages site,
which runs Jekyll and would not serve an underscore-prefixed directory.

The V2 contract also renamed a number of fields. Everything downstream — the
table, `update.py`'s `SCORE_MAPPINGS`, and the model pages this script still
scrapes — is keyed on the old names, so the response is translated once on the
way in:

| V2 field | Read as |
| --- | --- |
| `aa_lcr` | `lcr` |
| `tau2_telecom` | `tau2` |
| `gpqa_diamond` | `gpqa` |
| `aa_omniscience_index` | `omniscience` |
| `aa_omniscience_accuracy` | `omniscience_accuracy` |
| `aa_omniscience_non_hallucination_rate` | `omniscience_hallucination_rate`, as the complement — and only where the model page states no rate of its own, so an inferred figure never displaces a reported one |
| `gdpval_aa_elo` / `gdpval_aa_normalized` | `gdpval` / `gdpval_normalized` |
| `artificial_analysis_agentic_index` | `agentic_index` |
| `artificial_analysis_openness_index` | `openness_index` |
| `performance_v3.mean_output_tokens_per_second` / `mean_time_to_first_token_seconds` / `mean_time_to_first_answer_token_seconds` / `time_per_task_seconds` (Pro only) | `output_speed` / `ttft` / `ttfat` / `time_per_task` |

**Speed comes from `performance_v3` alone.** AA's
[deprecation](https://artificialanalysis.ai/data-api/docs#deprecations) turns
every field of the old `performance` block to `null` on 2026-12-10, and the
[v3 methodology](https://artificialanalysis.ai/methodology/performance-benchmarking)
measures something else — end-to-end speed averaged over the 1k/10k/100k and
multi-turn agentic workloads across five days, not the 10k median over 72
hours — so the old block is not read even while it still answers, and its
numbers would not be comparable if it were. v3 publishes means, no
percentiles, and the model pages dropped their `outputSpeedVariance` /
`timeToFirstChunkVariance` spread at the same time, so the table's `Out Speed
p05/p95` and `TTFT p05/p95` columns are now `Out Speed`, `TTFT`, `TTFAT` (time to
first answer token) and `Time/Task`, filled from the API record and never from a
page. This script never sent `prompt_type`, which AA ignores from the same
date.

**The model pages are still read, and still fill the gaps.** Pro carries the
open-weights flag, the context window, the parameter counts, the Hugging Face
url and most of the benchmarks natively — those no longer cost a page fetch —
but AA-Briefcase, IT-Bench SRE, Apex Agents, the Harvey and AutomationBench
rows, the openness breakdown and the creator's own url appear on the pages
only. MMLU-Pro is the other way round: the API is the only place it appears,
and it is gone from the pages entirely. A page value is used where the API sent none; it never overrides one that
arrived.

**The page's own field names drift, and a stale one fails silently.** The page
payload is read by name (`_PAGE_FLOAT_FIELDS`), and a name that matches nothing
is not an error — the field is simply absent from the parsed block, so the
column keeps whatever it last held and nothing in the run says why. That is
what happened to Terminal-Bench: AA renamed `terminalbenchV21` to
`terminalBench21` when it added `terminalBench40` beside it, and from then on
the v2.1 column had only whatever the API sent it, with the page fallback the
free tier runs on feeding it nothing at all. Both live revisions are read under
today's names now, and `test_artificialanalysis_api.py` pins them against the
payload. Terminal-Bench 4.0 is AA's own harness over the 4.0 task set — the same
column [tbench.ai's board](https://www.tbench.ai/leaderboard/terminal-bench/4.0)
publishes, which AA outranks, and the two differ by a few points on every model
they share because they are different harnesses, not different measurements of
one.

Terminal-Bench was not the only one. An audit of every name the parser expects
against five live pages found three more, all of which had been matching
nothing:

| Expected | What the payload has now |
| --- | --- |
| `terminalbenchV21` | `terminalBench21`, with `terminalBench40` beside it |
| `harveyLabCriteriaPass` | `harveyLab` — read as `harvey_lab`, since the name no longer says the number is a criteria-pass rate and nothing on the page does either |
| `agenticIndex` | *gone.* AA replaced the composite with a per-industry `capabilities` block (finance, strategy, legal, healthcare, engineering, economics) that `llm.json` has no column for. The Agentic Index column is API-only now |
| `omniscienceBreakdown` | *flattened.* Its `accuracy` and `hallucinationRate` are `omniscienceAccuracy` and `omniscienceHallucinationRate` on the record itself now |
| `codingIndex` | *gone*, the same way — and nothing read it: the Coding Index column has always taken `artificial_analysis_coding_index` off the API record, and `coding_index` is this file's own derived column, not AA's |

`./artificialanalysis.py --audit-page-fields` is that audit, kept: it reads a
handful of model pages — which cost no API request, so it runs without a key —
and exits non-zero if any name the parser expects is missing from all of them.
It also lists the numbers the pages carry that nothing here reads, which is how
a new evaluation like Terminal-Bench 4.0 announces itself.

**On the free tier the pages carry nearly everything.** Since AA's
September 2026 change to the free tier, its `evaluations` block holds three
composite indices — Intelligence, Coding and Agentic — and nothing else, and its
`performance_v3` block the three headline means only; there is no licensing, parameter,
context-window or Hugging Face field on the record at all. τ²-Bench Telecom
(`tau2`), τ³-Bench Banking (`tauBanking`) and AA-LCR (`lcr`) used to come off the
API record alone, so the cut would have left their columns unfed; they are
read off the page's `currentModel` record now like the rest, and filled 95
empty or stale cells on the first run. MMLU-Pro is the one AA column the pages
do not carry, so on free it keeps its last value (the run marks it blind rather
than dropped, above). A measured free-tier run of `gpt-oss-120b` returns 27
populated benchmarks, 24 of them scraped. That is why the page fetch is retried
and why a page failure is logged under `--verbose` rather than passed over: on
free it is the source, not the fallback.

The page lists comparison models right after the current one, with the same
keys, so the metrics record is read only up to the next record's
`microevalsEnabled`: a field the current model lacks is never read off its
neighbour.

**Where that record starts is anchored, not guessed.** Two page layouts are
live. The older wraps the model in a `"currentModel"` payload. The newer one,
rolled out in October 2026, has no wrapper: the slug first appears in a
`"currentRelease"` summary and a release picker, neither of which carries
metrics, and the model's own record is the one object that opens
`{"id":"<uuid>","slug":"<slug>"`. The parser used to start from the first bare
mention of the slug, which on the new layout ran on into the next record in the
list, on most pages a pinned Step 5 Preview. One refresh on 2026-10-08 wrote that
model's numbers onto eleven others, 154 cells across SciCode, HLE, AA-LCR,
CritPt, GDPval-AA and the rest, before the cells were restored by hand. A page
where neither anchor is found now reads as no record (`page_read: false`, which
`update.py` treats as a failed page rather than as AA withdrawing anything),
never as a neighbour's.

That "failed page" half was not true until the same day. The API record still
credits its own numbers to the model page, which counted the page as read
whether or not it had loaded, so a connection dropped on one page made every
column only the page carries look withdrawn, and `replace_dropped_scores()`
handed those cells to the cards and aggregators below AA (four models, ten
cells, in one validation run). A record with `page_read: false` now marks its
pages failed, like a Hugging Face card read in part, and `test_precedence.py`
pins it.

## Model Size and Context Fields

`params` and `context` come from Artificial Analysis, read by
`artificialanalysis.py` off the Pro API record (`parameters.total`,
`parameters.active`, `context_window_tokens`) and, where that carries neither —
every model on the free tier — off the model page's `currentModel` payload
(`parameters`, `inferenceParametersActiveBillions`, `contextWindowTokens`),
which reports the same counts. They are handled differently on purpose:

- **`context` is refreshed** on every `update.py` run. Sources report raw token counts,
  so `_context.py` snaps them to the advertised size (`262144` → `256k`, `131072` →
  `128k`, `1048576` → `1m`) before comparing.
- **`params` is only filled when missing**, never refreshed. AA reports *measured*
  counts, which sit just off the size a creator advertises (Qwen3-32B measures 32.8B,
  Gemma 4 E2B measures 5.1B/A2.3B). Refreshing would overwrite the advertised names
  the site displays, so a filled value is a starting point for `edit.py`, not a
  maintained one.
- **Hugging Face is the `params` fallback** (`_params.py`), used for models AA has no
  page for. Its API carries only `safetensors.total`, so those models get a total
  ("562B") and the `-A…` active half stays a manual edit.

As with scores, neither field is ever overwritten with `null`.

## License Field

The table's **License** column, the model page's **License** row, the CSV
export and `llm-cli` all read `license` — `{ name, url, source }` — off each
model. `_license.py` holds the rules and `test_license.py` pins them.

Whose reading lands follows the same idea as [source
precedence](#source-precedence) for scores, on a ladder of its own, decided by
the page in `source`:

| Rank | Source | Read from |
| --- | --- | --- |
| 0 | **Artificial Analysis** | The model page's own record: `licenseName` and `licenseUrl`, beside `isOpenWeights`. No API tier carries a licence name (Pro's `licensing` block is only `is_open_weights`), so the page is the one place AA states it, and it costs no API request. AA curates the name ("GLM-5.3 License", "Modified MIT License") and links the text, so it leads. |
| 1 | **The model's own repo** — first-party | The Hugging Face API record of the row's `url`: the card's `license` tag, its `license_name` / `license_link` when the tag is `other`, else the `license:` tag. The link is the card's `license_link`, else the repo's own LICENSE file (LICENSE-MODEL over LICENSE-CODE), else the canonical text of a well-known id. A bare `other` with no file to point at states nothing. |
| 2 | **By hand** | `edit.py --license / --license-url`, `add.py`'s flags, or the admin page's Models tab. Credited to nobody, so it seeds the field until a source states a licence, like a hand-entered score. |

A source replaces a value from its own rung or below, never one from above, and
nothing is ever overwritten with null: a page that stops naming a licence leaves
the last reading. `update.py` writes AA's reading in the AA pass, then
`fill_license_from_repo()` reads the repo only for models whose licence is
missing or came from a repo or by hand — an AA reading could not be replaced, so
asking would cost a request for nothing. Closed reference models are skipped on
every path. `_pending/mappings.json` lists `license` under the route that
supplied it in `contributions`, beside the scores and Spheron's VRAM.

## Vision Field

The table's **Vision** column (next to Params and Context), the model page's
and comparison view's **Vision** row and the CSV export read `vision`
(`true` / `false` / `null`) and `vision_source` off each model: whether the
model takes **images as input** at all. Only input counts. A model that only
generates images, or reads audio but no stills, is a `false`. `_vision.py`
holds the rules, and `test_vision.py` pins them.

The ladder works like the [licence's](#license-field), decided by the page in
`vision_source`:

| Rank | Source | Read from |
| --- | --- | --- |
| pinned | **By hand, pinned** | `edit.py --vision yes\|no --pin`. Stored as `vision_source: "pinned"` and never replaced by a refresh. This is for a source that has it wrong. |
| 0 | **Artificial Analysis** | The model page's `inputModalityImage`, read in the AA pass beside the licence. AA serves each model through the vendor's API and states the modalities that API accepts. |
| 1 | **OpenRouter** | The catalogue's `architecture.input_modalities` (`/api/v1/models`). A model counts as vision-capable when any of its catalogue variants takes an `image`. |
| 2 | **llm-stats** | The leaderboard record's `multimodal` flag. |
| 3 | **The weights repo** | The Hugging Face API record of the row's `url`. `image-text-to-text`, `any-to-any`, `video-text-to-text` and their kin as pipeline tag or tag mean yes. So does an `mmproj` file, which is a GGUF repo's vision projector: such repos are usually tagged `text-generation` even though llama.cpp reads images with them. A plain `text-generation` repo with neither means no. |
| 4 | **By hand** | `edit.py --vision yes\|no` or `add.py --vision`. Credited to nobody, so it only seeds the field until a source answers. `add.py` reads the repo when no flag is given. |

A source replaces a value from its own rung or below, never one from above.
Nothing is overwritten with null. `update.py` writes AA's answer in the AA pass
and then runs `fill_vision()` for the other three; `--skip-vision` skips that
fill. The result does not depend on the order the sources run in.

On the first fill (2026-12-07), 217 of 220 models got an answer: 193 from AA,
5 from OpenRouter, 4 from llm-stats and 15 from the weights repo. Three
remain blank because no source lists them: `atria-dawn-preview`,
`mai-code-2` and `mai-code-2-flash`. The cross-check is worth knowing:

- Where sources disagree, the higher rung is usually right. llm-stats flags
  `glm-4-6`, `glm-4-7` and `grok-2-1212` as multimodal, but they are text-only
  (their vision siblings are separate models).
- Three models carry a vision score with `vision: false`: `glm-4-7-flash` and
  `mimo-v2-5-pro` (AA's own MMMU Pro runs) and `qwen3-8-2-4t-a95b` (Qwen3.8
  Max's MMMU Pro and OSWorld, filed here by the mappings' convention). AA, the
  repo's `*ForCausalLM` architecture and OpenRouter all agree the weights are
  text-only. The flag follows the weights, so these stay `false` unless pinned.

## GPU Fit Filter and Hosting Presets

`gpu.json` is the card catalogue behind `llm.html`'s GPU filter: pick a card, set a
card count, and the page turns that into a total VRAM budget (minus the **Reserve**
share) that shades the VRAM columns and drops models that do not fit.

Leading that panel is a compact preset strip — one chip per mittwald
[Managed Dedicated AI Hosting](https://www.mittwald.de/mstudio/ai-dedicated-hosting)
tier, which is a shortcut into that same filter and nothing more: a chip fills in the
tier's card and card count, and everything downstream behaves exactly as if the fields
had been set by hand. Clicking the armed chip again clears the filter, and editing the
fields unarms it. The strip is a full-width row of the filters grid, so it collapses
with the panel like every other control.

| Tier | Cards | Total VRAM |
|---|---|---|
| **M** | 1 × NVIDIA RTX PRO 6000 Blackwell (Server) | 96 GB |
| **L** | 2 × | 192 GB |
| **XL** | 4 × | 384 GB |

The product name is set in the hosting brand's own headline face and weight
(Proxima Nova Semibold, tracked at `-0.016em`), which `--font-hosting` leads with for
anyone who has that licensed face installed; Figtree 600 — the closest free match on
width and x-height — is what everyone else gets, and `--font-ui` backs both up.

The chips are rendered from `gpu.json`, not from hard-coded totals, so the card's
VRAM there is the single source of truth for the labels. Tiers live in
`HOSTING_PRESETS` in `llm.html` (tier name + card count); the card they point at is
`HOSTING_PRESET_VENDOR`/`HOSTING_PRESET_GPU`. If that card is missing from
`gpu.json`, the strip stays hidden rather than offering a preset it cannot apply.

### When Spheron's VRAM figure is wrong

The `vram` columns the filter reads come from Spheron's GPU recommender, which
`update.py` lets overwrite them on every run. That is usually right, but now and
then the recommender sizes a model wrongly: it reads `mistralai/Mistral-Large-4-1T-A52B`
as a 52B model, taking the active count in the repo name for the total, and asks
113 GB at FP16 for a checkpoint of 1,053,161,553,184 parameters.

`edit.py --vram-fp16/--vram-int8/--vram-int4 --vram-url` writes a figure by hand
and, in the same step, records the Spheron reading it replaces in
`spheron-vram-overrides.json` (`_vram_overrides.py`), with the `--vram-reason`
for it. A refresh skips a quant while Spheron still reports exactly that reading,
so the hand figure and its source stand. Once Spheron reports anything else, the
pin no longer matches: Spheron takes the cell back, the run prints a note, and
the entry can be deleted. The override pins the wrong *value*, not the model, so
it lapses as soon as the bug is fixed. `test_vram_overrides.py` checks both halves,
and fails if a pinned cell is still credited to Spheron.

Mistral Large 4's hand figures, 2297 / 1148 / 574 GB, apply Spheron's own rate
(Mistral Large 3: 1472 GB at FP16 for 675B) to the checkpoint's parameter count,
read from the headers of its 54 safetensors shards.

### Device Presets

A second band sits directly under the tier strip, aimed the other way: hardware
someone already owns rather than a plan they would rent, so "does this model fit on
the thing in front of me" is one click too. The chips behave exactly like the tier
chips — arm, unarm on a hand edit, clear on a second click — and span the range the
question is usually asked across.

| Chip | Sets | Budget |
|---|---|---|
| **Spark** | 1 × NVIDIA GB10 (Project DIGITS) | 128 GB |
| **Mac mini** | M4 Pro, unified memory | 64 GB |
| **New GPU** | 1 × NVIDIA RTX 5090 | 32 GB |
| **Old GPU** | 1 × NVIDIA RTX 3050 (8 GB) | 8 GB |
| **Phone** | flagship handset, free share of its RAM | 4 GB |

Every chip in both bands is one fixed size — 118 × 32 px, the width of the widest
of them (the XL tier) rounded up to an even number — so the two rows read as rows
rather than as eight differently sized pills, and the leading label of each band
takes a fixed column so both rows start on the same line. A name that would outgrow
the box is shortened rather than allowed to stretch it; the full one is in the chip's
tooltip (`title`, where an entry carries one).

Entries live in `DEVICE_PRESETS` in `llm.html` and come in two kinds. One names a
card in `gpu.json` (`vendor` + `gpu` + `cards`) and is rendered from the catalogue's
VRAM like a tier chip, so a card missing there drops that chip instead of offering a
preset it cannot apply. The other carries a flat `vram` figure, for the
unified-memory devices the catalogue has no card for; those take the same path
through the filter as a VRAM figure typed in by hand, which is why they leave the
GPU model empty and the card count disabled. Unified memory is shared with the
OS — **Reserve** is where that share comes off.

## Data Quality Features

- **Model deduplication**: Same model across multiple benchmarks merged under one slug
- **Timestamp tracking**: Score update date stored for cache validation
- **Score precision**: every writer rounds onto the benchmark's grid, so a source
  reporting more digits than the site prints cannot restamp a score's date for an
  invisible change (see [Score Precision](#score-precision))
- **Derived columns**: benchmarks flagged `"derived": true` in `llm.json` are computed
  from other columns, so `add.py`/`edit.py` neither prompt for them nor offer them as
  a mapping target (see [Coding Index](#coding-index))
- **Source attribution**: Each score records its origin benchmark
- **Ignore lists**: Models or mappings can be explicitly ignored (`*-ignored.json` files)
- **Pruning**: Remove invalid or duplicate entries

## Development & Extension

### Adding a New Benchmark Source

1. Create `fetch_<benchmark>.py`:
   - Implement API client or web scraper
   - Output normalized score format
   - Map model names to canonical slugs

2. Create mapping files:
   - `model-name-mapping-<benchmark>-to-artificialanalysis.json`
   - May also need `<benchmark>-benchmark-name-mapping.json`

3. Create `update_<benchmark>_mapping.py`:
   - Fetches fresh model names from benchmark API
   - Updates mapping file

4. Create `_<benchmark>_mapping.py`, the loader the ingest reads the mapping
   through. `test_prompts.py` finds it by glob and drives it, so it has to expose
   the whole contract: `<SOURCE>_MAPPING`, `fetch_*_model_names()`,
   `load_*_to_slug_mapping()` (sentinels filtered out), `load_reviewed_*_names()`,
   `write_*_to_slug_mapping()` (a no-op under `freeze_decisions()`),
   `add_*_mapping()`, `add_*_unmappable()` and, if the source publishes weight
   availability, `add_*_closed_weights()`. Copy `_frontierswe_mapping.py`.
   It also exposes `fetch_*_model_pages()`: each name with the page it was read
   from, which `update_<benchmark>_mapping.py` passes to `prompt_select_or_new(...,
   source_url=...)` so the admin page's card links it. One board is
   `_source_pages.same_page(names, URL)`; several boards need the fetcher's
   `--format pages`, which `_source_pages.emit()` prints from the same rows as
   `--format names` (see `_source_pages.py`). `test_prompts.py` fails on a
   question queued without one.

5. Register in `update.py`:
   - Add fetch command builder
   - Add skip flags
   - Add to orchestration flow

6. Rank the source in `_precedence.py`. Import the module and add
   `<SOURCE>_SOURCE_URL = canonical(fetch_<benchmark>.LEADERBOARD_URL)` to
   `_ranked_prefixes()` at the rung it belongs on. Read the URL off the scraper's
   own constant, never spell it out again, and prefer the most specific page: a
   bare host prefix-matches every other board the site serves.

7. List the pages it reads in `fill_source_urls.build_inventory()`, so the
   leaderboard reaches `benchmarks[].urls` and the Sources panel. An API host with
   a human-facing equivalent goes in `COVERED_BY` instead, which reports it without
   inserting it.

8. Route its reviewer in `propose.ROUTES` — `test_propose.py` fails on an unrouted
   `update_*_mapping.py` — and add the ingest to the `CASES` list in
   `test_source_collisions.py`, which pins that row order cannot change the score.

9. Decide whether the new column joins a derived index. If it does, three places
   have to agree: `derive_indexes.INDEXES`, the `description` of the index entry in
   `llm.json` (it restates the weight list), and the rationale table in this file
   (see [Coding Index](#coding-index) and [Tooling Index](#tooling-index)). Check
   the ranked counts before and after: a new member's weight joins the denominator
   and lifts the [evidence bar](#why-the-evidence-bar-is-18) for every model that
   does not have the new score. Then run `./derive_indexes.py -w` to refit. A
   column that is not a percentage needs its `range` in `llm.json`: that is how the
   index knows not to read it as one.

`update-all` needs no change — it globs `update_*.py`.

### Key Dependencies

- **Python 3.9+**: Core language (the workflows run 3.13)
- **numpy**: the index math in `derive_indexes.py`, and so everything that refreshes
  the indexes after a change: `update.py`, `edit.py`, `prune.py`
- **requests, tabulate, PyYAML, argcomplete, openpyxl, pyarrow**: fetching and
  parsing; `requirements.txt` says which script needs which. Install them all with
  `pip install -r requirements.txt`
- **urllib**: HTTP requests in the scripts that do not use requests
- **argparse**: CLI argument parsing
- **json**: Data serialization
- **datetime**: Timestamp handling
- **pathlib**: File operations

## File Organization

```
ai-bench/
├── llm.json                    # Main unified dataset
├── llm.html                    # Web visualization
│
├── add.py                      # Add new model (interactive CLI)
├── edit.py                     # Edit model metadata and scores
├── push-main                   # How every workflow pushes to main: rebase, push, and again if another push got there first
├── rename.py                   # Rename a model slug, everywhere it is written
├── _rename.py                  # The file list and the rewrite behind rename.py
├── update.py                   # Master orchestrator (fetch all)
├── prune.py                    # Remove invalid entries
│
├── fetch_*.py                  # Benchmark data fetchers (26 files)
├── update_*_mapping.py         # Mapping sync scripts (39 files)
├── _*_mapping.py               # Mapping application modules (39 files)
│
├── derive_indexes.py           # Derived index columns: Elo with lead size, rank ranges, outside evidence (see above)
│
├── _scores.py                  # Score rounding grid, timestamps, derived-column helper
├── _effort.py                  # Reasoning effort per row, and keeping the highest-effort run (SWE-sweep, ProgramBench, GameDevBench)
├── _revisions.py               # Benchmark revisions: labels, order, and the column each feeds
├── _selector.py                # Type-to-search prompt: drawing + Tab completion
├── _openness.py                # Model openness classification
├── _reference.py               # The closed reference models: the list, the flag, the split
├── reference-models.json       # AA slugs of the closed models carried for reference
├── _params.py                  # params field: AA counts, HF fallback (see below)
├── _context.py                 # context field: token counts → advertised sizes
├── check_new.py                # Detect new/dismissed models
├── _new_models.py              # New-model decisions: add vs. ignore (see below)
├── fill_source_urls.py         # Utility for URLs
├── fill_missing_source_urls.py  # Interactive backfill of missing dates/source URLs
├── sync_score_dates.py         # Timestamp synchronization
├── make_favicons.py            # Render the icon set from the logo (see below)
│
├── model-name-mapping-*.json   # Benchmark → canonical slug mappings
├── answer.py                   # Apply queued answers directly (no PR)
├── _answers.py                 # Validation and writing behind answer.py
├── _admin/                     # The admin page and its dispatch endpoint
│                               #   (leading _, so Jekyll never publishes it)
├── _pending/pending.json       # The queue as data, for answer.py and the page
├── check_new-decisions.json    # Open add/ignore questions for the proposal PR
├── check_new-dismissed.json    # AA slugs never to offer again
├── huggingface-benchmark-name-mapping.json
├── huggingface-model-column-mapping.json   # repo -> the heading its card uses
├── llmstats-benchmark-name-mapping.json
├── gpu.json                    # GPU configuration reference
├── spheron-vram-overrides.json # Spheron VRAM readings ruled out by a hand figure
├── _vram_overrides.py          # Reading and writing it (edit.py --vram-*, update.py)
├── model-names-*.txt           # Cached model name lists
│
├── icons/mittwald.svg             # mittwald wordmark (source of truth; inlined into llm.html)
├── icons/openbenchindex_logo.svg  # Master logo (hand-edited source of truth)
├── icons/openbenchindex_mark.svg  # Generated: logo minus the "INDEX" wordmark
├── favicon.ico / favicon_*.png    # Generated icon set
│
└── index.html / site.webmanifest  # Web assets
```

### Logo and Favicons

`icons/openbenchindex_logo.svg` is the only file to edit by hand. Three shapes
are rendered from it:

| Shape | What it is | Where it lands |
|---|---|---|
| **full** | the master as-is: dark tile, monogram, `INDEX` wordmark | `favicon_120/152/180/192/512.png`, `icons/openbenchindex_logo.png` |
| **mark** | tile cropped square around the monogram, wordmark dropped | `icons/openbenchindex_mark.svg`, `favicon_16/32/48.png`, `favicon.ico`, and base64 `<link>`s in `_admin/index.html` between its `brand-icons` markers |
| **flat** | monogram only — no tile, no shadow, B painted in `currentColor` | injected into `llm.html` between its `brand-mark` markers |

```bash
python3 -m pip install cairosvg pillow   # build-only, not in requirements.txt
./make_favicons.py                       # rewrite whatever is stale
./make_favicons.py --check               # exit 1 if a file is out of date
```

Why three: the wordmark is unreadable much below 120px, so small icons take the
crop. And the page header needs the monogram to sit directly on the page in the
current text colour — an `<img>` cannot follow the theme toggle, so that variant
is inlined into the HTML instead of linked. The admin page carries its two tab
icons inlined too, for a different reason: `_admin/.htaccess` serves nothing in
that directory but `index.html` and `api.php`, and it is deployed to a host with
no copy of the icon set, so a linked `favicon_32.png` would 404. The crops are
measured off a render rather than hand-typed, so moving the artwork does not
leave a stale bounding box behind.

## Example Usage Patterns

### Get all scores for a model:
```bash
python3 -c "
import json
from pathlib import Path
doc = json.loads(Path('llm.json').read_text())
models = {m['slug']: m for m in doc['models']}
print(json.dumps(models['gpt-4']['scores'], indent=2))
"
```

### Find models by openness:
```bash
python3 -c "
from _openness import status_index
index = status_index()
print('Upcoming:', [k for k, v in index.items() if v == 'upcoming'])
"
```

### Export scores for analysis:
```bash
python3 -c "
import json, csv
from pathlib import Path
doc = json.loads(Path('llm.json').read_text())
rows = []
for m in doc['models']:
    for source, score_data in m['scores'].items():
        rows.append({
            'model': m['slug'],
            'source': source,
            'score': score_data.get('score'),
            'date': score_data.get('date')
        })
json.dump(rows, open('export.json','w'), indent=2)
"
```

## Performance Characteristics

- **Index size**: ~2,300 nodes, ~6,100 edges (code graph)
- **Data size**: llm.json ~1.9MB at 164 models, and it is read and rewritten
  whole by every writer
- **Update time**: `update-all` takes about 3 minutes on a GitHub-hosted
  runner, most of it waiting on the boards; the workflow around it adds
  roughly 30 seconds of checkout, dependency install and tests
- **Memory**: Minimal (loads entire llm.json into memory)

### Where a refresh's time goes

Every step of a refresh is timed, so a run that got slower says so itself
rather than leaving the reader to subtract log timestamps:

- `update-all` times each step it runs and prints a longest-first table at
  the end, under `step timings`.
- `update.py` times each fetcher subprocess *and* each in-process phase --
  the per-source update passes, the index refresh, the history sync, the
  write -- so its parts add up to its whole.
- `derive_indexes.py` times each of the seven indexes separately, both when
  run as a script and when update.py refreshes the columns in memory.
- `_llmstats_mapping` and `_huggingface_mapping` time their scrapes, and
  `_openness` times its three sources when it rebuilds.

All of it goes to stderr, which Python keeps line-buffered whether or not it
is a terminal, so the timings arrive as each step finishes rather than at
exit.

A cron run measured at 439 seconds, and where it went afterwards:

| Step | Was | Now | What changed |
| --- | ---: | ---: | --- |
| `update.py` | 254.4s | ~213s | the second index fit is update.py's only one |
| `update_llmstats_mapping.py` | 65.3s | ~1s | benchmark labels no longer resolve tool modes |
| `derive_indexes.py` | 41.0s | ~0.1s | reports the stored ranking instead of refitting it |
| `update_huggingface_mapping.py` | 37.9s | ~0.1s | the model-card crawl is shared with the fetcher |
| `check_new.py` | 13.5s | 13.5s | |
| the other 20 `update_*_mapping.py` | 22.0s | 22.0s | |

Inside update.py's time, about 212 seconds are fetcher subprocesses -- the AA
score fetch alone is 54s, llm-stats 59s, Spheron 48s, Hugging Face 39s -- and
about 41 are the in-memory index refresh. Every `update_*_scores` pass is
0.0s: the matching is free, and this is a network and CPU problem only.

#### What the refresh no longer does twice

Three shortcuts, each one allowed to exist only because it gives the same
answer as the work it skips. `test_refresh_cost.py` is what holds them to
that, in the daily full test run.

- **The ranking is fitted once, not twice.** `update.py -w` refreshes every
  derived index in memory before it writes -- it has to, since a score it just
  moved re-ranks the whole field -- so by the time `update-all` reaches
  `derive_indexes.py` the columns in llm.json are already that run's. It now
  runs `--report-only`, which prints the identical tables from the stored
  values and computes nothing. `./derive_indexes.py -w` is still the repair
  path for a file edited by hand, and `--report-only` still warns if a model
  carries no index at all.
- **Listing llm-stats' benchmark labels costs one request.** The mapping
  updater asks which names need reviewing; it used to ask `get_scores()`,
  which re-reads HLE per model to hold the no-tools columns to no-tools runs
  -- 63 seconds of a 65-second step to list two dozen strings.
  `benchmark_labels()` derives the same set from the flat leaderboard alone.
  Verified against the live source: the two lists are identical, 0.9s against
  80s.
- **The Hugging Face model cards are walked once.** The mapping updater wants
  the labels and update.py's fetcher wants the scores, and both walked all
  ~150 cards, in separate processes minutes apart. The crawl is now cached
  (see below), so the second reader gets the first one's result: 57s to 0.1s,
  byte-identical.
- **The Vals boards are read once.** Same shape, one page per board:
  `update_vals_mapping.py` wants the model paths and update.py's fetcher wants
  the scores, so eleven boards were fetched twice a run. The parsed board is
  now cached under the same rules, keyed on the board URL *and* the task read
  from it, so an edit to `fetch_vals.TASKS` cannot be answered from a crawl of
  the old one: 3.9s to 0.1s, and eleven requests saved a run.

#### The response cache

`_cache.py` holds a small TTL'd cache under `~/.cache/ai-bench`, on the same
terms artificialanalysis.py's has used for AA (see "The request budget"):

- The TTL decides freshness, not the caller. It is one hour against a
  three-hourly cron, so a *scheduled* refresh always re-reads every source;
  only the second read inside one run, and a merge- or dispatch-triggered run
  landing inside the window, are served from here.
- A key names what was asked for -- for the Hugging Face crawl, the set of
  models being walked -- so a model added to llm.json misses rather than being
  answered from a crawl that never saw it.
- Every failure is a miss. A corrupt file, an unwritable directory and a full
  disk all end as "fetch it again", and a crawl that came back short is not
  stored at all.

`AI_BENCH_LLMSTATS_CACHE_TTL`, `AI_BENCH_HF_CACHE_TTL` and
`AI_BENCH_VALS_CACHE_TTL` override the TTL per source; `0` turns that cache off.
The workflow already carries the directory between runs, under the
`responses-` cache step.

#### What runs side by side

Measured on a cron run of 173 seconds (plus 85 of pre-flight tests), each
change below gives byte-identical output to the work it replaced:

- **No test suites before the refresh.** `full-tests.yml` runs every suite
  daily; the refresh ran twenty of them first, every three hours, against code
  that had not changed since they last passed. What guards the data now is
  `check_data.py`, run on llm.json right before each commit: it parses, has
  not lost models or scores en masse against HEAD, and its history and sources
  are intact -- 0.3s. `test_answers.py` still runs, only on a run carrying
  answers, because it tests the validator in front of outside input.
- **The mapping updaters run side by side in every unattended run,** as the
  quick run already did (`run_parallel`, `AI_BENCH_JOBS` at a time), slowest
  first. 76s in sequence; about the slowest one now. At a terminal they still
  run in turn, since they prompt.
- **The Hugging Face cards are read 8 at a time** (`AI_BENCH_HF_WORKERS`):
  49s to 7s, in the same order, so the cached payload is the same.
- **AA's model pages are read 6 at a time** (`AI_BENCH_AA_PAGE_WORKERS`),
  prefetched with exactly the arguments the sequential first lookup used:
  40 pages, 19.7s to 5.6s.
- **The seven indexes run in worker processes** (`AI_BENCH_INDEX_JOBS`, default
  one per physical core): same function, same inputs, so bit-identical. The
  slowest is submitted first, by each index's last measured time (kept in
  `~/.cache/ai-bench/index-fit-seconds.json`). The matrices are numpy's since
  2026-12-25, so a fit takes hundredths of a second where the pure-Python one took
  up to 13s, and the time now goes into the 200 refits behind the rank ranges:
  about 6s for all six together, on 4 CPUs. Each worker keeps numpy to one thread,
  since the workers already fill the machine. Any failure to start the pool falls
  back to running in turn.
- **The openness index reads its three sources at once,** merged under the
  same all-must-say-closed rule, which does not depend on order.
- **One cache step instead of two** for `~/.cache/artificialanalysis` and
  `~/.cache/ai-bench`.
- **`check_new.py` reads AA once, not twice.** It used to run
  `artificialanalysis.py --open` and then `--closed`, and on the free tier each
  run decides open or closed by reading every recent model's page, one at a
  time. One `--tag-weights` run now returns both, split back into the same two
  lists (`check_new.split_tagged`), with those pages prefetched side by side.
- **The openness index is read while `check_new.py` runs,** in the
  background, and waited for before the updaters fan out. It reads three
  boards and nothing `check_new.py` writes.

#### Still on the table

- **The openness index reads llm-stats the expensive way.** `_pool_llmstats`
  calls `get_scores()`, which resolves every model's tool mode, to read one
  licence field per record. Only on a cache miss (12h TTL), so twice a day at
  most. `resolve_hle=False` would make it near-free, but it also changes which
  records survive -- a model whose only score is a rejected HLE run drops out
  -- and that changes which names the pooled index can call closed. Worth
  doing deliberately, not as a performance change.

## Notes

- **Few dependencies**: `requirements.txt` lists the third-party packages and which script needs each; the rest is Python stdlib
- **Stateless design**: All state stored in JSON files and mapping files
- **Idempotent operations**: Safe to re-run update scripts
- **Lenient parsing**: Handles missing fields, malformed data gracefully

---

## Live Demo

See https://dgrieser.github.io/ai-bench/ for OpenBench Index, aggregated benchmarks of open-weight LLMs.
