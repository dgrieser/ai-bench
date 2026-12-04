# Score-gap and fetcher audit, December 2026

Run on 2026-12-04 over the models added since the October audit. Same three
questions: which published scores `llm.json` was missing, which a fetcher could
have collected, and whether every fetcher still collects what its source
offers. Each source cited below was read on that date.

## The first findings: three sources silently broken

| Source | What broke | Effect | Fix | Test that now catches it |
| --- | --- | --- | --- | --- |
| FrontierCode | Cognition took the shared 1.x `data.json` down (404) | `fetch_frontiercode.py` exited non-zero, so the whole source was skipped every refresh | a 404 on the shared file is tolerated, and the per-revision files are still read; any other failure still raises | `test_frontiercode.TestSplitFiles` (offline), `test_live_sources` (live) |
| llm-stats | a truncated response (`http.client.IncompleteRead`) escaped the `URLError` handler | one bad board or detail page killed the whole llm-stats fetch | `http.client.HTTPException` is caught in `board_entries` and `_benchmark_entries`: that board is empty and a warning is printed | `test_llmstats_boards` (offline), `test_live_sources` (live) |
| Vals | Gemini 4 Neon is served as `google/cobalt-c-high-1p00`, which had been parked as `__unmappable__` | all four of its Vals scores dropped (TB 4 61.62, TB-Science 68.57, VCB 1.1 93.70, VCB 1.1.1 80.23) | mapped; so is `ant/ling-3.0-flash-af-rc3` (Ling-3.0-flash-Fin) | `test_live_sources.TestLiveVals`: the page's table names each row, so a JSON key scored exactly like a row it never names is a codename |

The three-hourly refresh had logged the first two as fetcher warnings. Those
read like weather, and no test went red. `test_live_sources.py` now runs every
fetcher that `update.py` drives, taken from its `*_SCRIPT` constants. It runs
each one end to end against the live page, with the cache bypassed, and fails
when a fetcher:

- exits non-zero;
- prints no rows;
- or reports a 404, "fetch failed", "could not read" or a traceback on stderr.

It also checks that every llm-stats board id still answers. The nightly
`full-tests.yml` sets `AI_BENCH_LIVE_TESTS=1` to run it.

A fourth gap was a misfiled revision. Two cards' structured results named
SWE-bench Pro v1 for what their prose calls the v2 figure: Flint 91.5 and
DaisyRose 94.7. `test_revision_twins.py` now fails when one source page fills
two revision columns of the same benchmark with the same value. It has two
explained exceptions, which are arithmetic coincidences.

## New mappings, so `update.py` collects them from now on

| Where | What |
| --- | --- |
| llm-stats boards | `deepswe-1.1` → deepswe_1_1. `livecodebench-v6` → livecodebench (drops with-tools and pass@k>1). `osworld-verified` → osworld_verified (drops OSWorld 2 rows) |
| llm-stats filters | the multilingual/multimodal boards drop OpenCode runs as well as OpenHands. `SCORE_EXCLUSIONS` adds longcat-2.5 BrowseComp (Discard-All, card footnote 4) |
| model names | Epoch `GLM-5.4`. OpenRouter and llm-stats `qwen4-35b-a3b`. Vals codenames above. Unmappable: Particle-1 (closed, API-only), Ember-1, Grok Code Fast 1, Seed 2.1 Turbo |
| HF column headings | Nemotron 3.5 Super VL heads its column "Nemotron 3.5 SuperGA BF16", which no naming rule reaches, so its 36-row table went unread. The heading is now in `huggingface-model-column-mapping.json`, and the card's labels are answered (tau2-bench ×3, CharXiv reasoning, HLE text-only; offline and AA-internal rows unmappable) |
| HF labels | "OSWorld V2.1" → osworld_2_0_vendor (vendor run). "Tau3-Bench", "GDPval-AA 1.0 Weighted score", "ITBench", and the pi and OpenCode TB 2.1 rows are unmappable |

### What the next refresh changes on its own

A dry run of `update.py --skip-aa` adds the following:

- **deepswe_1_1:** grok-4-7 71, longcat-2-5 64.6, claude-fable-5-2 74.3,
  qwen4-max 75.7, hy4-flash 64.6, qwen4-35b-a3b 61.8.
- **nemotron-3-5-super-vl:** livecodebench 88.2, osworld_verified 51.1.
- **muse-spark-open:** osworld_verified 80.4.
- **qwen4-35b-a3b:** gpqa 86.9, nl2repo 51.7, apex_agents_1_1 59.
- **glm-5-4:** gpqa 90.5, FrontierMath tiers 1-3 67.4, tier 4 41.5,
  simpleqa_verified 37 (all from Epoch).
- **flint-v1-1:** swe_bench_verified 76.6, terminal_bench_2_1 64.5.

It also **replaces ten deepswe_1_1 values** credited to AA's coding-agents
page with the labs' own numbers from llm-stats. AA's Coding Agent Index v2.1
dropped DeepSWE, so those cells now count as no longer reported, and the drop
rule (#226) hands them to the next source. Examples:

- claude-opus-5-5: 68.4 → 74.2
- muse-wonder: 75.8 → 78.8
- reflection-beam: 39.8 → 43.3
- gemini-4-argon: 78.8 → 77.9

That follows the rules as written, though it swaps an independent harness for
self-reports. It was approved on 2026-12-04 and applied with the refresh below.

## Hand entries

| Model | Column | Value | Source |
| --- | --- | --- | --- |
| flint-v1-1 | swe_bench_pro_2_0 | 91.5 | HF card prose and chart ("SWE-bench Pro v2") |
| inkling-2-small | deepswe_1_1 / swe_bench_multilingual / charxiv_reasoning / hmmt_feb_2026 | 72.1 / 81.2 / 85.6 / 95.8 | thinkingmachines.ai model card |
| hy4-flash | programbench_almost | 16.0 | HF card |
| longcat-2-5 | agents_last_exam_1_1 | 38.5 | HF card (the model has no `url`, so no fetcher reads it) |
| muse-wonder | programbench_almost | 50.0 | research.meta.ai/blog/muse-wonder |
| reflection-beam | swe_bench_pro_hard_2_0 | 76.5 | arXiv 2611.26358 |
| minicpm5-15b-a2-5b | livecodebench / gpqa_diamond / mmlu_pro / aime_2025 / aime_2026 / hmmt_feb_2026 / swe_bench_verified / bfcl_v4 / nl2repo | 82.1 / 84.4 / 83.5 / 97.3 / 95.8 / 90.0 / 68.4 / 65.1 / 27.3 | card table images |
| ling-3-2-air | scicode / nl2repo / swe_bench_pro | 51.8 / 45.66 / 58.28 | card table image |
| ling-3-1-flash-1019 | swe_bench_pro | 67.17 | card table image |
| nemotron-3-5-super-vl | tau2_bench_retail / airline / telecom / charxiv_reasoning | 69.24 / 76.5 / 73.19 / 80.82 | card table (now also fetched; see above) |
| kimi-k3-1-pro | osworld_2_0_vendor | 79.6 | moved from osworld_2_1 (vendor run, not the official board) |
| lfm3-1-7b | claw_eval | 68.64 | card average, replacing the pass^3 row |

## Values that were wrong, and cleared

Each one is also excluded at its source, so it does not come back:

| Cells | Problem |
| --- | --- |
| amazon-ergo gdpval_aa, nemotron-labs-dory-1-0 gdpval_aa | vendor estimates, not AA runs |
| xing-4-0-29b-a4b, nanbeige4-3-33b tau3_bench_banking; motif-3 itbench_aa | AA-only columns, vendor numbers |
| daisyrose-27b ifbench | "prompt-level loose" accuracy |
| daisyrose-27b terminal_bench_4_1 | mini-swe-agent with summarization |
| mai-code-2, mai-code-2-flash, inkling-2-mini (pi), lfm3-1-7b (OpenCode) terminal_bench_2_1 | not Terminus-2 |
| inkling-2-mini hle_diamond | the vendor's own run; Scale's board has no row for it |
| nanbeige4-3-33b claw_eval | pass^3 on a 157-task subset |
| lfm3-1-7b swe_bench_multilingual | OpenCode run |
| kimi-k3-1-pro osworld_2_1 | vendor number on the official-board column (moved to osworld_2_0_vendor) |
| longcat-2-5 browsecomp | Discard-All context management (card footnote 4) |

## Flagged, not changed

- **The "DeepSWE pass@1" label** maps to deepswe_1_1 without naming a revision:
  amazon-ergo 74.2, nanbeige 65.5.
- **Gemini Neon/Carbon/Hydrogen ALE** values are the rubric Score, not the Pass
  Rate.
- **Terminal-Bench 2.1 harnesses:**
  - nex-n2-6 84.1 and glm-5-3-flash 84.3 are probably Claude Code runs.
  - reflection-beam 80.1's harness is unverified.
  - nemotron-3-5-super-vl 60.7 names no harness.
- **Compaction vs context management:** Kimi K3.1 Pro and inkling-2-mini
  BrowseComp use compaction. `fetch_llmstats` comments say compaction is not
  context management, but the Kimi card exclusion treats it as such. The two
  rules disagree.
- **nemotron-3-5-super-vl gdpval_aa (card "GDPval-AA v2" 1211)** may be an
  internal estimate, like Dory's. AA's own run outranks it.
- **Dory** mixes loop settings across rows. **longcat swe_atlas_qna_1_0 58.3**
  names no revision.
- **Medium confidence, not added:**
  - Ling-3.2-air: hle 31.42, charxiv 84.50, mmmu_pro 79.02.
  - reflection-beam livecodebench 88.3: v6 is only implied.
  - xing claw_eval.
  - minimax-m4 Vals SWE-bench Multimodal: the 480-task split.
  - inkling-2-mini critpt_2_0 31.4.
  - qwen4-max HLE 51.7: the tool mode is not stated.
- **Particle-1** is closed and API-only. Its scores appear only on aggregators
  (llmreference.com, ai-tldr.dev), which give no primary source.

## Could the other sources be fetched?

| Source | What it would add | Verdict |
| --- | --- | --- |
| HF cards whose results are images or inline SVG (MiniCPM5, Ling 3.x, Hy4, Qwen4) | most of this audit's hand entries | No reliable route. OCR of comparison tables gets columns wrong, and a wrong column is worse than no score. Keep these as hand entries |
| HF cards with a column heading no rule reaches | whole tables, silently | Done; see the follow-up below |
| Vendor model-card pages (thinkingmachines.ai, research.meta.ai, x.ai, microsoft.ai PDFs) | a handful of scores per launch | No. One-off layouts, and llm-stats already relays most launch tables within days; it is read |
| llm-stats boards still unread: `agents-last-exam`, `deepswe` (parent), `claw-eval`, `mcp-atlas` | ALE, DeepSWE, Claw-Eval, MCP-Atlas | No, as they stand. ALE mixes tiers (CLI/Claw). The parent DeepSWE board mixes revisions (1.1 is now read separately). Claw-Eval mixes pass^3 and averages. MCP-Atlas is not tracked |
| Models with `url` = null whose HF card exists (e.g. longcat-2-5) | card scores via the HF fetcher | Done; see the follow-up below |
| Aggregators (llmreference.com, ai-tldr.dev, benchlm.ai) | closed models' launch numbers | No: no primary source per number, and variants are mislabelled |

## Follow-up: card urls and unread card tables

**Card urls.** Four of the six models without a `url` have a Hugging Face repo:

- ling-3-1-flash-1019
- longcat-2-5
- inkling-2-small
- hy4-flash

Those four now point at their repos. glm-5-4 and minimax-m4 have no official
repo yet, so they stay without one. Each card was previewed before it was
linked, and the wrong variants were excluded first:

- **LongCat-2.5:** TB 2.1, TB 4.0 and ProgramBench were Claude Code runs
  (footnote 1). BrowseComp used Discard-All (footnote 4). SWE Atlas names no
  revision.
- **Inkling-2-Small:** the structured "SWE-bench_Pro" 97.7 is the V2 figure.
- **Hy4-flash:** MMLU-Pro and MMMU-Pro come from the *base* model's few-shot
  table.

**Unread card tables.** A scan of every tracked card found five whose score
table yielded no rows:

| Card | Cause | Fix |
| --- | --- | --- |
| Nemotron 3.5 Super VL | heading "Nemotron 3.5 SuperGA BF16" | heading mapped |
| Nemotron 3.5 Bolt 24GB | heading "... 74B-A9B-24GB (IQ2)": the repo is the IQ2 checkpoint | heading mapped |
| Gemma 4 12B | heading "Gemma 4 12B Unified": the card's own name for it | heading mapped |
| Reflection Beam | heading "Beam (BF16)": the main repo is BF16; FP8 and NVFP4 are separate repos | heading mapped |
| Inkling | blank-headed category column read as the labels | `_find_label_column` now steps past a category column that is blank on every valued row; a re-parse of all cards changed only Inkling |

Three cards stay unread on purpose, each recorded with its reason in
`test_live_sources.UNREAD_CARDS`:

- Command A+: its only table is quantization throughput.
- Kolibri: its tables are training-data mixes.
- Qwen3.8-2.4T: its table's column is the hosted Qwen3.8-Max.

The nightly live run now fails when a tracked card has a score table and none
of it is read (`TestLiveCards`).

Most of these cards confirm values already stored. The new ones are:

- nemotron-3-5-bolt terminal_bench_2_1 50.98. The card names no harness;
  flagged, like Super VL's.
- reflection-beam swe_bench_pro 66.1 ("SWE Bench Pro v1", no split named).

The refresh (`update.py --skip-aa -w`) wrote all of the above, with the
DeepSWE handover. Its dry run caught one value coming back: lfm3-1-7b
swe_bench_multilingual 23, the OpenCode run cleared earlier. It returned
through the card's structured row and its "SWE-bench Multilingual (OpenCode)"
label. Both are now excluded. The column's excludes now name OpenCode
alongside OpenHands, matching the llm-stats filter.
