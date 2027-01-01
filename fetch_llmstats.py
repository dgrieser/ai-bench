#!/usr/bin/env python3
"""Fetch benchmark scores from the llm-stats.com Open LLM Leaderboard.

The leaderboard page is backed by the zeroeval API. A single endpoint returns
every model as a flat record with one column per benchmark (keys ending in
``_score``, values on a 0-1 scale). The source benchmark label is that key with
the ``_score`` suffix stripped (e.g. ``gpqa_score`` -> ``gpqa``).

Records also carry a ``license`` ("proprietary" or an open licence name), which
is reported as ``open_weights`` so closed models can be recognised without a
lookup elsewhere.

**HLE is the one column the flat endpoint cannot be read off directly.**
``hle_score`` is a single field over a mixed population: llm-stats republishes
whatever headline each lab printed, and the per-model endpoint's
``analysis_method`` string splits the 104 models carrying one into roughly 38
run *with* tools, 29 *without*, and 37 that never say. Our ``hle`` column is the
no-tools column (Artificial Analysis' text-only, no-tools run supplies 93% of
it), and tools are worth a median +11.5 points on this benchmark -- so taking
the flat field would blend two measurements a third of the way apart. See
docs/hle-tool-mode-audit-2026-09.md.

``resolve_tool_modes()`` therefore re-reads HLE per model from
``MODEL_URL``, where ``analysis_method`` says what was run, and emits it under
the label ``hle (no tools)``:

  * a note stating both modes ("With tools: 57.4%. Without tools: 43.2%") has
    the without-tools figure parsed out of it and used;
  * a note stating only no-tools keeps the headline score;
  * a note stating tools, or saying nothing about them, drops the score
    entirely. An unverified number is not a no-tools number.

The bare ``hle`` label is never emitted, so it cannot be ingested by accident.
The same pass holds the other no-tools columns llm-stats feeds -- AIME 2025,
GPQA, MMMU-Pro, SciCode -- to a no-tools run, dropping only the entries whose
``analysis_method`` says tools were used; see ``NO_TOOL_FIELDS``.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import _cache
from _openness import license_open, license_status

URL = "https://api.zeroeval.com/leaderboard/models/full"
# Per-model endpoint. Same records as URL plus a ``benchmarks`` list, where each
# entry carries the ``analysis_method`` prose the flat endpoint drops.
MODEL_URL = "https://api.zeroeval.com/leaderboard/models/{model_id}"
# Per-model detail requests in flight at once. Read one after another they
# were most of a refresh's wall time -- ~300 requests at a few hundred ms each.
DETAIL_WORKERS = 8
# Human-facing page publishing the same data; stored as the per-score source
# URL because the API host is not a page a reader can open.
LEADERBOARD_URL = "https://llm-stats.com/leaderboards/open-llm-leaderboard"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) ai-bench-fetcher/1.0"

_SCORE_SUFFIX = "_score"

# Seconds the flat leaderboard may be served from ~/.cache/ai-bench; 0 turns
# the cache off, which is what a test replacing fetch_json wants.
LEADERBOARD_CACHE_TTL_VAR = "AI_BENCH_LLMSTATS_CACHE_TTL"

# The flat-endpoint label we refuse to publish as-is, and the qualified label
# resolve_hle_no_tools() puts in its place.
HLE_LABEL = "hle"
HLE_NO_TOOLS_LABEL = "hle (no tools)"

# The other flat fields whose llm.json column is a no-tools column, mapped to
# the detail board their analysis_method lives on. HLE gets the stricter
# treatment above -- verify a no-tools run or publish nothing -- because its
# population really is a coin flip: labs lead with the tools number and 38 of
# 104 entries say so. On these four the no-tools run is the default and tools
# are the exception that gets labelled, so rejecting the labelled exceptions is
# proportionate and keeps the coverage. Today that rejects three AIME 2025
# entries (nemotron-3-nano at 99.2 against a 89.1 no-tools run, and both Sarvam
# models at 96.7 against a card reporting 88.3 "w/ Tools") and one MMMU-Pro
# ("w/ python"). See docs/hle-tool-mode-audit-2026-09.md.
NO_TOOL_FIELDS = {
    "aime_2025": "aime-2025",
    "gpqa": "gpqa-diamond",
    "mmmu_pro": "mmmu-pro",
    "scicode": "scicode",
}

# BrowseComp has no tool mode to police -- a browsing agent is the benchmark --
# but it does have a scaffold, and two of them are not the default: a swarm of
# agents, and an explicit context manager bolted onto one. Where a card reports
# both, the gap is the same size as HLE's tool gap: Kimi K2.5 60.6 plain against
# 74.9 with a context manager and 78.4 as a swarm, Step 3.5 Flash 51.6 against
# 69.0, MiMo V2 Flash 45.4 against 58.3. Those are the runs to refuse.
#
# Context *compaction* is not context management: it is how a single agent
# stays inside its window, which every long-horizon run does, so Claude Sonnet
# 5 ("Single-agent ... context compaction at 200k tokens. Multi-agent reaches
# 86.6%") keeps its 84.7 -- the note names the multi-agent number precisely
# because it is not the one being reported.
BROWSECOMP_FIELD = "browsecomp"
BROWSECOMP_BENCHMARK_ID = "browsecomp"
_NON_DEFAULT_SCAFFOLD_RE = re.compile(
    r"\bagent swarm\b|\bswarm\b|\bmulti-?agent (?:setup|harness|system)\b"
    r"|\bcontext manag(?:er|ement)\b",
    re.IGNORECASE,
)


# Boards the flat endpoint carries no field for, read from llm-stats' own
# per-benchmark endpoint instead: published label -> benchmark_id. OSWorld 2.0
# is the first. It is a board of lab self-reports that mixes binary accuracy
# with the partial checkpoint score, and releases 2026.06.24, 2026.08.08 and
# 2.1, often without saying which -- so it feeds a column that says exactly
# that (osworld_2_0_vendor), never one of the per-release columns the
# benchmark's own board fills.
BOARD_URL = "https://api.zeroeval.com/leaderboard/benchmarks/{benchmark_id}/details"
BOARD_FIELDS = {
    "osworld_2_0": "osworld-2.0",
    # The security boards, every row a lab's self-report. cybergym.io and
    # SEC-bench's own snapshot page outrank them; these fill the models those
    # boards never ran, which is most of the open-weight field. ExploitBench's
    # only other source is Epoch's copy of its board, which yields to these.
    "cybergym": "cybergym",
    # The same board, read once, for the rows the label above drops:
    # AA's CyberGym-E2E reproduce-and-patch score, which llm-stats files under
    # CyberGym and names in the note. It fills cybergym_e2e_aa below AA's own
    # evaluation page.
    "cybergym_e2e": "cybergym",
    "exploitgym": "exploitgym",
    "exploitbench": "exploitbench",
    "sec_bench_pro": "sec-bench-pro",
    # Toolathlon is read off its board rather than the flat field, because the
    # flat field folds two score series together: the Toolathlon-Verified
    # series the column holds, and the original pre-Verified one (GPT-5.6 Sol
    # 58.0 there against 74.9 on Verified). Only the board carries the note
    # that tells them apart -- see BOARD_METHOD_FILTERS. llm-stats also keeps a
    # separate Verified board, read under a label of its own that maps onto the
    # same column.
    "toolathlon": "toolathlon",
    "toolathlon_verified": "toolathlon-verified",
    # Lab self-reports for columns no first-party board reaches for the
    # current field: Anthropic's system cards are the main contributors
    # (Opus/Sonnet/Haiku 5.5 on both SWE-bench sets). The SWE Atlas Q&A board
    # is still read, but its label is parked on __unmappable__ since Scale's
    # v1.1 (2026-11-06): the board names no revision, and v1.0 and v1.1 are
    # separate columns. OSWorld 2.1 is the third release of OSWorld 2.0 and
    # lands in the vendor column beside osworld_2_0.
    "swe_bench_multilingual": "swe-bench-multilingual",
    "swe_bench_multimodal": "swe-bench-multimodal",
    "swe_atlas_qna": "swe-atlas-codebase-qna",
    "osworld_2_1_partial": "osworld-2.1-partial",
    # Self-reports for columns whose only other source is the model cards:
    # the two τ²-Bench domains that are not yet saturated (Telecom is), HMMT
    # February 2026, and NL2Repo. Claw-Eval's board is not read: its rows mix
    # pass@3, pass^3 and averages over different splits, while the column holds
    # the official General-split score the cards' eval results carry.
    "tau2_retail": "tau2-retail",
    "tau2_airline": "tau2-airline",
    "hmmt_feb_2026": "hmmt-feb-26",
    "nl2repo": "nl2repo",
    # APEX-Agents changed revision under the same name: Mercor's board moved
    # to 1.1 on 2026-09-08 (new judge, re-audited tasks, scores not
    # comparable), and the flat field folds both together. The board is read
    # twice, each row going to the revision apex_revision() gives it.
    # SWE-bench Pro (the original, not V2): the flat field mixes the public
    # split -- which most lab notes name -- with reports that name none, and
    # with Qwen's "refined" public set (problematic tasks corrected), which is
    # neither. Read off the board so the note can sort them.
    "swe_bench_pro": "swe-bench-pro",
    "swe_bench_pro_public": "swe-bench-pro",
    "apex_agents_1_0": "apex-agents",
    "apex_agents_1_1": "apex-agents",
    # Boards whose id names the revision the column holds, so a row needs no
    # note to be placed (score-gap audit, 2026-12): DeepSWE 1.1 -- the
    # parent "deepswe" board mixes 1.0 and 1.1 and stays unread -- the v6
    # release of LiveCodeBench, and OSWorld-Verified, whose column takes a
    # lab's own report for a model the benchmark's board has not run. All
    # three yield to the benchmark's own board (Datacurve, os-world.github.io)
    # under _precedence, and llm-stats is fill-only besides.
    "deepswe_1_1": "deepswe-1.1",
    "livecodebench_v6": "livecodebench-v6",
    "osworld_verified": "osworld-verified",
    # ZeroBench with tools, at pass@5 -- the run labs lead with. The board
    # mixes it with pass@1 and no-tools rows (and with scores on two scales:
    # Seed 1.8's 11.0 beside DeepSeek's 0.51), so the note decides which rows
    # are this column's; see BOARD_METHOD_FILTERS. The no-tools zerobench
    # column is not read from here: the maintainers' own board covers it.
    "zerobench_tools": "zerobench",
    # The vision boards added 2026-12-07. Each mixes runs allowed a code
    # interpreter (or a cropping tool, or search) with plain ones, and labs
    # lead with the tool number, so every one is read through a filter on the
    # note -- see BOARD_METHOD_FILTERS. BabyVision and CharXiv keep the tool
    # runs as columns of their own; the others drop them. CharXiv's no-tools
    # column is not read from here (the flat charxiv_r stays parked; see
    # _llmstats_mapping): only its labelled tool runs are.
    "babyvision": "babyvision",
    "babyvision_tools": "babyvision",
    "charxiv_r_tools": "charxiv-r",
    "mathvision": "mathvision",
    "screenspot_pro": "screenspot-pro",
    "simplevqa": "simplevqa",
    "omnidocbench_1_5": "omnidocbench-1.5",
}

# Flat fields that must not be ingested as-is because the board labels above
# split them; popped alongside the board labels.
SPLIT_FLAT_FIELDS = ("apex_agents",)

# APEX-Agents 1.1 replaced 1.0 on Mercor's board on this date; nothing
# announced before it can have been run on 1.1 at announcement.
APEX_AGENTS_1_1_DATE = "2026-09-08"
# A sampling setting ("temperature=1.0", "top_p 1.0") is a number, not a
# revision, and is taken out of the note before the revision is looked for.
_SAMPLING_SETTING_RE = re.compile(
    r"\b(?:temperature|temp|top[\s_-]?[pk]|min[\s_-]?p|(?:repetition|presence|frequency)[\s_-]penalty)"
    r"\s*(?:[=:]|of|is|at)?\s*v?\d+(?:\.\d+)?",
    re.IGNORECASE,
)
_APEX_1_1_RE = re.compile(r"\b(?:v\s*)?1\.1\b", re.IGNORECASE)
_APEX_1_0_RE = re.compile(r"\b(?:v\s*1(?:\.0)?|1\.0)\b(?!\.\d)", re.IGNORECASE)


def apex_revision(method: str | None, announced: str | None) -> str | None:
    """"1.0", "1.1" or None (unknowable) for one APEX-Agents row.

    A note naming the revision decides. Otherwise the model's announcement
    date does: a self-report published before 1.1 existed is a 1.0 number,
    and one published after it -- including "cited from Mercor's
    leaderboard" -- is the board's current 1.1.
    """
    text = _SAMPLING_SETTING_RE.sub(" ", method) if isinstance(method, str) else ""
    if _APEX_1_1_RE.search(text):
        return "1.1"
    if _APEX_1_0_RE.search(text):
        return "1.0"
    if isinstance(announced, str) and len(announced) >= 10:
        return "1.1" if announced[:10] >= APEX_AGENTS_1_1_DATE else "1.0"
    return None


_APEX_LABEL_REVISIONS = {"apex_agents_1_0": "1.0", "apex_agents_1_1": "1.1"}

# Board rows whose note says they are not what the column holds: label ->
# pattern a row's analysis_method must match (keep) or must not match (drop).
# A row with no note passes a "drop" rule and fails a "keep" rule, so the keep
# rules are kept for boards where the unwanted series is the common one.
_CYBERGYM_E2E_RE = re.compile(r"\bE2E\b", re.IGNORECASE)
# A vision board row run with tools: a code interpreter, Python, a cropping
# tool or search ("With CI", "w/ python", "with Python (cropping tool)",
# "With search"). Not when the note's first clause says the number is the
# no-tools one -- "without Python" does not match "with python" anyway, but
# a note can carry both numbers and say which one it reports first.
_VISION_TOOL_RUN_RE = re.compile(
    r"^(?![^.;]*\b(?:without|no)\s+(?:python|tools?|ci)\b)"
    r"(?=.*(?:\b(?:with|w/)\s*(?:python|tools?|code[\s-]*interpreter|ci|search)\b"
    r"|\bcropping tool\b))",
    re.IGNORECASE | re.DOTALL,
)
# llm-stats has one SWE-bench Pro board and no V2 one, so a V2 number can land on
# it with only the note saying so (Flint 1.1: "SWE-bench Pro v2 with
# mini-swe-agent", 91.5). V2 is another task set on another scale. A note that
# names V1 as well is explaining which of the two it stored (Nemotron Cascade 3:
# "only V1 is stored here. SWE Pro V2 (95.3) omitted"), so that row stays.
_SWE_PRO_V2_ONLY = r"(?!.*\bpro[- ]v\.? ?1\b)(?=.*\bpro[- ]v\.? ?2\b)"
BOARD_METHOD_FILTERS: dict[str, tuple[str, re.Pattern[str]]] = {
    # Pre-Verified Toolathlon numbers are labelled "Toolathlon" or not at all;
    # Verified ones say so, as the series' own leaderboard does.
    "toolathlon": ("keep", re.compile(r"verified", re.IGNORECASE)),
    # CyberGym-E2E is Artificial Analysis' reproduce-and-patch variant in its
    # Cyber Index, a different task from CyberGym's Level 1 reproduction
    # (Mistral Large 4: 82 there, under no CyberGym run of its own). Those rows
    # go to their own label instead.
    "cybergym": ("drop", _CYBERGYM_E2E_RE),
    "cybergym_e2e": ("keep", _CYBERGYM_E2E_RE),
    # The SWE-bench sets exclude runs named for a harness the column leaves
    # out, and Multimodal's public dev split is not the 517-task test set.
    "swe_bench_multilingual": ("drop", re.compile(r"\bOpen(?:Hands|Code)\b", re.IGNORECASE)),
    "swe_bench_multimodal": ("drop", re.compile(r"\bdev split\b|\bOpen(?:Hands|Code)\b", re.IGNORECASE)),
    "swe_bench_pro": (
        "drop",
        re.compile(rf"\bpublic\b|\brefined\b|\A{_SWE_PRO_V2_ONLY}", re.IGNORECASE | re.DOTALL),
    ),
    "swe_bench_pro_public": (
        "keep",
        re.compile(rf"\A(?!{_SWE_PRO_V2_ONLY})(?!.*\brefined\b).*\bpublic\b", re.IGNORECASE | re.DOTALL),
    ),
    # LiveCodeBench's column is the no-tool run; a row allowed a code tool
    # (or reporting best-of-k) is a different measurement.
    "livecodebench_v6": ("drop", re.compile(r"\bwith tools?\b|\bw/ ?tools?\b|\bpass@(?:[2-9]|\d{2,})\b", re.IGNORECASE)),
    # ZeroBench with tools: a note has to say both pass@5 and that tools (or
    # Python) were allowed. "Main split; pass@5" is Kimi K3.1 Pro's no-tools
    # pass@5 and stays out, as does a with-tools note naming no budget.
    "zerobench_tools": (
        "keep",
        re.compile(
            r"^(?=.*\bpass@5\b)(?=.*(?:\bwith(?:\s+|-)(?:tools?|python)\b|\bw/\s*(?:tools?|python)\b))",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    # The vision boards: one note pattern for "this run had tools", shared, so
    # each pair of columns splits the board the same way. A note whose first
    # clause says the number is the no-tools one ("ScreenSpot Pro (no tools)",
    # "original (without Python). Vendor card (original/with Python 76.5/
    # 87.7)") is a no-tools row whatever it says later.
    "babyvision": ("drop", _VISION_TOOL_RUN_RE),
    "babyvision_tools": ("keep", _VISION_TOOL_RUN_RE),
    "charxiv_r_tools": ("keep", _VISION_TOOL_RUN_RE),
    "mathvision": ("drop", _VISION_TOOL_RUN_RE),
    "screenspot_pro": ("drop", _VISION_TOOL_RUN_RE),
    "simplevqa": ("drop", _VISION_TOOL_RUN_RE),
    # OmniDocBench 1.5's column is the benchmark's Overall score (text edit
    # distance, table TEDS and formula CDM folded together, higher is
    # better), the number Qwen, Kimi and MiniMax print. The board also files
    # the text edit distance alone, raw (Seed 1.8 0.106, lower is better) or
    # inverted (GPT-5.4 0.891 = 1 - 0.109): a different metric on either
    # scale, so any row whose note names an edit distance or error rate goes.
    "omnidocbench_1_5": (
        "drop",
        re.compile(r"\bedit[\s-]*distance\b|\berror rate\b|\bv?1\.6\b", re.IGNORECASE),
    ),
    # OSWorld 2.x is its own column family, should a 2.0 note stray here.
    "osworld_verified": ("drop", re.compile(r"\bOSWorld[- ]?2\b", re.IGNORECASE)),
}


# Single scores whose variant is stated somewhere llm-stats' note does not
# reach -- a system card, a tech report -- so no pattern above can see it.
# (label, llm-stats model_id) -> why. Dropped from the published record
# whichever endpoint carried them.
SCORE_EXCLUSIONS: dict[tuple[str, str], str] = {
    ("browsecomp", "longcat-2.5"): (
        "LongCat-2.5 card (huggingface.co/meituan-longcat/LongCat-2.5), footnote 4: "
        "'Custom lightweight harness with Verify and Discard-All modules (Discard-All "
        "threshold 256K)' -- the discard-all context manager the column refuses"
    ),
    ("exploitbench", "gpt-6-astra"): (
        "GPT-6 Astra system card, Fig 46: the 'slightly updated scoring metric' "
        "(full credit if any of 5 seeds reaches ACE), not the plain 300-turn arm"
    ),
    ("exploitgym", "gpt-6-astra"): (
        "GPT-6 Astra system card, Fig 49: run 'without a cap on the wall-clock "
        "time' on the v1 implementation, not the 6-hour budget"
    ),
    ("sec_bench_pro", "gpt-6-astra"): (
        "GPT-6 Astra system card, Fig 48: graded by OpenAI's own root-cause "
        "agent in place of the public grader"
    ),
    ("scicode", "mistral-large-4"): (
        "Mistral Large 4 preview post chart: SciCode-Verified pass@1 (n=6), "
        "91.8 -- Mistral's own variant, not the main-problem SciCode column"
    ),
    ("browsecomp", "atria-dawn-preview"): (
        "Atria tech report (arXiv 2609.15818, Appendix B): 'BrowseComp "
        "additionally uses the discard-all context-management strategy'"
    ),
    ("browsecomp", "kimi-k3-1-pro"): (
        "Kimi K3.1 Pro launch blog (kimi.ai/blog/kimi-k3-1-pro) footnote: "
        "BrowseComp run with a context-compaction strategy triggered at 200K tokens"
    ),
}


def board_row_kept(label: str, method: str | None, entry: dict | None = None) -> bool:
    """Whether a board row's note allows it into the label's column."""
    if label in _APEX_LABEL_REVISIONS:
        announced = (entry or {}).get("announcement_date")
        return apex_revision(method, announced) == _APEX_LABEL_REVISIONS[label]
    rule = BOARD_METHOD_FILTERS.get(label)
    if rule is None:
        return True
    mode, pattern = rule
    matched = isinstance(method, str) and bool(pattern.search(method))
    return matched if mode == "keep" else not matched


def non_default_scaffold(method: str | None) -> bool:
    """True when the note says the run used a swarm or an explicit context manager."""
    if not isinstance(method, str) or not method.strip():
        return False
    if re.search(r"\bsingle-?agent\b", method, re.IGNORECASE):
        return False
    return bool(_NON_DEFAULT_SCAFFOLD_RE.search(method))
# llm-stats' benchmark_id for the full 2,500-question board, which is what
# hle_score is drawn from. Its sibling "hle-verified" is a different question
# set and never feeds it.
HLE_BENCHMARK_ID = "humanity\u2019s-last-exam".replace("\u2019", "'")
# And the board that is our column exactly: no tools, on the text-only subset,
# which is the question set Artificial Analysis runs and 93% of the column is.
# Where llm-stats has a model on this board its score is preferred outright --
# the flat field is the full multimodal set, so a no-tools headline from it is
# still a different question set, worth 2-3 points on the cards reporting both
# (DeepSeek-V4.1-Flash: 36.8 full against 39.1 text-only).
HLE_TEXT_ONLY_BENCHMARK_ID = HLE_BENCHMARK_ID + "-(no-tools,-text-only)"

# A code interpreter is a tool, so the python spellings belong here too: it is
# what separates MMMU-Pro "w/ python" from the run AA publishes.
_WITH_TOOLS_RE = re.compile(
    r"\bwith(?:\s+|-)(?:tools?|search|browsing|retrieval|python)\b"
    r"|\bw/\s*(?:tools?|python)\b|\bsearch agent\b|\btool[- ]augmented\b"
    r"|\bcode (?:execution|interpreter)\b",
    re.IGNORECASE,
)
_NO_TOOLS_RE = re.compile(
    r"\bno\s+tools?\b|\bwithout\s+tools?\b|\bw/o\s+tools?\b|\btool[- ]free\b",
    re.IGNORECASE,
)
# "Without tools: 43.2%" / "no tools: 43.2 %" -- the figure a both-modes note
# names for the run we actually want.
_NO_TOOLS_VALUE_RE = re.compile(
    r"(?:without\s+tools?|no\s+tools?|w/o\s+tools?)[^0-9%]{0,20}?(\d{1,3}(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)


def fetch_json(url: str, timeout: int = 60) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def fetch_leaderboard() -> list:
    """The flat leaderboard, cached for the rest of the refresh.

    One `update-all` reads this endpoint four times -- three from
    _llmstats_mapping (model ids, licences, benchmark labels) and once from
    update.py's own fetcher -- in four separate processes, so only a cache on
    disk can make them share a fetch. The per-model detail requests are not
    cached: those are the scores, and they are read once.
    """
    ttl = _cache.ttl_seconds(LEADERBOARD_CACHE_TTL_VAR)
    cached = _cache.load("llmstats-leaderboard", URL, ttl, label="llm-stats leaderboard")
    if isinstance(cached, list):
        return cached
    print(f"Fetching {URL} ...", file=sys.stderr)
    payload = fetch_json(URL)
    if not isinstance(payload, list):
        raise ValueError("Unexpected response: expected a JSON list")
    _cache.store("llmstats-leaderboard", URL, payload, ttl)
    return payload


def model_vision() -> dict[str, bool]:
    """llm-stats model_id -> its record's ``multimodal`` flag, where it states one.

    Not a score: update.py files it as the model's `vision` field (_vision.py,
    rank llm-stats). Read off the same cached flat leaderboard as the scores,
    so it costs no request of its own.
    """
    out: dict[str, bool] = {}
    for item in fetch_leaderboard():
        if not isinstance(item, dict):
            continue
        model_id = item.get("model_id")
        flag = item.get("multimodal")
        if isinstance(model_id, str) and model_id and isinstance(flag, bool):
            out.setdefault(model_id, flag)
    return out


def _flat_scores(item: dict) -> dict[str, float]:
    """The numeric ``*_score`` fields of one leaderboard record, unsuffixed."""
    scores: dict[str, float] = {}
    for key, value in item.items():
        if not key.endswith(_SCORE_SUFFIX):
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        scores[key[: -len(_SCORE_SUFFIX)]] = value
    return scores


def benchmark_labels() -> list[str]:
    """Every label get_scores() can publish, without resolving a single tool mode.

    The only caller that wants the label list is the mapping updater, asking
    which names it has to offer for review, and it does not care what any
    model scored. Deriving the list from the flat leaderboard alone costs one
    request; asking get_scores() for it cost one request per model carrying a
    gated score as well -- 63 seconds of a 65-second step, to list two dozen
    strings.

    The two lists agree. resolve_tool_modes() never *adds* a label beyond
    ``hle (no tools)`` and never renames one besides ``hle``, so the publishable
    set is the flat set with that one rename applied.

    It can differ in one direction only, and harmlessly: a gated column whose
    every entry is rejected as a with-tools run disappears from the resolved
    list, and is still offered here. Every gated label is already answered in
    llmstats-benchmark-name-mapping.json, so an already-answered name is simply
    not asked again -- whereas the reverse mistake, a label that never reaches
    review, is the one that loses a benchmark silently.
    """
    labels: set[str] = set(BOARD_FIELDS)
    for item in fetch_leaderboard():
        if isinstance(item, dict):
            labels.update(_flat_scores(item))
    labels.difference_update(SPLIT_FLAT_FIELDS)
    if HLE_LABEL in labels:
        labels.discard(HLE_LABEL)
        labels.add(HLE_NO_TOOLS_LABEL)
    return sorted(labels)


def _benchmark_entries(model_id: str, timeout: int = 30) -> dict[str, dict]:
    """benchmark_id -> that board's entry, from one per-model request.

    The flat leaderboard endpoint drops this prose; it is the only place
    llm-stats says how a score was produced. An empty result -- no entry, no
    method, or a failed request -- ends the same way at every call site: the
    score is dropped or kept on its own merits, never guessed at.
    """
    url = MODEL_URL.format(model_id=urllib.parse.quote(model_id, safe=""))
    try:
        payload = fetch_json(url, timeout=timeout)
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        print(f"warning: {model_id}: detail fetch failed: {exc}", file=sys.stderr)
        return {}
    if not isinstance(payload, dict):
        return {}
    out: dict[str, dict] = {}
    for entry in payload.get("benchmarks") or []:
        if not isinstance(entry, dict):
            continue
        bid = entry.get("benchmark_id")
        if isinstance(bid, str):
            out.setdefault(bid, entry)
    return out


def _method(entries: dict[str, dict], bid: str) -> str | None:
    m = (entries.get(bid) or {}).get("analysis_method")
    return m if isinstance(m, str) and m.strip() else None


def used_tools(method: str | None) -> bool:
    """True when the note says tools were used and does not also deny it.

    A note naming both modes describes two runs; it is handled where the
    headline's mode matters, not here.
    """
    if not isinstance(method, str) or not method.strip():
        return False
    return bool(_WITH_TOOLS_RE.search(method)) and not bool(_NO_TOOLS_RE.search(method))


def hle_no_tools_score(headline: float, method: str | None) -> float | None:
    """The no-tools HLE score this record supports, or None if it supports none.

    ``headline`` is the flat endpoint's 0-1 ``hle_score``; ``method`` the prose
    from the per-model endpoint. The three cases are spelled out in the module
    docstring. A note naming both modes wins over one naming neither, so the
    parse is tried before the with/without classification.
    """
    if not isinstance(method, str) or not method.strip():
        return None
    with_tools = bool(_WITH_TOOLS_RE.search(method))
    no_tools = bool(_NO_TOOLS_RE.search(method))
    if with_tools and no_tools:
        # Both runs described. Use the figure the note gives for the no-tools
        # one; without a parsable figure the headline is the tools run, so
        # there is nothing here to keep.
        match = _NO_TOOLS_VALUE_RE.search(method)
        if match is None:
            return None
        value = float(match.group(1))
        return value / 100.0 if value > 1.0 else value
    if no_tools:
        return headline
    return None


def resolve_tool_modes(results: list[dict], timeout: int = 30) -> None:
    """Hold every no-tools column to a no-tools run. Mutates ``results``.

    HLE is republished as a verified ``hle (no tools)`` or not at all; the other
    no-tools fields keep their label and lose only the entries whose note says
    tools were used. One request per model that carries any gated score, not one
    per model.
    """
    gated = (HLE_LABEL, *NO_TOOL_FIELDS, BROWSECOMP_FIELD)
    scored = [r for r in results if any(r["scores"].get(f) is not None for f in gated)]
    if scored:
        print(f"Resolving tool mode for {len(scored)} model(s) ...", file=sys.stderr)
    # The detail reads are independent of each other, so they run together;
    # the verdicts below are still applied one record at a time, in order.
    with ThreadPoolExecutor(max_workers=DETAIL_WORKERS) as pool:
        details = dict(
            zip(
                (id(r) for r in scored),
                pool.map(lambda r: _benchmark_entries(r["model"], timeout=timeout), scored),
            )
        )
    hle_seen = hle_kept = rejected = 0
    for record in results:
        if id(record) not in details:
            continue
        entries = details[id(record)]

        headline = record["scores"].pop(HLE_LABEL, None)
        exact = (entries.get(HLE_TEXT_ONLY_BENCHMARK_ID) or {}).get("score")
        if not isinstance(exact, (int, float)) or isinstance(exact, bool):
            exact = None
        # The exact board is worth publishing even where the flat field is null,
        # which costs nothing: these details are already fetched.
        if headline is not None or exact is not None:
            hle_seen += 1
            value = float(exact) if exact is not None else hle_no_tools_score(
                headline, _method(entries, HLE_BENCHMARK_ID)
            )
            if value is not None:
                record["scores"][HLE_NO_TOOLS_LABEL] = value
                hle_kept += 1

        for field, board in NO_TOOL_FIELDS.items():
            if record["scores"].get(field) is None:
                continue
            if used_tools(_method(entries, board)):
                del record["scores"][field]
                rejected += 1

        if record["scores"].get(BROWSECOMP_FIELD) is not None and non_default_scaffold(
            _method(entries, BROWSECOMP_BENCHMARK_ID)
        ):
            del record["scores"][BROWSECOMP_FIELD]
            rejected += 1
    if scored:
        print(
            f"  HLE: kept {hle_kept} of {hle_seen} as no-tools runs; "
            f"dropped {hle_seen - hle_kept} run with tools or not stated",
            file=sys.stderr,
        )
        print(f"  other gated columns: dropped {rejected} run with tools or a non-default scaffold", file=sys.stderr)


def board_entries(benchmark_id: str, timeout: int = 60) -> list:
    """The rows of one llm-stats board, from its details endpoint.

    A failed request or a changed layout yields nothing, with a warning: the
    board's column simply gets no llm-stats scores this refresh, which is what
    happens to a flat field that goes missing too.
    """
    url = BOARD_URL.format(benchmark_id=urllib.parse.quote(benchmark_id, safe=""))
    try:
        payload = fetch_json(url, timeout=timeout)
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        print(f"warning: board {benchmark_id}: fetch failed: {exc}", file=sys.stderr)
        return []
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        print(f"warning: board {benchmark_id}: no models list in {url}", file=sys.stderr)
        return []
    return models


def board_scores(
    benchmark_id: str, timeout: int = 60, label: str | None = None, entries: list | None = None
) -> dict[str, float]:
    """model_id -> 0-1 score on one llm-stats board.

    With ``label``, rows whose note fails that label's BOARD_METHOD_FILTERS
    rule are left out. ``entries`` are the board's rows when the caller has
    already read them: CyberGym's board serves two labels, and is read once.
    """
    if entries is None:
        entries = board_entries(benchmark_id, timeout=timeout)
    out: dict[str, float] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("model_id")
        score = entry.get("score")
        if not isinstance(model_id, str) or not model_id:
            continue
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            continue
        if label is not None and not board_row_kept(label, entry.get("analysis_method"), entry):
            continue
        # A board's own rows can disagree on scale (ZeroBench: 11.0 beside
        # 0.51). normalized_score is always 0-1, so a percentage-scale row is
        # read through it -- only when it says the same thing as the score.
        normalized = entry.get("normalized_score")
        if (
            score > 1
            and isinstance(normalized, (int, float))
            and not isinstance(normalized, bool)
            and abs(score / 100 - normalized) < 1e-6
        ):
            score = normalized
        out.setdefault(model_id, float(score))
    return out


def get_scores(resolve_hle: bool = True) -> list[dict]:
    """Return a list of dicts with keys: model, name, license, open_weights, scores.

    ``model`` is the llm-stats model_id, ``scores`` maps the source benchmark
    label (``_score`` suffix stripped) to its raw 0-1 value. ``open_weights`` is
    None when the record carries no licence. Records without any non-null score
    are dropped.

    ``resolve_hle`` re-reads the tool-mode-sensitive columns per model so only
    no-tools runs are published; see the module docstring. It costs one request
    per model carrying a gated score, so callers that only want model ids or
    licences turn it off.
    """
    results: list[dict] = []
    by_id: dict[str, dict] = {}
    for item in fetch_leaderboard():
        if not isinstance(item, dict):
            continue
        model_id = item.get("model_id")
        if not isinstance(model_id, str) or not model_id or model_id in by_id:
            continue
        # Kept even without a flat score: a board read below may give it one.
        record = {
            "model": model_id,
            "name": item.get("name"),
            "license": item.get("license"),
            "open_weights": license_open(item.get("license")),
            "weights": license_status(item.get("license")),
            "scores": _flat_scores(item),
        }
        results.append(record)
        by_id[model_id] = record

    # A label read off a board is the board's alone: a flat field of the same
    # name carries no note to filter it by, so it gives way even where the
    # board drops the model's row.
    for record in results:
        for label in (*BOARD_FIELDS, *SPLIT_FLAT_FIELDS):
            record["scores"].pop(label, None)

    # One request per board, however many labels it serves.
    boards: dict[str, list] = {}
    for label, benchmark_id in BOARD_FIELDS.items():
        if benchmark_id not in boards:
            boards[benchmark_id] = board_entries(benchmark_id)
        for model_id, score in board_scores(benchmark_id, label=label, entries=boards[benchmark_id]).items():
            record = by_id.get(model_id)
            if record is None:
                # On the board but not on the leaderboard: no licence to read,
                # but the score is still the model's own.
                record = {
                    "model": model_id, "name": None, "license": None,
                    "open_weights": None, "weights": None, "scores": {},
                }
                results.append(record)
                by_id[model_id] = record
            record["scores"][label] = score

    if resolve_hle:
        resolve_tool_modes(results)
    else:
        # The gated columns only exist in a publishable form once the tool mode
        # is known, so the cheap path drops them rather than letting an
        # unverified number out by a different door.
        for record in results:
            for field in (HLE_LABEL, *NO_TOOL_FIELDS, BROWSECOMP_FIELD):
                record["scores"].pop(field, None)
    for record in results:
        for label in list(record["scores"]):
            if (label, record["model"]) in SCORE_EXCLUSIONS:
                del record["scores"][label]
    results = [r for r in results if r["scores"]]

    results.sort(key=lambda r: r["model"])
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch benchmark scores from the llm-stats.com Open LLM Leaderboard."
    )
    parser.add_argument(
        "--format",
        choices=["json", "table", "names"],
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument(
        "--names",
        choices=["models", "benchmarks"],
        default="models",
        help="With --format names, list model ids or benchmark labels (default: models).",
    )
    parser.add_argument(
        "--no-hle-detail",
        action="store_true",
        help=(
            "Skip the per-model tool-mode lookup, dropping the gated columns "
            "instead. For callers that only need model ids or licences. "
            "--names benchmarks never runs the lookup, so the flag is a no-op "
            "there."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Listing the benchmark labels never needs a score, so it never needs the
    # per-model tool-mode pass -- and asking get_scores() for them would run it
    # before this branch could decline. Returned from here rather than falling
    # through for that reason alone.
    if args.format == "names" and args.names == "benchmarks":
        for label in benchmark_labels():
            print(label)
        return 0

    results = get_scores(resolve_hle=not args.no_hle_detail)

    if args.format == "json":
        print(json.dumps(results, ensure_ascii=False))
    elif args.format == "names":
        for entry in results:
            print(entry["model"])
    else:
        for entry in results:
            title = entry["model"]
            if entry.get("name"):
                title = f"{entry['model']} ({entry['name']})"
            print(f"\n## {title}")
            if not entry["scores"]:
                print("  (no scores)")
                continue
            width = max(len(k) for k in entry["scores"])
            for label, value in sorted(entry["scores"].items()):
                print(f"  {label:<{width}}  {value}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
