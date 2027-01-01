#!/usr/bin/env python3
"""Update benchmark JSON scores using artificialanalysis.py and the benchmark leaderboard scrapers."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import _fetch_warnings
import _switch_detector
import _history
import _vram_overrides
import artificialanalysis
import derive_indexes
import fetch_aa_coding_agents
import fetch_agents_last_exam
import fetch_bfcl
import fetch_cybergym
import fetch_datacurve
import fetch_deepswe
import fetch_epoch
import fetch_evals_report
import fetch_frontierswe
import fetch_hle_diamond
import fetch_huggingface
import fetch_llmstats
import fetch_mcp_atlas
import fetch_openrouter
import fetch_osworld
import fetch_programbench
import fetch_swe_sweep
import fetch_gamedevbench
import fetch_real_swe
import fetch_sec_bench
import fetch_deepcve
import fetch_swe_atlas
import fetch_swe_marathon
import fetch_tbench
import fetch_toolathlon
import fetch_vals
import fetch_zerobench
import fetch_arena
import fetch_arc_prize
from _context import format_context_tokens, snap_context_tokens
from _params import fetch_hf_params, normalize_params
import _license
import _vision
from _precedence import (
    AA_CODING_AGENTS_SOURCE_URL,
    AGENTS_LAST_EXAM_SOURCE_URL,
    AGENTS_LAST_EXAM_KEY_URLS,
    BFCL_SOURCE_URL,
    CYBERGYM_KEY_URLS,
    DATACURVE_SOURCE_URL,
    DEEPSWE_SOURCE_URL,
    EPOCH_PAGE_URLS,
    EVALS_REPORT_KEY_URLS,
    FRONTIERCODE_SOURCE_URL,
    FRONTIERSWE_KEY_URLS,
    FRONTIERSWE_SOURCE_URL,
    LLMSTATS_SOURCE_URL,
    MCP_ATLAS_SOURCE_URL,
    SWE_BENCH_PRO_V2_SOURCE_URL,
    OSWORLD_KEY_URLS,
    OSWORLD_SOURCE_URL,
    KERNELBENCH_KEY_URLS,
    KERNELBENCH_SOURCE_URL,
    PROGRAMBENCH_SOURCE_URL,
    SWE_SWEEP_SOURCE_URL,
    GAMEDEVBENCH_SOURCE_URL,
    MINEBENCH_SOURCE_URL,
    GAMEATLAS_SOURCE_URL,
    BLENDERWORLD_SOURCE_URL,
    WORLDS_ARENA_SOURCE_URL,
    HY3DUNIVERSE_SOURCE_URL,
    REAL_SWE_SOURCE_URL,
    SEC_BENCH_SOURCE_URL,
    SEC_BENCH_KEY_URLS,
    DEEPCVE_SOURCE_URL,
    DEEPCVE_KEY_URLS,
    HLE_DIAMOND_SOURCE_URL,
    RANK_AA,
    SWE_ATLAS_KEY_URLS,
    SWE_MARATHON_SOURCE_URL,
    TBENCH_KEY_URLS,
    TOOLATHLON_SOURCE_URL,
    VALS_KEY_URLS,
    ZEROBENCH_SOURCE_URL,
    ARENA_KEY_URLS,
    ARC_PRIZE_KEY_URLS,
    is_fetcher_source,
    may_overwrite,
    source_rank,
    yields_to_fill_only,
)
from _reference import apply_reference_flags, missing_reference_models
from _scores import (
    check_score_range, round_score, score_source, stamp_score_source, stamp_score_updated,
)
# run_fetch below accounts for the fetcher subprocesses, timed() for everything
# else this script does, so the two together add up to the wall time update-all
# attributes to update.py. They did not use to: the fetchers came to about 109
# of a 150-second run, and the missing 41 seconds -- the in-memory index
# refresh, mostly -- were invisible, which is the reverse of what a reader
# needs, since a slow fetcher is someone else's outage and a slow phase here is
# ours.
from _timing import timed
from fill_source_urls import canonical

from _aa_coding_agents_mapping import load_aa_coding_agents_to_slug_mapping
from _bfcl_mapping import load_bfcl_to_slug_mapping
from _mcp_atlas_mapping import load_mcp_atlas_to_slug_mapping
from _swe_bench_pro_v2_mapping import load_swe_bench_pro_v2_to_slug_mapping
from _zerobench_mapping import load_zerobench_to_slug_mapping
from _arena_mapping import load_arena_to_slug_mapping
from _arc_prize_mapping import load_arc_prize_to_slug_mapping
from _cybergym_mapping import load_cybergym_to_slug_mapping
from _sec_bench_mapping import load_sec_bench_to_slug_mapping
from _deepcve_mapping import load_deepcve_to_slug_mapping
from _hle_diamond_mapping import load_hle_diamond_to_slug_mapping
from _openrouter_mapping import load_openrouter_to_slug_mapping
from _epoch_mapping import load_epoch_to_slug_mapping
from _osworld_mapping import load_osworld_to_slug_mapping
import _inverse
from _huggingface_mapping import load_hf_card_exclusions, load_hf_to_key_mapping
from _deepswe_mapping import load_deepswe_to_slug_mapping
from _toolathlon_mapping import load_toolathlon_to_slug_mapping
from _programbench_mapping import load_programbench_to_slug_mapping
from _swe_sweep_mapping import load_swe_sweep_to_slug_mapping
from _gamedevbench_mapping import load_gamedevbench_to_slug_mapping
from _minebench_mapping import load_minebench_to_slug_mapping
from _gameatlas_mapping import load_gameatlas_to_slug_mapping
from _blenderworld_mapping import load_blenderworld_to_slug_mapping
from _worlds_arena_mapping import load_worlds_arena_to_slug_mapping
from _hy3duniverse_mapping import load_hy3duniverse_to_slug_mapping
from _effort import outranks as effort_outranks
from _kernelbench_mapping import load_kernelbench_to_slug_mapping
from _real_swe_mapping import load_real_swe_to_slug_mapping
from _frontierswe_mapping import load_frontierswe_to_slug_mapping
from _frontiercode_mapping import load_frontiercode_to_slug_mapping
from _swe_atlas_mapping import load_swe_atlas_to_slug_mapping
from _evals_report_mapping import load_evals_report_to_slug_mapping
from _vals_mapping import load_vals_to_slug_mapping
from _revisions import KNOWN_REVISIONS, known_revision_key, revision_label, revision_rank, subset_base
from _swe_marathon_mapping import load_swe_marathon_to_slug_mapping
from _tbench_mapping import load_tbench_to_slug_mapping
from _agents_last_exam_mapping import load_agents_last_exam_to_slug_mapping
from _spheron_mapping import load_spheron_to_slug_mapping
from _llmstats_mapping import (
    load_llmstats_to_slug_mapping,
    load_llmstats_benchmark_to_key_mapping,
)
from _artificialanalysis_mapping import (
    apply_checkpoint_fixes,
    load_llm_to_aa_slugs,
    load_raw_llm_to_aa,
)
from _openness import PENDING, SENTINELS
import _aa_checkpoints

AA_SCRIPT = Path(__file__).resolve().with_name("artificialanalysis.py")
AA_CODING_AGENTS_SCRIPT = Path(__file__).resolve().with_name("fetch_aa_coding_agents.py")
OSWORLD_SCRIPT = Path(__file__).resolve().with_name("fetch_osworld.py")
HF_SCRIPT = Path(__file__).resolve().with_name("fetch_huggingface.py")
DEEPSWE_SCRIPT = Path(__file__).resolve().with_name("fetch_deepswe.py")
DATACURVE_SCRIPT = Path(__file__).resolve().with_name("fetch_datacurve.py")
TOOLATHLON_SCRIPT = Path(__file__).resolve().with_name("fetch_toolathlon.py")
MCP_ATLAS_SCRIPT = Path(__file__).resolve().with_name("fetch_mcp_atlas.py")
SWE_BENCH_PRO_V2_SCRIPT = Path(__file__).resolve().with_name("fetch_swe_bench_pro_v2.py")
ZEROBENCH_SCRIPT = Path(__file__).resolve().with_name("fetch_zerobench.py")
# The with-tools column fetch_zerobench.py --table tools feeds.
ZEROBENCH_TOOLS_KEY = fetch_zerobench.TABLES["tools"]
ARENA_SCRIPT = Path(__file__).resolve().with_name("fetch_arena.py")
ARC_PRIZE_SCRIPT = Path(__file__).resolve().with_name("fetch_arc_prize.py")
CYBERGYM_SCRIPT = Path(__file__).resolve().with_name("fetch_cybergym.py")
SEC_BENCH_SCRIPT = Path(__file__).resolve().with_name("fetch_sec_bench.py")
DEEPCVE_SCRIPT = Path(__file__).resolve().with_name("fetch_deepcve.py")
HLE_DIAMOND_SCRIPT = Path(__file__).resolve().with_name("fetch_hle_diamond.py")
PROGRAMBENCH_SCRIPT = Path(__file__).resolve().with_name("fetch_programbench.py")
SWE_SWEEP_SCRIPT = Path(__file__).resolve().with_name("fetch_swe_sweep.py")
GAMEDEVBENCH_SCRIPT = Path(__file__).resolve().with_name("fetch_gamedevbench.py")
DESIGN_ARENA_SCRIPT = Path(__file__).resolve().with_name("fetch_design_arena.py")
MINEBENCH_SCRIPT = Path(__file__).resolve().with_name("fetch_minebench.py")
GAMEATLAS_SCRIPT = Path(__file__).resolve().with_name("fetch_gameatlas.py")
BLENDERWORLD_SCRIPT = Path(__file__).resolve().with_name("fetch_blenderworld.py")
WORLDS_ARENA_SCRIPT = Path(__file__).resolve().with_name("fetch_worlds_arena.py")
HY3DUNIVERSE_SCRIPT = Path(__file__).resolve().with_name("fetch_hy3duniverse.py")
KERNELBENCH_SCRIPT = Path(__file__).resolve().with_name("fetch_kernelbench.py")
REAL_SWE_SCRIPT = Path(__file__).resolve().with_name("fetch_real_swe.py")
BFCL_SCRIPT = Path(__file__).resolve().with_name("fetch_bfcl.py")
FRONTIERSWE_SCRIPT = Path(__file__).resolve().with_name("fetch_frontierswe.py")
TBENCH_SCRIPT = Path(__file__).resolve().with_name("fetch_tbench.py")
AGENTS_LAST_EXAM_SCRIPT = Path(__file__).resolve().with_name("fetch_agents_last_exam.py")
FRONTIERCODE_SCRIPT = Path(__file__).resolve().with_name("fetch_frontiercode.py")
SWE_ATLAS_SCRIPT = Path(__file__).resolve().with_name("fetch_swe_atlas.py")
EVALS_REPORT_SCRIPT = Path(__file__).resolve().with_name("fetch_evals_report.py")
VALS_SCRIPT = Path(__file__).resolve().with_name("fetch_vals.py")
SWE_MARATHON_SCRIPT = Path(__file__).resolve().with_name("fetch_swe_marathon.py")
SPHERON_SCRIPT = Path(__file__).resolve().with_name("fetch_spheron.py")
LLMSTATS_SCRIPT = Path(__file__).resolve().with_name("fetch_llmstats.py")
OPENROUTER_SCRIPT = Path(__file__).resolve().with_name("fetch_openrouter.py")
# OpenRouter stopped publishing gpqa_diamond on its model pages in November
# 2026 (they now carry an undocumented "GPQA Unsat" subset instead; see
# fetch_openrouter.py's docstring), so it is retired as a GPQA Diamond source:
# not read unless --openrouter asks for it. The values it wrote stay.
OPENROUTER_RETIRED = True
EPOCH_SCRIPT = Path(__file__).resolve().with_name("fetch_epoch.py")
DEFAULT_LLM_JSON = Path(__file__).resolve().with_name("llm.json")
JSON_DUMP_KWARGS = {"indent": 2, "ensure_ascii": False}


class HelpOnErrorArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_help(sys.stderr)
        self.exit(2, f"\nError: {message}\n")


def to_percent(value: Any) -> float | None:
    """Scale an Artificial Analysis 0-1 fraction to a percentage.

    Scaling only: apply_score() rounds every score, from every source, onto the
    benchmark's grid, so nothing rounds on the way in.
    """
    if value is None:
        return None
    return float(value) * 100.0


def to_index(value: Any) -> float | None:
    """Pass an Artificial Analysis index/Elo through unscaled.

    AA-Omniscience (-100..100) and the GDPval-AA and AA-Briefcase Elos are not
    fractions, so to_percent() would multiply them by 100.
    """
    if value is None:
        return None
    return float(value)


def fmt_change_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def normalize_context(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        raw = str(int(value))
    elif isinstance(value, str):
        raw = value.strip().lower()
    else:
        return None

    if not raw:
        return None

    match = re.fullmatch(r"([0-9]+)\s*([kmb]?)", raw)
    if not match:
        return None

    amount = int(match.group(1))
    unit = match.group(2)
    if unit == "b":
        tokens = amount * 1_000_000_000
    elif unit == "m":
        tokens = amount * 1_000_000
    elif unit == "k":
        tokens = amount * 1_000
    else:
        # Bare values are ambiguous; treat large values as raw tokens,
        # otherwise as shorthand for kilotokens (e.g. 262 -> 262k).
        tokens = amount if amount >= 10_000 else amount * 1_000

    # Snap close binary-window aliases from AA pages (e.g. 262k -> 256k).
    if unit in {"", "k"}:
        tokens = snap_context_tokens(tokens)

    return format_context_tokens(tokens)


def print_changes_table(changes: list[tuple[str, str, Any, Any]]) -> None:
    headers = ("MODEL", "BENCHMARK", "VALUE", "UPDATED")
    rows: list[tuple[str, str, str, str]] = [
        (model, benchmark, fmt_change_value(prev_value), fmt_change_value(new_value))
        for model, benchmark, prev_value, new_value in changes
    ]

    data = [headers, *rows]
    widths = [max(len(row[i]) for row in data) for i in range(4)]
    fmt = f"{{:<{widths[0]}}}  {{:<{widths[1]}}}  {{:<{widths[2]}}}  {{:<{widths[3]}}}"

    print(fmt.format(*headers))
    if not rows:
        print(fmt.format("-", "-", "-", "-"))
        return
    for row in rows:
        print(fmt.format(*row))


SCORE_MAPPINGS: dict[str, tuple[tuple[str, ...], Callable[[Any], Any]]] = {
    "terminal_bench_hard": (("terminalbench_hard",), to_percent),
    # AA runs both live Terminal-Bench revisions itself, under its own harness,
    # so each lands in the column its own board also publishes -- the 4.0 one
    # beside fetch_tbench.py's, which AA outranks (_precedence.RANK_AA), and the
    # two disagree by a few points because they are different harnesses over the
    # same task set. Since 2026-10-03 AA's own run outranks the Coding Agent
    # Index (_precedence.RANK_AA), so the model-page value lands wherever both
    # report. The pages' value lands under the first spelling; the v2 API
    # sends "terminalbench_v4_0", the third, and the two agree.
    "terminal_bench_4_0": (("terminalbench_4_0", "terminal_bench_4_0", "terminalbench_v4_0"), to_percent),
    # Intelligence Index v5.0.2 moved AA's own run to 4.1 (the same 66 tasks
    # under 4.1's hardened verifiers); the model pages carry it as
    # "terminalBench41" beside "terminalBench40". It lands in the column
    # tbench.ai's 4.1 board and the Coding Agent Index also feed, above both
    # (_precedence.RANK_AA), as the 4.0 run does in its own column.
    "terminal_bench_4_1": (("terminalbench_4_1", "terminal_bench_4_1", "terminalbench_v4_1"), to_percent),
    "terminal_bench_2_1": (("terminalbench_v2_1",), to_percent),
    # Terminal-Bench-Science 0.1, AA's own run (mini-SWE-agent, pass@1 over
    # three repeats) beside tbench.ai's board, which runs each model under its
    # vendor's agent. Same arrangement as Terminal-Bench 4.0: one column, AA's
    # single harness outranking the board (_precedence.RANK_AA). The page field
    # names no version, so AA_VERSION_GATES holds it to 0.1.
    "terminal_bench_science_0_1": (("terminalbench_science",), to_percent),
    # FrontierCode 2.0, AA's implementation of Cognition's 132-task suite. It
    # lands in the column Cognition's own board feeds, which it outranks, the
    # way AA's Terminal-Bench 4.0 run outranks tbench.ai's: within a couple of
    # points for most models (Opus 5.5 46.4 vs 45.5, GPT-6 Astra 42.4 vs 42.8),
    # further apart for a few. The field spells its revision
    # ("frontierCode20"), so no gate is needed.
    "frontiercode_2_0": (("frontiercode_2_0",), to_percent),
    # FrontierCode 1.1 the same way: AA's run on the 100-task Main set, which
    # is what frontiercode_1_1 holds (Extended has a column of its own and AA
    # does not run it). The field is a bare "frontierCode", so it is gated on
    # the "FrontierCode 1.1" AA's evaluation page names in its title.
    "frontiercode_1_1": (("frontiercode_1_1",), to_percent),
    # AA reports the τ³ Banking domain under the version-less key "tau_banking".
    "tau3_bench_banking": (("tau_banking",), to_percent),
    "tau2_bench_telecom": (("tau2",), to_percent),
    # AutomationBench-AA, which replaced τ³ Banking in AA's Intelligence Index
    # v4.3 (2026-09-07): Zapier's business-workflow benchmark on AA's held-out
    # set, scored with partial credit. Not Zapier's own pass rate, which labs
    # quote under the bare name "AutomationBench" on a different scale.
    # AutomationBench-AA 1.0.x only. AA moved the evaluation to 1.5 in place
    # (December 2026, "not directly comparable"), and the model pages no longer
    # carry the 1.0 field, so nothing feeds this any more: the column keeps the
    # 1.0.x values it holds (see artificialanalysis._PAGE_FLOAT_FIELDS).
    "automation_bench_aa": (("automation_bench_partial_score",), to_percent),
    # ... and 1.5 (100 private tasks, three runs each) in a column of its own,
    # gated on the version the evaluation page states.
    "automation_bench_aa_1_5": (("automation_bench_1_5_partial_score",), to_percent),
    # The other two evaluations Intelligence Index v5.1 brought in (December
    # 2026), off the model pages. FrontierPhysics states no version; GDP.pdf's
    # All-pass is gated on the v1.1 its evaluation page's title names.
    "frontierphysics": (("frontierphysics",), to_percent),
    "gdp_pdf_1_1": (("gdp_pdf_all_pass",), to_percent),
    # AA's independent ITBench implementation; the page reports the SRE track.
    "itbench_aa": (("it_bench_sre",), to_percent),
    "gdpval_aa": (("gdpval",), to_index),
    # AA-Briefcase reports a composite Elo (GPT-5.5 (medium) = 1000), not a fraction.
    "aa_briefcase": (("briefcase",), to_index),
    # AA-Omniscience is versioned in place (v1.1, 2026-10-27, cut the set from
    # 6,000 questions to 3,000), so its three columns are the current
    # version's and are written only while AA's page states it -- see
    # AA_VERSION_GATES. v1's values sit in the archived *_1_0 columns.
    "aa_omniscience_1_1": (("omniscience",), to_index),
    "aa_omniscience_hallucination_1_1": (("omniscience_hallucination_rate",), to_percent),
    # The other half of the same run: correct share before the Omniscience
    # Index nets confident errors off against it. Both halves feed the Trust
    # index, where the accuracy is what stops a model that abstains on
    # everything from topping the hallucination rate.
    "aa_omniscience_accuracy_1_1": (("omniscience_accuracy",), to_percent),
    "aa_lcr": (("lcr",), to_percent),
    # Ai2's IFBench, run independently by AA; the model pages carry it too.
    "ifbench": (("ifbench",), to_percent),
    "critpt": (("critpt",), to_percent),
    # CritPt v2, with a code-execution tool: the full 70 challenges and the
    # 40-challenge hard subset, each its own column and each a different run
    # from the v1 column above (no tools). Gated on the version the page states.
    "critpt_2_0": (("critpt_agentic",), to_percent),
    "critpt_hard_2_0": (("critpt_agentic_hard",), to_percent),
    "aime_2025": (("aime_25",), to_percent),
    # AA runs MMLU-Pro itself; the field is API-only, and the HF cards and
    # evals.report carry the same benchmark for models AA has not run.
    "mmlu_pro": (("mmlu_pro",), to_percent),
    "mmmu_pro": (("mmmu_pro",), to_percent),
    "gpqa_diamond": (("gpqa",), to_percent),
    "livecodebench": (("livecodebench",), to_percent),
    "scicode": (("scicode",), to_percent),
    "hle": (("hle",), to_percent),
    # The index is re-versioned in place as well (v4.3 on 2026-09-07, v5.0 on
    # 2026-10-27, v5.1 in December 2026, each on new components); the API
    # envelope states which version it serves, and only the matching column is
    # written. aa_intelligence_index_5_0 is archived as it stands.
    "aa_intelligence_index_5_1": (("artificial_analysis_intelligence_index",), lambda v: v),
    # AA's six domain indexes, published per model beside the Intelligence
    # Index on its own scale. AA states no version for them, so no gate holds
    # them; a re-versioning shows up in _switch_detector's report instead.
    "aa_finance_index": (("artificial_analysis_finance_and_accounting_index",), lambda v: v),
    "aa_strategy_ops_index": (("artificial_analysis_strategy_and_ops_index",), lambda v: v),
    "aa_legal_index": (("artificial_analysis_legal_index",), lambda v: v),
    "aa_healthcare_index": (("artificial_analysis_healthcare_and_medical_index",), lambda v: v),
    "aa_engineering_index": (("artificial_analysis_engineering_index",), lambda v: v),
    "aa_economics_index": (("artificial_analysis_economics_index",), lambda v: v),
    # Read off the Cyber Index's evaluation page (artificialanalysis.CYBER_INDEX_URL),
    # the only place AA publishes it; 0-100, so it passes through unscaled.
    "aa_cyber_index": (("cyber_index",), to_index),
    # The index's three components, off the same page. Each one's refusal rate
    # rides along into scores_refusal (AA_REFUSAL_RATES).
    "cwe_bench_aa": (("cwe_bench",), to_percent),
    "deepsec_bench_aa": (("deepsec_bench",), to_percent),
    "cybergym_e2e_aa": (("cybergym_e2e",), to_percent),
    # AA-3D's Elo from blind human votes, on its own evaluation page alone
    # (artificialanalysis.AA_3D_URL). Gated on the version the page states.
    "aa_3d": (("aa_3d",), to_index),
}

# Columns AA publishes on an evaluation page and on no model page. Their scores
# are credited to that page, the one a reader can check them on, rather than to
# the model page the rest of the record came from.
AA_EVAL_PAGE_SOURCES: dict[str, str] = {
    **{
        key: canonical(artificialanalysis.CYBER_INDEX_URL)
        for key in ("aa_cyber_index", "cwe_bench_aa", "deepsec_bench_aa", "cybergym_e2e_aa")
    },
    "critpt_2_0": canonical(artificialanalysis.CRITPT_V2_URL),
    "aa_3d": canonical(artificialanalysis.AA_3D_URL),
}

# Columns whose AA run scores a refusal as a failure, and the AA field holding
# the share of tasks the model refused. Stored per model in scores_refusal as a
# percentage beside the score, so a reader can tell a model that could not do
# the task from one that would not.
AA_REFUSAL_RATES: dict[str, str] = {
    "cwe_bench_aa": "cwe_bench_refusal_rate",
    "deepsec_bench_aa": "deepsec_bench_refusal_rate",
    "cybergym_e2e_aa": "cybergym_e2e_refusal_rate",
}


def record_refusal_rate(
    model: dict[str, Any], key: str, evaluations: dict[str, Any], url: str
) -> None:
    """Store AA's refusal rate for key, if the score is AA's own run.

    A rate describes one run, so it is kept only while scores_source credits
    that run's page: where a lower-ranked source kept its value, or AA sent the
    score without a rate, nothing is written for it.
    """
    if key not in AA_REFUSAL_RATES:
        return
    if (model.get("scores_source") or {}).get(key) != canonical(url):
        return
    rate = evaluations.get(AA_REFUSAL_RATES[key])
    refusals = model.get("scores_refusal")
    if is_number(rate):
        if not isinstance(refusals, dict):
            refusals = model["scores_refusal"] = {}
        refusals[key] = round(float(rate) * 100.0, 1)
    elif isinstance(refusals, dict):
        refusals.pop(key, None)


def prune_refusal_rates(doc: dict[str, Any]) -> None:
    """Drop refusal rates whose score is gone or now credited to another page.

    Run once every source has written: a rate outlives its score only if the
    score was cleared, replaced by another fetcher, or edited by hand, and in
    each case it no longer describes the number beside it.
    """
    for model in doc.get("models", []):
        refusals = model.get("scores_refusal")
        if not isinstance(refusals, dict):
            continue
        scores = model.get("scores") or {}
        sources = model.get("scores_source") or {}
        for key in list(refusals):
            if (
                scores.get(key) is None
                or key not in AA_EVAL_PAGE_SOURCES
                or sources.get(key) != AA_EVAL_PAGE_SOURCES[key]
                or not is_number(refusals[key])
            ):
                del refusals[key]
        if not refusals:
            del model["scores_refusal"]

# Per-score source pages live in _precedence.py, next to the rank each source
# carries: the page a score is attributed to and the authority that attribution
# confers are the same fact, and stating them apart invites them to drift. Both
# are read from the fetch_*.py constants (the fill_source_urls.py rule).


def aa_model_page_url(aa_slug: str) -> str:
    return canonical(artificialanalysis.MODEL_PAGE_URL.format(aa_slug))


def parse_args() -> argparse.Namespace:
    parser = HelpOnErrorArgumentParser(
        description="Update benchmark JSON scores by querying artificialanalysis.py and the benchmark leaderboard scrapers."
    )
    parser.add_argument(
        "json_file",
        nargs="?",
        default=str(DEFAULT_LLM_JSON),
        help='Path to JSON file to read/update (default: "./llm.json" next to this script)',
    )
    parser.add_argument(
        "--write",
        "-w",
        action="store_true",
        help="Write changes back to the input JSON file (default is dry-run).",
    )
    parser.add_argument(
        "--fill-source-urls",
        action="store_true",
        help=(
            "Backfill missing scores_source URLs instead of updating scores: "
            "for each source, in the usual order, attribute its page to every "
            "stored score its freshly fetched value equals, only where no URL "
            "is stored yet. Scores and dates are not touched. Respects the "
            "--skip-* flags and -w."
        ),
    )
    parser.add_argument(
        "--skip-aa",
        action="store_true",
        help="Skip fetching scores from artificialanalysis.py.",
    )
    parser.add_argument(
        "--skip-aa-coding-agents",
        action="store_true",
        help="Skip fetching scores from the AA Coding Agent Index.",
    )
    parser.add_argument(
        "--skip-osworld",
        action="store_true",
        help="Skip fetching OSWorld-Verified and OSWorld 2.0 scores.",
    )
    parser.add_argument(
        "--skip-huggingface",
        action="store_true",
        help="Skip fetching scores and fallback parameter counts from huggingface.",
    )
    parser.add_argument(
        "--skip-toolathlon",
        action="store_true",
        help="Skip fetching scores from toolathlon.",
    )
    parser.add_argument(
        "--skip-mcp-atlas",
        action="store_true",
        help="Skip fetching scores from the Scale Labs MCP-Atlas leaderboard.",
    )
    parser.add_argument(
        "--skip-swe-bench-pro-v2",
        action="store_true",
        help="Skip fetching scores from the Scale Labs SWE-Bench Pro V2 leaderboard.",
    )
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Skip filling the models' vision field from OpenRouter, llm-stats "
        "and the weights repos (Artificial Analysis' answer still lands with its pass).",
    )
    parser.add_argument(
        "--skip-zerobench",
        action="store_true",
        help="Skip fetching scores from the ZeroBench leaderboard.",
    )
    parser.add_argument(
        "--skip-arena",
        action="store_true",
        help="Skip fetching Arena leaderboard scores from its Hugging Face dataset.",
    )
    parser.add_argument(
        "--skip-arc-prize",
        action="store_true",
        help="Skip fetching ARC-AGI-1, -2 and -3 scores from ARC Prize's leaderboard.",
    )
    parser.add_argument(
        "--skip-cybergym",
        action="store_true",
        help="Skip fetching CyberGym and ExploitGym scores from cybergym.io.",
    )
    parser.add_argument(
        "--skip-sec-bench",
        action="store_true",
        help="Skip fetching scores from the SEC-bench Pro leaderboard.",
    )
    parser.add_argument(
        "--skip-deepcve",
        action="store_true",
        help="Skip fetching scores from the DeepCVE leaderboard.",
    )
    parser.add_argument(
        "--skip-hle-diamond",
        action="store_true",
        help="Skip fetching HLE-Diamond scores from lastexam.ai.",
    )
    parser.add_argument(
        "--skip-bfcl",
        action="store_true",
        help="Skip fetching scores from the Berkeley Function-Calling Leaderboard.",
    )
    parser.add_argument(
        "--skip-deepswe",
        action="store_true",
        help="Skip fetching scores from deepswe.",
    )
    parser.add_argument(
        "--skip-datacurve",
        action="store_true",
        help="Skip fetching DeepSWE scores from deepswe.datacurve.ai.",
    )
    parser.add_argument(
        "--skip-frontierswe",
        action="store_true",
        help="Skip fetching scores from frontierswe.",
    )
    parser.add_argument(
        "--skip-programbench",
        action="store_true",
        help="Skip fetching scores from the ProgramBench leaderboard.",
    )
    parser.add_argument(
        "--skip-swe-sweep",
        action="store_true",
        help="Skip fetching scores from the SWE-sweep leaderboard.",
    )
    parser.add_argument(
        "--skip-gamedevbench",
        action="store_true",
        help="Skip fetching scores from the GameDevBench leaderboard.",
    )
    parser.add_argument(
        "--skip-design-arena",
        action="store_true",
        help="Skip fetching Design Arena's game and 3D ratings from OpenRouter's catalogue.",
    )
    parser.add_argument(
        "--skip-minebench",
        action="store_true",
        help="Skip fetching scores from the MineBench leaderboard.",
    )
    parser.add_argument(
        "--skip-gameatlas",
        action="store_true",
        help="Skip fetching scores from the GameAtlas leaderboard.",
    )
    parser.add_argument(
        "--skip-blenderworld",
        action="store_true",
        help="Skip fetching scores from the BlenderWorld leaderboard.",
    )
    parser.add_argument(
        "--skip-worlds-arena",
        action="store_true",
        help="Skip fetching scores from the LLM 3D Worlds Arena leaderboard.",
    )
    parser.add_argument(
        "--skip-hy3duniverse",
        action="store_true",
        help="Skip fetching scores from the Hy3DUniverse leaderboard.",
    )
    parser.add_argument(
        "--skip-kernelbench",
        action="store_true",
        help="Skip fetching scores from the kernelbench.com leaderboard.",
    )
    parser.add_argument(
        "--skip-real-swe",
        action="store_true",
        help="Skip fetching scores from the Real-SWE leaderboard.",
    )
    parser.add_argument(
        "--skip-tbench",
        action="store_true",
        help=(
            "Skip fetching Terminal-Bench 4.1, 4.0, 3.0, 2.1 and 2.0 and "
            "Terminal-Bench-Science 0.1 scores from tbench.ai."
        ),
    )
    parser.add_argument(
        "--skip-agents-last-exam",
        action="store_true",
        help="Skip fetching Agents' Last Exam scores from agents-last-exam.org.",
    )
    parser.add_argument(
        "--skip-frontiercode",
        action="store_true",
        help="Skip fetching scores from cognition.com/frontiercode.",
    )
    parser.add_argument(
        "--skip-swe-atlas",
        action="store_true",
        help="Skip fetching scores from SWE Atlas.",
    )
    parser.add_argument(
        "--skip-evals-report",
        action="store_true",
        help="Skip fetching scores from evals.report.",
    )
    parser.add_argument(
        "--skip-vals",
        action="store_true",
        help="Skip fetching scores from vals.ai.",
    )
    parser.add_argument(
        "--skip-swe-marathon",
        action="store_true",
        help="Skip fetching scores from swe-marathon.org.",
    )
    parser.add_argument(
        "--skip-spheron",
        action="store_true",
        help="Skip fetching VRAM estimates from Spheron.",
    )
    parser.add_argument(
        "--skip-llmstats",
        action="store_true",
        help="Skip fetching scores from llm-stats.com.",
    )
    parser.add_argument(
        "--skip-openrouter",
        action="store_true",
        help="Skip fetching GPQA Diamond scores from OpenRouter's model pages. "
        "A no-op while OPENROUTER_RETIRED holds: the source is skipped anyway.",
    )
    parser.add_argument(
        "--openrouter",
        action="store_true",
        help="Read OpenRouter's model pages although the source is retired "
        "(OPENROUTER_RETIRED): it fails until they publish gpqa_diamond again.",
    )
    parser.add_argument(
        "--skip-epoch",
        action="store_true",
        help="Skip fetching scores from Epoch AI's Benchmarking Hub.",
    )
    return parser.parse_args()


def skip_retired_sources(args: argparse.Namespace) -> None:
    """Skip a retired source unless the run asked for it by name."""
    if OPENROUTER_RETIRED and not args.openrouter:
        args.skip_openrouter = True


def unique_names(models: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for model in models:
        name = model.get("name")
        if isinstance(name, str) and name and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def build_list_models_cmd(aa_script: Path) -> list[str]:
    # JSON, so the listing carries what each slug is today (AA's name for it),
    # which check_aa_checkpoints() needs before anything is read.
    return [sys.executable, str(aa_script), "--list-models", "-o", "json"]


def build_fetch_data_cmd(aa_script: Path, slugs: list[str]) -> list[str]:
    cmd = [sys.executable, str(aa_script), "-o", "json"]
    for slug in slugs:
        cmd.extend(["-m", slug])
    return cmd


# Fetcher subprocesses started ahead of need, keyed by their exact command.
# The fetchers read unrelated hosts and none depends on another's output, so
# prefetch() starts them all at once and each fetch_*_data() below collects its
# result as it reaches it; run one after another they were most of update.py's
# wall time, spent waiting on the network. Output goes to temporary files
# rather than pipes, so a chatty fetcher never stalls on a full pipe while
# nothing is reading it yet.
_PREFETCHED: dict[tuple[str, ...], tuple[subprocess.Popen, Any, Any, float]] = {}

# Seconds one fetcher may run, from launch, before it is killed and its source
# counted as failed. Without it a fetcher hung on a dead host holds update.py
# until the workflow's own timeout kills the job, and then nothing is written.
FETCH_TIMEOUT_VAR = "AI_BENCH_FETCH_TIMEOUT"
DEFAULT_FETCH_TIMEOUT = 900


def fetch_timeout() -> float:
    try:
        return float(os.getenv(FETCH_TIMEOUT_VAR, str(DEFAULT_FETCH_TIMEOUT)))
    except ValueError:
        return float(DEFAULT_FETCH_TIMEOUT)


def _timed_out(cmd: list[str], limit: float) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        cmd, -9, "", f"TimeoutError: killed after {limit:.0f}s ({FETCH_TIMEOUT_VAR})"
    )


def _kill_prefetched() -> None:
    """Stop fetchers nobody will collect -- a run that died early, or ^C."""
    for proc, out, err, _started in _PREFETCHED.values():
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        out.close()
        err.close()
    _PREFETCHED.clear()


def prefetch(cmds: list[list[str]]) -> None:
    """Start every fetcher command now; run_fetch() collects the results."""
    if not _PREFETCHED and cmds:
        atexit.register(_kill_prefetched)
    for cmd in cmds:
        key = tuple(cmd)
        if key in _PREFETCHED:
            continue
        out = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        err = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=out, stderr=err, text=True)
        _PREFETCHED[key] = (proc, out, err, time.monotonic())


def _collect(
    entry: tuple[subprocess.Popen, Any, Any, float]
) -> subprocess.CompletedProcess[str]:
    proc, out, err, started = entry
    try:
        limit = fetch_timeout()
        try:
            returncode = proc.wait(timeout=max(0.0, limit - (time.monotonic() - started)))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return _timed_out(list(proc.args), limit)
        out.seek(0)
        err.seek(0)
        return subprocess.CompletedProcess(proc.args, returncode, out.read(), err.read())
    finally:
        out.close()
        err.close()


def run_fetch(cmd: list[str], label: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run one fetcher, reporting on stderr what it cost.

    The commands are all listed up front, before any of them runs, so the
    listing says nothing about where a run's minutes went -- and a reader
    watching a log sees a stall with no fetcher's name against it. Worse in
    CI, where this script's stdout is a pipe and therefore block-buffered:
    the listing arrives in whatever chunk the buffer flushes, so a gap after
    one of those lines belongs to no particular source, though it reads
    exactly like the fetcher named just above it hanging.

    The timings go to stderr, which Python keeps line-buffered whether or not
    it is a terminal, so they show up as each fetcher finishes rather than at
    exit. That also leaves stdout as the report proper, for a run that pipes
    it somewhere.

    `label` is for the two commands that share a script name: the AA slug list
    and the AA score fetch would otherwise both report as artificialanalysis.py.

    A command prefetch() already started is collected rather than run again.
    Its line reports how long this process actually waited for it -- with the
    fetchers running side by side the waits, not the run times, are what add
    up to update.py's wall time.
    """
    name = label or Path(cmd[1]).name
    entry = _PREFETCHED.pop(tuple(cmd), None)
    if entry is not None:
        waited_from = time.monotonic()
        proc = _collect(entry)
        waited = time.monotonic() - waited_from
        # The fetcher may have finished long before it was asked for, so the
        # launch-to-collect span is an upper bound on its run time.
        print(
            f"  {name}: waited {waited:.1f}s (concurrent; collected "
            f"{time.monotonic() - entry[3]:.1f}s after launch)",
            file=sys.stderr,
        )
        return proc
    started = time.monotonic()
    try:
        limit = fetch_timeout()
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=limit)
        except subprocess.TimeoutExpired:
            return _timed_out(cmd, limit)
    finally:
        # In a finally, so an interrupted or unlaunchable fetcher is timed
        # too: how long a dead one took before giving up -- a timeout, a
        # retry loop -- is exactly what a reader is after.
        print(f"  {name}: {time.monotonic() - started:.1f}s", file=sys.stderr)


# AA slug -> the name AA lists it under this run, filled by
# fetch_available_slugs(). Empty until then, or when the listing came as bare
# slugs; load_aa_model_names() (yesterday's published list) stands in.
AA_LISTED_NAMES: dict[str, str] = {}


def parse_model_listing(stdout: str) -> tuple[set[str], dict[str, str]]:
    """(slugs, slug -> name) out of ``--list-models``, JSON or one slug a line."""
    text = stdout.strip()
    if text.startswith("["):
        slugs: set[str] = set()
        names: dict[str, str] = {}
        for entry in json.loads(text):
            if not isinstance(entry, dict):
                continue
            slug, name = entry.get("slug"), entry.get("name")
            if isinstance(slug, str) and slug:
                slugs.add(slug)
                if isinstance(name, str) and name:
                    names[slug] = name
        return slugs, names
    return {line.strip() for line in text.splitlines() if line.strip()}, {}


def fetch_available_slugs(aa_script: Path) -> set[str]:
    cmd = build_list_models_cmd(aa_script)
    proc = run_fetch(cmd, "artificialanalysis.py --list-models")
    if proc.returncode != 0:
        raise RuntimeError(f"artificialanalysis.py --list-models failed ({proc.returncode}): {proc.stderr.strip()}")
    slugs, names = parse_model_listing(proc.stdout)
    AA_LISTED_NAMES.clear()
    AA_LISTED_NAMES.update(names)
    return slugs


# Columns AA re-versions in place, and how this run learns which version AA is
# serving. Neither record says: on 2026-10-27 AA moved the Intelligence Index to
# v5.0 and AA-Omniscience to v1.1, the refresh kept writing into the same
# columns, and each was left holding two versions -- 38 index values on v5.0
# beside 133 on v4.x, a scale apart. So each versioned column names the
# version it holds, and is written only while AA states that version: the
# index's from the API envelope (intelligence_index_version), Omniscience's
# from its evaluation page. A different version, or none stated, writes
# nothing to the column and is reported -- a new version needs a column of its
# own, and the old one is archived as it stands.
AA_VERSION_GATES: dict[str, tuple[str, tuple[str, ...]]] = {
    # gate name -> (the version the columns hold, the columns)
    "intelligence_index": ("5.1", ("aa_intelligence_index_5_1",)),
    "omniscience": ("1.1", (
        "aa_omniscience_1_1", "aa_omniscience_accuracy_1_1", "aa_omniscience_hallucination_1_1",
    )),
    # The other evaluations AA versions in their page titles. Each of these
    # columns switched in place before the gates existed -- AA-LCR to v1.1 on
    # 2026-09-04, GDPval-AA's re-anchored v2.1 on 2026-09-19 -- re-scoring
    # nearly the whole column at once, so it stayed one measurement; the next
    # switch stops at the gate instead.
    "gdpval": ("2.1", ("gdpval_aa",)),
    "lcr": ("1.1", ("aa_lcr",)),
    "briefcase": ("1.1", ("aa_briefcase",)),
    # The page field is a bare "terminalBenchScience", so a 0.2 re-run would
    # arrive under the same name; the evaluation page's title says which.
    "terminal_bench_science": ("0.1", ("terminal_bench_science_0_1",)),
    "critpt": ("2.0", ("critpt_2_0", "critpt_hard_2_0")),
    "frontiercode": ("1.1", ("frontiercode_1_1",)),
    # Both moved in place with Intelligence Index v5.1 (December 2026), and the
    # model pages' fields name neither version.
    "automationbench": ("1.5", ("automation_bench_aa_1_5",)),
    "gdp_pdf": ("1.1", ("gdp_pdf_1_1",)),
    # v2 (new tasks, a GPU sandbox, failed tasks counted as losses) replaced v1
    # on the same page; AA says the two ratings are not comparable.
    "aa_3d": ("2.0", ("aa_3d",)),
}
# Gates read off an evaluation page's text rather than the API: gate name ->
# (the page, the pattern its version label follows).
AA_PAGE_VERSIONS: dict[str, tuple[str, re.Pattern[str]]] = {
    "omniscience": (
        "https://artificialanalysis.ai/evaluations/omniscience",
        re.compile(r"AA-Omniscience v(\d+(?:\.\d+)*)"),
    ),
    "gdpval": (
        "https://artificialanalysis.ai/evaluations/gdpval-aa",
        re.compile(r"GDPval-AA v(\d+(?:\.\d+)*)"),
    ),
    "lcr": (
        "https://artificialanalysis.ai/evaluations/artificial-analysis-long-context-reasoning",
        re.compile(r"AA-LCR v(\d+(?:\.\d+)*)"),
    ),
    "briefcase": (
        "https://artificialanalysis.ai/evaluations/aa-briefcase",
        re.compile(r"AA-Briefcase v(\d+(?:\.\d+)*)"),
    ),
    # "Terminal-Bench-Science 0.1" in the title; the methodology also cites
    # the task release ("0.1.0"), which the lookahead keeps out of the count.
    "terminal_bench_science": (
        "https://artificialanalysis.ai/evaluations/terminal-bench-science",
        re.compile(r"Terminal-Bench-Science v?(\d+\.\d+)(?![.\d])"),
    ),
    # "CritPt v2" in the title; the one "CritPt v1" in the background text is
    # outvoted by the most-cited rule.
    "critpt": (
        "https://artificialanalysis.ai/evaluations/critpt-v2",
        re.compile(r"CritPt v(\d+(?:\.\d+)*)"),
    ),
    # The page's own title only: its navigation names FrontierCode 2.0 too.
    "frontiercode": (
        "https://artificialanalysis.ai/evaluations/frontiercode",
        re.compile(r"FrontierCode (\d+\.\d+) Benchmark \| Artificial Analysis"),
    ),
    # The title names no version; the methodology and changelog do, "1.5"
    # most often (the "1.0.6 -> 1.5" changelog line cites the old one once).
    "automationbench": (
        "https://artificialanalysis.ai/evaluations/automationbench-aa",
        re.compile(r"AutomationBench-AA v?(\d+\.\d+(?:\.\d+)?)(?![\d.])"),
    ),
    # The title: "GDP.pdf v1.1 Benchmark | Artificial Analysis". The changelog
    # text names v1.0 too.
    "gdp_pdf": (
        "https://artificialanalysis.ai/evaluations/gdp-pdf",
        re.compile(r"GDP\.pdf v(\d+\.\d+) Benchmark \| Artificial Analysis"),
    ),
    "aa_3d": (artificialanalysis.AA_3D_URL, re.compile(r"AA-3D v(\d+(?:\.\d+)*)")),
}
AA_OMNISCIENCE_URL = AA_PAGE_VERSIONS["omniscience"][0]
# What AA stated this run, filled in as the data is read: gate name -> version.
AA_STATED_VERSIONS: dict[str, str | None] = {}


def version_label(value: Any) -> str | None:
    """4.1 / "4.1" / "v5" / 5 -> "4.1" / "4.1" / "5.0" / "5.0"; None if unstated."""
    if isinstance(value, bool) or value is None:
        return None
    numbers = re.findall(r"\d+", str(value))
    if not numbers:
        return None
    return ".".join(numbers if len(numbers) > 1 else [numbers[0], "0"])


def aa_page_version(gate: str, fetch_text=None) -> str | None:
    """The version an AA evaluation page names for itself, the most-cited one."""
    url, pattern = AA_PAGE_VERSIONS[gate]
    fetch_text = fetch_text or artificialanalysis._fetch_rsc_text
    text = fetch_text(url)
    if not text:
        return None
    found = pattern.findall(text)
    if not found:
        return None
    return version_label(max(set(found), key=found.count))


def aa_omniscience_version(fetch_text=None) -> str | None:
    """The AA-Omniscience version AA's evaluation page names."""
    return aa_page_version("omniscience", fetch_text)


def aa_blocked_columns(stated: dict[str, str | None]) -> dict[str, str]:
    """Columns this run must not write, each with the reason it is held back."""
    blocked: dict[str, str] = {}
    for gate, (expected, columns) in AA_VERSION_GATES.items():
        got = stated.get(gate)
        if got == expected:
            continue
        reason = (
            f"AA states {gate} version {got}, which llm.json has no column for"
            if got else f"AA stated no {gate} version this run"
        ) + f" ({', '.join(columns)} hold{'s' if len(columns) == 1 else ''} {expected}); not written"
        for column in columns:
            blocked[column] = reason
    return blocked


def fetch_aa_data(aa_script: Path, slugs: list[str]) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_data_cmd(aa_script, slugs)
    proc = run_fetch(cmd, "artificialanalysis.py -o json")
    if proc.returncode != 0:
        raise RuntimeError(f"artificialanalysis.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    AA_STATED_VERSIONS["intelligence_index"] = version_label(
        payload.get("intelligence_index_version")
    )
    for gate, (url, _pattern) in AA_PAGE_VERSIONS.items():
        try:
            AA_STATED_VERSIONS[gate] = aa_page_version(gate)
        except Exception as exc:  # a page that cannot be read states nothing
            print(f"  warning: could not read {url}: {exc}", file=sys.stderr)
            AA_STATED_VERSIONS[gate] = None
    data = payload.get("data", [])
    by_slug: dict[str, dict[str, Any]] = {}
    for row in data:
        slug = row.get("slug")
        if isinstance(slug, str) and slug:
            by_slug[slug] = row
    return by_slug


# Artificial Analysis runs one model several ways -- "GLM-4.6 (Reasoning)" and
# "GLM-4.6 (Non-reasoning)", "GPT-5.6 Sol (max)" down to "(low)" -- and gives
# each run its own slug. Which run the bare slug is was AA's choice and differs
# from model to model (glm-4-6 is the non-reasoning run, gpt-oss-120b the high
# one), so reading the bare slug put max-effort reasoning runs and
# non-reasoning runs side by side in one column. The policy instead: a row reads
# its model's highest-effort reasoning run, the bare slug on a tie.
AA_PUBLISHED_MODELS = Path(__file__).resolve().parent / "_aa" / "models.json"

# Slug suffixes that name a run of the same checkpoint rather than another
# model: "glm-4-6-reasoning" is GLM-4.6 run another way, "deepseek-v4-flash-0420"
# is a different checkpoint and never a candidate.
AA_EFFORT_RANKS = {
    "non-reasoning": 0,
    "minimal": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
    "reasoning": 4,
    "thinking": 4,
    "xhigh": 5,
    "max": 6,
}
# A run AA names without an effort, "(Reasoning)" or nothing at all, is its
# default reasoning run.
AA_DEFAULT_EFFORT = 4
_EFFORT_WORD = re.compile(r"\b(minimal|low|medium|xhigh|high|max)\b")


def load_aa_model_names(path: Path = AA_PUBLISHED_MODELS) -> dict[str, str]:
    """AA slug -> display name, from the list the refresh publishes to _aa/."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    names: dict[str, str] = {}
    for entry in payload.get("models", []) if isinstance(payload, dict) else []:
        if isinstance(entry, dict):
            slug, name = entry.get("slug"), entry.get("name")
            if isinstance(slug, str) and isinstance(name, str) and name:
                names[slug] = name
    return names


def aa_name_effort(name: str) -> int:
    """How hard the run an AA display name describes thinks, 0 = not at all."""
    detail = " ".join(re.findall(r"\(([^)]*)\)", name)).lower()
    if re.search(r"non[- ]reasoning", detail):
        return 0
    levels = [AA_EFFORT_RANKS[word] for word in _EFFORT_WORD.findall(detail)]
    return max(levels) if levels else AA_DEFAULT_EFFORT


def aa_variant_siblings(slug: str, available_slugs: set[str]) -> dict[str, str]:
    """AA slugs that are another run of `slug`'s model, mapped to their suffix."""
    return {
        f"{slug}-{suffix}": suffix
        for suffix in AA_EFFORT_RANKS
        if f"{slug}-{suffix}" in available_slugs
    }


def pick_aa_variant(
    slug: str, available_slugs: set[str], claimed: set[str], aa_names: dict[str, str]
) -> str:
    """The AA slug the variant policy reads for the llm.json row `slug`.

    A sibling that is an llm.json row of its own is that row's to read. Effort
    comes from the display name when the published list has one, else from the
    slug's suffix; a bare slug with no name is AA's default run, which yields
    only to a "-reasoning"/"-thinking" sibling, since that sibling existing is
    what says the bare slug is the non-reasoning run.
    """
    siblings = {
        sibling: suffix
        for sibling, suffix in aa_variant_siblings(slug, available_slugs).items()
        if sibling not in claimed
    }
    if not siblings:
        return slug

    if slug in aa_names:
        own = aa_name_effort(aa_names[slug])
    elif any(suffix in {"reasoning", "thinking"} for suffix in siblings.values()):
        own = 0
    else:
        return slug

    best, best_effort = slug, own
    for sibling in sorted(siblings):
        name = aa_names.get(sibling)
        effort = aa_name_effort(name) if name else AA_EFFORT_RANKS[siblings[sibling]]
        if effort > best_effort:
            best, best_effort = sibling, effort
    return best


def resolve_aa_slugs(
    slugs: list[str],
    available_slugs: set[str],
    mapping_path: Path,
    aa_names: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    """AA slugs to read per llm.json model, highest priority first.

    A mapping entry is a reviewer's decision and is read as written: usually
    one slug, sometimes several when Artificial Analysis tracks the same model
    under more than one, each carrying a different slice of the benchmarks. A
    model's own slug leads unless the entry places it somewhere else.

    A model without an entry reads its own slug, or -- when AA also runs it
    another way -- whichever run pick_aa_variant() chooses.

    Except where another row's entry claims that slug: AA moves a bare slug
    onto a model's newest checkpoint (``deepseek-v4-1-flash`` became the 1214
    release), and the row for that checkpoint is then mapped onto it. The row
    that shares the slug's name is another checkpoint and must not read it as
    well -- not by default, and not ahead of its own entry.
    """
    llm_to_aa = load_llm_to_aa_slugs(mapping_path)
    taken = {
        aa_slug for name, aa_slugs in llm_to_aa.items() for aa_slug in aa_slugs
    }

    def claimed_elsewhere(slug: str) -> bool:
        return slug in taken and slug not in llm_to_aa.get(slug, [])

    claimed = set(slugs) | taken
    names = aa_names or {}
    resolved: dict[str, list[str]] = {}
    for slug in slugs:
        if slug not in llm_to_aa:
            if slug in available_slugs and not claimed_elsewhere(slug):
                resolved[slug] = [pick_aa_variant(slug, available_slugs, claimed - {slug}, names)]
            continue
        candidates = [
            mapped for mapped in llm_to_aa[slug] if mapped in available_slugs
        ]
        if slug in available_slugs and slug not in candidates and not claimed_elsewhere(slug):
            candidates.insert(0, slug)
        if candidates:
            resolved[slug] = candidates
    return resolved


def settled_by_hand(mapping_path: Path) -> set[str]:
    """Rows a reviewer marked rather than mapped (``__unmappable__``, closed
    weights): the checkpoint check leaves them alone. A parked ``__pending__``
    is not a decision."""
    return {
        name
        for name, value in load_raw_llm_to_aa(mapping_path).items()
        if any(v in SENTINELS and v != PENDING for v in ([value] if isinstance(value, str) else value))
    }


def check_aa_checkpoints(
    doc: dict[str, Any],
    resolved: dict[str, list[str]],
    aa_names: dict[str, str],
    mapping_path: Path,
    *,
    write: bool = True,
) -> list[_aa_checkpoints.Finding]:
    """Rows reading another checkpoint than their own; fixed in the mapping.

    AA moves slugs between checkpoints without notice -- the bare
    ``deepseek-v4-1-flash`` turned from the 0910 release into the 1214 one --
    and only the name AA gives the slug says so. _aa_checkpoints compares that
    name with each row, and every finding it can resolve is written to the
    mapping, so the caller resolves again and reads the right slugs this run.
    """
    findings = _aa_checkpoints.audit(
        doc.get("models", []),
        {row: slugs[0] for row, slugs in resolved.items() if slugs},
        aa_names,
        skip=settled_by_hand(mapping_path),
        effort=aa_name_effort,
    )
    fixes = {f.row: f.target for f in findings if f.fixable}
    for finding in findings:
        print(f"  AA checkpoint: {finding.describe()}", file=sys.stderr)
    if fixes and write:
        for row, (old, new) in apply_checkpoint_fixes(fixes, mapping_path).items():
            print(f"  AA checkpoint: mapped {row} -> {new} (was {old})", file=sys.stderr)
    return findings


def verify_aa_pages(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    resolved: dict[str, list[str]],
    aa_names: dict[str, str],
    mapping_path: Path,
) -> set[str]:
    """Hold back the rows whose model page states another checkpoint.

    The listing can lag the page: AA has served a page that already names the
    new checkpoint while the API still lists the slug under the old name. The
    page is what the scores are read from, so what it says it is -- its record's
    name, else its title -- overrides the listing here. A row that then reads
    another checkpoint gets no AA scores this run, and its mapping is fixed for
    the next one. Returns the rows held back.
    """
    stated = dict(aa_names)
    for row, record in by_slug.items():
        lead = (resolved.get(row) or [None])[0]
        identity = record.get("page_identity") or {}
        says = identity.get("name") or identity.get("title")
        if not lead or record.get("slug") != lead or not isinstance(says, str):
            continue
        listed = aa_names.get(lead)
        if _aa_checkpoints.name_tag(says) != _aa_checkpoints.name_tag(listed):
            print(
                f"  AA checkpoint: the page for {lead} states {says!r}, the listing {listed!r}",
                file=sys.stderr,
            )
        stated[lead] = says
    if stated == aa_names:
        return set()
    held = {
        f.row for f in check_aa_checkpoints(doc, resolved, stated, mapping_path)
        if f.lead is not None and f.row in by_slug
    }
    for row in sorted(held):
        by_slug.pop(row, None)
        print(f"  AA checkpoint: {row} gets no AA scores this run", file=sys.stderr)
    return held


def aa_value_missing(value: Any) -> bool:
    # AA reports an untested benchmark as null. A 0 is a measurement -- CritPt
    # and ZeroBench floors are real -- and is kept like any other score.
    if isinstance(value, bool):
        return False
    return value is None or value == ""


def aa_field_missing(value: Any) -> bool:
    # Model fields (context, params) are a different matter: a 0 there is AA
    # not knowing, never a model with no context window.
    if isinstance(value, bool):
        return False
    return aa_value_missing(value) or value == 0


def merge_aa_models(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Fold the AA records of one model into one, earlier records winning.

    The leading record decides every value it measured; the rest only fill the
    gaps it leaves, per benchmark rather than per record. "_eval_origins"
    remembers which record's AA slug supplied each evaluation, so the source
    URL can point at the model page the number actually sits on.
    """
    merged = dict(records[0])
    evaluations = dict(merged.get("evaluations") or {})
    origins = {key: merged.get("slug") for key in evaluations}
    for record in records[1:]:
        for key, value in record.items():
            if key == "evaluations":
                continue
            if aa_field_missing(merged.get(key)) and not aa_field_missing(value):
                merged[key] = value
        for key, value in (record.get("evaluations") or {}).items():
            if aa_value_missing(evaluations.get(key)) and not aa_value_missing(value):
                evaluations[key] = value
                origins[key] = record.get("slug")
    if evaluations:
        merged["evaluations"] = evaluations
    merged["_eval_origins"] = origins
    merged["_aa_slugs"] = [record.get("slug") for record in records]
    # Complete only if every page was read: a gap from a page that failed to
    # load is not AA saying it has no number.
    merged["page_read"] = all(record.get("page_read", True) is not False for record in records)
    return merged


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def keep_best_row(
    by_slug: dict[str, dict[str, Any]],
    slug: str,
    row: dict[str, Any],
    score_key: str,
) -> None:
    """Keep the higher-scoring row when several source rows fold onto one slug.

    The mapping files fold a model's variants -- a base row and its "[high]"
    sibling, or one label spelled two ways -- onto a single llm.json slug. Which
    row is read must not depend on the leaderboard's own ordering, so the best
    reported run wins, the rule the swe-atlas, evals.report and SWE-Marathon
    ingests already apply.
    """
    current = by_slug.get(slug)
    if current is None:
        by_slug[slug] = row
        return
    new_score = row.get(score_key)
    if not is_number(new_score):
        return
    old_score = current.get(score_key)
    if not is_number(old_score) or new_score > old_score:
        by_slug[slug] = row


def revision_model_count(by_key: dict[str, dict[str, dict[str, Any]]]) -> int:
    """Distinct models a revision-split source matched, across all its columns."""
    return len({slug for by_slug in by_key.values() for slug in by_slug})


def revision_breakdown(by_key: dict[str, dict[str, dict[str, Any]]]) -> str:
    """" (key: n, key: n)" for the summary line, or "" for a source that filled nothing."""
    if not by_key:
        return ""
    parts = ", ".join(f"{key}: {len(by_key[key])}" for key in sorted(by_key))
    return f" ({parts})"


# Values apply_score() refused this run -- out of range, or not a number. The
# run carries on without them and main() exits non-zero listing them.
REJECTED_SCORES: list[str] = []


@dataclass
class RunReports:
    """What this run's fetchers reported, for replacing scores a source dropped.

    apply_score() never overwrites with null, so a score its source stops
    listing -- the model removed from the board, or re-run under a new label --
    would otherwise sit behind that source's rank for good (issue #226). It is
    never withdrawn; instead, once its page has been read in this run and did
    not report it, any other fetcher reporting that score in the same run may
    replace it, whatever the two ranks. Only a page a fetcher writes counts
    (_precedence.is_fetcher_source): a custom source is replaceable anyway.

    Everything here is one run's: a page is "read" only if it produced a row in
    this process, so a fetch that failed or was skipped drops nothing, and a
    write refused in one run is never applied by a later one. A fetcher that
    failed partway drops nothing either: every page its failed step read, and
    any page it reports it could read only in part, is in failed_pages.
    """

    # Canonical pages some fetcher read at least one row from this run.
    read_pages: set[str] = field(default_factory=set)
    # Pages whose read failed partway: what they did not report proves nothing.
    failed_pages: set[str] = field(default_factory=set)
    # benchmark -> pages read this run through a feed that carried that
    # benchmark for no model at all (AA's API-only fields when the API sent
    # none of them): silence there says nothing about the page.
    blind: dict[str, set[str]] = field(default_factory=dict)
    # Pages read by the ingest step now running, so a failure can mark them.
    step_pages: set[str] = field(default_factory=set)
    # (model, benchmark) -> canonical pages that reported a number for it.
    reported: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    # (model, benchmark) -> writes refused by rank or fill-only, in run order:
    # (model, new value, page).
    refused: dict[tuple[str, str], list[tuple[dict[str, Any], Any, str]]] = field(
        default_factory=dict
    )

    def saw(self, slug: str, key: str, value: Any, url: str) -> None:
        page = canonical(url)
        self.read_pages.add(page)
        self.step_pages.add(page)
        if value is not None:
            self.reported.setdefault((slug, key), set()).add(page)

    def dropped(self, slug: str, key: str, stored_url: str | None) -> bool:
        """Whether the stored score's own page was read this run and no longer reports it."""
        if not is_fetcher_source(stored_url):
            return False
        page = canonical(stored_url)
        return (
            page in self.read_pages
            and page not in self.failed_pages
            and page not in self.blind.get(key, set())
            and page not in self.reported.get((slug, key), set())
        )

    def failed(self, url: str) -> None:
        self.failed_pages.add(canonical(url))

    def could_not_show(self, key: str, urls) -> None:
        """These pages were read, but nothing this run could have shown key on them."""
        self.blind.setdefault(key, set()).update(canonical(url) for url in urls)


RUN_REPORTS = RunReports()


def replace_dropped_scores(
    doc: dict[str, Any], changes: list[tuple[str, str, Any, Any]]
) -> int:
    """Apply refused writes whose blocking score its own source no longer reports.

    Called once, after every ingest of the run, so the outcome does not depend
    on whether the replacing fetcher ran before or after the one that dropped
    the score. Of several candidates the best-ranked page wins, then the first
    in run order. The score is never nulled: with no candidate it stays.
    """
    replaced = 0
    for (slug, key), offers in RUN_REPORTS.refused.items():
        model = offers[0][0]
        stored_url = score_source(model, key)
        if not RUN_REPORTS.dropped(slug, key, stored_url):
            continue
        _, new_value, url = min(
            enumerate(offers), key=lambda item: (source_rank(item[1][2]), item[0])
        )[1]
        scores = model.get("scores")
        old_value = scores.get(key) if isinstance(scores, dict) else None
        if old_value is None or old_value == new_value:
            continue
        scores[key] = new_value
        stamp_score_updated(model, key)
        stamp_score_source(model, key, url)
        changes.append((slug, key, old_value, new_value))
        replaced += 1
    return replaced


def apply_score(
    doc: dict[str, Any],
    model: dict[str, Any],
    slug: str,
    key: str,
    new_value: Any,
    url: str,
    changes: list[tuple[str, str, Any, Any]],
    *,
    fill_only: bool = False,
    fill_urls_only: bool = False,
) -> int:
    """Write one benchmark score with its date and source-page bookkeeping.

    Returns the number of updates made (0 or 1). Shared by every source so the
    write rules live in one place:

      * refuse a value outside the benchmark's declared range (a percentage
        unless llm.json says otherwise), or one that is not a number: a scale
        flip upstream is recorded in REJECTED_SCORES and skipped rather than
        stored, since rounding cannot tell 0.42 from 0.4;
      * round onto the benchmark's grid first, so a leaderboard that reports
        two decimals and one that reports one cannot disagree about a score the
        site prints identically either way;
      * never overwrite an existing non-null value with null;
      * never overwrite a value credited to a better-ranked source: precedence
        is declared in _precedence.py, not implied by the order main() calls
        the ingests, so which numbers land does not depend on which subset of
        the ingests ran (see the module docstring there);
      * fill_only: only fill nulls, never overwrite (the low-trust rule the
        Hugging Face and llm-stats aggregates follow) -- except a value from a
        custom source, a page no fetcher writes (_precedence.is_fetcher_source),
        which every fetcher may replace, a value credited to the very page
        being read, which is that page refreshing its own number, and an
        OpenRouter or Epoch AI hub value when the fill-only source outranks it
        (_precedence.yields_to_fill_only);
      * a fetcher reporting the very number a custom source gave takes over its
        credit, so the value is attributed to a page this repo re-reads;
      * fill_urls_only (--fill-source-urls): scores and dates stay untouched;
        the URL is stamped only where none is stored yet and this source's
        fetched value equals the stored score, so the first source in the
        usual update order claims a score it could have produced. Rounding
        comes first here too, or a stored score could never match the raw
        number the source that wrote it hands back today.
    """
    scores = model.setdefault("scores", {})
    if not isinstance(scores, dict):
        return 0
    try:
        check_score_range(doc, key, new_value, url)
        new_value = round_score(doc, key, new_value)
    except (TypeError, ValueError) as exc:
        # One bad value is that value's problem: it is refused and reported,
        # and every other score of the run still lands.
        REJECTED_SCORES.append(f"{slug} {key}: {exc}")
        print(f"error: {slug} {key}: {exc}", file=sys.stderr)
        return 0
    old_value = scores.get(key)
    if not fill_urls_only:
        RUN_REPORTS.saw(slug, key, new_value, url)

    if fill_urls_only:
        if new_value is None or old_value != new_value:
            return 0
        existing = model.get("scores_source")
        if isinstance(existing, dict) and existing.get(key) is not None:
            return 0
        stamp_score_source(model, key, url)
        changes.append((slug, key, old_value, url))
        return 1

    stored_url = score_source(model, key)
    custom = not is_fetcher_source(stored_url)
    own = stored_url is not None and canonical(stored_url) == canonical(url)
    if fill_only and old_value is not None and not (
        custom or own or yields_to_fill_only(url, stored_url)
    ):
        if new_value is not None and new_value != old_value:
            RUN_REPORTS.refused.setdefault((slug, key), []).append((model, new_value, url))
        return 0
    # Never overwrite an existing non-null value with null.
    if old_value is not None and new_value is None:
        return 0
    if old_value == new_value:
        # An equal AA measurement still takes ownership of a lower-ranked
        # score, so later non-AA updates cannot displace AA's authority -- and
        # the Coding Agent Index, ranked above the other AA surfaces, takes it
        # from them too. So does any fetcher confirming a custom source's number.
        if new_value is not None and (
            (source_rank(url) <= RANK_AA and source_rank(stored_url) > source_rank(url))
            or (custom and is_fetcher_source(url))
        ):
            stamp_score_source(model, key, url)
            changes.append((slug, key, old_value, new_value))
            return 1
        return 0
    # A stored value keeps its number until a source of at least its own
    # standing reports a different one.
    if old_value is not None and not may_overwrite(url, stored_url):
        RUN_REPORTS.refused.setdefault((slug, key), []).append((model, new_value, url))
        return 0
    scores[key] = new_value
    stamp_score_updated(model, key)
    stamp_score_source(model, key, url)
    changes.append((slug, key, old_value, new_value))
    return 1


# Revisions a source published this run that are newer than every revision
# llm.json has a column for: (base, label). Reported once at the end of the run.
NEWER_REVISIONS: set[tuple[str, str]] = set()


def note_newer_revision(base: str, revision: Any) -> None:
    """Remember a row's revision if it is newer than every column ``base`` has --
    a re-run the source has published and this table has not split out yet.
    An older or sideways one (a subset without a column) is routine."""
    if not isinstance(revision, str) or not revision:
        return
    label = revision_label(revision)
    known = KNOWN_REVISIONS.get(base, ())
    if known and revision_rank(label) > max(revision_rank(k) for k in known):
        NEWER_REVISIONS.add((base, label))


def keep_best_by_revision(
    by_key: dict[str, dict[str, dict[str, Any]]],
    base: str,
    slug: str,
    row: dict[str, Any],
    score_key: str = "score",
) -> bool:
    """File one source row under its revision's column, best run per model.

    DeepSWE, FrontierCode and SWE-Marathon each publish more than one revision
    of themselves, and llm.json keeps a column per revision because the numbers
    are not comparable across one (see _revisions.py). A row therefore has to
    say which revision it measured before it can be written anywhere, and rows
    are ranked against their own revision only -- keep_best_row's best-run rule
    would otherwise let a retired revision's higher number displace the current
    re-run's, which is exactly the blend the split exists to end.

    Returns False for a row naming no revision, or one naming a revision this
    table has no column for; the caller counts those and reports them rather
    than folding them into a neighbouring column.
    """
    key = known_revision_key(base, row.get("revision"))
    if key is None:
        note_newer_revision(base, row.get("revision"))
        return False
    keep_best_row(by_key.setdefault(key, {}), slug, row, score_key)
    return True


def apply_revision_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    url: str,
    key_urls: dict[str, str] | None = None,
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    """Write every revision column one source filled, with its source page.

    Most split boards publish both revisions on one page -- Cognition toggles
    between them, Datacurve swaps the artifact behind the same leaderboard --
    so they are credited to that page and the column is what keeps them apart.
    FrontierSWE is the exception: its V1 board is preserved at its own URL, and
    a score cites the page that carries it, so `key_urls` names the page per
    column and `url` covers the rest.
    """
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        hit = False
        for key, by_slug in by_key.items():
            row = by_slug.get(slug)
            if row is None:
                continue
            hit = True
            updated += apply_score(
                doc, model, slug, key, row.get("score"),
                (key_urls or {}).get(key, url), changes,
                fill_urls_only=fill_urls_only,
            )
        matched += 1 if hit else 0

    return matched, updated, changes


def ensure_scores_source(model: dict[str, Any], benchmark_keys: list[str]) -> None:
    """Materialize the full-key scores_source map, placed after scores_updated.

    Mirrors the scores/scores_updated convention: every benchmark key present,
    null until a source is attributed. Existing values are preserved.
    """
    existing = model.get("scores_source")
    filled = {
        key: (existing.get(key) if isinstance(existing, dict) else None)
        for key in benchmark_keys
    }
    if "scores_source" in model:
        model["scores_source"] = filled
        return
    items = list(model.items())
    model.clear()
    for key, value in items:
        model[key] = value
        if key == "scores_updated":
            model["scores_source"] = filled
    if "scores_source" not in model:
        model["scores_source"] = filled


def aa_variant_record(aa_model: dict[str, Any]) -> dict[str, Any]:
    """Which Artificial Analysis run a row reads, as stored on the model.

    The slug is the one the row's AA scores lead with; the name is AA's own
    label for that run -- "GLM-4.6 (Reasoning)" -- which is what says which
    variant a column compares. Every score still names its own page in
    scores_source, which is where a gap filled from a second slug shows.
    """
    slug = aa_model.get("slug")
    name = aa_model.get("name")
    return {
        "slug": slug if isinstance(slug, str) else None,
        "name": name if isinstance(name, str) and name else None,
    }


def drop_other_variant_score(
    model: dict[str, Any],
    slug: str,
    key: str,
    read_pages: set[str],
    changes: list[tuple[str, str, Any, Any]],
) -> int:
    """Clear an AA score left behind by a run this row no longer reads.

    apply_score() never overwrites with null, which is right for a source that
    simply has no number today -- but a score credited to another AA model page
    (the row used to read a different variant, or a second checkpoint the
    mapping has since dropped) is not this row's measurement at all, and kept
    it would mix two runs in one row. Anything credited elsewhere is left alone.
    """
    scores = model.get("scores")
    if not isinstance(scores, dict) or scores.get(key) is None:
        return 0
    stored = score_source(model, key)
    if not stored or source_rank(stored) != RANK_AA:
        return 0
    stored = canonical(stored)
    if stored in read_pages or not stored.startswith(aa_model_page_url("") + "/"):
        return 0
    old_value = scores[key]
    scores[key] = None
    stamp_score_updated(model, key)
    stamp_score_source(model, key, None)
    changes.append((slug, key, old_value, None))
    return 1


def update_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, set[str], list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    seen_eval_keys: set[str] = set()
    changes: list[tuple[str, str, Any, Any]] = []
    # Which benchmarks this run's AA data carried for any model at all, and
    # every page it was read from: see RunReports.blind.
    delivered: set[str] = set()
    all_read_pages: set[str] = set()
    # Versioned columns whose version AA did not state this run: nothing is
    # written to them, nor dropped from them, and the reason is reported once.
    blocked = aa_blocked_columns(AA_STATED_VERSIONS) if by_slug else {}
    for reason in sorted(set(blocked.values())):
        print(f"  warning: {reason}", file=sys.stderr)
        _fetch_warnings.record("update.py", reason, source="artificialanalysis")

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        aa_model = by_slug.get(slug)
        if aa_model is None:
            continue

        matched += 1
        evaluations = aa_model.get("evaluations", {})
        if not isinstance(evaluations, dict):
            continue
        seen_eval_keys.update(k for k in evaluations.keys() if isinstance(k, str))

        if not fill_urls_only:
            old_context = model.get("context")
            new_context = normalize_context(aa_model.get("context"))
            if not (old_context is not None and new_context is None) and old_context != new_context:
                model["context"] = new_context
                updated += 1
                changes.append((slug, "context", old_context, new_context))

            # Params are filled, never refreshed: AA reports measured counts, so a
            # refresh would overwrite curated advertised sizes (E2B -> 5.1B-A2.3B).
            old_params = model.get("params")
            if not old_params:
                new_params = normalize_params(aa_model.get("params"))
                if new_params:
                    model["params"] = new_params
                    updated += 1
                    changes.append((slug, "params", old_params, new_params))

            # Whether the model takes images, as the model page states it.
            # AA leads the vision ladder (_vision.RANK_AA); a page that was
            # not read says nothing and leaves whatever is stored.
            aa_page_slug = aa_model.get("slug")
            if isinstance(aa_page_slug, str) and aa_page_slug:
                updated += _vision.apply_vision(
                    model,
                    aa_model.get("input_modality_image"),
                    aa_model_page_url(aa_page_slug),
                    changes,
                )

            # The licence the model page states, credited to that page. AA
            # leads the licence ladder (_license.RANK_AA), and a page that
            # states none leaves whatever is stored.
            aa_license = aa_model.get("license")
            if isinstance(aa_license, dict):
                updated += _license.apply_license(
                    model,
                    _license.make_license(
                        aa_license.get("name"), aa_license.get("url"), aa_license.get("source")
                    ),
                    changes,
                )

        if not fill_urls_only:
            variant = aa_variant_record(aa_model)
            if model.get("aa_variant") != variant:
                changes.append((slug, "aa_variant", model.get("aa_variant"), variant))
                model["aa_variant"] = variant
                updated += 1

        origins = aa_model.get("_eval_origins") or {}
        complete = aa_model.get("page_read", True) is not False
        read_pages = {
            aa_model_page_url(aa_slug)
            for aa_slug in aa_model.get("_aa_slugs") or [aa_model.get("slug")]
            if isinstance(aa_slug, str) and aa_slug
        }
        all_read_pages |= read_pages
        if not complete:
            # The API record still credits its numbers to these pages, which
            # would count them as read; what the page itself carries (most
            # columns on the free tier, HLE, GPQA, SciCode, the tau benches...)
            # was never seen, so its absence must not read as AA withdrawing
            # it. A dropped connection to one model page used to hand that
            # model's page-only cells to the cards and aggregators below AA.
            for page in read_pages:
                RUN_REPORTS.failed(page)
        for llm_key, (aa_keys, transform) in SCORE_MAPPINGS.items():
            if llm_key in blocked:
                continue
            aa_value = None
            aa_key_used = None
            for aa_key in aa_keys:
                if aa_key in evaluations and evaluations.get(aa_key) is not None:
                    aa_value = evaluations.get(aa_key)
                    aa_key_used = aa_key
                    break
            new_value = transform(aa_value)
            if new_value is not None:
                delivered.add(llm_key)
            if new_value is None and not fill_urls_only:
                if complete:
                    updated += drop_other_variant_score(model, slug, llm_key, read_pages, changes)
                continue
            origin_slug = origins.get(aa_key_used) or aa_model.get("slug")
            url = AA_EVAL_PAGE_SOURCES.get(llm_key) or aa_model_page_url(origin_slug)
            updated += apply_score(
                doc, model, slug, llm_key, new_value, url, changes,
                fill_urls_only=fill_urls_only,
            )
            if not fill_urls_only:
                record_refusal_rate(model, llm_key, evaluations, url)

    # An API-only field (MMLU-Pro, which the model pages do not carry) arrives
    # with the API record or not at all. A run whose API answer carried one for
    # no model -- a tier without it, a field renamed upstream -- still reads
    # every page for the rest, and without this the #226 pass would take that
    # silence for AA withdrawing all of them: the 2026-09-24 11:48 refresh
    # handed 21 mmlu_pro and 22 aa_lcr rows to cards, Vals and evals.report,
    # back when AA-LCR and the tau benches were read off the API alone too.
    if not fill_urls_only:
        for llm_key in SCORE_MAPPINGS.keys() - delivered:
            eval_page = AA_EVAL_PAGE_SOURCES.get(llm_key)
            RUN_REPORTS.could_not_show(llm_key, {eval_page} if eval_page else all_read_pages)

    return matched, updated, seen_eval_keys, changes


def build_fetch_aa_coding_agents_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_aa_coding_agents_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_aa_coding_agents_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_aa_coding_agents.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected aa_coding_agents JSON format: expected a list")

    aa_coding_agents_to_slug = load_aa_coding_agents_to_slug_mapping(mapping_path)
    # slug -> {benchmark_key -> best score across agent/effort variants}
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        key = row.get("key")
        score = row.get("score")
        if not isinstance(name, str) or not isinstance(key, str):
            continue
        if not isinstance(score, (int, float)):
            continue
        slug = aa_coding_agents_to_slug.get(name)
        if not slug:
            continue
        scores = by_slug.setdefault(slug, {})
        # A model appears once per agent and effort variant; keep the best.
        if key not in scores or score > scores[key]:
            scores[key] = score
    return by_slug


def update_aa_coding_agents_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        aa_coding_agents_scores = by_slug.get(slug)
        if not aa_coding_agents_scores:
            continue

        matched += 1
        for benchmark_key, new_value in aa_coding_agents_scores.items():
            # Ranked under AA's model pages and above every benchmark site
            # (_precedence.RANK_AA_CODING_AGENTS): the vendor-agent run fills
            # FrontierCode 2.0 where the pages lack a model, and outranks
            # tbench.ai's board in Terminal-Bench 4.1.
            updated += apply_score(
                doc, model, slug, benchmark_key, new_value,
                AA_CODING_AGENTS_SOURCE_URL, changes,
                fill_urls_only=fill_urls_only,
            )

    return matched, updated, changes


def build_fetch_osworld_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_osworld_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """OSWorld-Verified and the OSWorld 2.0 releases, one column each.

    fetch_osworld.py names the column on every row -- the Verified workbook
    feeds osworld_verified, each tracked OSWorld 2.0 release its own column --
    so a model on several boards arrives once per board and is ranked only
    against that board's runs. One mapping file serves both boards: they are
    one lab's leaderboards and share most of their labels.
    """
    cmd = build_fetch_osworld_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_osworld.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected osworld JSON format: expected a list")

    osworld_to_slug = load_osworld_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        key = row.get("benchmark")
        if key not in OSWORLD_KEY_URLS:
            continue
        osworld_name = row.get("model")
        if not isinstance(osworld_name, str) or not osworld_name:
            continue
        slug = osworld_to_slug.get(osworld_name)
        if not slug:
            continue
        # OSWorld 2.0 publishes a row per (reasoning effort, tool setting) run;
        # the board ranks by the best of them, so the collision rule matches it.
        keep_best_row(by_key.setdefault(key, {}), slug, row, "score")
    return by_key


def update_osworld_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, OSWORLD_KEY_URLS["osworld_verified"],
        key_urls=OSWORLD_KEY_URLS, fill_urls_only=fill_urls_only,
    )


def build_fetch_huggingface_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--all-models", "--format", "json"]


# Words that say a card label names one *run* of a benchmark rather than the
# benchmark: which harness drove it, whether tools were allowed, which subset
# or grading it used. The mapping file parks the qualified spellings it knows
# about (see `huggingface-benchmark-name-mapping.json`), and this is the net
# under it -- a label nobody has reviewed yet cannot displace a plain one.
# `pass@k` counts as a qualifier for every k but 1: best-of-k is a different
# measurement, and the gap is not small -- see docs/cybergym-coverage-2026-08.md
# for pass@1 against pass@10 on the same model.
# "No tools" is deliberately absent: every benchmark column here holds the
# no-tool run, so a label that says so names the column rather than a variant
# of it, and ranking it below a bare label would hand HLE the tools number on
# every card that prints both.
_HF_QUALIFIED_LABEL_RE = re.compile(
    r"\bw/\s*tools?\b|\bwith\s+tools?\b|\btool[- ]augmented\b"
    r"|\bharness\b|\bscaffold\b|\bterminus\b|\bopenhands\b"
    r"|\bopencode\b|\bcodex\b|\bmini-?swe\b|\bbest\b|\bstrict\b|\bpublic\b"
    r"|\bwith\s+python\b|\bw/\s*python\b|\bpass@(?!1\b)\d+\b|\bw/\s*cot\b",
    re.IGNORECASE,
)


def hf_label_rank(label: str) -> int:
    """0 for a label that names the benchmark, 1 for one that names a run of it."""
    return 1 if _HF_QUALIFIED_LABEL_RE.search(label) else 0


# Revision columns a model card's *unversioned* label can only be placed in by
# date. APEX-Agents moved to 1.1 on Mercor's board on 2026-09-08 under the same
# name, and the cards rarely say which they ran. A label naming no revision is
# mapped to the older column and kept there only for a model added before the
# cutoff (its llm.json date_added), when 1.1 did not exist yet; for a later
# model it is ambiguous and dropped. Release date alone cannot promote it to
# 1.1: Step-5-Preview's card (October) prints Opus 5 at 41.8 beside its own
# "Apex-Agents" score, where Mercor's 1.1 board has 65.8. A label that names
# its revision maps straight to its column and is never touched.
# old column -> cutoff date.
HF_DATED_REVISIONS: dict[str, str] = {
    "apex_agents_1_0": "2026-09-08",
}
_DATED_SUFFIX = "@dated"
_NAMES_A_REVISION_RE = re.compile(r"\bv?\d+\.\d+\b|\bv\d+\b", re.IGNORECASE)


def dated_revision_key(key: str, model: dict[str, Any]) -> str | None:
    """The column an unversioned card label's ``key@dated`` resolves to, or
    None when the model is too recent to tell which revision it ran."""
    if not key.endswith(_DATED_SUFFIX):
        return key
    base = key[: -len(_DATED_SUFFIX)]
    added = model.get("date_added")
    if isinstance(added, str) and added[:10] < HF_DATED_REVISIONS[base]:
        return base
    return None


def fetch_huggingface_data(
    script: Path, mapping_path: Path, lower_is_better: frozenset[str] = frozenset()
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_huggingface_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_huggingface.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected huggingface JSON format: expected a list")

    hf_to_key = load_hf_to_key_mapping(mapping_path)
    excluded = load_hf_card_exclusions()
    # slug -> {benchmark_key -> (best score, model-card URL it came from)}
    by_slug: dict[str, dict[str, tuple[Any, str]]] = {}

    def better(key: str, new: Any, old: Any) -> bool:
        return new < old if key in lower_is_better else new > old

    for row in payload:
        if not isinstance(row, dict):
            continue
        slug = row.get("model")
        repo = row.get("repo")
        scores = row.get("scores")
        if not isinstance(slug, str) or not slug or not isinstance(scores, dict):
            continue
        if not isinstance(repo, str) or not repo:
            continue
        channels = row.get("channels")
        channels = channels if isinstance(channels, dict) else {}
        url = canonical(f"{fetch_huggingface.HF_BASE}/{repo}")
        if row.get("partial"):
            # A channel of the card failed to load; what it lacks is unknown.
            RUN_REPORTS.failed(url)
        mapped: dict[str, tuple[int, int, Any, str]] = {}
        ruled_out = excluded.get(repo.casefold(), set())
        for label, value in scores.items():
            target = hf_to_key.get(label)
            if not target or value is None or label in ruled_out:
                continue
            # A card printing a column's complement ("non-hallucination") is
            # flipped here, before anything compares it (see _inverse.py).
            key, _ = _inverse.split(target)
            value = _inverse.read(target, value)
            if key in HF_DATED_REVISIONS and not _NAMES_A_REVISION_RE.search(label):
                key += _DATED_SUFFIX
            # Several card labels can alias one llm.json benchmark, and they do
            # not all name the same run. Three things decide between them, in
            # this order:
            #
            #   1. An unqualified label -- one that names the benchmark and
            #      nothing else -- is the column's own number and wins outright
            #      over one carrying a harness, a tool mode or a subset,
            #      however the values compare.
            #   2. The structured channel beats the card's own table. That is
            #      the precedence extract_scores() applies label by label, and
            #      it has to survive the mapping: "Idavidrein/gpqa (diamond)"
            #      and "GPQA Diamond" are one column read two ways, and once
            #      they are both `gpqa_diamond` nothing in the label says which
            #      came from where.
            #   3. Only between labels that tie on both does the best reported
            #      run win, which is what a card printing the same benchmark
            #      twice at two budgets asks for.
            rank = hf_label_rank(label)
            channel = 0 if channels.get(label) == fetch_huggingface.CHANNEL_METADATA else 1
            old = mapped.get(key)
            if old is None or (rank, channel) < old[:2] or (
                (rank, channel) == old[:2]
                and (not is_number(old[2]) or (is_number(value) and better(key, value, old[2])))
            ):
                mapped[key] = (rank, channel, value, url)
        if not mapped:
            continue
        merged = by_slug.setdefault(slug, {})
        for key, (rank, channel, value, source) in mapped.items():
            old = merged.get(key)
            if old is None or not is_number(old[0]) or (is_number(value) and better(key, value, old[0])):
                merged[key] = (value, source)
    return by_slug


def update_huggingface_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, tuple[Any, str]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        hf_scores = by_slug.get(slug)
        if not hf_scores:
            continue

        matched += 1
        for benchmark_key, (new_value, url) in hf_scores.items():
            benchmark_key = dated_revision_key(benchmark_key, model)
            if benchmark_key is None:
                continue
            # HF self-reports are lowest-trust: only fill nulls, never overwrite.
            updated += apply_score(
                doc, model, slug, benchmark_key, new_value, url, changes,
                fill_only=True, fill_urls_only=fill_urls_only,
            )

    return matched, updated, changes


def fill_missing_params_from_huggingface(
    doc: dict[str, Any]
) -> tuple[int, list[tuple[str, str, Any, Any]]]:
    """Last resort for params: models AA has no page for (or no count on it).

    Hugging Face carries no active-parameter count, so MoE models land here as a
    total only ("117B") and the "-A..." half stays a manual edit.
    """
    models = doc.get("models", [])
    filled = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        old_params = model.get("params")
        if not isinstance(slug, str) or not slug or old_params:
            continue

        new_params = fetch_hf_params(model.get("url"))
        if not new_params:
            continue

        model["params"] = new_params
        filled += 1
        changes.append((slug, "params", old_params, new_params))

    return filled, changes


def fill_license_from_repo(
    doc: dict[str, Any]
) -> tuple[int, list[tuple[str, str, Any, Any]]]:
    """The licence the model's own weights repo states, under AA's.

    Runs after the AA pass, and reads only the repos of models whose licence
    is missing or was itself read from a repo or typed in by hand: a licence
    AA stated outranks the repo (_license.RANK_AA), so asking would cost a
    request for an answer that could not land.
    """
    filled = 0
    changes: list[tuple[str, str, Any, Any]] = []
    for model in doc.get("models", []):
        if not isinstance(model.get("name"), str) or not _license.needs_repo_license(model):
            continue
        filled += _license.apply_license(model, _license.fetch_hf_license(model.get("url")), changes)
    return filled, changes


def fold_vision(answers: dict[str, bool | None], to_slug: dict[str, str]) -> dict[str, tuple[bool, str]]:
    """slug -> (answer, source id) from one source's per-id answers.

    Several ids fold onto one slug (a base id and its thinking sibling, a
    dated re-release). Any of them taking images makes the model vision-capable;
    the id cited is the first, in sorted order, that gave the winning answer, so
    the payload's ordering cannot decide the source.
    """
    folded: dict[str, tuple[bool, str]] = {}
    for source_id in sorted(answers):
        answer = answers[source_id]
        slug = to_slug.get(source_id)
        if not slug or not isinstance(answer, bool):
            continue
        current = folded.get(slug)
        if current is None or (answer and not current[0]):
            folded[slug] = (answer, source_id)
    return folded


def fill_vision(
    doc: dict[str, Any],
    openrouter_mapping_path: Path,
    llmstats_mapping_path: Path,
    read_repos: bool = True,
) -> tuple[int, list[tuple[str, str, Any, Any]]]:
    """The `vision` field from every source below Artificial Analysis.

    AA's page answer lands in the AA pass (update_scores). This reads the rest
    of the ladder in _vision.py -- OpenRouter's catalogue, llm-stats'
    leaderboard, the weights repo -- and each lands only where its rank lets it,
    so the result does not depend on which ran first. A source that cannot be
    read is reported and skipped; the others still land.
    """
    filled = 0
    changes: list[tuple[str, str, Any, Any]] = []
    models = [m for m in doc.get("models", []) if isinstance(m.get("name"), str)]

    def apply_source(label: str, read: Callable[[], dict[str, tuple[bool, str]]]) -> None:
        nonlocal filled
        try:
            by_slug = read()
        except Exception as exc:  # noqa: BLE001 - one source, not the pass
            print(f"warning: vision from {label} skipped: {exc}", file=sys.stderr)
            _fetch_warnings.record("update.py", f"vision from {label}: {exc}", source=label)
            return
        for model in models:
            hit = by_slug.get(model["name"])
            if hit is not None:
                filled += _vision.apply_vision(model, hit[0], hit[1], changes)

    def openrouter() -> dict[str, tuple[bool, str]]:
        folded = fold_vision(
            fetch_openrouter.fetch_model_vision(),
            load_openrouter_to_slug_mapping(openrouter_mapping_path),
        )
        return {
            slug: (answer, fetch_openrouter.MODEL_PAGE_URL.format(model=source_id))
            for slug, (answer, source_id) in folded.items()
        }

    def llmstats() -> dict[str, tuple[bool, str]]:
        folded = fold_vision(
            fetch_llmstats.model_vision(),
            load_llmstats_to_slug_mapping(llmstats_mapping_path),
        )
        return {
            slug: (answer, _vision.LLMSTATS_MODEL_URL.format(source_id))
            for slug, (answer, source_id) in folded.items()
        }

    apply_source("openrouter", openrouter)
    apply_source("llmstats", llmstats)
    if read_repos:
        # One API request per repo, so only where the repo's answer could land.
        for model in models:
            if not _vision.needs_repo_vision(model):
                continue
            answer, page = _vision.fetch_hf_vision(model.get("url"))
            if page is not None:
                filled += _vision.apply_vision(model, answer, page, changes)
    return filled, changes


def build_fetch_toolathlon_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_toolathlon_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_toolathlon_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_toolathlon.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected toolathlon JSON format: expected a list")

    toolathlon_to_slug = load_toolathlon_to_slug_mapping(mapping_path)
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        toolathlon_name = row.get("model")
        if not isinstance(toolathlon_name, str) or not toolathlon_name:
            continue
        slug = toolathlon_to_slug.get(toolathlon_name)
        if not slug:
            continue
        keep_best_row(by_slug, slug, row, "score")
    return by_slug


def update_toolathlon_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        toolathlon_model = by_slug.get(slug)
        if toolathlon_model is None:
            continue

        matched += 1
        updated += apply_score(
            doc, model, slug, "toolathlon", toolathlon_model.get("score"),
            TOOLATHLON_SOURCE_URL, changes, fill_urls_only=fill_urls_only,
        )

    return matched, updated, changes


def build_fetch_programbench_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_programbench_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_programbench_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_programbench.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected programbench JSON format: expected a list")

    programbench_to_slug = load_programbench_to_slug_mapping(mapping_path)
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        # Keyed by the model, effort removed ("GPT-5.6 Sol" for "GPT-5.6 Sol
        # (xhigh)"), so one answer covers every effort it is run at.
        programbench_name = row.get("base_model") or row.get("model")
        if not isinstance(programbench_name, str) or not programbench_name:
            continue
        slug = programbench_to_slug.get(programbench_name)
        if not slug:
            continue
        # One row per effort, and a bare label is the model's default effort,
        # not its max (fetch_programbench.py), so the highest-effort run is
        # kept and the score only breaks a tie at the same effort (_effort.py).
        if effort_outranks(row, by_slug.get(slug)):
            by_slug[slug] = row
    return by_slug


def update_programbench_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        programbench_model = by_slug.get(slug)
        if programbench_model is None:
            continue

        matched += 1
        updated += apply_score(
            doc, model, slug, "programbench_almost", programbench_model.get("score"),
            PROGRAMBENCH_SOURCE_URL, changes, fill_urls_only=fill_urls_only,
        )

    return matched, updated, changes


def build_fetch_swe_sweep_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_swe_sweep_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_swe_sweep_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_swe_sweep.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected swe-sweep JSON format: expected a list")

    swe_sweep_to_slug = load_swe_sweep_to_slug_mapping(mapping_path)
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        # The mapping is keyed by the model, effort removed ("Luna 5.6" for
        # "Luna 5.6 (xhigh)"), so one answer covers every effort it is run at.
        base_name = row.get("base_model") or row.get("model")
        if not isinstance(base_name, str) or not base_name:
            continue
        slug = swe_sweep_to_slug.get(base_name)
        if not slug:
            continue
        # One row per effort, and this board's bare label is the model's
        # default effort, not its max (fetch_swe_sweep.py's docstring), so
        # "best reported run wins" is not the rule here: the highest-effort
        # run is kept, and the score only breaks a tie between two runs at the
        # same effort. GLM 5.3 is the case that tells the two rules apart:
        # 1.01% at high, 0.93% at max, and max is the one stored.
        if effort_outranks(row, by_slug.get(slug)):
            by_slug[slug] = row
    return by_slug




def update_swe_sweep_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        swe_sweep_model = by_slug.get(slug)
        if swe_sweep_model is None:
            continue

        matched += 1
        updated += apply_score(
            doc, model, slug, "swe_sweep", swe_sweep_model.get("score"),
            SWE_SWEEP_SOURCE_URL, changes, fill_urls_only=fill_urls_only,
        )

    return matched, updated, changes


def build_fetch_gamedevbench_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_gamedevbench_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_gamedevbench_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_gamedevbench.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected gamedevbench JSON format: expected a list")

    gamedevbench_to_slug = load_gamedevbench_to_slug_mapping(mapping_path)
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        # The mapping is keyed by the model, effort removed ("gpt-5.6-sol" for
        # "gpt-5.6-sol (xhigh)"), so one answer covers every effort it is run at.
        gamedevbench_name = row.get("base_model") or row.get("model")
        if not isinstance(gamedevbench_name, str) or not gamedevbench_name:
            continue
        slug = gamedevbench_to_slug.get(gamedevbench_name)
        if not slug:
            continue
        # One bar per effort, and a bare label is a run at the model's default
        # effort (fetch_gamedevbench.py), so the highest-effort run is kept.
        if effort_outranks(row, by_slug.get(slug)):
            by_slug[slug] = row
    return by_slug


def update_gamedevbench_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        gamedevbench_model = by_slug.get(slug)
        if gamedevbench_model is None:
            continue

        matched += 1
        updated += apply_score(
            doc, model, slug, "gamedevbench", gamedevbench_model.get("score"),
            GAMEDEVBENCH_SOURCE_URL, changes, fill_urls_only=fill_urls_only,
        )

    return matched, updated, changes


def build_fetch_design_arena_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_design_arena_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """Design Arena's game and 3D boards, one column each, off OpenRouter.

    fetch_design_arena.py names the column on every row and keys it by
    OpenRouter's catalogue id, so `mapping_path` is OpenRouter's mapping file.
    """
    cmd = build_fetch_design_arena_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_design_arena.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected design arena JSON format: expected a list")

    openrouter_to_slug = load_openrouter_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in payload:
        if not isinstance(row, dict) or not isinstance(row.get("key"), str):
            continue
        slug = openrouter_to_slug.get(row.get("model"))
        if not slug:
            continue
        # Two catalogue ids can be one model of ours (a dated id beside a
        # plain one); the better rating is kept, as on every board.
        keep_best_row(by_key.setdefault(row["key"], {}), slug, row, "score")
    return by_key


def update_design_arena_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    matched: set[str] = set()
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []
    for model in doc.get("models", []):
        slug = model.get("name")
        for key, by_slug in by_key.items():
            row = by_slug.get(slug)
            if row is None:
                continue
            matched.add(slug)
            # Credited to the model's own page on OpenRouter, which shows the
            # rating; designarena.ai itself is never requested.
            updated += apply_score(
                doc, model, slug, key, row.get("score"), row.get("source"),
                changes, fill_urls_only=fill_urls_only,
            )
    return len(matched), updated, changes


def fetch_single_board(
    source: str, cmd: list[str], to_slug: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """slug -> row for a source that is one board with one score per row."""
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_{source}.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected {source} JSON format: expected a list")

    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        slug = to_slug.get(row.get("model")) if isinstance(row, dict) else None
        if slug:
            keep_best_row(by_slug, slug, row, "score")
    return by_slug


def build_fetch_minebench_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_minebench_data(script: Path, mapping_path: Path) -> dict[str, dict[str, Any]]:
    return fetch_single_board(
        "minebench", build_fetch_minebench_cmd(script), load_minebench_to_slug_mapping(mapping_path)
    )


def update_minebench_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, {"minebench": by_slug}, MINEBENCH_SOURCE_URL, fill_urls_only=fill_urls_only
    )


def build_fetch_gameatlas_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_gameatlas_data(script: Path, mapping_path: Path) -> dict[str, dict[str, Any]]:
    return fetch_single_board(
        "gameatlas", build_fetch_gameatlas_cmd(script), load_gameatlas_to_slug_mapping(mapping_path)
    )


def update_gameatlas_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, {"gameatlas": by_slug}, GAMEATLAS_SOURCE_URL, fill_urls_only=fill_urls_only
    )


def build_fetch_blenderworld_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_blenderworld_data(script: Path, mapping_path: Path) -> dict[str, dict[str, Any]]:
    return fetch_single_board(
        "blenderworld", build_fetch_blenderworld_cmd(script), load_blenderworld_to_slug_mapping(mapping_path)
    )


def update_blenderworld_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, {"blenderworld": by_slug}, BLENDERWORLD_SOURCE_URL, fill_urls_only=fill_urls_only
    )


def build_fetch_worlds_arena_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_worlds_arena_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """One board, two columns: fetch_worlds_arena.py names the builder's column
    (Blender or three.js) on every row."""
    proc = run_fetch(build_fetch_worlds_arena_cmd(script))
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_worlds_arena.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected worlds arena JSON format: expected a list")

    to_slug = load_worlds_arena_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in payload:
        if not isinstance(row, dict) or not isinstance(row.get("key"), str):
            continue
        slug = to_slug.get(row.get("model"))
        if slug:
            keep_best_row(by_key.setdefault(row["key"], {}), slug, row, "score")
    return by_key


def update_worlds_arena_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, WORLDS_ARENA_SOURCE_URL, fill_urls_only=fill_urls_only
    )


def build_fetch_hy3duniverse_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_hy3duniverse_data(script: Path, mapping_path: Path) -> dict[str, dict[str, Any]]:
    return fetch_single_board(
        "hy3duniverse", build_fetch_hy3duniverse_cmd(script), load_hy3duniverse_to_slug_mapping(mapping_path)
    )


def update_hy3duniverse_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, {"hy3duniverse": by_slug}, HY3DUNIVERSE_SOURCE_URL, fill_urls_only=fill_urls_only
    )


def build_fetch_kernelbench_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_kernelbench_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """Column -> slug -> row: fetch_kernelbench.py names the column on every row
    (Mega from the homepage, Hard from its frozen archive)."""
    cmd = build_fetch_kernelbench_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_kernelbench.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected kernelbench JSON format: expected a list")

    kernelbench_to_slug = load_kernelbench_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        key = row.get("benchmark")
        if key not in KERNELBENCH_KEY_URLS:
            continue
        kernelbench_name = row.get("model")
        if not isinstance(kernelbench_name, str) or not kernelbench_name:
            continue
        slug = kernelbench_to_slug.get(kernelbench_name)
        if not slug:
            continue
        # The board shows one row per model today, but a slug that collects two
        # names (a dated snapshot beside its alias) keeps the best reported run.
        keep_best_row(by_key.setdefault(key, {}), slug, row, "score")
    return by_key


def update_kernelbench_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    # Each column cites its own board: Mega the homepage, Hard the /hard archive.
    return apply_revision_scores(
        doc, by_key, KERNELBENCH_SOURCE_URL,
        key_urls=KERNELBENCH_KEY_URLS, fill_urls_only=fill_urls_only,
    )


def build_fetch_real_swe_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_real_swe_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_real_swe_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_real_swe.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected real-swe JSON format: expected a list")

    real_swe_to_slug = load_real_swe_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    unversioned = 0
    for row in payload:
        if not isinstance(row, dict):
            continue
        real_swe_name = row.get("model")
        if not isinstance(real_swe_name, str) or not real_swe_name:
            continue
        slug = real_swe_to_slug.get(real_swe_name)
        if not slug:
            continue
        # The page carries one release at a time and names it in its title;
        # a release with no column is reported, never filed next door.
        if not keep_best_by_revision(by_key, "real_swe", slug, row):
            unversioned += 1
    if unversioned:
        print(
            f"  skipped {unversioned} real-swe row(s) naming no known revision",
            file=sys.stderr,
        )
    return by_key


def update_real_swe_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, REAL_SWE_SOURCE_URL, fill_urls_only=fill_urls_only,
    )


def build_fetch_mcp_atlas_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_mcp_atlas_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_mcp_atlas_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_mcp_atlas.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected mcp_atlas JSON format: expected a list")

    mcp_atlas_to_slug = load_mcp_atlas_to_slug_mapping(mapping_path)
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        mcp_atlas_name = row.get("model")
        if not isinstance(mcp_atlas_name, str) or not mcp_atlas_name:
            continue
        slug = mcp_atlas_to_slug.get(mcp_atlas_name)
        if not slug:
            continue
        keep_best_row(by_slug, slug, row, "score")
    return by_slug


def update_mcp_atlas_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        mcp_atlas_model = by_slug.get(slug)
        if mcp_atlas_model is None:
            continue

        matched += 1
        updated += apply_score(
            doc, model, slug, "mcp_atlas", mcp_atlas_model.get("score"),
            MCP_ATLAS_SOURCE_URL, changes, fill_urls_only=fill_urls_only,
        )

    return matched, updated, changes


def build_fetch_swe_bench_pro_v2_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--variant", "all", "--format", "json"]


def fetch_swe_bench_pro_v2_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_swe_bench_pro_v2_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_swe_bench_pro_v2.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected swe_bench_pro_v2 JSON format: expected a list")

    swe_bench_pro_v2_to_slug = load_swe_bench_pro_v2_to_slug_mapping(mapping_path)
    # slug -> {benchmark_key -> best score across harness/effort variants}
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        key = row.get("key")
        score = row.get("score")
        if not isinstance(name, str) or not isinstance(key, str):
            continue
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            continue
        slug = swe_bench_pro_v2_to_slug.get(name)
        if not slug:
            continue
        scores = by_slug.setdefault(slug, {})
        # A model may appear under several harnesses per table; keep the best.
        if key not in scores or score > scores[key]:
            scores[key] = score
    return by_slug


def update_swe_bench_pro_v2_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        swe_bench_pro_v2_scores = by_slug.get(slug)
        if not swe_bench_pro_v2_scores:
            continue

        matched += 1
        for benchmark_key, new_value in swe_bench_pro_v2_scores.items():
            updated += apply_score(
                doc, model, slug, benchmark_key, new_value,
                SWE_BENCH_PRO_V2_SOURCE_URL, changes,
                fill_urls_only=fill_urls_only,
            )

    return matched, updated, changes


def build_fetch_zerobench_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_zerobench_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_zerobench_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_zerobench.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected zerobench JSON format: expected a list")

    zerobench_to_slug = load_zerobench_to_slug_mapping(mapping_path)
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        zerobench_name = row.get("model")
        if not isinstance(zerobench_name, str) or not zerobench_name:
            continue
        slug = zerobench_to_slug.get(zerobench_name)
        if not slug:
            continue
        keep_best_row(by_slug, slug, row, "score")
    return by_slug


def update_zerobench_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        zerobench_model = by_slug.get(slug)
        if zerobench_model is None:
            continue

        matched += 1
        updated += apply_score(
            doc, model, slug, "zerobench", zerobench_model.get("score"),
            ZEROBENCH_SOURCE_URL, changes, fill_urls_only=fill_urls_only,
        )

    return matched, updated, changes


def build_fetch_zerobench_tools_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--table", "tools", "--format", "json"]


def fetch_zerobench_tools_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    """slug -> best pass@5 with-tools row of ZeroBench's externally-reported table.

    One name mapping serves both ZeroBench tables. Several publishers report
    one model with tools, each in its own harness; the best of them is kept
    (keep_best_row), the rule fetch_zerobench.py's docstring explains.
    """
    cmd = build_fetch_zerobench_tools_cmd(script)
    proc = run_fetch(cmd, label="fetch_zerobench.py --table tools")
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_zerobench.py --table tools failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected zerobench tools JSON format: expected a list")

    zerobench_to_slug = load_zerobench_to_slug_mapping(mapping_path)
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        if not isinstance(name, str) or not name:
            continue
        slug = zerobench_to_slug.get(name)
        if not slug:
            continue
        keep_best_row(by_slug, slug, row, "score")
    return by_slug


def update_zerobench_tools_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    """Write zerobench_tools from the externally-reported table.

    The value cites zerobench.github.io, the page it was read from; the
    maintainers vet each row (harness, sampling, provenance) in its notes,
    which is why this ranks over the raw model cards that feed the same column.
    """
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []
    for model in doc.get("models", []):
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        row = by_slug.get(slug)
        if row is None:
            continue
        matched += 1
        updated += apply_score(
            doc, model, slug, ZEROBENCH_TOOLS_KEY, row.get("score"),
            ZEROBENCH_SOURCE_URL, changes, fill_urls_only=fill_urls_only,
        )
    return matched, updated, changes


def build_fetch_arena_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_arena_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """Arena's five boards, one column each, off its Hugging Face dataset.

    fetch_arena.py names the column on every row, and one mapping file serves
    every board: they are one site's leaderboards and label models the same way.
    """
    cmd = build_fetch_arena_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_arena.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected arena JSON format: expected a list")

    arena_to_slug = load_arena_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        key = row.get("key")
        if key not in ARENA_KEY_URLS:
            continue
        name = row.get("model")
        if not isinstance(name, str) or not name:
            continue
        slug = arena_to_slug.get(name)
        if not slug:
            continue
        # A model listed at several efforts ("(High)", "(Max)") keeps its best
        # row, as on every board.
        keep_best_row(by_key.setdefault(key, {}), slug, row, "score")
    return by_key


def update_arena_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, ARENA_KEY_URLS["arena_text"],
        key_urls=ARENA_KEY_URLS, fill_urls_only=fill_urls_only,
    )


def build_fetch_arc_prize_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_arc_prize_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """ARC-AGI-1, -2 and -3 off ARC Prize's own board, one column each.

    fetch_arc_prize.py names the column on every row and one mapping serves
    all three versions: they are one site's boards and label models alike.
    """
    cmd = build_fetch_arc_prize_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_arc_prize.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected arc_prize JSON format: expected a list")

    arc_prize_to_slug = load_arc_prize_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        key = row.get("key")
        if key not in ARC_PRIZE_KEY_URLS:
            continue
        name = row.get("model")
        if not isinstance(name, str) or not name:
            continue
        slug = arc_prize_to_slug.get(name)
        if not slug:
            continue
        # A model listed at several efforts keeps its best run per version.
        keep_best_row(by_key.setdefault(key, {}), slug, row, "score")
    return by_key


def update_arc_prize_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, ARC_PRIZE_KEY_URLS["arc_agi_3"],
        key_urls=ARC_PRIZE_KEY_URLS, fill_urls_only=fill_urls_only,
    )


def build_fetch_cybergym_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_cybergym_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """CyberGym and ExploitGym, one column each, off cybergym.io.

    fetch_cybergym.py names the column on every row, as fetch_osworld.py does,
    and one mapping file serves both boards: they are one site's leaderboards
    and label models the same way.
    """
    cmd = build_fetch_cybergym_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_cybergym.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected cybergym JSON format: expected a list")

    cybergym_to_slug = load_cybergym_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        key = row.get("benchmark")
        if key not in CYBERGYM_KEY_URLS:
            continue
        name = row.get("model")
        if not isinstance(name, str) or not name:
            continue
        slug = cybergym_to_slug.get(name)
        if not slug:
            continue
        # A model run under two agents (GPT-5.4 in OpenAI's own and in Codex
        # CLI) keeps its better row, as the board ranks it.
        keep_best_row(by_key.setdefault(key, {}), slug, row, "score")
    return by_key


def update_cybergym_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, CYBERGYM_KEY_URLS[fetch_cybergym.CYBERGYM_KEY],
        key_urls=CYBERGYM_KEY_URLS, fill_urls_only=fill_urls_only,
    )


def build_fetch_sec_bench_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_sec_bench_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """SEC-bench Pro's snapshots, one column each; every row names its own."""
    cmd = build_fetch_sec_bench_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_sec_bench.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected sec_bench JSON format: expected a list")

    sec_bench_to_slug = load_sec_bench_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        if not isinstance(name, str) or not name:
            continue
        slug = sec_bench_to_slug.get(name)
        if not slug:
            continue
        key = row.get("key")
        if key not in SEC_BENCH_KEY_URLS:
            continue
        keep_best_row(by_key.setdefault(key, {}), slug, row, "score")
    return by_key


def update_sec_bench_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, SEC_BENCH_SOURCE_URL,
        key_urls=SEC_BENCH_KEY_URLS, fill_urls_only=fill_urls_only,
    )


def build_fetch_deepcve_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_deepcve_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """DeepCVE's one column. A row per (model, effort); a model's best wins,
    which is the board's own default "Best effort" view."""
    cmd = build_fetch_deepcve_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_deepcve.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected deepcve JSON format: expected a list")

    deepcve_to_slug = load_deepcve_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        if not isinstance(name, str) or not name:
            continue
        slug = deepcve_to_slug.get(name)
        if not slug:
            continue
        key = row.get("key")
        if key not in DEEPCVE_KEY_URLS:
            continue
        keep_best_row(by_key.setdefault(key, {}), slug, row, "score")
    return by_key


def update_deepcve_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, DEEPCVE_SOURCE_URL,
        key_urls=DEEPCVE_KEY_URLS, fill_urls_only=fill_urls_only,
    )


def build_fetch_hle_diamond_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_hle_diamond_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_hle_diamond_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_hle_diamond.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected hle_diamond JSON format: expected a list")

    hle_diamond_to_slug = load_hle_diamond_to_slug_mapping(mapping_path)
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        if not isinstance(name, str) or not name:
            continue
        slug = hle_diamond_to_slug.get(name)
        if not slug:
            continue
        keep_best_row(by_slug, slug, row, "score")
    return by_slug


def update_hle_diamond_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        row = by_slug.get(slug)
        if row is None:
            continue

        matched += 1
        updated += apply_score(
            doc, model, slug, fetch_hle_diamond.KEY, row.get("score"),
            HLE_DIAMOND_SOURCE_URL, changes, fill_urls_only=fill_urls_only,
        )

    return matched, updated, changes


def build_fetch_bfcl_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_bfcl_data(script: Path, mapping_path: Path) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_bfcl_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_bfcl.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected bfcl JSON format: expected a list")

    bfcl_to_slug = load_bfcl_to_slug_mapping(mapping_path)
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        bfcl_name = row.get("model")
        if not isinstance(bfcl_name, str) or not bfcl_name:
            continue
        slug = bfcl_to_slug.get(bfcl_name)
        if not slug:
            continue
        # One mapped name covers a model's "(FC)" and "(Prompt)" rows; the
        # better of the two is the model's reported result.
        keep_best_row(by_slug, slug, row, "score")
    return by_slug


def update_bfcl_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        bfcl_model = by_slug.get(slug)
        if bfcl_model is None:
            continue

        matched += 1
        updated += apply_score(
            doc, model, slug, "bfcl_v4", bfcl_model.get("score"),
            BFCL_SOURCE_URL, changes, fill_urls_only=fill_urls_only,
        )

    return matched, updated, changes


def build_fetch_deepswe_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_deepswe_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """benchlm.ai's DeepSWE mirror, filed under the revision it mirrors.

    benchlm reads one of Datacurve's artifacts and names which; rows that
    arrive without a revision are dropped rather than guessed into a column.
    """
    cmd = build_fetch_deepswe_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_deepswe.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected deepswe JSON format: expected a list")

    deepswe_to_slug = load_deepswe_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    unversioned = 0
    for row in payload:
        if not isinstance(row, dict):
            continue
        deepswe_name = row.get("model")
        if not isinstance(deepswe_name, str) or not deepswe_name:
            continue
        slug = deepswe_to_slug.get(deepswe_name)
        if not slug:
            continue
        if not keep_best_by_revision(by_key, "deepswe", slug, row):
            unversioned += 1
    if unversioned:
        print(
            f"  skipped {unversioned} deepswe row(s) naming no known revision",
            file=sys.stderr,
        )
    return by_key


def update_deepswe_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, DEEPSWE_SOURCE_URL, fill_urls_only=fill_urls_only
    )


def build_fetch_frontierswe_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_frontierswe_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """FrontierSWE's boards, one column per revision the site publishes.

    The scraper reports V2 and the preserved V1 board without merging them, so
    a model on both arrives twice; each row goes to its own revision's column
    and is ranked only against that revision. The two do not share a metric --
    V2 is a mean@5 task percentage, V1 a pairwise win rate -- so a blend would
    not even be a blend of like numbers.
    """
    cmd = build_fetch_frontierswe_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_frontierswe.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected frontierswe JSON format: expected a list")

    frontierswe_to_slug = load_frontierswe_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    unversioned = 0
    for row in payload:
        if not isinstance(row, dict):
            continue
        frontierswe_name = row.get("model")
        if not isinstance(frontierswe_name, str) or not frontierswe_name:
            continue
        slug = frontierswe_to_slug.get(frontierswe_name)
        if not slug:
            continue
        if not keep_best_by_revision(by_key, "frontierswe", slug, row):
            unversioned += 1
    if unversioned:
        print(
            f"  skipped {unversioned} frontierswe row(s) naming no known revision",
            file=sys.stderr,
        )
    return by_key


def update_frontierswe_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, FRONTIERSWE_SOURCE_URL,
        key_urls=FRONTIERSWE_KEY_URLS, fill_urls_only=fill_urls_only,
    )


def build_fetch_tbench_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_tbench_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """tbench.ai's boards, one column per Terminal-Bench revision.

    Each row names the column it was read for, so a model on several boards
    arrives once per board and is ranked only against that board's runs.
    """
    cmd = build_fetch_tbench_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_tbench.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected tbench JSON format: expected a list")

    tbench_to_slug = load_tbench_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        key = row.get("benchmark")
        if key not in TBENCH_KEY_URLS:
            continue
        tbench_name = row.get("model")
        if not isinstance(tbench_name, str) or not tbench_name:
            continue
        slug = tbench_to_slug.get(tbench_name)
        if not slug:
            continue
        if not fetch_tbench.agent_allowed(key, row.get("agent")):
            continue
        # One row per (agent, model, reasoning effort); the leaderboard's own
        # ranking takes the best run, so the collision rule matches it.
        keep_best_row(by_key.setdefault(key, {}), slug, row, "score")
    return by_key


def update_tbench_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, TBENCH_KEY_URLS["terminal_bench_4_0"],
        key_urls=TBENCH_KEY_URLS, fill_urls_only=fill_urls_only,
    )


def build_fetch_agents_last_exam_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_agents_last_exam_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """ALE's releases, one column each: v1.5, and the legacy v1.1 and v1.0."""
    cmd = build_fetch_agents_last_exam_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_agents_last_exam.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected agents-last-exam JSON format: expected a list")

    ale_to_slug = load_agents_last_exam_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    unversioned = 0
    for row in payload:
        if not isinstance(row, dict):
            continue
        ale_name = row.get("model")
        if not isinstance(ale_name, str) or not ale_name:
            continue
        slug = ale_to_slug.get(ale_name)
        if not slug:
            continue
        # One row per (harness, model, harness variant); best run wins within
        # its release, which is how the leaderboard ranks a model across its
        # efforts. A release with no column is counted, never filed next door.
        if not keep_best_by_revision(by_key, "agents_last_exam", slug, row):
            unversioned += 1
    if unversioned:
        print(
            f"  skipped {unversioned} agents-last-exam row(s) naming no known release",
            file=sys.stderr,
        )
    return by_key


def update_agents_last_exam_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, AGENTS_LAST_EXAM_SOURCE_URL,
        key_urls=AGENTS_LAST_EXAM_KEY_URLS, fill_urls_only=fill_urls_only,
    )


def build_fetch_datacurve_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json", "--all-configs"]


def fetch_datacurve_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """DeepSWE scores from the benchmark's own leaderboard, one column per revision.

    Shares the benchlm mapping file: both sources label a run
    "<model>[<effort>]", so a configuration reviewed once is mapped for both.
    Every configuration of every published revision is fetched
    (--all-configs), and within a revision the best configuration that maps to
    a slug wins -- the same rule keep_best_row applies to harness variants,
    applied per revision so a 1.0 number can never outrank a 1.1 one.
    """
    cmd = build_fetch_datacurve_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_datacurve.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected datacurve JSON format: expected a list")

    deepswe_to_slug = load_deepswe_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    unversioned = 0
    for row in payload:
        if not isinstance(row, dict):
            continue
        datacurve_name = row.get("model")
        if not isinstance(datacurve_name, str) or not datacurve_name:
            continue
        slug = deepswe_to_slug.get(datacurve_name)
        if not slug:
            continue
        if not keep_best_by_revision(by_key, "deepswe", slug, row):
            unversioned += 1
    if unversioned:
        print(
            f"  skipped {unversioned} datacurve row(s) naming no known revision",
            file=sys.stderr,
        )
    return by_key


def update_datacurve_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, DATACURVE_SOURCE_URL, fill_urls_only=fill_urls_only
    )


def build_fetch_frontiercode_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_frontiercode_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """Cognition's FrontierCode boards, one column per revision and task subset.

    The scraper reports every revision and every subset without merging them,
    so a model published throughout arrives four times -- 1.1 Main, 1.1
    Extended, 1.0 Main, 1.0 Extended. Each row goes to the column for its own
    board and is ranked only against that board: Extended reads about thirteen
    points above Main for the same model, so letting the two compete for one
    column would be the same blend the revision split exists to end.

    A row whose subset has no column (1.0's Extended board) or whose revision
    has none is counted and reported rather than folded into a neighbour's.
    """
    cmd = build_fetch_frontiercode_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_frontiercode.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected frontiercode JSON format: expected a list")

    frontiercode_to_slug = load_frontiercode_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    uncolumned = 0
    for row in payload:
        if not isinstance(row, dict):
            continue
        frontiercode_name = row.get("model")
        if not isinstance(frontiercode_name, str) or not frontiercode_name:
            continue
        slug = frontiercode_to_slug.get(frontiercode_name)
        if not slug:
            continue
        base = subset_base("frontiercode", row.get("subset"))
        if base is None or not keep_best_by_revision(by_key, base, slug, row):
            uncolumned += 1
    if uncolumned:
        print(
            f"  skipped {uncolumned} frontiercode row(s) naming no known revision or subset",
            file=sys.stderr,
        )
    return by_key


def update_frontiercode_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, FRONTIERCODE_SOURCE_URL, fill_urls_only=fill_urls_only
    )


def build_fetch_swe_atlas_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--track", "all", "--format", "json"]


def fetch_swe_atlas_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_swe_atlas_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_swe_atlas.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected swe_atlas JSON format: expected a list")

    swe_atlas_to_slug = load_swe_atlas_to_slug_mapping(mapping_path)
    # slug -> {benchmark_key -> best score across harness variants}
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        score = row.get("score")
        # The legacy v1.0 track boards and the v1.1 page each name their
        # revision; the column is the base plus that revision, and a revision
        # llm.json has no column for is noted and not written (see
        # _revisions.py).
        base = row.get("base")
        if not isinstance(name, str) or not isinstance(base, str):
            continue
        key = known_revision_key(base, row.get("revision"))
        if key is None:
            note_newer_revision(base, row.get("revision"))
            continue
        if not isinstance(score, (int, float)):
            continue
        slug = swe_atlas_to_slug.get(name)
        if not slug:
            continue
        scores = by_slug.setdefault(slug, {})
        # A model may appear under several harnesses per track; keep the best.
        if key not in scores or score > scores[key]:
            scores[key] = score
    return by_slug


def update_swe_atlas_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        swe_atlas_scores = by_slug.get(slug)
        if not swe_atlas_scores:
            continue

        matched += 1
        for benchmark_key, new_value in swe_atlas_scores.items():
            updated += apply_score(
                doc, model, slug, benchmark_key, new_value,
                SWE_ATLAS_KEY_URLS[benchmark_key], changes,
                fill_urls_only=fill_urls_only,
            )

    return matched, updated, changes


def build_fetch_evals_report_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--benchmark", "all", "--format", "json"]


def fetch_evals_report_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_evals_report_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_evals_report.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected evals_report JSON format: expected a list")

    evals_report_to_slug = load_evals_report_to_slug_mapping(mapping_path)
    # slug -> {benchmark_key -> best score across reported runs}
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        key = row.get("key")
        score = row.get("score")
        if not isinstance(name, str) or not isinstance(key, str):
            continue
        if not isinstance(score, (int, float)):
            continue
        slug = evals_report_to_slug.get(name)
        if not slug:
            continue
        scores = by_slug.setdefault(slug, {})
        # A model may have several reported runs per benchmark; keep the best.
        if key not in scores or score > scores[key]:
            scores[key] = score
    return by_slug


def update_evals_report_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        evals_report_scores = by_slug.get(slug)
        if not evals_report_scores:
            continue

        matched += 1
        for benchmark_key, new_value in evals_report_scores.items():
            updated += apply_score(
                doc, model, slug, benchmark_key, new_value,
                EVALS_REPORT_KEY_URLS[benchmark_key], changes,
                fill_urls_only=fill_urls_only,
            )

    return matched, updated, changes


def build_fetch_vals_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--benchmark", "all", "--format", "json"]


def fetch_vals_data(script: Path, mapping_path: Path) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_vals_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_vals.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected vals JSON format: expected a list")

    vals_to_slug = load_vals_to_slug_mapping(mapping_path)
    # slug -> {benchmark_key -> best score across the rows that reach it}
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        key = row.get("key")
        score = row.get("score")
        if not isinstance(name, str) or not isinstance(key, str):
            continue
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            continue
        slug = vals_to_slug.get(name)
        if not slug:
            continue
        scores = by_slug.setdefault(slug, {})
        # Two Vals paths can map to one slug (a model served by more than one
        # provider); keep the best, the same rule keep_best_row() applies
        # within a single board.
        if key not in scores or score > scores[key]:
            scores[key] = score
    return by_slug


def update_vals_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        vals_scores = by_slug.get(slug)
        if not vals_scores:
            continue

        matched += 1
        for benchmark_key, new_value in vals_scores.items():
            updated += apply_score(
                doc, model, slug, benchmark_key, new_value,
                VALS_KEY_URLS[benchmark_key], changes,
                fill_urls_only=fill_urls_only,
            )

    return matched, updated, changes


def build_fetch_swe_marathon_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_swe_marathon_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, dict[str, Any]]]:
    """SWE-Marathon pass@1, one column per published board.

    The site ships the current v1.2 board beside the v1.1 and v1.0 archives and
    none of them are comparable, so each fills its own column. Within a board the rows are
    one per (model, scaffold, reasoning effort) and the score is
    configuration-dependent, so the model's best result on that board is what
    lands -- the same "best reported run wins" rule the evals.report ingest
    uses, applied per revision.
    """
    cmd = build_fetch_swe_marathon_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_swe_marathon.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected swe_marathon JSON format: expected a list")

    swe_marathon_to_slug = load_swe_marathon_to_slug_mapping(mapping_path)
    by_key: dict[str, dict[str, dict[str, Any]]] = {}
    unversioned = 0
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        if not isinstance(name, str) or not is_number(row.get("score")):
            continue
        slug = swe_marathon_to_slug.get(name)
        if not slug:
            continue
        if not keep_best_by_revision(by_key, "swe_marathon", slug, row):
            unversioned += 1
    if unversioned:
        print(
            f"  skipped {unversioned} swe_marathon row(s) naming no known revision",
            file=sys.stderr,
        )
    return by_key


def update_swe_marathon_scores(
    doc: dict[str, Any],
    by_key: dict[str, dict[str, dict[str, Any]]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    return apply_revision_scores(
        doc, by_key, SWE_MARATHON_SOURCE_URL, fill_urls_only=fill_urls_only
    )


def build_fetch_spheron_cmd(script: Path, paths: list[str]) -> list[str]:
    cmd = [sys.executable, str(script), "--format", "json"]
    for path in paths:
        cmd.extend(["--model", path])
    return cmd


def fetch_spheron_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    spheron_to_slug = load_spheron_to_slug_mapping(mapping_path)
    paths = sorted(spheron_to_slug)
    if not paths:
        return {}

    cmd = build_fetch_spheron_cmd(script, paths)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_spheron.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected spheron JSON format: expected a list")

    spheron_folded = {path.casefold(): slug for path, slug in spheron_to_slug.items()}
    # slug -> {quant -> vram GB, source -> {quant -> per-model page}}
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        if not isinstance(name, str):
            continue
        # Spheron answers with its own capitalisation of the repo id
        # (nex-agi/Nex-N2.5-Max for a request for Nex-N2.5-max), and Hugging
        # Face ids are case-insensitive, so the lookup is too.
        slug = spheron_to_slug.get(name) or spheron_folded.get(name.casefold())
        if not slug:
            continue
        vram = by_slug.setdefault(
            slug,
            {"fp16": None, "int8": None, "int4": None, "source": {}},
        )
        source = row.get("source")
        for quant, source_key in (
            ("fp16", "vram_fp16"),
            ("int8", "vram_int8"),
            ("int4", "vram_int4"),
        ):
            value = row.get(source_key)
            old = vram.get(quant)
            # Two spheron paths can fold onto one slug (a repo and its dated
            # revision). VRAM is a requirement rather than a score, so the
            # larger estimate wins: it is the one the model actually fits in.
            if not is_number(old) or (is_number(value) and value > old):
                vram[quant] = value
                if isinstance(source, str) and source:
                    vram["source"][quant] = source
    return by_slug


def update_spheron_vram(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    if overrides is None:
        overrides = _vram_overrides.load()
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        vram_data = by_slug.get(slug)
        if not vram_data:
            continue

        matched += 1
        vram = model.setdefault("vram", {})
        if not isinstance(vram, dict):
            continue
        vram_source = model.get("vram_source")
        if not isinstance(vram_source, dict):
            vram_source = None

        for quant in ("fp16", "int8", "int4"):
            new_value = vram_data.get(quant)
            old_value = vram.get(quant)
            # A reading ruled out by hand (_vram_overrides) leaves the hand
            # figure and its source standing; any other reading means Spheron
            # has moved, and it takes the cell back.
            ignored = _vram_overrides.ignored_value(overrides, slug, quant)
            if ignored is not None:
                if new_value == ignored:
                    continue
                print(
                    f"note: spheron now reports vram_{quant}={new_value} for {slug}, "
                    f"not the {ignored} ruled out in {_vram_overrides.OVERRIDES_PATH.name}; "
                    "taking it and the entry can be removed",
                    file=sys.stderr,
                )
            # Never overwrite an existing non-null value with null.
            if old_value is not None and new_value is None:
                continue
            if old_value != new_value:
                vram[quant] = new_value
                updated += 1
                changes.append((slug, f"vram_{quant}", old_value, new_value))
            source = vram_data.get("source", {}).get(quant)
            if new_value is not None and isinstance(source, str) and source:
                if vram_source is None:
                    vram_source = {}
                    model["vram_source"] = vram_source
                vram_source[quant] = source

    return matched, updated, changes


def build_fetch_llmstats_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--format", "json"]


def fetch_llmstats_data(
    script: Path, model_mapping_path: Path, benchmark_mapping_path: Path
) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_llmstats_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_llmstats.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected llmstats JSON format: expected a list")

    llmstats_to_slug = load_llmstats_to_slug_mapping(model_mapping_path)
    label_to_key = load_llmstats_benchmark_to_key_mapping(benchmark_mapping_path)
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        llmstats_name = row.get("model")
        scores = row.get("scores")
        if not isinstance(llmstats_name, str) or not llmstats_name or not isinstance(scores, dict):
            continue
        slug = llmstats_to_slug.get(llmstats_name)
        if not slug:
            continue
        mapped: dict[str, Any] = {}
        for label, value in scores.items():
            key = label_to_key.get(label)
            if not key or value is None:
                continue
            # llm-stats reports 0-1 scores; store as percentages like other sources.
            # Several labels can alias one benchmark; the best run wins.
            percent = to_percent(value)
            old = mapped.get(key)
            if not is_number(old) or (is_number(percent) and percent > old):
                mapped[key] = percent
        if not mapped:
            continue
        # Several llm-stats ids fold onto one slug (a base id and its "-high"
        # sibling, a dated re-release). Merge them per benchmark, best run wins,
        # so the payload's ordering cannot decide the number.
        merged = by_slug.setdefault(slug, {})
        for key, value in mapped.items():
            old = merged.get(key)
            if not is_number(old) or (is_number(value) and value > old):
                merged[key] = value
    return by_slug


def update_llmstats_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        llmstats_scores = by_slug.get(slug)
        if not llmstats_scores:
            continue

        matched += 1
        for benchmark_key, new_value in llmstats_scores.items():
            # General aggregator: keep aa (and every named source) leading.
            # Only fill nulls, never overwrite an existing value.
            updated += apply_score(
                doc, model, slug, benchmark_key, new_value,
                LLMSTATS_SOURCE_URL, changes,
                fill_only=True, fill_urls_only=fill_urls_only,
            )

    return matched, updated, changes


def build_fetch_openrouter_cmd(script: Path, models: list[str]) -> list[str]:
    cmd = [sys.executable, str(script), "--format", "json"]
    for model in models:
        cmd.extend(["--model", model])
    return cmd


def fetch_openrouter_data(
    script: Path, mapping_path: Path
) -> dict[str, dict[str, Any]]:
    # Per-model like Spheron: the mapped ids are the pages that get read.
    openrouter_to_slug = load_openrouter_to_slug_mapping(mapping_path)
    models = sorted(openrouter_to_slug)
    if not models:
        return {}

    cmd = build_fetch_openrouter_cmd(script, models)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_openrouter.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected openrouter JSON format: expected a list")

    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        slug = openrouter_to_slug.get(row.get("model"))
        if not slug:
            continue
        keep_best_row(by_slug, slug, row, "score")
    return by_slug


def update_openrouter_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        openrouter_model = by_slug.get(slug)
        if openrouter_model is None:
            continue
        source = openrouter_model.get("source")
        if not isinstance(source, str) or not source:
            continue

        matched += 1
        # Not fill-only: rank decides (_precedence.RANK_ENDPOINT_RUN), so the
        # model cards and hand entries yield to it and every other fetcher,
        # llm-stats' fill-only ingest included, takes it over.
        updated += apply_score(
            doc, model, slug, fetch_openrouter.BENCHMARK, openrouter_model.get("score"),
            source, changes, fill_urls_only=fill_urls_only,
        )

    return matched, updated, changes


def build_fetch_epoch_cmd(script: Path) -> list[str]:
    return [sys.executable, str(script), "--benchmark", "all", "--format", "json"]


def fetch_epoch_data(script: Path, mapping_path: Path) -> dict[str, dict[str, Any]]:
    cmd = build_fetch_epoch_cmd(script)
    proc = run_fetch(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"fetch_epoch.py failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout)
    if not isinstance(payload, list):
        raise RuntimeError("Unexpected epoch JSON format: expected a list")

    epoch_to_slug = load_epoch_to_slug_mapping(mapping_path)
    # Only the columns fetch_epoch.py can file a row under, each credited to
    # the hub page it was read from: a row naming anything else is not one
    # this ingest knows how to rank.
    known_keys = fetch_epoch.possible_keys()
    known_pages = set(EPOCH_PAGE_URLS.values())
    # slug -> {benchmark_key -> the best-scoring configuration's row}
    by_slug: dict[str, dict[str, Any]] = {}
    for row in payload:
        if not isinstance(row, dict):
            continue
        key = row.get("key")
        source = row.get("source")
        if key not in known_keys or not isinstance(source, str):
            continue
        if canonical(source) not in known_pages:
            continue
        slug = epoch_to_slug.get(row.get("model"))
        if not slug:
            continue
        # A model's reasoning efforts and provider copies fold onto one slug;
        # the best configuration wins, as on every board.
        keep_best_row(by_slug.setdefault(slug, {}), key, row, "score")
    return by_slug


def update_epoch_scores(
    doc: dict[str, Any],
    by_slug: dict[str, dict[str, Any]],
    fill_urls_only: bool = False,
) -> tuple[int, int, list[tuple[str, str, Any, Any]]]:
    models = doc.get("models", [])
    matched = 0
    updated = 0
    changes: list[tuple[str, str, Any, Any]] = []

    for model in models:
        slug = model.get("name")
        if not isinstance(slug, str) or not slug:
            continue
        epoch_rows = by_slug.get(slug)
        if not epoch_rows:
            continue

        matched += 1
        # Not fill-only: rank decides (_precedence.RANK_BENCHMARKING_HUB), so
        # it takes a cell only from the model cards and hand entries, and
        # every other fetcher -- llm-stats' fill-only ingest included
        # (_precedence.yields_to_fill_only) -- takes a hub value over.
        for benchmark_key, row in epoch_rows.items():
            updated += apply_score(
                doc, model, slug, benchmark_key, row.get("score"),
                row["source"], changes, fill_urls_only=fill_urls_only,
            )

    return matched, updated, changes


def report_switches(doc: dict[str, Any], found: dict[str, tuple[dict, dict, dict]]) -> list:
    """Report every column whose scores moved together this run.

    The net under the sources that state no version (see _switch_detector):
    a column re-scored in place is printed and recorded as a fetch warning, so
    it reaches the workflow's warnings and the run summary instead of passing
    as a routine refresh. Nothing is changed or held back.
    """
    shifts = _switch_detector.detect(
        {name: state[0] for name, state in found.items()},
        _switch_detector.doc_scores(doc),
        skip=_switch_detector.derived_keys(doc),
        sources_before={name: state[2] for name, state in found.items()},
        sources_after=_switch_detector.doc_scores(doc, "scores_source"),
    )
    for shift in shifts:
        message = shift.describe()
        print(f"  warning: {message}", file=sys.stderr)
        if shift.same_source:
            _fetch_warnings.record("update.py", message, source=f"switch:{shift.key}")
    for base, label in sorted(NEWER_REVISIONS):
        message = (
            f"{base} publishes revision {label}, newer than every llm.json column for it; "
            "its rows were skipped -- add a column (_revisions.KNOWN_REVISIONS) to read them"
        )
        print(f"  warning: {message}", file=sys.stderr)
        _fetch_warnings.record("update.py", message, source=f"new-version:{base}")
    return shifts


def snapshot_scores(doc: dict[str, Any]) -> dict[str, tuple[dict, dict, dict]]:
    """Each model's scores, dates and sources as the run found them."""
    snapshot: dict[str, tuple[dict, dict, dict]] = {}
    for model in doc.get("models", []):
        name = model.get("name")
        if isinstance(name, str):
            snapshot[name] = tuple(
                dict(model.get(field) or {}) if isinstance(model.get(field), dict) else {}
                for field in ("scores", "scores_updated", "scores_source")
            )
    return snapshot


def undo_round_trips(
    doc: dict[str, Any],
    snapshot: dict[str, tuple[dict, dict, dict]],
    changes: list[tuple[str, str, Any, Any]],
) -> list[tuple[str, str, Any, Any]]:
    """Drop the writes that ended where they started; return the changes left.

    Two sources of equal standing that disagree on one column both write it
    every run -- evals.report's 80.9 for Llama 4 Maverick's MMLU-Pro, then Vals'
    79.4 -- so the score ends the run exactly as it began, but its date is
    restamped to today every time. A (model, benchmark) whose value and source
    are back to what the run found gets its original date back, and its
    intermediate writes leave the change table.
    """
    by_name = {m.get("name"): m for m in doc.get("models", []) if isinstance(m, dict)}
    reverted: set[tuple[str, str]] = set()
    for slug, key in {(slug, key) for slug, key, _old, _new in changes}:
        model = by_name.get(slug)
        before = snapshot.get(slug)
        if model is None or before is None or key not in before[0]:
            continue
        scores_before, updated_before, source_before = before
        if (
            (model.get("scores") or {}).get(key) == scores_before.get(key)
            and (model.get("scores_source") or {}).get(key) == source_before.get(key)
        ):
            if isinstance(model.get("scores_updated"), dict) and key in updated_before:
                model["scores_updated"][key] = updated_before[key]
            reverted.add((slug, key))
    return [change for change in changes if (change[0], change[1]) not in reverted]


def source_update(
    failures: list[str], empty: Any, label: str, fn: Callable[..., Any], *args: Any,
    **kwargs: Any,
) -> Any:
    """One source's update_*() under timed(), or `empty` when it raised.

    The ingest counterpart of source_data(): a source whose rows trip a bug
    in its ingest loses the rest of its own writes, not the whole run's. What
    it wrote before raising stays -- each of those writes went through
    apply_score() and is valid on its own.
    """
    RUN_REPORTS.step_pages = set()
    try:
        return timed(label, fn, *args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - any ingest bug is one source's
        # It stopped partway, so a score missing from what it read is not one
        # its source dropped (replace_dropped_scores).
        RUN_REPORTS.failed_pages |= RUN_REPORTS.step_pages
        failures.append(f"{label}: {type(exc).__name__}: {exc}")
        print(f"error: {label} failed; its remaining writes are skipped: {exc!r}", file=sys.stderr)
        return empty


def source_data(
    failures: list[str], fetch: Callable[..., dict[str, Any]], *args: Any
) -> dict[str, Any]:
    """One source's fetch_*_data(), or {} when that source failed.

    A fetcher raises -- and exits non-zero -- when its page moved: a table gone,
    a column renamed, a scale that no longer reads as a percentage. That is one
    source to look at, not a reason to throw away every other source's scores
    for the run, so the failure is recorded, the source contributes nothing,
    and main() exits WARNINGS_ONLY_EXIT once the rest are written -- a warning
    on CI, not a failed run (_fetch_warnings.py). Which values land does
    not depend on which sources ran (_precedence.py), so a skipped source only
    leaves its own columns where the last good run put them.
    """
    try:
        return fetch(*args)
    except Exception as exc:  # noqa: BLE001 - any failure is this source's
        name = fetch.__name__.removeprefix("fetch_").removesuffix("_data")
        message = str(exc).strip().splitlines()
        summary = message[-1] if message else type(exc).__name__
        failures.append(f"{name}: {summary}")
        _fetch_warnings.record("update.py", str(exc).strip() or summary, source=name)
        print(f"error: source {name} failed and is skipped this run:\n{exc}", file=sys.stderr)
        return {}


def main() -> int:
    # Against the same clock the per-phase lines use, so the phases can be read
    # against the whole and what is left over is visibly what is left over.
    run_started = time.monotonic()
    # One run's reports only: nothing a previous call saw may drop a score.
    global RUN_REPORTS
    RUN_REPORTS = RunReports()
    args = parse_args()
    skip_retired_sources(args)
    if args.fill_source_urls:
        # Spheron carries VRAM estimates, not benchmark scores; the URL
        # backfill has nothing to attribute there.
        args.skip_spheron = True
    llm_path = Path(args.json_file)
    aa_path = AA_SCRIPT
    aa_coding_agents_path = AA_CODING_AGENTS_SCRIPT
    osworld_path = OSWORLD_SCRIPT
    huggingface_path = HF_SCRIPT
    deepswe_path = DEEPSWE_SCRIPT
    datacurve_path = DATACURVE_SCRIPT
    toolathlon_path = TOOLATHLON_SCRIPT
    mcp_atlas_path = MCP_ATLAS_SCRIPT
    swe_bench_pro_v2_path = SWE_BENCH_PRO_V2_SCRIPT
    zerobench_path = ZEROBENCH_SCRIPT
    arena_path = ARENA_SCRIPT
    arc_prize_path = ARC_PRIZE_SCRIPT
    bfcl_path = BFCL_SCRIPT
    frontierswe_path = FRONTIERSWE_SCRIPT
    programbench_path = PROGRAMBENCH_SCRIPT
    swe_sweep_path = SWE_SWEEP_SCRIPT
    gamedevbench_path = GAMEDEVBENCH_SCRIPT
    design_arena_path = DESIGN_ARENA_SCRIPT
    minebench_path = MINEBENCH_SCRIPT
    gameatlas_path = GAMEATLAS_SCRIPT
    blenderworld_path = BLENDERWORLD_SCRIPT
    worlds_arena_path = WORLDS_ARENA_SCRIPT
    hy3duniverse_path = HY3DUNIVERSE_SCRIPT
    kernelbench_path = KERNELBENCH_SCRIPT
    real_swe_path = REAL_SWE_SCRIPT
    tbench_path = TBENCH_SCRIPT
    agents_last_exam_path = AGENTS_LAST_EXAM_SCRIPT
    frontiercode_path = FRONTIERCODE_SCRIPT
    swe_atlas_path = SWE_ATLAS_SCRIPT
    evals_report_path = EVALS_REPORT_SCRIPT
    vals_path = VALS_SCRIPT
    swe_marathon_path = SWE_MARATHON_SCRIPT
    spheron_path = SPHERON_SCRIPT
    llmstats_path = LLMSTATS_SCRIPT
    openrouter_path = OPENROUTER_SCRIPT
    epoch_path = EPOCH_SCRIPT
    cybergym_path = CYBERGYM_SCRIPT
    sec_bench_path = SEC_BENCH_SCRIPT
    deepcve_path = DEEPCVE_SCRIPT
    hle_diamond_path = HLE_DIAMOND_SCRIPT
    aa_coding_agents_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-aa-coding-agents-to-artificialanalysis.json"
    )
    osworld_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-osworld-to-artificialanalysis.json"
    )
    huggingface_mapping_path = Path(__file__).resolve().with_name(
        "huggingface-benchmark-name-mapping.json"
    )
    deepswe_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-deepswe-to-artificialanalysis.json"
    )
    toolathlon_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-toolathlon-to-artificialanalysis.json"
    )
    programbench_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-programbench-to-artificialanalysis.json"
    )
    swe_sweep_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-swe-sweep-to-artificialanalysis.json"
    )
    gamedevbench_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-gamedevbench-to-artificialanalysis.json"
    )
    minebench_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-minebench-to-artificialanalysis.json"
    )
    gameatlas_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-gameatlas-to-artificialanalysis.json"
    )
    blenderworld_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-blenderworld-to-artificialanalysis.json"
    )
    worlds_arena_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-worlds-arena-to-artificialanalysis.json"
    )
    hy3duniverse_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-hy3duniverse-to-artificialanalysis.json"
    )
    kernelbench_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-kernelbench-to-artificialanalysis.json"
    )
    real_swe_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-real-swe-to-artificialanalysis.json"
    )
    mcp_atlas_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-mcp-atlas-to-artificialanalysis.json"
    )
    swe_bench_pro_v2_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-swe-bench-pro-v2-to-artificialanalysis.json"
    )
    zerobench_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-zerobench-to-artificialanalysis.json"
    )
    arena_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-arena-to-artificialanalysis.json"
    )
    arc_prize_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-arc-prize-to-artificialanalysis.json"
    )
    bfcl_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-bfcl-to-artificialanalysis.json"
    )
    frontierswe_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-frontierswe-to-artificialanalysis.json"
    )
    tbench_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-tbench-to-artificialanalysis.json"
    )
    agents_last_exam_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-agents-last-exam-to-artificialanalysis.json"
    )
    frontiercode_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-frontiercode-to-artificialanalysis.json"
    )
    swe_atlas_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-swe-atlas-to-artificialanalysis.json"
    )
    evals_report_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-evals-report-to-artificialanalysis.json"
    )
    vals_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-vals-to-artificialanalysis.json"
    )
    swe_marathon_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-swe-marathon-to-artificialanalysis.json"
    )
    spheron_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-spheron-to-artificialanalysis.json"
    )
    llmstats_model_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-llmstats-to-artificialanalysis.json"
    )
    openrouter_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-openrouter-to-artificialanalysis.json"
    )
    epoch_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-epoch-to-artificialanalysis.json"
    )
    cybergym_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-cybergym-to-artificialanalysis.json"
    )
    sec_bench_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-sec-bench-to-artificialanalysis.json"
    )
    deepcve_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-deepcve-to-artificialanalysis.json"
    )
    hle_diamond_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-hle-diamond-to-artificialanalysis.json"
    )
    aa_model_mapping_path = Path(__file__).resolve().with_name(
        "model-name-mapping-llm-to-artificialanalysis.json"
    )
    llmstats_benchmark_mapping_path = Path(__file__).resolve().with_name(
        "llmstats-benchmark-name-mapping.json"
    )

    doc = timed(
        f"read {llm_path.name}",
        lambda: json.loads(llm_path.read_text(encoding="utf-8")),
    )
    models = doc.get("models", [])
    if not isinstance(models, list):
        raise RuntimeError("Invalid JSON: models must be a list")

    # Which rows are closed reference models is decided by
    # reference-models.json, and carried in llm.json for the consumers that
    # read nothing else (llm.html, llm-cli, an export). Brought in step here,
    # before any score is written, so a slug added to the list is a reference
    # row from this run on rather than the next one.
    for name, marked in apply_reference_flags(doc):
        print(f"{name}: {'now' if marked else 'no longer'} a reference model")
    for slug in missing_reference_models(doc):
        print(
            f"Warning: reference model '{slug}' has no entry in {llm_path.name}; "
            f"add it with ./add.py --name {slug}",
            file=sys.stderr,
        )

    if args.fill_source_urls:
        # Materialize the map for every model so the file ends up with the
        # same full-key null-placeholder convention scores/scores_updated use.
        benchmark_keys = list((doc.get("benchmarks") or {}).keys())
        for model in models:
            if isinstance(model, dict):
                ensure_scores_source(model, benchmark_keys)

    slugs = unique_names(models)
    spheron_paths = sorted(load_spheron_to_slug_mapping(spheron_mapping_path))
    openrouter_models = sorted(load_openrouter_to_slug_mapping(openrouter_mapping_path))
    listed: list[list[str]] = []
    if not args.skip_aa:
        listed.append(build_list_models_cmd(aa_path))
    if not args.skip_aa_coding_agents:
        listed.append(build_fetch_aa_coding_agents_cmd(aa_coding_agents_path))
    if not args.skip_osworld:
        listed.append(build_fetch_osworld_cmd(osworld_path))
    if not args.skip_llmstats:
        listed.append(build_fetch_llmstats_cmd(llmstats_path))
    if not args.skip_openrouter and openrouter_models:
        listed.append(build_fetch_openrouter_cmd(openrouter_path, openrouter_models))
    if not args.skip_epoch:
        listed.append(build_fetch_epoch_cmd(epoch_path))
    if not args.skip_huggingface:
        listed.append(build_fetch_huggingface_cmd(huggingface_path))
    if not args.skip_toolathlon:
        listed.append(build_fetch_toolathlon_cmd(toolathlon_path))
    if not args.skip_programbench:
        listed.append(build_fetch_programbench_cmd(programbench_path))
    if not args.skip_swe_sweep:
        listed.append(build_fetch_swe_sweep_cmd(swe_sweep_path))
    if not args.skip_gamedevbench:
        listed.append(build_fetch_gamedevbench_cmd(gamedevbench_path))
    if not args.skip_design_arena:
        listed.append(build_fetch_design_arena_cmd(design_arena_path))
    if not args.skip_minebench:
        listed.append(build_fetch_minebench_cmd(minebench_path))
    if not args.skip_gameatlas:
        listed.append(build_fetch_gameatlas_cmd(gameatlas_path))
    if not args.skip_blenderworld:
        listed.append(build_fetch_blenderworld_cmd(blenderworld_path))
    if not args.skip_worlds_arena:
        listed.append(build_fetch_worlds_arena_cmd(worlds_arena_path))
    if not args.skip_hy3duniverse:
        listed.append(build_fetch_hy3duniverse_cmd(hy3duniverse_path))
    if not args.skip_kernelbench:
        listed.append(build_fetch_kernelbench_cmd(kernelbench_path))
    if not args.skip_real_swe:
        listed.append(build_fetch_real_swe_cmd(real_swe_path))
    if not args.skip_deepswe:
        listed.append(build_fetch_deepswe_cmd(deepswe_path))
    if not args.skip_datacurve:
        listed.append(build_fetch_datacurve_cmd(datacurve_path))
    if not args.skip_frontierswe:
        listed.append(build_fetch_frontierswe_cmd(frontierswe_path))
    if not args.skip_tbench:
        listed.append(build_fetch_tbench_cmd(tbench_path))
    if not args.skip_agents_last_exam:
        listed.append(build_fetch_agents_last_exam_cmd(agents_last_exam_path))
    if not args.skip_frontiercode:
        listed.append(build_fetch_frontiercode_cmd(frontiercode_path))
    if not args.skip_swe_atlas:
        listed.append(build_fetch_swe_atlas_cmd(swe_atlas_path))
    if not args.skip_evals_report:
        listed.append(build_fetch_evals_report_cmd(evals_report_path))
    if not args.skip_vals:
        listed.append(build_fetch_vals_cmd(vals_path))
    if not args.skip_swe_marathon:
        listed.append(build_fetch_swe_marathon_cmd(swe_marathon_path))
    if not args.skip_mcp_atlas:
        listed.append(build_fetch_mcp_atlas_cmd(mcp_atlas_path))
    if not args.skip_swe_bench_pro_v2:
        listed.append(build_fetch_swe_bench_pro_v2_cmd(swe_bench_pro_v2_path))
    if not args.skip_zerobench:
        listed.append(build_fetch_zerobench_cmd(zerobench_path))
        listed.append(build_fetch_zerobench_tools_cmd(zerobench_path))
    if not args.skip_arena:
        listed.append(build_fetch_arena_cmd(arena_path))
    if not args.skip_arc_prize:
        listed.append(build_fetch_arc_prize_cmd(arc_prize_path))
    if not args.skip_cybergym:
        listed.append(build_fetch_cybergym_cmd(cybergym_path))
    if not args.skip_sec_bench:
        listed.append(build_fetch_sec_bench_cmd(sec_bench_path))
    if not args.skip_deepcve:
        listed.append(build_fetch_deepcve_cmd(deepcve_path))
    if not args.skip_hle_diamond:
        listed.append(build_fetch_hle_diamond_cmd(hle_diamond_path))
    if not args.skip_bfcl:
        listed.append(build_fetch_bfcl_cmd(bfcl_path))
    if not args.skip_spheron and spheron_paths:
        listed.append(build_fetch_spheron_cmd(spheron_path, spheron_paths))

    print("commands:")
    for cmd in listed:
        print(f"  - {shlex.join(cmd)}")
    prefetch(listed)

    changes: list[tuple[str, str, Any, Any]] = []
    # Sources whose fetch failed this run; the rest still land. See source_data().
    # Kept apart from failed_sources, which is everything else that went wrong:
    # a source that could not be read is a warning, a bug here is a failure.
    fetch_failures: list[str] = []
    failed_sources: list[str] = []
    found = snapshot_scores(doc)
    available_slugs: set[str] = set()
    existing_slugs: list[str] = []
    aa_slug_by_model: dict[str, list[str]] = {}
    by_slug: dict[str, dict[str, Any]] = {}
    matched = 0
    aa_updated = 0
    seen_eval_keys: set[str] = set()

    # Artificial Analysis is the base source, but a run without it still
    # writes every other source's scores; aa_ok says whether it answered.
    aa_ok = not args.skip_aa
    if aa_ok:
        try:
            available_slugs = fetch_available_slugs(aa_path)
        except Exception as exc:  # noqa: BLE001 - AA down is one source down
            aa_ok = False
            fetch_failures.append(f"artificialanalysis: {exc}".splitlines()[0])
            _fetch_warnings.record("update.py", str(exc), source="artificialanalysis")
            print(f"error: artificialanalysis failed and is skipped this run:\n{exc}", file=sys.stderr)
    # The mapping the AA slugs are resolved from. The checkpoint check below
    # rewrites it; a dry run does that to a scratch copy, so the run reads what
    # a written one would and the file stays as it was.
    aa_resolve_path = aa_model_mapping_path
    if aa_ok and not args.write:
        scratch = tempfile.NamedTemporaryFile(
            "w", suffix=".json", prefix="aa-mapping-", delete=False, encoding="utf-8"
        )
        scratch.write(aa_model_mapping_path.read_text(encoding="utf-8") if aa_model_mapping_path.exists() else "{}")
        scratch.close()
        aa_resolve_path = Path(scratch.name)
    if aa_ok:
        aa_names = {**load_aa_model_names(), **AA_LISTED_NAMES}
        aa_slug_by_model = resolve_aa_slugs(
            slugs, available_slugs, aa_resolve_path, aa_names
        )
        if not args.fill_source_urls and any(
            f.fixable for f in check_aa_checkpoints(doc, aa_slug_by_model, aa_names, aa_resolve_path)
        ):
            aa_slug_by_model = resolve_aa_slugs(
                slugs, available_slugs, aa_resolve_path, aa_names
            )
        existing_slugs = list(
            dict.fromkeys(
                aa_slug
                for aa_slugs in aa_slug_by_model.values()
                for aa_slug in aa_slugs
            )
        )
        print(f"  - {shlex.join(build_fetch_data_cmd(aa_path, existing_slugs))}")
    print()

    if aa_ok:
        by_aa_slug = source_data(fetch_failures, fetch_aa_data, aa_path, existing_slugs)
        by_slug = {}
        for slug, aa_slugs in aa_slug_by_model.items():
            records = [by_aa_slug[aa_slug] for aa_slug in aa_slugs if aa_slug in by_aa_slug]
            if records:
                by_slug[slug] = merge_aa_models(records)
        if not args.fill_source_urls:
            verify_aa_pages(doc, by_slug, aa_slug_by_model, aa_names, aa_resolve_path)
        if aa_resolve_path != aa_model_mapping_path:
            aa_resolve_path.unlink(missing_ok=True)
        matched, aa_updated, seen_eval_keys, aa_changes = source_update(
            failed_sources, (0, 0, set(), []),
            "update_scores",
            update_scores,
            doc, by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(aa_changes)

    # Not fill-only: the Coding Agent Index is the strongest rung
    # (_precedence.RANK_AA_CODING_AGENTS), so it replaces what the model pages
    # above wrote for Terminal-Bench 4.0, and Datacurve/benchlm for DeepSWE and
    # Scale for SWE Atlas, wherever it reports the model. Rank, not this call's
    # position, decides that: a run that skips the model pages ends the same.
    aa_coding_agents_by_slug: dict[str, dict[str, Any]] = {}
    aa_coding_agents_matched = 0
    aa_coding_agents_updated = 0
    if not args.skip_aa_coding_agents:
        aa_coding_agents_by_slug = source_data(
            fetch_failures, fetch_aa_coding_agents_data,
            aa_coding_agents_path, aa_coding_agents_mapping_path
        )
        aa_coding_agents_matched, aa_coding_agents_updated, aa_coding_agents_changes = (
            source_update(
                failed_sources, (0, 0, []),
                "update_aa_coding_agents_scores",
                update_aa_coding_agents_scores,
                doc, aa_coding_agents_by_slug, fill_urls_only=args.fill_source_urls
            )
        )
        changes.extend(aa_coding_agents_changes)

    osworld_by_slug: dict[str, dict[str, dict[str, Any]]] = {}
    osworld_matched = 0
    osworld_updated = 0
    if not args.skip_osworld:
        osworld_by_slug = source_data(
            fetch_failures, fetch_osworld_data, osworld_path, osworld_mapping_path
        )
        osworld_matched, osworld_updated, osworld_changes = source_update(
            failed_sources, (0, 0, []),
            "update_osworld_scores",
            update_osworld_scores,
            doc, osworld_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(osworld_changes)

    llmstats_by_slug: dict[str, dict[str, Any]] = {}
    llmstats_matched = 0
    llmstats_updated = 0
    if not args.skip_llmstats:
        llmstats_by_slug = source_data(
            fetch_failures, fetch_llmstats_data,
            llmstats_path, llmstats_model_mapping_path, llmstats_benchmark_mapping_path
        )
        llmstats_matched, llmstats_updated, llmstats_changes = source_update(
            failed_sources, (0, 0, []),
            "update_llmstats_scores",
            update_llmstats_scores,
            doc, llmstats_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(llmstats_changes)

    openrouter_by_slug: dict[str, dict[str, Any]] = {}
    openrouter_matched = 0
    openrouter_updated = 0
    if not args.skip_openrouter:
        openrouter_by_slug = source_data(
            fetch_failures, fetch_openrouter_data, openrouter_path, openrouter_mapping_path
        )
        openrouter_matched, openrouter_updated, openrouter_changes = source_update(
            failed_sources, (0, 0, []),
            "update_openrouter_scores",
            update_openrouter_scores,
            doc, openrouter_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(openrouter_changes)

    epoch_by_slug: dict[str, dict[str, Any]] = {}
    epoch_matched = 0
    epoch_updated = 0
    if not args.skip_epoch:
        epoch_by_slug = source_data(
            fetch_failures, fetch_epoch_data, epoch_path, epoch_mapping_path
        )
        epoch_matched, epoch_updated, epoch_changes = source_update(
            failed_sources, (0, 0, []),
            "update_epoch_scores",
            update_epoch_scores,
            doc, epoch_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(epoch_changes)

    huggingface_by_slug: dict[str, dict[str, Any]] = {}
    hf_matched = 0
    hf_updated = 0
    hf_params_filled = 0
    hf_license_filled = 0
    if not args.skip_huggingface:
        huggingface_by_slug = source_data(
            fetch_failures, fetch_huggingface_data, huggingface_path, huggingface_mapping_path,
            frozenset(_inverse.lower_is_better(doc)),
        )
        hf_matched, hf_updated, hf_changes = source_update(
            failed_sources, (0, 0, []),
            "update_huggingface_scores",
            update_huggingface_scores,
            doc, huggingface_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(hf_changes)
        # Runs after the AA pass above so AA's total+active pair wins. Params
        # are not scores, so the URL backfill leaves them alone.
        if not args.fill_source_urls:
            hf_params_filled, hf_params_changes = source_update(
                failed_sources, (0, []),
                "fill_missing_params_from_huggingface",
                fill_missing_params_from_huggingface,
                doc,
            )
            changes.extend(hf_params_changes)
            hf_license_filled, hf_license_changes = source_update(
                failed_sources, (0, []),
                "fill_license_from_repo",
                fill_license_from_repo,
                doc,
            )
            changes.extend(hf_license_changes)

    # Whether each model takes images, from every source under AA's (whose
    # answer landed in the AA pass). Not a score, so the URL backfill skips it.
    vision_filled = 0
    if not args.skip_vision and not args.fill_source_urls:
        vision_filled, vision_changes = source_update(
            failed_sources, (0, []),
            "fill_vision",
            fill_vision,
            doc, openrouter_mapping_path, llmstats_model_mapping_path,
            read_repos=not args.skip_huggingface,
        )
        changes.extend(vision_changes)

    toolathlon_by_slug: dict[str, dict[str, Any]] = {}
    toolathlon_matched = 0
    toolathlon_updated = 0
    if not args.skip_toolathlon:
        toolathlon_by_slug = source_data(
            fetch_failures, fetch_toolathlon_data, toolathlon_path, toolathlon_mapping_path
        )
        toolathlon_matched, toolathlon_updated, toolathlon_changes = source_update(
            failed_sources, (0, 0, []),
            "update_toolathlon_scores",
            update_toolathlon_scores,
            doc, toolathlon_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(toolathlon_changes)

    programbench_by_slug: dict[str, dict[str, Any]] = {}
    programbench_matched = 0
    programbench_updated = 0
    if not args.skip_programbench:
        programbench_by_slug = source_data(
            fetch_failures, fetch_programbench_data,
            programbench_path, programbench_mapping_path
        )
        programbench_matched, programbench_updated, programbench_changes = (
            source_update(
                failed_sources, (0, 0, []),
                "update_programbench_scores",
                update_programbench_scores,
                doc, programbench_by_slug, fill_urls_only=args.fill_source_urls
            )
        )
        changes.extend(programbench_changes)

    swe_sweep_by_slug: dict[str, dict[str, Any]] = {}
    swe_sweep_matched = 0
    swe_sweep_updated = 0
    if not args.skip_swe_sweep:
        swe_sweep_by_slug = source_data(
            fetch_failures, fetch_swe_sweep_data,
            swe_sweep_path, swe_sweep_mapping_path
        )
        swe_sweep_matched, swe_sweep_updated, swe_sweep_changes = (
            source_update(
                failed_sources, (0, 0, []),
                "update_swe_sweep_scores",
                update_swe_sweep_scores,
                doc, swe_sweep_by_slug, fill_urls_only=args.fill_source_urls
            )
        )
        changes.extend(swe_sweep_changes)

    gamedevbench_by_slug: dict[str, dict[str, Any]] = {}
    gamedevbench_matched = 0
    gamedevbench_updated = 0
    if not args.skip_gamedevbench:
        gamedevbench_by_slug = source_data(
            fetch_failures, fetch_gamedevbench_data,
            gamedevbench_path, gamedevbench_mapping_path
        )
        gamedevbench_matched, gamedevbench_updated, gamedevbench_changes = (
            source_update(
                failed_sources, (0, 0, []),
                "update_gamedevbench_scores",
                update_gamedevbench_scores,
                doc, gamedevbench_by_slug, fill_urls_only=args.fill_source_urls
            )
        )
        changes.extend(gamedevbench_changes)

    # Design Arena's four game and 3D boards, off OpenRouter's catalogue, so
    # its model ids are resolved with OpenRouter's own mapping file.
    design_arena_by_key: dict[str, dict[str, dict[str, Any]]] = {}
    design_arena_matched = 0
    design_arena_updated = 0
    if not args.skip_design_arena:
        design_arena_by_key = source_data(
            fetch_failures, fetch_design_arena_data, design_arena_path, openrouter_mapping_path
        )
        design_arena_matched, design_arena_updated, design_arena_changes = source_update(
            failed_sources, (0, 0, []),
            "update_design_arena_scores",
            update_design_arena_scores,
            doc, design_arena_by_key, fill_urls_only=args.fill_source_urls
        )
        changes.extend(design_arena_changes)

    minebench_by_slug: dict[str, dict[str, Any]] = {}
    minebench_matched = 0
    minebench_updated = 0
    if not args.skip_minebench:
        minebench_by_slug = source_data(
            fetch_failures, fetch_minebench_data, minebench_path, minebench_mapping_path
        )
        minebench_matched, minebench_updated, minebench_changes = source_update(
            failed_sources, (0, 0, []),
            "update_minebench_scores",
            update_minebench_scores,
            doc, minebench_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(minebench_changes)

    gameatlas_by_slug: dict[str, dict[str, Any]] = {}
    gameatlas_matched = 0
    gameatlas_updated = 0
    if not args.skip_gameatlas:
        gameatlas_by_slug = source_data(
            fetch_failures, fetch_gameatlas_data, gameatlas_path, gameatlas_mapping_path
        )
        gameatlas_matched, gameatlas_updated, gameatlas_changes = source_update(
            failed_sources, (0, 0, []),
            "update_gameatlas_scores",
            update_gameatlas_scores,
            doc, gameatlas_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(gameatlas_changes)

    blenderworld_by_slug: dict[str, dict[str, Any]] = {}
    blenderworld_matched = 0
    blenderworld_updated = 0
    if not args.skip_blenderworld:
        blenderworld_by_slug = source_data(
            fetch_failures, fetch_blenderworld_data, blenderworld_path, blenderworld_mapping_path
        )
        blenderworld_matched, blenderworld_updated, blenderworld_changes = source_update(
            failed_sources, (0, 0, []),
            "update_blenderworld_scores",
            update_blenderworld_scores,
            doc, blenderworld_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(blenderworld_changes)

    worlds_arena_by_key: dict[str, dict[str, dict[str, Any]]] = {}
    worlds_arena_matched = 0
    worlds_arena_updated = 0
    if not args.skip_worlds_arena:
        worlds_arena_by_key = source_data(
            fetch_failures, fetch_worlds_arena_data, worlds_arena_path, worlds_arena_mapping_path
        )
        worlds_arena_matched, worlds_arena_updated, worlds_arena_changes = source_update(
            failed_sources, (0, 0, []),
            "update_worlds_arena_scores",
            update_worlds_arena_scores,
            doc, worlds_arena_by_key, fill_urls_only=args.fill_source_urls
        )
        changes.extend(worlds_arena_changes)

    hy3duniverse_by_slug: dict[str, dict[str, Any]] = {}
    hy3duniverse_matched = 0
    hy3duniverse_updated = 0
    if not args.skip_hy3duniverse:
        hy3duniverse_by_slug = source_data(
            fetch_failures, fetch_hy3duniverse_data, hy3duniverse_path, hy3duniverse_mapping_path
        )
        hy3duniverse_matched, hy3duniverse_updated, hy3duniverse_changes = source_update(
            failed_sources, (0, 0, []),
            "update_hy3duniverse_scores",
            update_hy3duniverse_scores,
            doc, hy3duniverse_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(hy3duniverse_changes)

    # kernelbench.com: the Mega deck on the RTX PRO 6000 as each model's mean
    # speedup over the torch baseline, and the retired Hard deck's frozen
    # archive as its mean fraction of roofline. Each board is its column's
    # first-hand source; see fetch_kernelbench.py for why those decks and numbers.
    kernelbench_by_key: dict[str, dict[str, dict[str, Any]]] = {}
    kernelbench_matched = 0
    kernelbench_updated = 0
    if not args.skip_kernelbench:
        kernelbench_by_key = source_data(
            fetch_failures, fetch_kernelbench_data,
            kernelbench_path, kernelbench_mapping_path
        )
        kernelbench_matched, kernelbench_updated, kernelbench_changes = source_update(
            failed_sources, (0, 0, []),
            "update_kernelbench_scores",
            update_kernelbench_scores,
            doc, kernelbench_by_key, fill_urls_only=args.fill_source_urls
        )
        changes.extend(kernelbench_changes)

    real_swe_by_slug: dict[str, dict[str, dict[str, Any]]] = {}
    real_swe_matched = 0
    real_swe_updated = 0
    if not args.skip_real_swe:
        real_swe_by_slug = source_data(
            fetch_failures, fetch_real_swe_data, real_swe_path, real_swe_mapping_path
        )
        real_swe_matched, real_swe_updated, real_swe_changes = source_update(
            failed_sources, (0, 0, []),
            "update_real_swe_scores",
            update_real_swe_scores,
            doc, real_swe_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(real_swe_changes)

    deepswe_by_slug: dict[str, dict[str, Any]] = {}
    deepswe_matched = 0
    deepswe_updated = 0
    if not args.skip_deepswe:
        deepswe_by_slug = source_data(
            fetch_failures, fetch_deepswe_data, deepswe_path, deepswe_mapping_path
        )
        deepswe_matched, deepswe_updated, deepswe_changes = source_update(
            failed_sources, (0, 0, []),
            "update_deepswe_scores",
            update_deepswe_scores,
            doc, deepswe_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(deepswe_changes)

    # Runs after benchlm.ai so DeepSWE's own leaderboard wins on disagreement.
    datacurve_by_slug: dict[str, dict[str, Any]] = {}
    datacurve_matched = 0
    datacurve_updated = 0
    if not args.skip_datacurve:
        datacurve_by_slug = source_data(
            fetch_failures, fetch_datacurve_data, datacurve_path, deepswe_mapping_path
        )
        datacurve_matched, datacurve_updated, datacurve_changes = source_update(
            failed_sources, (0, 0, []),
            "update_datacurve_scores",
            update_datacurve_scores,
            doc, datacurve_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(datacurve_changes)

    frontierswe_by_slug: dict[str, dict[str, dict[str, Any]]] = {}
    frontierswe_matched = 0
    frontierswe_updated = 0
    if not args.skip_frontierswe:
        frontierswe_by_slug = source_data(
            fetch_failures, fetch_frontierswe_data, frontierswe_path, frontierswe_mapping_path
        )
        frontierswe_matched, frontierswe_updated, frontierswe_changes = source_update(
            failed_sources, (0, 0, []),
            "update_frontierswe_scores",
            update_frontierswe_scores,
            doc, frontierswe_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(frontierswe_changes)

    tbench_by_slug: dict[str, dict[str, dict[str, Any]]] = {}
    tbench_matched = 0
    tbench_updated = 0
    if not args.skip_tbench:
        tbench_by_slug = source_data(
            fetch_failures, fetch_tbench_data, tbench_path, tbench_mapping_path
        )
        tbench_matched, tbench_updated, tbench_changes = source_update(
            failed_sources, (0, 0, []),
            "update_tbench_scores",
            update_tbench_scores,
            doc, tbench_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(tbench_changes)

    agents_last_exam_by_slug: dict[str, dict[str, dict[str, Any]]] = {}
    agents_last_exam_matched = 0
    agents_last_exam_updated = 0
    if not args.skip_agents_last_exam:
        agents_last_exam_by_slug = source_data(
            fetch_failures, fetch_agents_last_exam_data,
            agents_last_exam_path, agents_last_exam_mapping_path
        )
        (
            agents_last_exam_matched,
            agents_last_exam_updated,
            agents_last_exam_changes,
        ) = source_update(
            failed_sources, (0, 0, []),
            "update_agents_last_exam_scores",
            update_agents_last_exam_scores,
            doc, agents_last_exam_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(agents_last_exam_changes)

    swe_atlas_by_slug: dict[str, dict[str, Any]] = {}
    swe_atlas_matched = 0
    swe_atlas_updated = 0
    if not args.skip_swe_atlas:
        swe_atlas_by_slug = source_data(
            fetch_failures, fetch_swe_atlas_data, swe_atlas_path, swe_atlas_mapping_path
        )
        swe_atlas_matched, swe_atlas_updated, swe_atlas_changes = source_update(
            failed_sources, (0, 0, []),
            "update_swe_atlas_scores",
            update_swe_atlas_scores,
            doc, swe_atlas_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(swe_atlas_changes)

    evals_report_by_slug: dict[str, dict[str, Any]] = {}
    evals_report_matched = 0
    evals_report_updated = 0
    if not args.skip_evals_report:
        evals_report_by_slug = source_data(
            fetch_failures, fetch_evals_report_data, evals_report_path, evals_report_mapping_path
        )
        evals_report_matched, evals_report_updated, evals_report_changes = source_update(
            failed_sources, (0, 0, []),
            "update_evals_report_scores",
            update_evals_report_scores,
            doc, evals_report_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(evals_report_changes)

    vals_by_slug: dict[str, dict[str, Any]] = {}
    vals_matched = 0
    vals_updated = 0
    if not args.skip_vals:
        vals_by_slug = source_data(fetch_failures, fetch_vals_data, vals_path, vals_mapping_path)
        vals_matched, vals_updated, vals_changes = source_update(
            failed_sources, (0, 0, []),
            "update_vals_scores",
            update_vals_scores,
            doc, vals_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(vals_changes)

    # Runs after evals.report so the benchmark's own site wins on disagreement.
    frontiercode_by_slug: dict[str, dict[str, Any]] = {}
    frontiercode_matched = 0
    frontiercode_updated = 0
    if not args.skip_frontiercode:
        frontiercode_by_slug = source_data(
            fetch_failures, fetch_frontiercode_data, frontiercode_path, frontiercode_mapping_path
        )
        frontiercode_matched, frontiercode_updated, frontiercode_changes = source_update(
            failed_sources, (0, 0, []),
            "update_frontiercode_scores",
            update_frontiercode_scores,
            doc, frontiercode_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(frontiercode_changes)

    # Same reason as frontiercode above.
    swe_marathon_by_slug: dict[str, Any] = {}
    swe_marathon_matched = 0
    swe_marathon_updated = 0
    if not args.skip_swe_marathon:
        swe_marathon_by_slug = source_data(
            fetch_failures, fetch_swe_marathon_data, swe_marathon_path, swe_marathon_mapping_path
        )
        swe_marathon_matched, swe_marathon_updated, swe_marathon_changes = source_update(
            failed_sources, (0, 0, []),
            "update_swe_marathon_scores",
            update_swe_marathon_scores,
            doc, swe_marathon_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(swe_marathon_changes)

    # Same reason as frontiercode above: Scale's own board wins over the
    # self-reported MCP-Atlas numbers llm-stats, evals.report and model cards
    # republish.
    mcp_atlas_by_slug: dict[str, dict[str, Any]] = {}
    mcp_atlas_matched = 0
    mcp_atlas_updated = 0
    if not args.skip_mcp_atlas:
        mcp_atlas_by_slug = source_data(
            fetch_failures, fetch_mcp_atlas_data, mcp_atlas_path, mcp_atlas_mapping_path
        )
        mcp_atlas_matched, mcp_atlas_updated, mcp_atlas_changes = source_update(
            failed_sources, (0, 0, []),
            "update_mcp_atlas_scores",
            update_mcp_atlas_scores,
            doc, mcp_atlas_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(mcp_atlas_changes)

    # And for SWE-Bench Pro V2: Scale's own runs of its refreshed split, Full
    # and Hard from one page, each into its own column. Nothing else feeds
    # those columns but model cards that name V2, which this takes over.
    swe_bench_pro_v2_by_slug: dict[str, dict[str, Any]] = {}
    swe_bench_pro_v2_matched = 0
    swe_bench_pro_v2_updated = 0
    if not args.skip_swe_bench_pro_v2:
        swe_bench_pro_v2_by_slug = source_data(
            fetch_failures, fetch_swe_bench_pro_v2_data,
            swe_bench_pro_v2_path, swe_bench_pro_v2_mapping_path,
        )
        swe_bench_pro_v2_matched, swe_bench_pro_v2_updated, swe_bench_pro_v2_changes = source_update(
            failed_sources, (0, 0, []),
            "update_swe_bench_pro_v2_scores",
            update_swe_bench_pro_v2_scores,
            doc, swe_bench_pro_v2_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(swe_bench_pro_v2_changes)

    # And again for ZeroBench: the maintainers' own board over the model-card
    # and evals.report readings of it, which is the whole point of reading it --
    # the board has Maverick at 0.4 and Scout at 1.6 where evals.report has 0.0.
    zerobench_by_slug: dict[str, dict[str, Any]] = {}
    zerobench_matched = 0
    zerobench_updated = 0
    if not args.skip_zerobench:
        zerobench_by_slug = source_data(
            fetch_failures, fetch_zerobench_data, zerobench_path, zerobench_mapping_path
        )
        zerobench_matched, zerobench_updated, zerobench_changes = source_update(
            failed_sources, (0, 0, []),
            "update_zerobench_scores",
            update_zerobench_scores,
            doc, zerobench_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(zerobench_changes)
        # The same page's externally-reported table, for the with-tools column
        # no official board publishes.
        zerobench_tools_by_slug = source_data(
            fetch_failures, fetch_zerobench_tools_data, zerobench_path, zerobench_mapping_path
        )
        zerobench_tools_matched, zerobench_tools_updated, zerobench_tools_changes = source_update(
            failed_sources, (0, 0, []),
            "update_zerobench_tools_scores",
            update_zerobench_tools_scores,
            doc, zerobench_tools_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(zerobench_tools_changes)
        zerobench_matched += zerobench_tools_matched
        zerobench_updated += zerobench_tools_updated

    # Arena: people's votes between two answers, and Agent Arena's session
    # scores. First-party for its five columns, which nothing else reports.
    arena_by_key: dict[str, dict[str, dict[str, Any]]] = {}
    arena_matched = 0
    arena_updated = 0
    if not args.skip_arena:
        arena_by_key = source_data(
            fetch_failures, fetch_arena_data, arena_path, arena_mapping_path
        )
        arena_matched, arena_updated, arena_changes = source_update(
            failed_sources, (0, 0, []),
            "update_arena_scores",
            update_arena_scores,
            doc, arena_by_key, fill_urls_only=args.fill_source_urls
        )
        changes.extend(arena_changes)

    # ARC Prize: the ARC-AGI versions' own board, over Epoch's copy of it.
    arc_prize_by_key: dict[str, dict[str, dict[str, Any]]] = {}
    arc_prize_matched = 0
    arc_prize_updated = 0
    if not args.skip_arc_prize:
        arc_prize_by_key = source_data(
            fetch_failures, fetch_arc_prize_data, arc_prize_path, arc_prize_mapping_path
        )
        arc_prize_matched, arc_prize_updated, arc_prize_changes = source_update(
            failed_sources, (0, 0, []),
            "update_arc_prize_scores",
            update_arc_prize_scores,
            doc, arc_prize_by_key, fill_urls_only=args.fill_source_urls
        )
        changes.extend(arc_prize_changes)

    # The security boards: cybergym.io's CyberGym and ExploitGym, and the
    # SEC-bench Pro snapshot the vendors report on. First-party each, over the
    # llm-stats boards and model cards that repeat vendors' numbers for them.
    cybergym_by_slug: dict[str, dict[str, dict[str, Any]]] = {}
    cybergym_matched = 0
    cybergym_updated = 0
    if not args.skip_cybergym:
        cybergym_by_slug = source_data(
            fetch_failures, fetch_cybergym_data, cybergym_path, cybergym_mapping_path
        )
        cybergym_matched, cybergym_updated, cybergym_changes = source_update(
            failed_sources, (0, 0, []),
            "update_cybergym_scores",
            update_cybergym_scores,
            doc, cybergym_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(cybergym_changes)

    sec_bench_by_slug: dict[str, dict[str, dict[str, Any]]] = {}
    sec_bench_matched = 0
    sec_bench_updated = 0
    if not args.skip_sec_bench:
        sec_bench_by_slug = source_data(
            fetch_failures, fetch_sec_bench_data, sec_bench_path, sec_bench_mapping_path
        )
        sec_bench_matched, sec_bench_updated, sec_bench_changes = source_update(
            failed_sources, (0, 0, []),
            "update_sec_bench_scores",
            update_sec_bench_scores,
            doc, sec_bench_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(sec_bench_changes)

    # DeepCVE: General Analysis runs every model itself, on its own board.
    deepcve_by_slug: dict[str, dict[str, dict[str, Any]]] = {}
    deepcve_matched = 0
    deepcve_updated = 0
    if not args.skip_deepcve:
        deepcve_by_slug = source_data(
            fetch_failures, fetch_deepcve_data, deepcve_path, deepcve_mapping_path
        )
        deepcve_matched, deepcve_updated, deepcve_changes = source_update(
            failed_sources, (0, 0, []),
            "update_deepcve_scores",
            update_deepcve_scores,
            doc, deepcve_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(deepcve_changes)

    # HLE-Diamond's maintainers' own runs, off the announcement post. The one
    # source for the column today; first-party over anything that repeats it.
    hle_diamond_by_slug: dict[str, dict[str, Any]] = {}
    hle_diamond_matched = 0
    hle_diamond_updated = 0
    if not args.skip_hle_diamond:
        hle_diamond_by_slug = source_data(
            fetch_failures, fetch_hle_diamond_data, hle_diamond_path, hle_diamond_mapping_path
        )
        hle_diamond_matched, hle_diamond_updated, hle_diamond_changes = source_update(
            failed_sources, (0, 0, []),
            "update_hle_diamond_scores",
            update_hle_diamond_scores,
            doc, hle_diamond_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(hle_diamond_changes)

    # And again: BFCL's own leaderboard over evals.report's mirror of it.
    bfcl_by_slug: dict[str, dict[str, Any]] = {}
    bfcl_matched = 0
    bfcl_updated = 0
    if not args.skip_bfcl:
        bfcl_by_slug = source_data(fetch_failures, fetch_bfcl_data, bfcl_path, bfcl_mapping_path)
        bfcl_matched, bfcl_updated, bfcl_changes = source_update(
            failed_sources, (0, 0, []),
            "update_bfcl_scores",
            update_bfcl_scores,
            doc, bfcl_by_slug, fill_urls_only=args.fill_source_urls
        )
        changes.extend(bfcl_changes)

    spheron_by_slug: dict[str, dict[str, Any]] = {}
    spheron_matched = 0
    spheron_updated = 0
    if not args.skip_spheron:
        spheron_by_slug = source_data(
            fetch_failures, fetch_spheron_data, spheron_path, spheron_mapping_path
        )
        spheron_matched, spheron_updated, spheron_changes = source_update(
            failed_sources, (0, 0, []),
            "update_spheron_vram", update_spheron_vram, doc, spheron_by_slug
        )
        changes.extend(spheron_changes)

    # Last, once every source has reported: a score whose own page was read
    # this run and no longer lists it gives way to one another fetcher did.
    if not args.fill_source_urls:
        dropped_replaced = replace_dropped_scores(doc, changes)
        if dropped_replaced:
            print(f"scores replaced after their source dropped them: {dropped_replaced}")
    changes = undo_round_trips(doc, found, changes)
    if not args.fill_source_urls:
        prune_refusal_rates(doc)
        report_switches(doc, found)
    missing = [slug for slug in slugs if slug not in aa_slug_by_model] if aa_ok else []
    if args.write:
        # The derived indexes are a function of the scores just fetched, so
        # they go stale the moment any of them moves. Refreshed in memory here
        # so a direct `update.py -w` leaves llm.json consistent on its own,
        # without depending on update-all's later derive step. The URL backfill
        # moves no score, and skipping the refresh keeps its diff pure.
        #
        # Neither refresh may cost the run its scores: one that raises is
        # reported and the file is written with the scores regardless, leaving
        # `./derive_indexes.py -w` (or the next run) to bring them level.
        if not args.fill_source_urls:
            source_update(
                failed_sources, (), "derive_indexes.refresh_and_report",
                derive_indexes.refresh_and_report, doc,
            )
        # Every score this run wrote is now in place with its date and source
        # page; the history is brought level with them in one pass rather than
        # each ingest remembering to log its own writes.
        source_update(failed_sources, (), "_history.sync", _history.sync, doc)
        timed(
            f"write {llm_path.name}",
            lambda: llm_path.write_text(
                json.dumps(doc, **JSON_DUMP_KWARGS) + "\n", encoding="utf-8"
            ),
        )

    print(f"models in {llm_path}: {len(slugs)}")
    if not args.skip_aa:
        print(f"models available on artificialanalysis.py: {len(existing_slugs)}")
        print(f"models returned by artificialanalysis.py: {len(by_slug)}")
    if not args.skip_aa_coding_agents:
        print(f"models returned by aa_coding_agents: {len(aa_coding_agents_by_slug)}")
    if not args.skip_osworld:
        print(f"models returned by osworld: {revision_model_count(osworld_by_slug)}" + revision_breakdown(osworld_by_slug))
    if not args.skip_llmstats:
        print(f"models returned by llmstats: {len(llmstats_by_slug)}")
    if not args.skip_openrouter:
        print(f"models returned by openrouter: {len(openrouter_by_slug)}")
    if not args.skip_epoch:
        print(f"models returned by epoch: {len(epoch_by_slug)}")
    if not args.skip_huggingface:
        print(f"models returned by huggingface: {len(huggingface_by_slug)}")
    if not args.skip_toolathlon:
        print(f"models returned by toolathlon: {len(toolathlon_by_slug)}")
    if not args.skip_programbench:
        print(f"models returned by programbench: {len(programbench_by_slug)}")
    if not args.skip_swe_sweep:
        print(f"models returned by swe-sweep: {len(swe_sweep_by_slug)}")
    if not args.skip_gamedevbench:
        print(f"models returned by gamedevbench: {len(gamedevbench_by_slug)}")
    if not args.skip_design_arena:
        print(f"models returned by design arena: {revision_model_count(design_arena_by_key)}" + revision_breakdown(design_arena_by_key))
    if not args.skip_minebench:
        print(f"models returned by minebench: {len(minebench_by_slug)}")
    if not args.skip_gameatlas:
        print(f"models returned by gameatlas: {len(gameatlas_by_slug)}")
    if not args.skip_blenderworld:
        print(f"models returned by blenderworld: {len(blenderworld_by_slug)}")
    if not args.skip_worlds_arena:
        print(f"models returned by worlds arena: {revision_model_count(worlds_arena_by_key)}" + revision_breakdown(worlds_arena_by_key))
    if not args.skip_hy3duniverse:
        print(f"models returned by hy3duniverse: {len(hy3duniverse_by_slug)}")
    if not args.skip_kernelbench:
        print(f"models returned by kernelbench: {revision_model_count(kernelbench_by_key)}" + revision_breakdown(kernelbench_by_key))
    if not args.skip_real_swe:
        print(f"models returned by real-swe: {revision_model_count(real_swe_by_slug)}" + revision_breakdown(real_swe_by_slug))
    if not args.skip_deepswe:
        print(f"models returned by deepswe: {revision_model_count(deepswe_by_slug)}" + revision_breakdown(deepswe_by_slug))
    if not args.skip_datacurve:
        print(f"models returned by datacurve: {revision_model_count(datacurve_by_slug)}" + revision_breakdown(datacurve_by_slug))
    if not args.skip_frontierswe:
        print(f"models returned by frontierswe: {revision_model_count(frontierswe_by_slug)}" + revision_breakdown(frontierswe_by_slug))
    if not args.skip_tbench:
        print(f"models returned by tbench: {revision_model_count(tbench_by_slug)}" + revision_breakdown(tbench_by_slug))
    if not args.skip_agents_last_exam:
        print(f"models returned by agents-last-exam: {revision_model_count(agents_last_exam_by_slug)}" + revision_breakdown(agents_last_exam_by_slug))
    if not args.skip_frontiercode:
        print(f"models returned by frontiercode: {revision_model_count(frontiercode_by_slug)}" + revision_breakdown(frontiercode_by_slug))
    if not args.skip_swe_atlas:
        print(f"models returned by swe_atlas: {len(swe_atlas_by_slug)}")
    if not args.skip_evals_report:
        print(f"models returned by evals_report: {len(evals_report_by_slug)}")
    if not args.skip_vals:
        print(f"models returned by vals: {len(vals_by_slug)}")
    if not args.skip_swe_marathon:
        print(f"models returned by swe_marathon: {revision_model_count(swe_marathon_by_slug)}" + revision_breakdown(swe_marathon_by_slug))
    if not args.skip_mcp_atlas:
        print(f"models returned by mcp_atlas: {len(mcp_atlas_by_slug)}")
    if not args.skip_swe_bench_pro_v2:
        print(f"models returned by swe_bench_pro_v2: {len(swe_bench_pro_v2_by_slug)}")
    if not args.skip_zerobench:
        print(f"models returned by zerobench: {len(zerobench_by_slug)}")
    if not args.skip_arena:
        print(f"models returned by arena: {revision_model_count(arena_by_key)}" + revision_breakdown(arena_by_key))
    if not args.skip_arc_prize:
        print(f"models returned by arc_prize: {revision_model_count(arc_prize_by_key)}" + revision_breakdown(arc_prize_by_key))
    if not args.skip_cybergym:
        print(f"models returned by cybergym: {revision_model_count(cybergym_by_slug)}" + revision_breakdown(cybergym_by_slug))
    if not args.skip_sec_bench:
        print(f"models returned by sec_bench: {revision_model_count(sec_bench_by_slug)}" + revision_breakdown(sec_bench_by_slug))
    if not args.skip_deepcve:
        print(f"models returned by deepcve: {revision_model_count(deepcve_by_slug)}")
    if not args.skip_hle_diamond:
        print(f"models returned by hle_diamond: {len(hle_diamond_by_slug)}")
    if not args.skip_bfcl:
        print(f"models returned by bfcl: {len(bfcl_by_slug)}")
    if not args.skip_spheron:
        print(f"models returned by spheron: {len(spheron_by_slug)}")
    if missing:
        print("missing models:")
        for slug in missing:
            print(f"  - {slug}")
    if not args.skip_aa:
        mapped_aa_keys = {aa_key for aa_keys, _transform in SCORE_MAPPINGS.values() for aa_key in aa_keys}
        mapped_aa_keys |= set(AA_REFUSAL_RATES.values())
        ignored_aa_keys = sorted(seen_eval_keys - mapped_aa_keys)
        print("ignored keys:")
        if ignored_aa_keys:
            for key in ignored_aa_keys:
                print(f"  - {key}")
        else:
            print("  - (none)")
    print()
    if not args.skip_aa:
        print(f"models matched on artificialanalysis.py: {matched}")
    if not args.skip_aa_coding_agents:
        print(f"models matched on aa_coding_agents: {aa_coding_agents_matched}")
    if not args.skip_osworld:
        print(f"models matched on osworld: {osworld_matched}")
    if not args.skip_llmstats:
        print(f"models matched on llmstats: {llmstats_matched}")
    if not args.skip_openrouter:
        print(f"models matched on openrouter: {openrouter_matched}")
    if not args.skip_epoch:
        print(f"models matched on epoch: {epoch_matched}")
    if not args.skip_huggingface:
        print(f"models matched on huggingface: {hf_matched}")
    if not args.skip_toolathlon:
        print(f"models matched on toolathlon: {toolathlon_matched}")
    if not args.skip_programbench:
        print(f"models matched on programbench: {programbench_matched}")
    if not args.skip_swe_sweep:
        print(f"models matched on swe-sweep: {swe_sweep_matched}")
    if not args.skip_gamedevbench:
        print(f"models matched on gamedevbench: {gamedevbench_matched}")
    if not args.skip_design_arena:
        print(f"models matched on design arena: {design_arena_matched}")
    if not args.skip_minebench:
        print(f"models matched on minebench: {minebench_matched}")
    if not args.skip_gameatlas:
        print(f"models matched on gameatlas: {gameatlas_matched}")
    if not args.skip_blenderworld:
        print(f"models matched on blenderworld: {blenderworld_matched}")
    if not args.skip_worlds_arena:
        print(f"models matched on worlds arena: {worlds_arena_matched}")
    if not args.skip_hy3duniverse:
        print(f"models matched on hy3duniverse: {hy3duniverse_matched}")
    if not args.skip_kernelbench:
        print(f"models matched on kernelbench: {kernelbench_matched}")
    if not args.skip_real_swe:
        print(f"models matched on real-swe: {real_swe_matched}")
    if not args.skip_deepswe:
        print(f"models matched on deepswe: {deepswe_matched}")
    if not args.skip_datacurve:
        print(f"models matched on datacurve: {datacurve_matched}")
    if not args.skip_frontierswe:
        print(f"models matched on frontierswe: {frontierswe_matched}")
    if not args.skip_tbench:
        print(f"models matched on tbench: {tbench_matched}")
    if not args.skip_agents_last_exam:
        print(f"models matched on agents-last-exam: {agents_last_exam_matched}")
    if not args.skip_frontiercode:
        print(f"models matched on frontiercode: {frontiercode_matched}")
    if not args.skip_swe_atlas:
        print(f"models matched on swe_atlas: {swe_atlas_matched}")
    if not args.skip_evals_report:
        print(f"models matched on evals_report: {evals_report_matched}")
    if not args.skip_vals:
        print(f"models matched on vals: {vals_matched}")
    if not args.skip_swe_marathon:
        print(f"models matched on swe_marathon: {swe_marathon_matched}")
    if not args.skip_mcp_atlas:
        print(f"models matched on mcp_atlas: {mcp_atlas_matched}")
    if not args.skip_swe_bench_pro_v2:
        print(f"models matched on swe_bench_pro_v2: {swe_bench_pro_v2_matched}")
    if not args.skip_zerobench:
        print(f"models matched on zerobench: {zerobench_matched}")
    if not args.skip_arena:
        print(f"models matched on arena: {arena_matched}")
    if not args.skip_arc_prize:
        print(f"models matched on arc_prize: {arc_prize_matched}")
    if not args.skip_cybergym:
        print(f"models matched on cybergym: {cybergym_matched}")
    if not args.skip_sec_bench:
        print(f"models matched on sec_bench: {sec_bench_matched}")
    if not args.skip_deepcve:
        print(f"models matched on deepcve: {deepcve_matched}")
    if not args.skip_hle_diamond:
        print(f"models matched on hle_diamond: {hle_diamond_matched}")
    if not args.skip_bfcl:
        print(f"models matched on bfcl: {bfcl_matched}")
    if not args.skip_spheron:
        print(f"models matched on spheron: {spheron_matched}")
    action = "source URLs filled" if args.fill_source_urls else "score values updated"
    if not args.skip_aa:
        print(f"{action} from artificialanalysis.py: {aa_updated}")
    if not args.skip_aa_coding_agents:
        print(f"{action} from aa_coding_agents: {aa_coding_agents_updated}")
    if not args.skip_osworld:
        print(f"{action} from osworld: {osworld_updated}")
    if not args.skip_llmstats:
        print(f"{action} from llmstats: {llmstats_updated}")
    if not args.skip_openrouter:
        print(f"{action} from openrouter: {openrouter_updated}")
    if not args.skip_epoch:
        print(f"{action} from epoch: {epoch_updated}")
    if not args.skip_huggingface:
        print(f"{action} from huggingface: {hf_updated}")
        if not args.fill_source_urls:
            print(f"params values filled from huggingface: {hf_params_filled}")
            print(f"license values filled from huggingface: {hf_license_filled}")
    if not args.skip_vision and not args.fill_source_urls:
        print(f"vision values written: {vision_filled}")
    if not args.skip_toolathlon:
        print(f"{action} from toolathlon: {toolathlon_updated}")
    if not args.skip_programbench:
        print(f"{action} from programbench: {programbench_updated}")
    if not args.skip_swe_sweep:
        print(f"{action} from swe-sweep: {swe_sweep_updated}")
    if not args.skip_gamedevbench:
        print(f"{action} from gamedevbench: {gamedevbench_updated}")
    if not args.skip_design_arena:
        print(f"{action} from design arena: {design_arena_updated}")
    if not args.skip_minebench:
        print(f"{action} from minebench: {minebench_updated}")
    if not args.skip_gameatlas:
        print(f"{action} from gameatlas: {gameatlas_updated}")
    if not args.skip_blenderworld:
        print(f"{action} from blenderworld: {blenderworld_updated}")
    if not args.skip_worlds_arena:
        print(f"{action} from worlds arena: {worlds_arena_updated}")
    if not args.skip_hy3duniverse:
        print(f"{action} from hy3duniverse: {hy3duniverse_updated}")
    if not args.skip_kernelbench:
        print(f"{action} from kernelbench: {kernelbench_updated}")
    if not args.skip_real_swe:
        print(f"{action} from real-swe: {real_swe_updated}")
    if not args.skip_deepswe:
        print(f"{action} from deepswe: {deepswe_updated}")
    if not args.skip_datacurve:
        print(f"{action} from datacurve: {datacurve_updated}")
    if not args.skip_frontierswe:
        print(f"{action} from frontierswe: {frontierswe_updated}")
    if not args.skip_tbench:
        print(f"{action} from tbench: {tbench_updated}")
    if not args.skip_agents_last_exam:
        print(f"{action} from agents-last-exam: {agents_last_exam_updated}")
    if not args.skip_frontiercode:
        print(f"{action} from frontiercode: {frontiercode_updated}")
    if not args.skip_swe_atlas:
        print(f"{action} from swe_atlas: {swe_atlas_updated}")
    if not args.skip_evals_report:
        print(f"{action} from evals_report: {evals_report_updated}")
    if not args.skip_vals:
        print(f"{action} from vals: {vals_updated}")
    if not args.skip_swe_marathon:
        print(f"{action} from swe_marathon: {swe_marathon_updated}")
    if not args.skip_mcp_atlas:
        print(f"{action} from mcp_atlas: {mcp_atlas_updated}")
    if not args.skip_swe_bench_pro_v2:
        print(f"{action} from swe_bench_pro_v2: {swe_bench_pro_v2_updated}")
    if not args.skip_zerobench:
        print(f"{action} from zerobench: {zerobench_updated}")
    if not args.skip_arena:
        print(f"{action} from arena: {arena_updated}")
    if not args.skip_arc_prize:
        print(f"{action} from arc_prize: {arc_prize_updated}")
    if not args.skip_cybergym:
        print(f"{action} from cybergym: {cybergym_updated}")
    if not args.skip_sec_bench:
        print(f"{action} from sec_bench: {sec_bench_updated}")
    if not args.skip_deepcve:
        print(f"{action} from deepcve: {deepcve_updated}")
    if not args.skip_hle_diamond:
        print(f"{action} from hle_diamond: {hle_diamond_updated}")
    if not args.skip_bfcl:
        print(f"{action} from bfcl: {bfcl_updated}")
    if not args.skip_spheron:
        print(f"vram values updated from spheron: {spheron_updated}")
    print()
    print_changes_table(changes)
    print()
    if not args.write:
        print("dry-run only, pass --write to persist changes")
    print(f"  update.py total: {time.monotonic() - run_started:.1f}s", file=sys.stderr)
    # Scores are written above whatever failed; the exit status is how the
    # failures reach update-all and the workflow. A source that could not be
    # read alone is WARNINGS_ONLY_EXIT, which update-all reports as a warning
    # rather than a failed step; anything else is 1, and wins.
    status = 0
    if fetch_failures:
        print(file=sys.stderr)
        print(f"{len(fetch_failures)} source(s) could not be read and were skipped:", file=sys.stderr)
        for failure in fetch_failures:
            print(f"  - {failure}", file=sys.stderr)
        status = _fetch_warnings.WARNINGS_ONLY_EXIT
    if failed_sources:
        print(file=sys.stderr)
        print(f"{len(failed_sources)} step(s) failed and were skipped:", file=sys.stderr)
        for failure in failed_sources:
            print(f"  - {failure}", file=sys.stderr)
        status = 1
    if REJECTED_SCORES:
        print(file=sys.stderr)
        print(f"{len(REJECTED_SCORES)} value(s) refused and not stored:", file=sys.stderr)
        for rejected in REJECTED_SCORES:
            print(f"  - {rejected}", file=sys.stderr)
        status = 1
    return status


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
