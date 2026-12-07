"""Helper module for managing Hugging Face benchmark name mappings."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from _openness import PENDING
from _prompts import freeze_decisions
# The scrape below is a second full read of the Hugging Face model cards, on
# top of the one update.py's fetcher makes; timing it says so in the log.
from _timing import timed
import _source_pages

HF_SCRIPT = Path(__file__).resolve().with_name("fetch_huggingface.py")
HF_MAPPING = Path(__file__).resolve().with_name("huggingface-benchmark-name-mapping.json")
HF_CARD_EXCLUSIONS = Path(__file__).resolve().with_name("huggingface-card-exclusions.json")

# Sentinel value stored for HF labels reviewed but deliberately not mapped.
# Kept in the mapping file so they are not prompted again, but never used as a
# real llm.json benchmark key.
#
# Only two labels near the Artificial Analysis columns are unmappable because
# they name a *different* benchmark, and those two are permanent:
#
#   * "TAU3-Bench" is the τ³ cross-domain aggregate, not the Banking domain that
#     tau3_bench_banking tracks -- one card reports 67.2 where AA's Banking
#     number for the same model is 8.7.
#   * "Long Context" is not AA-LCR; its values reach 99.3 against AA-LCR's 74.7
#     ceiling, so it is some other long-context test.
#
# The rest ("AA-LCR", "CritPt", "τ³-Banking", "GDPval-AA v2 (Elo)", "Toolathlon",
# "Toolathlon-Verified") are mapped, and can only ever fill a gap:
# update_huggingface_scores() writes into nulls and never overwrites, and every
# one of those columns has a first-party source that runs before or after it and
# does overwrite. Worth knowing when reading a filled-in value, though: these
# self-reports agree with the first-party number in only 4 of 17 cases -- AA-LCR
# is the worst, with 13 of 14 cards off by up to 5 points because the labs ran it
# themselves -- and "Toolathlon" without the suffix is the pre-Verified series,
# which is a different score series (see fetch_toolathlon.py).
#
# "Multimodal software engineering SWE-MM" is mapped on the same terms, and is
# the loosest of them: the one card reporting it (Qwen3.8-27B) footnotes the
# public *dev* split of SWE-bench Multimodal run on the Claude Code harness with
# the modifications from Appendix 8.3 of the Claude Opus 4.7 system card, so it
# is not the official test-split number the leaderboard reports. It is mapped
# rather than parked because it names the same benchmark -- the bar for
# __unmappable__ is a label naming a *different* one, and the harness variants
# ("SWE-Bench Verified (OpenHands)" and friends) are mapped already -- and
# because fetch_evals_report.py runs after this ingest and does overwrite, so an
# official run displaces the self-report as soon as one exists.
#
# The mmlu_pro and swe_bench_multilingual aliases were mapped on the same terms
# (evals.report carries both, and runs after this ingest). Two things to know
# when reading a value that came from here:
#
#   * A card can report the same benchmark twice -- once as structured Hub eval
#     metadata under the dataset id, once as a README table cell -- and the two
#     do not always agree. extract_scores() lets the structured value win, which
#     is the channel a benchmark owner can also write to via a Hub PR. On the 27
#     models reporting MMLU-Pro both ways 25 agree exactly, but deepseek-v4-pro
#     reports 87.5 in metadata against 73.5 in its own table.
#   * Scale is not normalized anywhere in the ingest, so a label is only mapped
#     when every card reporting it uses percentage points. That is why
#     "Multilingual MMLU" and "MMLU 5-shot" stay parked: the Ministral cards
#     report them as 0-1 fractions (0.742, 0.794), which would land in llm.json
#     as sub-1% scores. "MMLU-ProX" and "KMMLU-Pro" stay parked for the ordinary
#     reason -- a multilingual extension and a Korean one are not MMLU-Pro.
#
# The two vision columns are the same story with one extra trap: the cards do
# not all report the same *run*, so only the plain label is mapped.
#
#   * ZeroBench. "ZEROBench" and "ZeroBench" are pass@1 over the 100 main
#     questions, which is what zerobench tracks, and so is Kimi's
#     "ZeroBench_main (avg@5 / pass@5)": its cell prints "29.8 / 39.0", and the
#     first number is the mean pass@1 over five samplings -- the official
#     board's own protocol -- which is what the parser reads. "ZEROBench_sub"
#     is the 334 subquestions -- a different question set, scoring three to
#     four times higher on the same card -- and stays parked.
#     The with-tools run has a column of its own, zerobench_tools, which is
#     pass@5: every lab that prints a with-tools number prints that one.
#     "ZeroBench-main w/ tools (Pass@5)" (DeepSeek-V4.1-Flash), its 1017
#     card's "ZeroBench-main (w/tools)" (pass@5 by its changelog) and
#     "ZeroBench_main w/ python (pass@5)" (Kimi K3.1 Pro) map there. Parked:
#     "ZeroBench (pass@5)" / "(Pass@5)" (pass@5 *without* tools, a budget
#     neither column holds), "ZeroBench (w/ tools)" (Kimi K2.5's, a pass@1
#     with tools: 9.0 plain against 11.0) and Inkling's "ZeroBench (main)
#     original / with Python", whose cell is two runs and names no pass@k.
#     Parking matters more here than elsewhere, because update.py's HF ingest
#     keeps the *best* value when several labels alias one key -- mapping a
#     variant would hand the column the flattered number on every card
#     carrying both.
#   * MathVista. Every card reporting it reports the 1,000-example testmini
#     split, whether or not the label says so ("MathVista", "MathVista (mini)",
#     "MathVista mini", "MathVista_MINI", "Mathvista(mini)"), so all five map
#     onto mathvista_mini. MathVerse and MathVision are different benchmarks
#     and stay parked.
#   * CharXiv. charxiv_reasoning is the reasoning split ("RQ") run without
#     tools, so five spellings of that one thing are mapped -- "CharXiv (RQ)",
#     "CharXiv(RQ)", "CharXiv RQ", "CharXiv (reasoning)", "Charxiv Reasoning"
#     and Qwen's capability-prefixed "Scientific chart analysis CharXiv (RQ)".
#     Two labels on the same cards stay parked, and both would win best-value:
#     "CharXiv (descriptive)" is the other, far easier split (Apriel-1.6 reports
#     89.85 descriptive against 56.0 reasoning, a 34-point gap), and
#     "CharXiv (RQ) (w/ python)" is the same questions with a code interpreter
#     (kimi-k2-6 reports 80.4 plain against 86.7 with python). The tool-mode gap
#     is systematic at about 6 points wherever a card reports both -- Qwen3.8
#     prints it as "Without CI / With CI" (83.7 / 90.2) and Kimi K3 as "without
#     and with tool augmentation" (84.8 / 91.3) -- which is also why llm-stats'
#     charxiv_r stays parked in llmstats-benchmark-name-mapping.json: it serves
#     the with-tools number for those models, and its ingest runs before this
#     one, so mapping it would take the null this column wants for the no-tool
#     value. See README, "Vision".
# HLE is the third column with a tool-mode split, and the worst of the three,
# which is why it gets a mechanism rather than a parking note. Across the 25
# models whose publisher states both, tools are worth a median +11.5 points and
# up to +27.1 (DeepSeek-V4.1-Flash reports 36.8 plain against 63.9 with tools) --
# and the best-value rule above means a card printing both hands the column the
# tools number every time. Five with-tools values did land, and they were the
# whole of the column's top five; see docs/hle-tool-mode-audit-2026-09.md.
#
#   * Six label spellings are parked for naming the tools run outright:
#     "HLE (w/ Tools)", "HLE (with tools)", "HLE w/ Tools", "HLE w/ tool",
#     "HLE with search" and "HLE-Full (w/ tools)". "HLE w/ CoT" stays mapped --
#     chain of thought is not a tool -- as do the text-only and no-tools
#     spellings, which name the same run AA publishes.
#   * "HLE-Verified\u00b9" is parked for the other reason: it is a different
#     question set, not a different mode, and scores about 9 points above the
#     full set on the one card reporting both (Qwen3.5-397B, 37.6 against 28.7).
#     llm-stats runs it as a board of its own.
#   * The labels alone are not enough, because the structured channel reports
#     both runs under the bare dataset id. fetch_huggingface.py folds the
#     entry's `notes` into the label for the datasets in its
#     TOOL_MODE_SENSITIVE_DATASETS set, which splits `cais/hle` into
#     "cais/hle (no tools)" (mapped) and "cais/hle (with tools)" (parked).
#     Unqualified "cais/hle" stays mapped: a card that says nothing about tools
#     is not a card that used them. That is a rule with a known exception --
#     Kimi K3 files 56.0 under the bare id with no note, which llm-stats reads
#     as its with-tools run, against the 43.5 the same card prints as
#     "HLE-Full" -- and it is left standing anyway, because refusing every
#     unqualified entry would drop some 50 correct values to catch that one.
#     AA covers kimi-k3, so nothing lands; see the audit's section 8.
#   * HLE-Diamond is a column of its own (hle_diamond), never hle: 1,000 of the
#     questions, refined, and a different question set. Its plain, no-tools and
#     "Humanity's Last Exam Diamond" spellings are mapped before any card has
#     printed one, and so is `cais/hle-diamond`, which is split by tool mode
#     the same way; the with-tools spellings are parked. A self-report fills
#     only what the maintainers' post does not carry, like every model-card
#     number.
#
# The four security columns are mapped from their plain and "(Pass@1)"
# spellings, with one label parked for its unit rather than its run:
#
#   * "ExploitGym (2h / 6h)" is Z.ai's, and its cells are task counts at two
#     budgets ("105 / 130" of 869), not percentages; the parser reads the cell
#     as 105.0. It stays parked, and the column takes GLM-5.3's 15.0 from
#     cybergym.io, which divides the 6-hour count by the task total. The
#     percentage labels ("ExploitGym", "ExploitGym (Pass@1)") are mapped.
#   * "SEC Bench Pro" and "SEC-Bench Pro (Pass@1)" are the 183-task 260505
#     snapshot that sec_bench_pro is pinned to -- the one vendors report.
#   * "MiMo Cyber Bench" is Xiaomi's in-house board and stays parked.

UNMAPPABLE = "__unmappable__"


def fetch_huggingface_benchmark_names(models: list[str] | None = None) -> list[str]:
    """Every benchmark label on the cards llm.json points at, or on `models`' only."""
    cmd = [sys.executable, str(HF_SCRIPT), "--all-models", "--format", "names"]
    if models is not None:
        cmd += ["--models", ",".join(models)]
    proc = timed(
        "fetch_huggingface.py --names",
        subprocess.run,
        cmd,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"fetch_huggingface.py failed ({proc.returncode}): {proc.stderr.strip()}"
        )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def fetch_huggingface_benchmark_pages(models: list[str] | None = None) -> dict[str, str | None]:
    """fetch_huggingface_benchmark_names(), each label with a model card carrying it.

    The first card in llm.json order: a label is asked about once however many
    cards use it, and any one of them shows the table it came from.
    """
    cmd = ["--all-models"]
    if models is not None:
        cmd += ["--models", ",".join(models)]
    return timed("fetch_huggingface.py --pages", _source_pages.run, HF_SCRIPT, *cmd)


def _load_raw_mapping(path: Path = HF_MAPPING) -> dict[str, str]:
    if not path.exists():
        return {}
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def load_hf_to_key_mapping(path: Path = HF_MAPPING) -> dict[str, str]:
    """Real HF label -> llm.json key mappings (excludes unmappable entries)."""
    return {k: v for k, v in _load_raw_mapping(path).items() if v not in (UNMAPPABLE, PENDING)}


def load_hf_card_exclusions(path: Path = HF_CARD_EXCLUSIONS) -> dict[str, set[str]]:
    """Casefolded repo -> the card labels ruled out for that card alone.

    See huggingface-card-exclusions.json: a label the name mapping takes for
    every card, but that one card qualifies somewhere the table does not show.
    A missing file rules nothing out.
    """
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    for repo, labels in raw.items():
        if repo.startswith("#") or not isinstance(labels, dict):
            continue
        out[repo.casefold()] = {label for label in labels if not label.startswith("#")}
    return out


def load_reviewed_hf_labels(path: Path = HF_MAPPING) -> set[str]:
    """All HF labels already reviewed, excluding ones still marked __pending__."""
    return {
        name
        for name, value in _load_raw_mapping(path).items()
        if value != PENDING
    }


def write_hf_to_key_mapping(mapping: dict[str, str], path: Path = HF_MAPPING) -> None:
    # Collect mode queues the question instead of asking it; recording an answer
    # here would stop it ever being asked again.
    if freeze_decisions():
        return
    path.write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def add_hf_mapping(hf_label: str, key: str, path: Path = HF_MAPPING) -> None:
    mapping = _load_raw_mapping(path)
    if mapping.get(hf_label) == key:
        return
    mapping[hf_label] = key
    write_hf_to_key_mapping(mapping, path)


def add_hf_unmappable(hf_label: str, path: Path = HF_MAPPING) -> None:
    """Record an HF label as reviewed-but-unmapped so it is not prompted again."""
    add_hf_mapping(hf_label, UNMAPPABLE, path)
