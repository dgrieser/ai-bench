#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK

import argparse
import html
import json
import os
import re
import sys
import time
from datetime import datetime, date
from urllib.parse import urlparse

import argcomplete
import requests
from tabulate import tabulate

import _aa_checkpoints
import yaml

from _context import format_context_tokens, snap_context_tokens
from _matching import normalize_slug
from _params import format_params

API_BASE_URL = "https://artificialanalysis.ai/api/v2"
# The legacy /api/v2/data/llms/models route answers 410 Gone from 2026-11-04
# (https://artificialanalysis.ai/data-api/migrate-v2-data). These are its
# documented replacements. Pro carries the licensing, parameter, context-window
# and Hugging Face fields the table would otherwise scrape off the model pages,
# so it is tried first and the free route is the fallback for a key without a
# subscription -- same shape, fewer fields.
MODELS_URL = f"{API_BASE_URL}/language/models"
MODELS_FREE_URL = f"{API_BASE_URL}/language/models/free"
TIERS = ("auto", "pro", "free")
_ENV_TIER = os.getenv("ARTIFICIAL_ANALYSIS_API_TIER", "").strip().lower()
DEFAULT_TIER = _ENV_TIER if _ENV_TIER in TIERS else "auto"
# The list endpoints page at 200 records. The cap is a runaway guard against a
# response that keeps claiming another page, not a limit we expect to reach:
# AA lists ~600 models.
MAX_PAGES = 25
FORMATS = {"json", "yaml", "md", "text"}
MODEL_PAGE_URL = "https://artificialanalysis.ai/models/{}"
# The Cyber Index and its three components (CWE-Bench-AA, DeepsecBench-AA and
# CyberGym-E2E-AA, refusals scored as failures), with each component's refusal
# rate, are on no model page and in no API tier: the index's evaluation page is
# the one place AA publishes them, as the "initialModels" list it renders its
# charts from. One read serves every model, joined on the AA slug.
CYBER_INDEX_URL = "https://artificialanalysis.ai/evaluations/artificial-analysis-cyber-index"
# CritPt v2's evaluation page: the only place AA publishes the full-set score
# (the model pages carry the hard subset alone).
CRITPT_V2_URL = "https://artificialanalysis.ai/evaluations/critpt-v2"
# AA-3D's evaluation page: its Elo is on no model page and in no API tier.
AA_3D_URL = "https://artificialanalysis.ai/evaluations/aa-3d"
# One update-all run reads the list three times in three processes:
# update_artificialanalysis_mapping.py and update.py each ask for the slugs,
# then update.py asks for the records. Paged, that is 3 x 4 requests against a
# free key's 100 a day, which the three-hourly cron blows through by tea time.
# The answer is the same list every time, so the whole response is cached on
# disk between processes and the run costs one fetch. The window is well under
# the cron interval, so no cron ever serves another's data.
RESPONSE_CACHE_PATH = os.path.expanduser("~/.cache/artificialanalysis/response.json")
try:
    RESPONSE_CACHE_TTL = int(os.getenv("ARTIFICIAL_ANALYSIS_CACHE_TTL", "3600"))
except ValueError:
    RESPONSE_CACHE_TTL = 3600
# A 403 from the Pro route costs a request of the same budget, so "auto"
# remembers the refusal rather than paying to rediscover it every fetch.
PRO_RETRY_INTERVAL = 86400
# A page that dies at the transport layer takes the whole walk with it, and the
# pages already read are spent either way. One retry, since a request that got
# no response was not billed; an HTTP status is never retried, because it was.
PAGE_RETRIES = 1
PAGE_RETRY_DELAY = 2.0
# --publish-models refuses to write fewer than this. AA lists ~644; a paged
# walk fails whole rather than short, so a truncated list cannot reach the
# writer -- this is the guard against the day AA answers 200 OK with almost
# nothing in it, which would otherwise commit an empty list over a good one.
MIN_PUBLISHED_MODELS = 100
_PAGE_METRICS_CACHE = {}
_EVAL_PAGE_CACHE = {}
_CONTEXT_ENABLED = True
_PARAMS_ENABLED = True
_MMMU_PRO_ENABLED = True
_VERBOSE = False
CACHE_PATH = os.path.expanduser("~/.cache/artificialanalysis/models.json")
_CACHE_WARMED = False


def _is_open_source(model: dict):
    licensing = model.get("licensing")
    if isinstance(licensing, dict) and licensing.get("is_open_weights") is not None:
        return bool(licensing["is_open_weights"])
    for key in ("open_source", "is_open_source", "open"):
        if key in model:
            return bool(model.get(key))
    # The free tier drops the licensing block; fall back to the model page,
    # which links a weights repo ("Model weights" row) only for open models.
    # Page metrics are cached, so enrichment reuses this fetch.
    slug = model.get("slug", "")
    if not slug:
        return None
    return bool(_fetch_page_metrics(slug).get("hugging_face_url", ""))


def _needs_page_for_weights(model: dict) -> bool:
    """Whether _is_open_source() has to read this model's page to decide."""
    licensing = model.get("licensing")
    if isinstance(licensing, dict) and licensing.get("is_open_weights") is not None:
        return False
    return not any(key in model for key in ("open_source", "is_open_source", "open"))


def _parse_release_date(raw: str) -> date:
    return datetime.strptime(raw, "%Y-%m-%d").date()


# The documented V2 contract spells a number of fields differently from the
# legacy /api/v2/data route. Everything downstream is keyed on the old names --
# the table below, update.py's SCORE_MAPPINGS, and the model pages this script
# still scrapes for the benchmarks no endpoint carries -- so the response is
# translated once on the way in rather than every reader learning both
# spellings.
_API_EVAL_ALIASES = {
    "artificial_analysis_agentic_index": "agentic_index",
    "artificial_analysis_openness_index": "openness_index",
    "aa_lcr": "lcr",
    "tau2_telecom": "tau2",
    "gpqa_diamond": "gpqa",
    "aa_omniscience_index": "omniscience",
    "aa_omniscience_accuracy": "omniscience_accuracy",
    "gdpval_aa_elo": "gdpval",
    "gdpval_aa_normalized": "gdpval_normalized",
}

# Performance v3 (https://artificialanalysis.ai/methodology/performance-benchmarking)
# replaces the old ``performance`` block, which returns nothing but nulls from
# 2026-12-10 (https://artificialanalysis.ai/data-api/docs#deprecations). v3 is
# a different measurement -- end-to-end speed averaged over the 1k/10k/100k and
# multi-turn agentic workloads across a trailing 5-day window, where the old
# block was the 10k workload's median over 72 hours -- so its numbers land under
# their own keys rather than the old ones, and nothing mixes the two. It carries
# no percentiles; the p05..p95 spread the old block and the model pages used to
# publish is gone from both. The free tier carries the three headline means,
# Pro adds the time per Intelligence Index task.
_API_PERFORMANCE_V3_ALIASES = {
    "mean_output_tokens_per_second": "output_speed",
    "mean_time_to_first_token_seconds": "ttft",
    "mean_time_to_first_answer_token_seconds": "ttfat",
    "time_per_task_seconds": "time_per_task",
}
PERFORMANCE_KEYS = tuple(_API_PERFORMANCE_V3_ALIASES.values())


def _normalize_model(m: dict) -> dict:
    """Rewrite a V2 record into the field names the rest of this script uses."""
    evals = m.get("evaluations")
    if isinstance(evals, dict):
        for api_name, internal in _API_EVAL_ALIASES.items():
            if api_name not in evals:
                continue
            value = evals.pop(api_name)
            if evals.get(internal) is None:
                evals[internal] = value

    # The deprecated ``performance`` block is not read: until 2026-12-10 it
    # holds the old methodology's numbers, after that only nulls.
    performance = m.get("performance_v3")
    if isinstance(performance, dict):
        for api_name, internal in _API_PERFORMANCE_V3_ALIASES.items():
            value = performance.get(api_name)
            if value is not None and m.get(internal) is None:
                m[internal] = value

    return m


def _normalize_models(models):
    for m in models:
        if isinstance(m, dict):
            _normalize_model(m)
    return models


def _tier_url(tier: str) -> str:
    return MODELS_FREE_URL if tier == "free" else MODELS_URL


def _read_response_cache() -> dict:
    try:
        with open(RESPONSE_CACHE_PATH, "r", encoding="utf-8") as f:
            cached = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return cached if isinstance(cached, dict) else {}


def _write_response_cache(cached: dict) -> None:
    try:
        os.makedirs(os.path.dirname(RESPONSE_CACHE_PATH), exist_ok=True)
        with open(RESPONSE_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cached, f)
    except OSError:
        pass


def _cached_response(tier: str):
    """A payload from a recent fetch, where one is still inside the window.

    A pinned tier only accepts its own; "auto" takes whichever tier the last
    fetch reached, which is the one it would reach again.
    """
    if RESPONSE_CACHE_TTL <= 0:
        return None
    cached = _read_response_cache()
    payload = cached.get("payload")
    if not isinstance(payload, dict):
        return None
    if tier != "auto" and cached.get("tier") != tier:
        return None
    age = time.time() - cached.get("fetched_at", 0)
    if age < 0 or age > RESPONSE_CACHE_TTL:
        return None
    if _VERBOSE:
        print(
            f"< {len(payload.get('data', []))} models from the response cache "
            f"({int(age)}s old, tier {cached.get('tier')})",
            file=sys.stderr,
        )
    return payload


def _store_response(tier: str, payload: dict) -> None:
    cached = _read_response_cache()
    cached.update({"tier": tier, "fetched_at": time.time(), "payload": payload})
    _write_response_cache(cached)


def _pro_recently_denied() -> bool:
    denied_at = _read_response_cache().get("pro_denied_at")
    if not isinstance(denied_at, (int, float)):
        return False
    return 0 <= time.time() - denied_at <= PRO_RETRY_INTERVAL


def _remember_pro_denied() -> None:
    cached = _read_response_cache()
    cached["pro_denied_at"] = time.time()
    _write_response_cache(cached)


def _log_rate_limit(resp) -> None:
    if not _VERBOSE:
        return
    limit = resp.headers.get("X-RateLimit-Limit")
    remaining = resp.headers.get("X-RateLimit-Remaining")
    if limit or remaining:
        print(
            f"< rate limit {remaining or '?'}/{limit or '?'} left this window",
            file=sys.stderr,
        )


def _error_message(resp) -> str:
    """The API's own error text where it sent one, else the bare status."""
    message = f"status {resp.status_code}"
    try:
        payload = resp.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("error"), str) and payload["error"]:
        message = f"{message}: {payload['error']}"
    retry_after = resp.headers.get("Retry-After")
    if resp.status_code == 429 and retry_after:
        message = f"{message} (retry after {retry_after}s)"
    return message


def _fetch_all_pages(url: str, api_key: str, timeout: int):
    """Walk one endpoint's pages. Returns (payload, error, status)."""
    merged = None
    models = []
    page = 1
    while page <= MAX_PAGES:
        resp = None
        for attempt in range(PAGE_RETRIES + 1):
            try:
                if _VERBOSE:
                    print(f"> GET {url}?page={page}", file=sys.stderr)
                resp = requests.get(
                    url,
                    headers={"x-api-key": api_key},
                    params={"page": page},
                    timeout=timeout,
                )
                break
            except requests.RequestException as exc:
                if attempt == PAGE_RETRIES:
                    return None, f"request failed: {exc}", None
                if _VERBOSE:
                    print(f"< {exc}; retrying page {page}", file=sys.stderr)
                time.sleep(PAGE_RETRY_DELAY)
        if _VERBOSE:
            print(f"< {resp.status_code} {url}?page={page}", file=sys.stderr)
        _log_rate_limit(resp)
        if resp.status_code != 200:
            return None, _error_message(resp), resp.status_code
        try:
            payload = resp.json()
        except ValueError:
            return None, "response was not JSON", resp.status_code
        if not isinstance(payload, dict):
            return None, "response was not an object", resp.status_code

        data = payload.get("data")
        if isinstance(data, dict):
            data = [data]
        if isinstance(data, list):
            models.extend(item for item in data if isinstance(item, dict))
        if merged is None:
            # The envelope (tier, intelligence_index_version) is the same on
            # every page; the pagination block describes one page and would
            # only mislead about the merged list, so it is dropped.
            merged = {k: v for k, v in payload.items() if k not in {"data", "pagination"}}

        pagination = payload.get("pagination")
        if not isinstance(pagination, dict) or not pagination.get("has_more"):
            break
        page += 1

    merged = merged if merged is not None else {}
    merged["data"] = _normalize_models(models)
    return merged, "", 200


def _fetch_models(api_key: str, tier: str = "auto", timeout: int = 30, use_cache: bool = True):
    """Every model AA lists, as (payload, error).

    The V2 list endpoints paginate, so this walks them and hands back one
    payload whose "data" holds the lot, normalized -- served from the response
    cache where a recent fetch left one. On "auto" a 403 from the Pro route --
    a key without a Pro subscription -- falls back to the free route, and the
    refusal is remembered so the next fetch does not pay for it again. Any
    other failure is reported as it stands rather than silently downgrading the
    fields the caller gets.
    """
    if use_cache:
        payload = _cached_response(tier)
        if payload is not None:
            return payload, ""

    if tier == "auto":
        order = ["free"] if _pro_recently_denied() else ["pro", "free"]
    else:
        order = [tier]

    error = ""
    for index, attempt in enumerate(order):
        url = _tier_url(attempt)
        payload, failure, status = _fetch_all_pages(url, api_key, timeout)
        if payload is not None:
            _store_response(attempt, payload)
            return payload, ""
        error = f"{url}: {failure}"
        if status == 403 and attempt == "pro":
            _remember_pro_denied()
        if status != 403 or index == len(order) - 1:
            break
        if _VERBOSE:
            print(f"< no Pro access; retrying on {MODELS_FREE_URL}", file=sys.stderr)
    return None, error


def _published_models(models):
    """The published list: what a page needs to offer a slug, and nothing else.

    Sorted, and deliberately carrying no timestamp. This file is committed on
    every refresh, and a wall clock in it would rewrite it on runs where AA
    published nothing new -- the same churn pending_prompts.py keeps out of
    the queue. The fields below change about as often as the list itself does,
    so an unchanged list is an unchanged file and an empty diff.
    """
    published = []
    for m in models:
        slug = m.get("slug")
        if not isinstance(slug, str) or not slug:
            continue
        creator = m.get("model_creator")
        published.append(
            {
                "slug": slug,
                "name": m.get("name") or "",
                "creator": (creator or {}).get("name", "") if isinstance(creator, dict) else "",
                "release_date": m.get("release_date") or "",
            }
        )
    # Case-insensitive, so "QwQ-32B-Preview" sits with its neighbours rather
    # than above every lowercase slug -- then the rest of the record, so the
    # order is total even where two entries share a slug. Sorting on the slug
    # alone would leave those two in whatever order the API happened to send,
    # which is the one input to this file that is not stable run to run.
    published.sort(
        key=lambda entry: (
            entry["slug"].lower(),
            entry["slug"],
            entry["name"],
            entry["creator"],
            entry["release_date"],
        )
    )

    # And then one entry per slug. Offset paging can hand back the same model
    # twice all by itself -- four page reads seconds apart, and a model
    # inserted at AA's end between two of them shifts everything after it --
    # so a duplicate here is a fetch artefact rather than news. The page keys
    # its lookup by slug and would otherwise offer the same suggestion twice.
    deduped = []
    for entry in published:
        if deduped and deduped[-1]["slug"] == entry["slug"]:
            continue
        deduped.append(entry)
    return {"count": len(deduped), "models": deduped}


def _write_published_models(models, path: str) -> int:
    payload = _published_models(models)
    if payload["count"] < MIN_PUBLISHED_MODELS:
        # Leave whatever is already committed in place. A page with a stale
        # list still offers the right slugs for every model AA had yesterday;
        # a page with an empty one offers nothing at all.
        print(
            f"refusing to publish {payload['count']} models (under {MIN_PUBLISHED_MODELS});"
            " leaving the existing file alone",
            file=sys.stderr,
        )
        return 1

    out = os.path.abspath(path)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"published {payload['count']} models to {path}", file=sys.stderr)
    return 0


def _format_headers(labels, style):
    headers = []
    for label in labels:
        if style == "text":
            headers.append(f"\x1b[1m{label.upper()}\x1b[0m")
        else:
            headers.append(label)
    return headers


def _extract_creator(m: dict) -> str:
    if isinstance(m.get("model_creator"), dict):
        return m["model_creator"].get("slug") or m["model_creator"].get("name", "")
    return ""


def _creator_slug(m: dict) -> str:
    """The creator's slug, derived from its name where the API sends none.

    The legacy route carried "model_creator.slug"; the V2 records carry an id,
    a name and (on Pro) a country. The names slugify to what AA itself uses in
    its urls ("OpenAI" -> "openai"), which is what --creator has always taken
    and what the completion cache is filled with.
    """
    creator = m.get("model_creator")
    if not isinstance(creator, dict):
        return ""
    slug = creator.get("slug")
    if isinstance(slug, str) and slug:
        return slug
    name = creator.get("name")
    if isinstance(name, str) and name:
        return normalize_slug(name)
    return ""


def _normalize_page_text(text: str):
    normalized = html.unescape(text)
    normalized = normalized.replace("\\/", "/")
    normalized = re.sub(r"\\u002[fF]", "/", normalized)
    normalized = normalized.replace("\\u003a", ":").replace("\\u003A", ":")
    return normalized


def _current_model_start(text: str, slug: str) -> int:
    """Where the page's own model record starts, or -1 if it cannot be told apart.

    The page carries hundreds of comparison models with the same keys, so the
    first ``"slug":"<slug>"`` is not necessarily this model's record. Two
    layouts are live. The older one wraps the record in a "currentModel"
    payload. The newer one (October 2026) has no such wrapper: the slug first
    appears in a "currentRelease" summary and a release picker, neither of
    which carries metrics, and the record itself is the one object that opens
    ``{"id":"<uuid>","slug":"<slug>"``. Reading on from the first bare slug
    there landed on the next record in the list -- on most pages a pinned
    comparison model -- and wrote its numbers onto every model with that
    layout. A page where neither anchor is found reads as no record rather than
    as somebody else's.
    """
    anchor = text.find('"currentModel":')
    if anchor != -1 and f'"slug":"{slug}"' in text[anchor : anchor + 2000]:
        return anchor
    match = re.search(r'\{"id":"[^"]*","slug":"' + re.escape(slug) + '"', text)
    return match.start() if match else -1


def _current_model_chunk(text: str, slug: str):
    anchor = _current_model_start(text, slug)
    if anchor == -1:
        return ""
    return text[anchor : anchor + 2000]


def _parse_context_window(text: str, slug: str = ""):
    m = re.search(r"Context window.+?<span[^>]*>([0-9]+[kmb])", text, re.IGNORECASE)
    if m:
        return m.group(1)

    # RSC payloads expose raw token counts instead of the rendered label, as
    # "contextWindowTokens" on the model record and "context_window_tokens"
    # elsewhere. Snap them back to the advertised size (131072 -> 128k).
    tokens = None
    chunk = _current_model_chunk(text, slug) if slug else ""
    if chunk:
        m = re.search(r'"contextWindowTokens":([0-9]+)', chunk)
        if m:
            tokens = int(m.group(1))
    if tokens is None:
        m = re.search(r'"context_window_tokens"\s*:\s*([0-9]+)', text, re.IGNORECASE)
        if m:
            tokens = int(m.group(1))
    if tokens is None or tokens <= 0:
        return ""

    return format_context_tokens(snap_context_tokens(tokens))


def _parse_params(text: str, slug: str):
    chunk = _current_model_chunk(text, slug)
    if not chunk:
        return ""

    match = re.search(
        r'"parameters":(null|[0-9.]+),"inferenceParametersActiveBillions":(null|[0-9.]+)',
        chunk,
    )
    if not match:
        return ""

    total, active = (None if g == "null" else g for g in match.groups())
    return format_params(total, active)


# A JSON string literal as the RSC payload spells it, escapes and all.
_JSON_STRING = r'"((?:[^"\\]|\\.)*)"'


def _parse_license(text: str, slug: str):
    """{"name", "url"} off the model's own record header, or None.

    The record states ``licenseName`` and ``licenseUrl`` beside
    ``isOpenWeights``, ahead of its ``microevalsEnabled``; both are null on a
    closed model. Read only between the record's start and that marker, so a
    licence is never taken from the comparison model that follows.
    """
    start = _current_model_start(text, slug)
    if start == -1:
        return None
    end = text.find('"microevalsEnabled"', start, start + _RECORD_HEADER_MAX)
    if end == -1:
        return None
    header = text[start:end]
    values = {}
    for page_key, key in (("licenseName", "name"), ("licenseUrl", "url")):
        m = re.search(rf'"{page_key}":(?:null|{_JSON_STRING})', header)
        if m and m.group(1) is not None:
            try:
                value = json.loads(f'"{m.group(1)}"')
            except ValueError:
                value = None
            if isinstance(value, str) and value.strip():
                values[key] = value.strip()
    if not values.get("name"):
        return None
    url = values.get("url")
    return {"name": values["name"], "url": url if url and re.match(r"^https?://", url) else None}


def _canonical_hf_url(url: str) -> str:
    # Reduce to the canonical repo url (https://huggingface.co/<org>/<repo>),
    # dropping trailing paths like /tree/main, /blob/main/LICENSE, query, or
    # fragment that sometimes trail the href.
    match = re.match(r"(https://huggingface\.co/[^/\s\"'<>\\),?#]+/[^/\s\"'<>\\),?#]+)", url)
    if match:
        return match.group(1)
    return url.rstrip("/.,;:")


def _parse_hugging_face_url(text: str):
    normalized = _normalize_page_text(text)
    # The model's own weights repo lives in the page's "Model weights" row; the
    # rest of the page links a global model catalog, so grabbing the first
    # huggingface.co link picks up an unrelated repo on closed-weights models.
    # Anchor on the label and take the href that immediately follows it.
    match = re.search(
        r'"Model weights".{0,400}?"href":"(https://huggingface\.co/[^"]+)"',
        normalized,
        re.DOTALL,
    )
    if not match:
        return ""

    return _canonical_hf_url(match.group(1))


# Links that sit on every model page and are never a creator's: AA's own site
# and the CDN its legal documents are served from. The nameless link pattern
# below used to settle on the first of these -- "Data Platform Terms", a PDF --
# once the creator's own link was dropped from the pages.
_AA_OWN_HOSTS = ("artificialanalysis.ai", "artificialanalysiscdn.com")


def _is_aa_own_url(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return any(host == h or host.endswith("." + h) for h in _AA_OWN_HOSTS)


def _parse_page_creator_name(normalized: str, slug: str = "") -> str:
    """The creator the page itself is about, off its own model record.

    The page lists hundreds of models, each with a creator, so only the first
    creator object in this model's record is this model's.
    """
    start = normalized.find('"currentModel":{')
    if start < 0 and slug:
        start = _current_model_start(normalized, slug)
    if start < 0:
        return ""
    match = re.compile(r'"creator":\{([^{}]*)\}').search(normalized, start)
    if not match:
        return ""
    name = re.search(r'"name":"([^"]+)"', match.group(1))
    return name.group(1) if name else ""


def _parse_creator(text: str, expected_name: str = "", slug: str = ""):
    """The model's creator: a name, and the creator's own page where one is linked.

    The name is the API's when it sent one, else the page's own record of it.
    A link is only taken when it is labelled with that name: an arbitrary
    external link on the page is not the creator's, and with no name at all
    there is nothing to tell the two apart.
    """
    normalized = _normalize_page_text(text)
    name = expected_name or _parse_page_creator_name(normalized, slug)
    result = {"name": name, "url": ""}
    if not name:
        return result

    name_pattern = re.escape(name)
    patterns = [
        rf'"href":"(https?://[^"]+)","target":"_blank"[^{{}}]{{0,250}}"children":"{name_pattern}"',
        rf'"name":"{name_pattern}"[^{{}}]{{0,500}}"creator_url":"([^"]*)"',
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, normalized):
            url = match.group(1)
            if url and not _is_aa_own_url(url):
                result["url"] = url
                return result

    return result


# The page payload's own spellings, which drift. A name that matches nothing
# is not an error here -- the field is simply absent from the parsed block, so
# whatever reads it keeps its last value and the run says nothing. Three entries
# had gone stale this way before anyone noticed; ``--audit-page-fields`` is the
# check that finds the next one.
_PAGE_FLOAT_FIELDS = [
    ("omniscience", "omniscience"),
    ("gdpval", "gdpval"),
    ("itBenchSre", "it_bench_sre"),
    ("critpt", "critpt"),
    ("apexAgents", "apex_agents"),
    ("mmmuPro", "mmmu_pro"),
    # AA renamed the page's Terminal-Bench field when it added the 4.0 run, and
    # the old spelling matched nothing from then on: the v2.1 column kept the
    # numbers the API had already sent and quietly lost the page fallback the
    # free tier depends on entirely. Both revisions are read here, under the
    # names the payload uses today.
    ("terminalBench40", "terminalbench_4_0"),
    # Intelligence Index v5.0.2 (2026-11) replaced 4.0 with 4.1: the same 66
    # tasks re-graded under 4.1's hardened verifiers. The pages carry both
    # fields side by side, each naming its revision.
    ("terminalBench41", "terminalbench_4_1"),
    ("terminalBench21", "terminalbench_v2_1"),
    ("terminalbenchHard", "terminalbench_hard"),
    # AA's own runs of two outside boards, both on every model page since
    # 2026-10. FrontierCode 2.0's field names its revision (frontiercode20);
    # the bare "frontiercode" beside it is AA's 1.1 run on the 100-task Main
    # set, and like Terminal-Bench-Science's it names no version, so update.py
    # gates both on the version their evaluation pages state. Spelled
    # "frontierCode"/"frontierCode20" until December 2026, when the payload
    # lower-cased both.
    ("frontiercode", "frontiercode_1_1"),
    ("frontiercode20", "frontiercode_2_0"),
    # CritPt v2's hard subset (40 of the 70 challenges, with a code-execution
    # tool), the Intelligence Index v5.0 component. The bare "critpt" is v1.
    # The full-set "critptAgentic" is not on the model pages; it is read off
    # CRITPT_V2_URL instead. Neither names a version, so update.py gates both
    # on the evaluation page's title.
    ("critptAgenticHard", "critpt_agentic_hard"),
    ("terminalBenchScience", "terminalbench_science"),
    ("ifbench", "ifbench"),
    # HLE and GPQA Diamond are on every page too. The free API tier returns
    # neither, so without these a row that switches to another AA run has no
    # way to get them back.
    ("hle", "hle"),
    ("gpqa", "gpqa"),
    ("harveyLab", "harvey_lab"),
    # AA's September 2026 cut of the free API tier left its evaluations block
    # with the three composite indices and nothing else. These three used to be
    # API-only -- the page carried no fallback, since the API always sent them
    # -- so on free they would simply stop arriving, and update.py would read
    # the silence as AA withdrawing them. The pages carry every one.
    ("tau2", "tau2"),
    ("tauBanking", "tau_banking"),
    ("lcr", "lcr"),
    # The Omniscience split used to sit in an "omniscienceBreakdown" object;
    # the payload flattened it onto the record itself.
    ("omniscienceAccuracy", "omniscience_accuracy"),
    ("omniscienceHallucinationRate", "omniscience_hallucination_rate"),
    # AutomationBench-AA 1.5. The 1.0.x field, "automationBenchPartialScore"
    # (657 tasks run once), fed automation_bench_aa; with Intelligence Index
    # v5.1 (December 2026) AA moved the evaluation to 1.5 -- 100 private tasks
    # run three times, "not directly comparable" in AA's own words -- and the
    # field came back lower-cased, carrying the 1.5 numbers. So it gets a key
    # of its own: update.py files it under automation_bench_aa_1_5, gated on
    # the 1.5 the evaluation page states, and the 1.0 column keeps what it holds.
    ("automationbenchPartialScore", "automation_bench_1_5_partial_score"),
    # The two other evaluations Intelligence Index v5.1 brought in, December
    # 2026. FrontierPhysics (BenchFlow's agentic physics-research tasks,
    # scored by verifier and reviewer rubric) took CritPt v2 Hard's 10% in
    # Science; its field names no version and AA states none. GDP.pdf v1.1's
    # headline is All-pass, the share of attempts that pass every criterion;
    # the field names no version either, so update.py gates it on the "GDP.pdf
    # v1.1" its evaluation page's title states.
    ("frontierphysics", "frontierphysics"),
    ("gdpPdfAllPass", "gdp_pdf_all_pass"),
    ("enterpriseOpsGym", "enterprise_ops_gym"),
    ("intelligenceIndex", "intelligence_index"),
    ("livecodebench", "livecodebench"),
    ("scicode", "scicode"),
    ("aime25", "aime_25"),
]

_PAGE_BOOL_FIELDS = [
    ("microevalsEnabled", "microevals_enabled"),
    # Whether the model takes images, near the end of its own record (after its
    # providers list, still before the next record's "microevalsEnabled"):
    # update.py files it as the model's `vision` field (_vision.py).
    ("inputModalityImage", "input_modality_image"),
]

_PAGE_OBJECT_FIELDS = {
    # The capture stops at the first "}", i.e. inside the leading "overall"
    # sub-object, so "elo" is Briefcase's composite Elo rather than the
    # analytical-quality or presentation Elo that follow it.
    "briefcaseBreakdown": [
        ("elo", "briefcase", float),
    ],
    "openness": [
        ("opennessIndex", "openness_index", float),
        ("modelAvailability", "openness_model_availability", int),
        ("transparencyMethodology", "openness_transparency_methodology", int),
        ("transparencyPostTrainingData", "openness_transparency_post_training_data", int),
        ("transparencyPreTrainingData", "openness_transparency_pre_training_data", int),
    ],
}


# How far into a model record its "microevalsEnabled" may sit. The header
# before it (names, effort, release, licence, sizes) runs to about a thousand
# characters; a match beyond this belongs to a later record.
_RECORD_HEADER_MAX = 4000

# How far past "microevalsEnabled" a record's metrics may run. The record has
# grown past the 5000 characters this used to be: briefcaseBreakdown, which
# feeds aa_briefcase, now sits about 4,600 in, and the speed and TTFT spreads
# after it had already fallen off the end. The next record's own
# "microevalsEnabled" still ends the window first wherever it comes sooner.
_METRICS_WINDOW = 12000


def _metrics_chunk(text: str, slug: str) -> str:
    """The page's own metrics record, from its "microevalsEnabled" onward.

    Capped at _METRICS_WINDOW characters, and at the next record's "microevalsEnabled":
    the page lists comparison models right after the current one with the same
    keys, so on a short record the window would otherwise run into the next
    model's, and a field the current record lacks would be read off its
    neighbour. It starts from the record ``_current_model_start`` finds, never
    from the first mention of the slug, and the "microevalsEnabled" it reads
    from has to sit in that record's own header: one further on is another
    model's.
    """
    start = _current_model_start(text, slug)
    if start == -1:
        return ""
    me_pos = text.find('"microevalsEnabled"', start, start + _RECORD_HEADER_MAX)
    if me_pos == -1:
        return ""
    end = me_pos + _METRICS_WINDOW
    next_record = text.find('"microevalsEnabled"', me_pos + 1, end)
    if next_record != -1:
        end = next_record
    return text[me_pos:end]


def _parse_metrics_block(text: str, slug: str):
    chunk = _metrics_chunk(text, slug)
    if not chunk:
        return {}

    result = {}

    for page_key, result_key in _PAGE_FLOAT_FIELDS:
        m = re.search(rf'"{page_key}":(null|-?[0-9.]+)', chunk)
        if m:
            val = m.group(1)
            result[result_key] = None if val == "null" else float(val)

    for page_key, result_key in _PAGE_BOOL_FIELDS:
        m = re.search(rf'"{page_key}":(true|false)', chunk)
        if m:
            result[result_key] = m.group(1) == "true"

    for obj_name, sub_fields in _PAGE_OBJECT_FIELDS.items():
        pattern = r'"' + obj_name + r'":\{([^}]+)\}'
        m = re.search(pattern, chunk)
        if not m:
            continue
        obj_chunk = m.group(1)
        for sub_key, result_key, caster in sub_fields:
            sm = re.search(rf'"{sub_key}":(null|-?[0-9.]+)', obj_chunk)
            if sm:
                val = sm.group(1)
                if val == "null":
                    result[result_key] = None
                else:
                    result[result_key] = caster(float(val))

    return result


def _parse_page_identity(text: str, slug: str) -> dict:
    """What the page says it is: its title's model name, and its own record's
    name and release.

    AA moves slugs between checkpoints (the page for ``deepseek-v4-1-flash``
    turned from the 0910 release into the 1214 one overnight) and these are the
    only places the page names the checkpoint it serves today: "DeepSeek V4.1
    Flash 1214" in the title and as the record's release, "DeepSeek V4.1 Flash
    1214 (Max)" as the record's name. update.py checks them against the row
    reading the page (_aa_checkpoints). Empty where the page states none.
    """
    normalized = _normalize_page_text(text)
    identity = {}
    title = _aa_checkpoints.page_title_name(normalized)
    if title:
        identity["title"] = title
    start = _current_model_start(normalized, slug)
    if start != -1:
        record = normalized[start : start + _RECORD_HEADER_MAX]
        m = re.search(r'"slug":"' + re.escape(slug) + r'","name":' + _JSON_STRING, record)
        if m:
            identity["name"] = m.group(1)
        m = re.search(r'"release":\{"slug":' + _JSON_STRING + r',"name":' + _JSON_STRING, record)
        if m:
            identity["release_slug"], identity["release"] = m.group(1), m.group(2)
    return identity


def _fetch_page_text(slug: str):
    """A model page's payload, or None if it could not be read.

    These pages are megabytes each and they carry most of a free-tier run's
    columns, so a dropped connection is worth one retry: the alternative is a
    model that silently reports none of them. They cost no API request, which
    is what lets --audit-page-fields run without a key.
    """
    return _fetch_rsc_text(MODEL_PAGE_URL.format(slug))


def _fetch_rsc_text(url: str):
    """An AA page's RSC payload, or None if it could not be read."""
    resp = None
    for attempt in range(PAGE_RETRIES + 1):
        try:
            if _VERBOSE:
                print(f"> GET {url}", file=sys.stderr)
            resp = requests.get(url, headers={"RSC": "1"}, timeout=15)
            break
        except requests.RequestException as exc:
            if attempt == PAGE_RETRIES:
                if _VERBOSE:
                    print(f"< {exc}; giving up on {url}", file=sys.stderr)
                return None
            if _VERBOSE:
                print(f"< {exc}; retrying {url}", file=sys.stderr)
            time.sleep(PAGE_RETRY_DELAY)

    if _VERBOSE:
        print(f"< {resp.status_code} {url}", file=sys.stderr)
    if resp.status_code != 200:
        return None
    return resp.text


# The evaluation pages' own spellings, as on the model records they list.
_CYBER_INDEX_FIELDS = [
    ("cyberIndex", "cyber_index"),
    ("cweBench", "cwe_bench"),
    ("cweBenchRefusalRate", "cwe_bench_refusal_rate"),
    ("deepsecBench", "deepsec_bench"),
    ("deepsecBenchRefusalRate", "deepsec_bench_refusal_rate"),
    ("cybergymE2e", "cybergym_e2e"),
    ("cybergymE2eRefusalRate", "cybergym_e2e_refusal_rate"),
]
_CYBER_INDEX_KEYS = [key for _page_key, key in _CYBER_INDEX_FIELDS]


def _parse_eval_page_models(text: str, fields) -> dict:
    """slug -> {key: value} off an evaluation page's "initialModels" list.

    The list is plain JSON inside the RSC payload, so it is decoded rather than
    pattern-matched: each record carries its own slug, and a field the record
    has no number for (null) is left out, like a model page's missing metric.
    """
    marker = '"initialModels":'
    start = text.find(marker)
    if start < 0:
        return {}
    try:
        records, _ = json.JSONDecoder().raw_decode(text, start + len(marker))
    except json.JSONDecodeError:
        return {}
    result = {}
    for record in records if isinstance(records, list) else []:
        slug = record.get("slug") if isinstance(record, dict) else None
        if not isinstance(slug, str) or not slug:
            continue
        values = {}
        for page_key, key in fields:
            value = record.get(page_key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values[key] = float(value)
        if values:
            result[slug] = values
    return result


def _fetch_eval_page_models(url: str, fields) -> dict:
    """An evaluation page's per-model values, read once per process.

    None if the page could not be read or no longer carries the list, so a
    caller can tell that apart from a page that lists no number for a model.
    """
    if url not in _EVAL_PAGE_CACHE:
        text = _fetch_rsc_text(url)
        parsed = _parse_eval_page_models(text, fields) if text is not None else {}
        if not parsed and _VERBOSE:
            print(f"< no per-model values read from {url}", file=sys.stderr)
        _EVAL_PAGE_CACHE[url] = parsed or None
    return _EVAL_PAGE_CACHE[url]


# CritPt v2's full 70-challenge set, which AA lists on its evaluation page for
# the models it charts there (28 on 2026-11-03) and on no model page.
_CRITPT_V2_FIELDS = [("critptAgentic", "critpt_agentic")]
_CRITPT_V2_KEYS = [key for _page_key, key in _CRITPT_V2_FIELDS]


def _extract_critpt_v2_metric(m: dict, key: str):
    val = _extract_eval_any(m, [key])
    if val is not None:
        return val
    by_slug = _fetch_eval_page_models(CRITPT_V2_URL, _CRITPT_V2_FIELDS) or {}
    return (by_slug.get(m.get("slug", "")) or {}).get(key)


# AA-3D, where each record of the page's list holds the benchmark's Elo under the
# bare name "score" -- so the field is only ever read off AA_3D_URL.
_AA_3D_FIELDS = [("score", "aa_3d")]
_AA_3D_KEYS = [key for _page_key, key in _AA_3D_FIELDS]


def _extract_aa_3d_metric(m: dict, key: str):
    val = _extract_eval_any(m, [key])
    if val is not None:
        return val
    by_slug = _fetch_eval_page_models(AA_3D_URL, _AA_3D_FIELDS) or {}
    return (by_slug.get(m.get("slug", "")) or {}).get(key)


def _extract_cyber_metric(m: dict, key: str):
    val = _extract_eval_any(m, [key])
    if val is not None:
        return val
    by_slug = _fetch_eval_page_models(CYBER_INDEX_URL, _CYBER_INDEX_FIELDS) or {}
    return (by_slug.get(m.get("slug", "")) or {}).get(key)


def _fetch_page_metrics(slug: str, creator_name: str = ""):
    if not slug:
        return {"context_window": "", "params": "", "hugging_face_url": "", "license": None, "creator": {"name": creator_name, "url": ""}, "mmmu_pro": None}
    if slug in _PAGE_METRICS_CACHE:
        return _PAGE_METRICS_CACHE[slug]

    # page_read says whether the page's metrics block was actually read. A
    # model whose page failed to load reports every page field as missing,
    # which update.py must not mistake for AA having no number.
    result = {"context_window": "", "params": "", "hugging_face_url": "", "license": None, "creator": {"name": creator_name, "url": ""}, "mmmu_pro": None, "page_read": False}
    text = _fetch_page_text(slug)
    if text is None:
        _PAGE_METRICS_CACHE[slug] = result
        return result

    result["context_window"] = _parse_context_window(text, slug)
    result["params"] = _parse_params(text, slug)
    result["hugging_face_url"] = _parse_hugging_face_url(text)
    result["license"] = _parse_license(text, slug)
    result["creator"] = _parse_creator(text, creator_name, slug)
    result["page_identity"] = _parse_page_identity(text, slug)
    metrics = _parse_metrics_block(text, slug)
    result.update(metrics)
    result["page_read"] = bool(metrics)
    if "mmmu_pro" not in result:
        result["mmmu_pro"] = None

    _PAGE_METRICS_CACHE[slug] = result
    return result


# Slugs --audit-page-fields reads when none are named. A handful of frontier
# models from different creators, because AA runs a new evaluation on those
# first: a field absent from every one of them is absent from the schema, not
# merely unrun on the model that happened to be checked. Current and earlier
# frontier models alike, and the first two from both eras (test_versions_
# aggregators reads only those): AA runs a new evaluation on current models
# and retires old ones from them -- Intelligence Index v5.1's AutomationBench-AA
# 1.5 and GDP.pdf v1.1 are on Fable 5.2 and not on Opus 5, EnterpriseOps-Gym
# the other way round.
AUDIT_SLUGS = (
    "claude-fable-5-2", "claude-opus-5", "gpt-6-3-astra", "gpt-6-astra",
    "gemini-3-8-flash", "glm-5-3", "kimi-k3",
)
# Structural and non-benchmark keys in the block: cost and token breakdowns,
# per-prompt-type latencies, pricing, and the identity fields. The object
# blocks' own sub-keys are not listed here -- they are derived from
# _PAGE_OBJECT_FIELDS below, so a sub-field added there stops being reported
# without anyone remembering to edit two lists.
_AUDIT_IGNORED_PAGE_KEYS = frozenset(
    {"id", "name", "slug", "logo", "color", "country", "url", "type",
     "providerName", "hostModelCount", "performanceDataSource",
     "weightedCostPerTask", "total", "input", "output", "answer", "reasoning",
     "nonCacheInput", "cacheRead", "cacheWrite", "cost"}
)


def _audit_page_fields(slugs) -> int:
    """Report where _PAGE_FLOAT_FIELDS and friends have drifted from the payload.

    AA renames and retires the page payload's fields, and the parser answers a
    name that matches nothing by leaving the field out of its result rather than
    failing -- so a column stops being fed and the run says nothing. Three
    entries went stale that way before anyone noticed (``terminalbenchV21``,
    ``agenticIndex``, ``codingIndex``), which is what this is for: it reads the
    pages, which cost no API request, and prints both halves of the drift --
    names this file expects and the payload no longer has, and numbers the
    payload carries that this file reads nothing from.

    Exit status is non-zero on a stale name, so a cron can run it as a check.
    The unread half is informational: most of what it lists is pricing and
    latency this file deliberately leaves to the API record.
    """
    expected = {key: internal for key, internal in _PAGE_FLOAT_FIELDS}
    expected.update({key: internal for key, internal in _PAGE_BOOL_FIELDS})
    expected.update({key: key for key in _PAGE_OBJECT_FIELDS})
    # The nested blocks are matched by their outer name; their sub-keys are read
    # too, so they are known rather than unread.
    nested = {sub for subs in _PAGE_OBJECT_FIELDS.values() for sub, _, _ in subs}

    seen = {key: 0 for key in expected}
    unread: dict[str, int] = {}
    read: list[str] = []

    for slug in slugs:
        text = _fetch_page_text(slug)
        if text is None:
            print(f"  {slug}: page could not be read, skipped", file=sys.stderr)
            continue
        chunk = _metrics_chunk(_normalize_page_text(text), slug)
        if not chunk:
            print(f"  {slug}: no metrics block on the page, skipped", file=sys.stderr)
            continue
        read.append(slug)
        for key in expected:
            if f'"{key}"' in chunk:
                seen[key] += 1
        # Per page, not per occurrence: the nested blocks repeat their own key
        # names, and a count above the page count reads as nonsense.
        for key in set(re.findall(r'"([a-zA-Z0-9_]+)":(?:null|-?[0-9.]+)', chunk)):
            if key in expected or key in nested or key in _AUDIT_IGNORED_PAGE_KEYS:
                continue
            unread[key] = unread.get(key, 0) + 1

    if not read:
        print("no pages could be read", file=sys.stderr)
        return 1

    stale = sorted(key for key, count in seen.items() if count == 0)
    print(f"{len(read)} page(s) read: {', '.join(read)}\n")
    if stale:
        print("STALE — this file expects these and no page carries them:")
        for key in stale:
            print(f"  {key} -> {expected[key]}")
    else:
        print("no stale field names: every key this file expects is on the pages")
    if unread:
        print(f"\nUNREAD — the pages carry these and this file reads none:")
        for key in sorted(unread):
            print(f"  {key} (on {unread[key]} of {len(read)})")
    return 1 if stale else 0


def _api_context_window(m: dict):
    tokens = m.get("context_window_tokens")
    if not isinstance(tokens, (int, float)) or isinstance(tokens, bool) or tokens <= 0:
        return ""
    # The API reports the raw count, same as the pages do, so it goes through
    # the same snap back to the advertised size (131072 -> 128k).
    return format_context_tokens(snap_context_tokens(int(tokens)))


def _api_params(m: dict):
    parameters = m.get("parameters")
    if not isinstance(parameters, dict):
        return ""
    return format_params(parameters.get("total"), parameters.get("active"))


def _extract_context_window(m: dict):
    value = _api_context_window(m)
    if value:
        return value
    if not _CONTEXT_ENABLED:
        return ""
    return _fetch_page_metrics(m.get("slug", "")).get("context_window", "")


def _extract_params(m: dict):
    value = _api_params(m)
    if value:
        return value
    if not _PARAMS_ENABLED:
        return ""
    return _fetch_page_metrics(m.get("slug", "")).get("params", "")


def _extract_creator_name(m: dict):
    creator = _extract_page_creator(m)
    return creator.get("name") or _extract_creator(m)


def _extract_creator_url(m: dict):
    return _extract_page_creator(m).get("url", "")


def _extract_page_creator(m: dict):
    creator_name = ""
    if isinstance(m.get("model_creator"), dict):
        creator_name = m["model_creator"].get("name", "")
    # The page metrics are cached per slug, and whichever extractor asked first
    # decided the creator: often one passing no name. The API's name wins over
    # whatever was parsed then, and the url only stands if it was found for it.
    creator = dict(_fetch_page_metrics(m.get("slug", ""), creator_name).get("creator") or {})
    if creator_name and creator.get("name") != creator_name:
        creator = {"name": creator_name, "url": ""}
    return creator


def _extract_hugging_face_url(m: dict):
    url = m.get("huggingface_url")
    if isinstance(url, str) and url:
        return _canonical_hf_url(url)
    return _fetch_page_metrics(m.get("slug", "")).get("hugging_face_url", "")


def _extract_license(m: dict):
    """The licence the model page states, credited to that page, or None.

    No API tier carries it: Pro's ``licensing`` block holds only
    ``is_open_weights``, so the page is the one place AA names a licence.
    """
    slug = m.get("slug", "")
    if not slug:
        return None
    page_license = _fetch_page_metrics(slug).get("license")
    if not isinstance(page_license, dict) or not page_license.get("name"):
        return None
    return {**page_license, "source": MODEL_PAGE_URL.format(slug)}


def _extract_mmmu_pro(m: dict):
    val = _extract_eval_any(m, ["mmmu_pro"])
    if val is not None:
        return val
    if not _MMMU_PRO_ENABLED:
        return None
    return _fetch_page_metrics(m.get("slug", "")).get("mmmu_pro")


# Benchmarks the model pages carry. Pro answers most of them itself, so these
# fill the gaps rather than override: a page value is used where the API sent
# none, which is every one of them on the free tier -- whose evaluations block
# is down to the Intelligence, Coding and Agentic indices -- and the handful
# below that no endpoint carries at all.
_PAGE_EVALS = [
    "omniscience",
    "omniscience_accuracy",
    "omniscience_hallucination_rate",
    "gdpval",
    "it_bench_sre",
    "briefcase",
    "critpt",
    "critpt_agentic_hard",
    "apex_agents",
    "harvey_lab",
    "enterprise_ops_gym",
    "tau2",
    "tau_banking",
    "lcr",
    "terminalbench_4_0",
    "terminalbench_4_1",
    "terminalbench_v2_1",
    "terminalbench_hard",
    "frontiercode_1_1",
    "frontiercode_2_0",
    "terminalbench_science",
    "ifbench",
    "hle",
    "gpqa",
    "livecodebench",
    "scicode",
    "aime_25",
    "automation_bench_1_5_partial_score",
    "frontierphysics",
    "gdp_pdf_all_pass",
]

_PAGE_META_KEYS = [
    "microevals_enabled",
    "input_modality_image",
    "openness_index",
    "openness_model_availability",
    "openness_transparency_methodology",
    "openness_transparency_post_training_data",
    "openness_transparency_pre_training_data",
]


def _extract_metric(m: dict, key: str):
    """A metric off the API record where it carries one, else off the page.

    Normalization lands the API's own values under these keys -- the speed
    spread at the top level, the benchmarks under "evaluations" -- so both
    shapes are checked before paying for a page fetch.
    """
    val = m.get(key)
    if val is not None:
        return val
    val = _extract_eval_any(m, [key])
    if val is not None:
        return val
    return _fetch_page_metrics(m.get("slug", "")).get(key)


def _extract_eval_or_page(m: dict, api_keys, page_key: str):
    val = _extract_eval_any(m, api_keys)
    if val is not None:
        return val
    return _fetch_page_metrics(m.get("slug", "")).get(page_key)


# Model pages read at once by _prefetch_pages(). Each is megabytes and nearly
# all of its time is the transfer, so a few in flight turn a 150-page walk from
# the slowest fetch of a refresh into a handful of seconds, without hammering
# a public site.
try:
    PAGE_WORKERS = max(1, int(os.getenv("AI_BENCH_AA_PAGE_WORKERS", "6")))
except ValueError:
    PAGE_WORKERS = 6


def _prefetch_pages(models) -> None:
    """Fill _PAGE_METRICS_CACHE for every model's page, PAGE_WORKERS at a time.

    Called with no creator name, which is exactly how the first lookup of each
    page in _enrich_structured_metrics() asks for it (_extract_mmmu_pro, then
    the page pass) -- and the cache is keyed by slug, so the first caller is
    the one whose arguments count. The enrichment that follows then reads every
    page from memory and comes out as it did when it fetched them in turn.
    """
    slugs = sorted({m.get("slug") for m in models if m.get("slug")} - set(_PAGE_METRICS_CACHE))
    if len(slugs) < 2 or PAGE_WORKERS < 2:
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=PAGE_WORKERS) as executor:
        for _ in executor.map(_fetch_page_metrics, slugs):
            pass


def _enrich_structured_metrics(models):
    _prefetch_pages(models)
    for m in models:
        evals = m.get("evaluations")
        if not isinstance(evals, dict):
            evals = {}
        evals["mmmu_pro"] = _extract_mmmu_pro(m)
        for key in _CYBER_INDEX_KEYS:
            evals[key] = _extract_cyber_metric(m, key)
        for key in _CRITPT_V2_KEYS:
            evals[key] = _extract_critpt_v2_metric(m, key)
        for key in _AA_3D_KEYS:
            evals[key] = _extract_aa_3d_metric(m, key)

        page_metrics = _fetch_page_metrics(m.get("slug", ""))
        for key in _PAGE_EVALS:
            if evals.get(key) is None:
                val = page_metrics.get(key)
                if val is not None:
                    evals[key] = val

        # The one field the API states the other way round: it reports the
        # share of answers that are *not* hallucinated, while the pages, the
        # column and update.py are keyed on the rate itself. Taken as the
        # complement, and only after the page pass above, so a rate AA reported
        # directly is never displaced by one inferred from its opposite.
        if evals.get("omniscience_hallucination_rate") is None:
            rate = evals.get("aa_omniscience_non_hallucination_rate")
            if isinstance(rate, (int, float)) and not isinstance(rate, bool):
                evals["omniscience_hallucination_rate"] = 1 - rate

        m["evaluations"] = evals
        m["page_read"] = bool(page_metrics.get("page_read"))
        if page_metrics.get("page_identity"):
            m["page_identity"] = page_metrics["page_identity"]

        for key in _PAGE_META_KEYS:
            if m.get(key) is None:
                val = page_metrics.get(key)
                if val is not None:
                    m[key] = val

        context = _extract_context_window(m)
        params = _extract_params(m)
        hugging_face_url = _extract_hugging_face_url(m)
        model_license = _extract_license(m)
        page_creator = _extract_page_creator(m)
        if isinstance(m.get("model_creator"), dict):
            if page_creator.get("name"):
                m["model_creator"]["name"] = page_creator["name"]
            if page_creator.get("url"):
                m["model_creator"]["url"] = page_creator["url"]
        model_url = hugging_face_url or m.get("url")
        if "evaluations" in m:
            reordered = {}
            for key, value in m.items():
                if key in {"url", "params", "context", "license"}:
                    continue
                if key == "evaluations":
                    if model_url:
                        reordered["url"] = model_url
                    reordered["params"] = params
                    reordered["context"] = context
                    reordered["license"] = model_license
                reordered[key] = value
            m.clear()
            m.update(reordered)
        else:
            if model_url:
                m["url"] = model_url
            m["params"] = params
            m["context"] = context
            m["license"] = model_license


def _load_cache():
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _save_cache(models):
    try:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        creators = set()
        slugs = []
        for m in models:
            slug = m.get("slug")
            if slug:
                slugs.append(slug)
            cslug = _creator_slug(m)
            if cslug:
                creators.add(cslug)
        payload = {
            "slugs": sorted(set(slugs)),
            "creators": sorted(creators),
        }
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f)
    except OSError:
        pass


def _ensure_cache():
    global _CACHE_WARMED
    if _CACHE_WARMED:
        return _load_cache()
    cache = _load_cache()
    if cache.get("slugs") or cache.get("creators"):
        _CACHE_WARMED = True
        return cache
    api_key = os.getenv("ARTIFICIAL_ANALYSIS_API_KEY")
    if not api_key:
        _CACHE_WARMED = True
        return cache
    payload, _error = _fetch_models(api_key, tier=DEFAULT_TIER, timeout=15)
    if payload is not None:
        _save_cache(payload.get("data", []))
    _CACHE_WARMED = True
    return _load_cache()


def _model_completer(prefix, _parsed_args=None, **_kwargs):
    cache = _ensure_cache()
    for slug in cache.get("slugs", []):
        if slug.startswith(prefix):
            yield slug


def _creator_completer(prefix, _parsed_args=None, **_kwargs):
    cache = _ensure_cache()
    for creator in cache.get("creators", []):
        if creator.startswith(prefix):
            yield creator


def _extract_eval_any(m: dict, keys):
    evals = m.get("evaluations") or {}
    for key in keys:
        if key in evals and evals.get(key) is not None:
            return evals.get(key)
    return None


def _print_table(models, output):
    columns = [
        ("Name", lambda m: m.get("slug", "")),
        ("Creator", _extract_creator_name),
        ("Creator URL", _extract_creator_url),
        ("Parameters", _extract_params),
        ("Context Window", _extract_context_window),
        ("Hugging Face", _extract_hugging_face_url),
        ("Intelligence Index", lambda m: _extract_eval_any(m, ["artificial_analysis_intelligence_index"])),
        # Both composites are API-only now. AA dropped them from the model
        # pages when it replaced them with the per-industry "capabilities"
        # block (finance, legal, engineering, ...), which llm.json has no
        # column for, so these columns are blank on a tier whose response
        # carries neither rather than falling back to a page that has neither.
        ("Coding Index", lambda m: _extract_eval_any(m, ["artificial_analysis_coding_index"])),
        ("Math Index", lambda m: _extract_eval_any(m, ["artificial_analysis_math_index"])),
        ("Agentic Index", lambda m: _extract_metric(m, "agentic_index")),
        ("Cyber Index", lambda m: _extract_cyber_metric(m, "cyber_index")),
        ("CWE-Bench-AA", lambda m: _extract_cyber_metric(m, "cwe_bench")),
        ("DeepsecBench-AA", lambda m: _extract_cyber_metric(m, "deepsec_bench")),
        ("CyberGym-E2E-AA", lambda m: _extract_cyber_metric(m, "cybergym_e2e")),
        ("AA-3D Elo", lambda m: _extract_aa_3d_metric(m, "aa_3d")),
        ("AA-Omniscience", lambda m: _extract_metric(m, "omniscience")),
        ("Terminal-Bench 4.0", lambda m: _extract_eval_or_page(m, ["terminalbench_4_0", "terminal_bench_4_0", "terminalbench_v4_0"], "terminalbench_4_0")),
        ("Terminal-Bench 4.1", lambda m: _extract_eval_or_page(m, ["terminalbench_4_1", "terminal_bench_4_1", "terminalbench_v4_1"], "terminalbench_4_1")),
        ("Terminal-Bench v2.1", lambda m: _extract_eval_or_page(m, ["terminalbench_v2_1"], "terminalbench_v2_1")),
        ("Terminal-Bench-Science", lambda m: _extract_metric(m, "terminalbench_science")),
        ("FrontierCode 2.0", lambda m: _extract_metric(m, "frontiercode_2_0")),
        ("FrontierCode 1.1", lambda m: _extract_metric(m, "frontiercode_1_1")),
        ("tau^2 Bench Telecom", lambda m: _extract_eval_or_page(m, ["tau2"], "tau2")),
        ("tau^3 Bench Banking", lambda m: _extract_eval_or_page(m, ["tau_banking"], "tau_banking")),
        ("AA-LCR", lambda m: _extract_eval_or_page(m, ["lcr"], "lcr")),
        ("HLE", lambda m: _extract_eval_or_page(m, ["hle"], "hle")),
        ("GPQA Diamond", lambda m: _extract_eval_or_page(m, ["gpqa_diamond", "gpqa"], "gpqa")),
        ("LiveCodeBench", lambda m: _extract_eval_or_page(m, ["livecodebench"], "livecodebench")),
        ("SciCode", lambda m: _extract_eval_or_page(m, ["scicode"], "scicode")),
        ("IFBench", lambda m: _extract_eval_or_page(m, ["ifbench"], "ifbench")),
        ("AIME 2025", lambda m: _extract_eval_or_page(m, ["aime_25"], "aime_25")),
        ("MMMU Pro", _extract_mmmu_pro),
        # The Elo, not AA's 0..1 normalization of it: the pages dropped
        # gdpvalNormalized and the free tier never sent it, so only a Pro key
        # could fill a normalized column. The Elo is on every page and in Pro,
        # and it is what update.py writes to llm.json's gdpval_aa.
        ("GDPval Elo", lambda m: _extract_metric(m, "gdpval")),
        ("IT-Bench SRE", lambda m: _extract_metric(m, "it_bench_sre")),
        ("Briefcase", lambda m: _extract_metric(m, "briefcase")),
        ("Crit-Pt", lambda m: _extract_metric(m, "critpt")),
        ("CritPt v2", lambda m: _extract_critpt_v2_metric(m, "critpt_agentic")),
        ("CritPt v2 Hard", lambda m: _extract_metric(m, "critpt_agentic_hard")),
        ("Apex Agents", lambda m: _extract_metric(m, "apex_agents")),
        ("Openness", lambda m: _extract_metric(m, "openness_index")),
        # Performance v3 is API-only (the pages no longer carry a speed
        # block this script can read), so these never cost a page fetch.
        ("Out Speed", lambda m: m.get("output_speed")),
        ("TTFT", lambda m: m.get("ttft")),
        ("TTFAT", lambda m: m.get("ttfat")),
        ("Time/Task", lambda m: m.get("time_per_task")),
    ]

    headers = _format_headers([c[0] for c in columns], output)
    rows = []
    percent_cols = {
        "Terminal-Bench 4.0",
        "Terminal-Bench 4.1",
        "Terminal-Bench v2.1",
        "Terminal-Bench-Science",
        "FrontierCode 2.0",
        "FrontierCode 1.1",
        "tau^2 Bench Telecom",
        "tau^3 Bench Banking",
        "AA-LCR",
        "HLE",
        "GPQA Diamond",
        "LiveCodeBench",
        "SciCode",
        "IFBench",
        "AIME 2025",
        "MMMU Pro",
        "IT-Bench SRE",
        "Crit-Pt",
        "CritPt v2",
        "CritPt v2 Hard",
        "Apex Agents",
        "CWE-Bench-AA",
        "DeepsecBench-AA",
        "CyberGym-E2E-AA",
    }
    for m in models:
        row = []
        for label, extractor in columns:
            val = extractor(m)
            if output in {"text", "md"} and label in percent_cols and isinstance(val, (int, float)):
                val = f"{val:.1%}"
            row.append(val)
        rows.append(row)

    if output == "text":
        colalign = [
            "right" if label in percent_cols else "left"
            for label, _ in columns
        ]
        print(tabulate(rows, headers=headers, tablefmt="plain", colalign=colalign))
    else:
        print(tabulate(rows, headers=headers, tablefmt="github"))


def main():
    parser = argparse.ArgumentParser(prog="artificialanalysis")
    parser.add_argument("--list-models", action="store_true", help="list all model slugs")
    parser.add_argument(
        "--audit-page-fields",
        action="store_true",
        help=(
            "check the model pages' field names against the ones this script "
            "reads, and exit non-zero if any has gone stale (needs no API key)"
        ),
    )
    model_arg = parser.add_argument(
        "--model",
        "-m",
        action="append",
        default=[],
        help="filter by model slug (can be repeated)",
    )
    parser.add_argument("--open", action="store_true", help="only open source")
    parser.add_argument("--closed", action="store_true", help="only closed source")
    parser.add_argument(
        "--tag-weights",
        action="store_true",
        help=(
            "keep open and closed models alike, each tagged \"_open\": true or "
            "false, and drop the ones neither (one pass instead of an --open "
            "and a --closed run, which read every page twice)"
        ),
    )
    parser.add_argument(
        "--no-context-window",
        action="store_true",
        help="skip context window retrieval from model pages",
    )
    parser.add_argument(
        "--no-params",
        action="store_true",
        help="skip parameter count retrieval from model pages",
    )
    parser.add_argument(
        "--no-mmmu-pro",
        action="store_true",
        help="skip MMMU Pro retrieval from model pages",
    )
    parser.add_argument(
        "--creator",
        "-c",
        action="append",
        default=[],
        help="filter by model_creator.slug (can be repeated)",
    )
    parser.add_argument(
        "--tier",
        choices=TIERS,
        default=DEFAULT_TIER,
        help="which endpoint to read (auto falls back to free without Pro access)",
    )
    parser.add_argument(
        "--publish-models",
        metavar="FILE",
        help="write the slug list the admin page reads to FILE, and stop",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="re-read the API even if a recent response is cached",
    )
    parser.add_argument("--output", "-o", choices=sorted(FORMATS), default="text", help="output format")
    parser.add_argument("--release-date", "-d", help="release date on/after YYYY-mm-dd")
    parser.add_argument("--verbose", action="store_true", help="log requests to stderr")

    model_arg.completer = _model_completer
    # creator arg needs handle to set completer
    for action in parser._actions:
        if "--creator" in action.option_strings:
            action.completer = _creator_completer
            break
    
    argcomplete.autocomplete(parser)
    args = parser.parse_args()
    
    global _CONTEXT_ENABLED
    global _PARAMS_ENABLED
    global _MMMU_PRO_ENABLED
    global _VERBOSE
    if args.verbose:
        _VERBOSE = True
    if args.no_context_window:
        _CONTEXT_ENABLED = False
    if args.no_params:
        _PARAMS_ENABLED = False
    if args.no_mmmu_pro:
        _MMMU_PRO_ENABLED = False

    has_filters = any(
        [
            args.model,
            args.open,
            args.closed,
            args.tag_weights,
            args.creator,
            args.release_date,
        ]
    )
    if args.audit_page_fields:
        return _audit_page_fields(list(args.model) or list(AUDIT_SLUGS))

    if not args.list_models and not args.publish_models and not has_filters:
        parser.print_usage(sys.stderr)
        return 2

    api_key = os.getenv("ARTIFICIAL_ANALYSIS_API_KEY")
    if not api_key:
        print("ARTIFICIAL_ANALYSIS_API_KEY is not set", file=sys.stderr)
        return 1

    payload, error = _fetch_models(api_key, tier=args.tier, use_cache=not args.no_cache)
    if payload is None:
        print(f"request failed: {error}", file=sys.stderr)
        return 1

    models = payload.get("data", [])
    _save_cache(models)

    if args.publish_models:
        return _write_published_models(models, args.publish_models)

    if args.list_models:
        if args.output == "json":
            # The listing with what each slug is today -- AA's name and release
            # date -- which update.py checks the mapping against before it
            # reads anything (_aa_checkpoints).
            print(json.dumps(_published_models(models)["models"], ensure_ascii=False))
            return 0
        for m in models:
            slug = m.get("slug")
            if slug:
                print(slug)
        return 0

    if args.model:
        wanted = set(args.model)
        models = [m for m in models if m.get("slug") in wanted]

    if args.creator:
        wanted = {normalize_slug(c) for c in args.creator}
        models = [m for m in models if _creator_slug(m) in wanted]

    if args.release_date:
        try:
            min_date = _parse_release_date(args.release_date)
        except ValueError:
            print("invalid --release-date, expected YYYY-mm-dd", file=sys.stderr)
            return 2
        filtered = []
        for m in models:
            rd = m.get("release_date")
            if not rd:
                continue
            try:
                if _parse_release_date(rd) >= min_date:
                    filtered.append(m)
            except ValueError:
                continue
        models = filtered

    if args.open or args.closed or args.tag_weights:
        # On the free tier the verdict comes from each model's page, read one
        # at a time below; read them all at once first. Same lookup, same
        # arguments, so the verdicts are unchanged.
        _prefetch_pages([m for m in models if _needs_page_for_weights(m)])
        filtered = []
        for m in models:
            is_open = _is_open_source(m)
            if args.tag_weights:
                if is_open is not None:
                    m["_open"] = is_open
                    filtered.append(m)
                continue
            if args.open and is_open is True:
                filtered.append(m)
            elif args.closed and is_open is False:
                filtered.append(m)
        models = filtered

    if args.output == "json":
        _enrich_structured_metrics(models)
        payload["data"] = models
        print(json.dumps(payload, indent=2))
        return 0
    if args.output == "yaml":
        _enrich_structured_metrics(models)
        payload["data"] = models
        print(yaml.safe_dump(payload, sort_keys=False))
        return 0

    _print_table(models, args.output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
