#!/usr/bin/env python3
"""
Fetch Agents' Last Exam (ALE) scores from https://agents-last-exam.org/

The leaderboard page is a Next.js app that hydrates from a plain JSON endpoint,
so this reads the endpoint directly: one flat list of rows, each a
(split, harness, model, harness variant) measurement.

ALE publishes several views of the same runs and they are NOT interchangeable:

  * ``full/overall``        every public task, the site's default view. This is
                            the one we read.
  * ``full/near-term``      the subset today's agents partially solve
  * ``full/full-spectrum``  one task per sub-industry
  * ``full/last-exam``      the hardest workflows, where pass rates are ~0-3%
  * ``unlicensed/*``        the same cuts restricted to unlicensed tasks
  * ``linux_only``          the ALE-CLI subset

Reading the wrong one would look like every model collapsing or jumping, so the
split is selected by name and a missing one is an error rather than a fallback.

The metric is Pass Rate -- the share of tasks fully passed -- which is what the
site sorts by and what model cards quote. ``avgScore`` (partial credit against
the hidden reference) is carried through for transparency but is not the stored
score. The "Best-per-task" row the site shows on top is synthesised in the
browser from the rows below it and is not in this payload; nothing to filter.

Three releases are published side by side, and every row names the
``revision`` it came from, which update.py files under its own column
(_revisions.py):

  * v1.5, the board the site opens on. It has no endpoint: the rows are a JSON
    literal inside the page's own script bundle, so the bundle is found through
    the page and read there. Its metric is Pass (>=0.9), the share of tasks
    scored at least 0.9 out of 1, not the full passes the older two count.
  * v1.1 (122 tasks), the legacy board at ``/leaderboard/v1.1``, served from
    ``/api/demo/leaderboard/v1.1`` as one view whose rows are split "v1.1".
  * v1.0 (152 public tasks), the legacy board at ``/leaderboard/v1``, from the
    endpoint above, where the views listed above live.

The current release is read off the leaderboard page ("ALE v1.5"), so a newer
one the page moves to is tried and reported rather than missed. One that cannot
be read yet is a warning: it has no column, and must not cost the known
releases their refresh. A known release that cannot be read is an error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request

from _fetch_checks import check_fractions, require_rows
from _revisions import revision_label, revision_rank


URL = "https://agents-last-exam.org/api/demo/leaderboard"
# Human-facing page publishing the same data; stored as the per-score source
# URL because the API path is not a page a reader can open.
LEADERBOARD_URL = "https://agents-last-exam.org/leaderboard"

# The site's default view: every public task, license filter off.
SPLIT = "full/overall"

# The legacy endpoint above is release 1.0; a later release is served from its
# own path and read whole, being one view.
LEGACY_REVISION = "1.0"
RELEASE_URL = URL + "/v{version}"
KNOWN_RELEASES = ("1.1", "1.5")
# Releases with no endpoint, whose rows ship inside the page's script bundle.
BUNDLED_RELEASES = ("1.5",)
_RELEASE_LABEL_RE = re.compile(r"\bALE v(\d+(?:\.\d+)+)\b")
SITE_URL = "https://agents-last-exam.org"
_BUNDLE_RE = re.compile(r"/_next/static/chunks/app/leaderboard/page-[\w-]+\.js")
_JSON_LITERAL_RE = re.compile(r"JSON\.parse\('((?:[^'\\]|\\.)*)'\)")
_BUNDLE_SPLIT_RE = re.compile(r"""\bsplit:\s*["']v(\d+(?:\.\d+)+)["']""")
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) ai-bench-fetcher/1.0"

# The page each release is credited to. The newest is the page the site opens on.
_BOARD_PATHS = {LEGACY_REVISION: "/v1", "1.1": "/v1.1"}


def board_url(revision: str) -> str:
    """The page a score of ``revision`` is credited to: a legacy board's own
    page, or the leaderboard for the release the site opens on."""
    return LEADERBOARD_URL + _BOARD_PATHS.get(revision, "")


def fetch_page(url: str, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def current_releases(fetch_text=None) -> list[str]:
    """The releases after 1.0 to read: the one the leaderboard page names, plus
    the ones already known, so an unreadable page still yields them."""
    found = set(KNOWN_RELEASES)
    try:
        found.update(_RELEASE_LABEL_RE.findall((fetch_text or fetch_page)(LEADERBOARD_URL)))
    except (OSError, ValueError) as exc:
        print(f"  warning: could not read {LEADERBOARD_URL} ({exc}); "
              f"reading {', '.join(KNOWN_RELEASES)} only", file=sys.stderr)
    found = {revision_label(v) for v in found} - {LEGACY_REVISION}
    return sorted(found, key=revision_rank)


def fetch_json(url: str = URL, timeout: int = 60) -> object:
    return json.loads(fetch_page(url, timeout))


def bundled_rows(version: str, fetch_text=None) -> tuple[list[dict], str]:
    """(rows, bundle URL) of a release shipped inside the page's script.

    The bundle stamps its rows with the release ("v1.5") in code, not in the
    data, so that stamp is checked: rows of a later release filed as this one
    would be indistinguishable from every model moving at once. A row the board
    lists as TBD carries no numbers and is dropped with the other scoreless
    rows. Rows come back in the endpoint's own field names.
    """
    fetch_text = fetch_text or fetch_page
    bundle = _BUNDLE_RE.search(fetch_text(LEADERBOARD_URL))
    if not bundle:
        raise ValueError(f"{LEADERBOARD_URL} loads no leaderboard script bundle any more")
    url = SITE_URL + bundle.group(0)
    script = fetch_text(url)
    stamps = set(_BUNDLE_SPLIT_RE.findall(script))
    if stamps != {version}:
        raise ValueError(f"{url} holds release {sorted(stamps)}, expected {version!r}")
    for literal in _JSON_LITERAL_RE.findall(script):
        # A JS single-quoted string: undo its escapes to get the JSON text.
        data = json.loads(re.sub(r"\\(['\\])", r"\1", literal))
        if isinstance(data, list) and any(isinstance(r, dict) and "pass90" in r for r in data):
            return [
                {**row, "split": f"v{version}", "passRate": row.get("pass90"),
                 "avgScore": row.get("score")}
                for row in data if isinstance(row, dict)
            ], url
    raise ValueError(f"{url} holds no table with a 'pass90' field")


def release_rows(version: str, fetch, fetch_text=None) -> tuple[list[dict], str]:
    """(rows, URL read) of one release after 1.0."""
    if version in BUNDLED_RELEASES:
        return bundled_rows(version, fetch_text)
    url = RELEASE_URL.format(version=version)
    payload = fetch(url)
    return [r for r in (payload.get("rows") if isinstance(payload, dict) else None) or []
            if isinstance(r, dict) and r.get("split") == f"v{version}"], url


def select_split(payload: object, split: str) -> list[dict]:
    """Rows of one leaderboard view.

    Raises when the split is gone rather than falling back to another one: the
    tiers differ by an order of magnitude in pass rate, so a silent switch would
    be indistinguishable from every model regressing at once.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ValueError(f"Unexpected response from {URL}: expected an object with 'rows'")

    rows = [row for row in payload["rows"] if isinstance(row, dict)]
    selected = [row for row in rows if row.get("split") == split]
    if not selected:
        available = sorted({row.get("split") for row in rows if isinstance(row.get("split"), str)})
        raise ValueError(f"Split {split!r} not found; available: {available}")
    return selected


def get_scores(split: str = SPLIT, releases: list[str] | None = None, fetch=None,
               fetch_text=None) -> list[dict]:
    """Return a list of dicts: model, raw, harness, harness_variant, score,
    avg_score, passes, tasks, runs, revision, source, rank.

    ``score`` is the percentage the release's leaderboard sorts by: Pass Rate,
    or Pass (>=0.9) for v1.5.
    One entry per (harness, model, variant) row; rank is within its release.
    The legacy endpoint gives release 1.0 at ``split``; each later release is
    read whole, and one not in KNOWN_RELEASES may fail without failing the rest.
    """
    fetch = fetch or fetch_json
    results = board_scores(select_split(fetch(URL), split), URL, LEGACY_REVISION, split)
    for version in current_releases(fetch_text) if releases is None else releases:
        try:
            rows, url = release_rows(version, fetch, fetch_text)
            results.extend(board_scores(rows, url, revision_label(version), f"v{version}"))
        except (OSError, ValueError) as exc:
            if version in KNOWN_RELEASES:
                raise
            print(f"  warning: ALE v{version} is out but could not be read ({exc}); "
                  "it has no column yet", file=sys.stderr)
    return results


def board_scores(rows: list[dict], url: str, revision: str, split: str) -> list[dict]:
    """One release's rows as scores, ranked within the release."""
    print(f"Fetching {url} ...", file=sys.stderr)
    print(f"  parsed {len(rows)} rows for split {split!r}", file=sys.stderr)
    # passRate and avgScore are 0-1 fractions, multiplied into percentages
    # below; a board that switched to percentages would otherwise be stored
    # a hundred times too large.
    check_fractions((row.get("passRate") for row in rows), url, "passRate")
    check_fractions((row.get("avgScore") for row in rows), url, "avgScore")

    results: list[dict] = []
    for row in rows:
        model = row.get("model")
        pass_rate = row.get("passRate")
        if not isinstance(model, str) or not model.strip():
            continue
        if not isinstance(pass_rate, (int, float)) or isinstance(pass_rate, bool):
            continue
        avg_score = row.get("avgScore")
        results.append(
            {
                "model": model.strip(),
                "raw": model.strip(),
                "harness": row.get("harness") or None,
                "harness_variant": row.get("harnessVariant") or None,
                "score": round(float(pass_rate) * 100.0, 2),
                "avg_score": (
                    round(float(avg_score) * 100.0, 2)
                    if isinstance(avg_score, (int, float)) and not isinstance(avg_score, bool)
                    else None
                ),
                "passes": row.get("passes"),
                "tasks": row.get("tasks"),
                "runs": row.get("runs"),
                "revision": revision,
                "source": board_url(revision),
            }
        )

    # A renamed "model" or "passRate" field drops every row one at a time.
    require_rows(results, url, f"scored rows for split {split!r}")

    results.sort(key=lambda r: -r["score"])
    for i, entry in enumerate(results, 1):
        entry["rank"] = i
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Agents' Last Exam leaderboard scores.")
    parser.add_argument(
        "--format",
        choices=["table", "json", "names"],
        default="table",
        help="Output format (default: table).",
    )
    parser.add_argument(
        "--split",
        default=SPLIT,
        help=f"Leaderboard view to read (default: {SPLIT}). Other tiers are on a "
        "different scale and are not what llm.json stores.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    scores = get_scores(split=args.split)

    if args.format == "json":
        print(json.dumps(scores, ensure_ascii=False))
    elif args.format == "names":
        for name in sorted({entry["model"] for entry in scores}):
            print(name)
    else:
        widths = [
            max([len("MODEL")] + [len(e["model"]) for e in scores]),
            8,
            6,
            max([len("HARNESS")] + [len(e["harness"] or "") for e in scores]),
            max([len("VARIANT")] + [len(e["harness_variant"] or "") for e in scores]),
        ]
        fmt = (
            f"{{:<{widths[0]}}}  {{:>{widths[1]}}}  {{:>{widths[2]}}}  "
            f"{{:<{widths[3]}}}  {{:<{widths[4]}}}"
        )
        print(fmt.format("MODEL", "PASSRATE", "SCORE", "HARNESS", "VARIANT"))
        for entry in scores:
            print(
                fmt.format(
                    entry["model"],
                    str(entry["score"]),
                    "" if entry["avg_score"] is None else str(entry["avg_score"]),
                    entry["harness"] or "",
                    entry["harness_variant"] or "",
                )
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print()
        raise SystemExit(130)
    except (OSError, ValueError) as exc:
        print(f"error: could not fetch the Agents' Last Exam leaderboard: {exc}", file=sys.stderr)
        raise SystemExit(1)
