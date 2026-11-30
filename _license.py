"""The `license` field: which licence an open-weight model ships under.

Stored on the model as

    "license": {
      "name":   "Apache 2.0",
      "url":    "https://www.apache.org/licenses/LICENSE-2.0",   # or null
      "source": "https://artificialanalysis.ai/models/gpt-oss-120b"  # or null
    }

``source`` is the page the licence was read from, which is also what decides
whose reading lands -- the same rule ``_precedence`` applies to scores, on a
ladder of its own:

  0  Artificial Analysis   the model page's ``licenseName`` / ``licenseUrl``.
                           AA curates the licence of every open model it lists
                           and links the licence text itself, so it leads.
  1  the model's own repo  the weights repository the row links (``url``),
                           read off the Hugging Face API: the card's
                           ``license`` tag, its ``license_name`` /
                           ``license_link`` when the tag is "other", and the
                           repo's own LICENSE file as the link. It is the
                           creator's own statement, so it is first-party.
  2  by hand               ``edit.py --license`` / the admin page. Seeds the
                           field until a source reports one, like a hand-entered
                           score; anything without a source ranks here.

A source may overwrite a value from its own rank or below, never from above,
and nothing is ever overwritten with null: a page that stops stating the
licence leaves the last reading in place. Closed reference models carry no
licence and are never written.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from urllib.parse import urlsplit, urlunsplit

from _params import HF_API_URL, _auth_headers, _hf_repo


def canonical(url: str) -> str:
    """fill_source_urls.canonical, without importing every fetcher with it."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


AA_MODEL_PAGE_PREFIX = canonical("https://artificialanalysis.ai/models/")
HF_PREFIX = canonical("https://huggingface.co")

RANK_AA = 0
RANK_REPO = 1
RANK_HAND = 2

FIELD = "license"
# Shown for a repo whose card says "other" and names nothing.
CUSTOM_LICENSE = "Custom License"


def _under(url: str, prefix: str) -> bool:
    candidate = canonical(url)
    return candidate == prefix or candidate.startswith(f"{prefix}/")


def license_rank(source: Any) -> int:
    """The rung a stored licence's source sits on (lower wins)."""
    if not isinstance(source, str) or not source:
        return RANK_HAND
    if _under(source, AA_MODEL_PAGE_PREFIX):
        return RANK_AA
    if _under(source, HF_PREFIX):
        return RANK_REPO
    return RANK_HAND


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _http_url(value: Any) -> str | None:
    text = _text(value)
    if text and re.match(r"^https?://\S+$", text):
        return text
    return None


def make_license(name: Any, url: Any = None, source: Any = None) -> dict[str, Any] | None:
    """A licence record, or None when there is no name to show."""
    name = _text(name)
    if not name:
        return None
    return {"name": name, "url": _http_url(url), "source": _http_url(source)}


def apply_license(
    model: dict[str, Any],
    new: dict[str, Any] | None,
    changes: list[tuple[str, str, Any, Any]],
) -> int:
    """Write ``new`` onto the model if its source may replace the stored one.

    Returns 1 when the field changed. The change is reported as the licence
    name, or the name with "(link)" when only the link or source moved, so the
    run's change table reads like it does for scores.
    """
    if not new or model.get("reference"):
        return 0
    slug = model.get("name")
    old = model.get(FIELD)
    if not isinstance(old, dict) or not _text(old.get("name")):
        old = None
    if old is not None:
        if license_rank(old.get("source")) < license_rank(new.get("source")):
            return 0
        same = all(old.get(key) == new.get(key) for key in ("name", "url", "source"))
        if same:
            return 0
    _store(model, dict(new))
    old_label = old.get("name") if old else None
    new_label = new["name"]
    if old_label == new_label:
        new_label = f"{new_label} (link)"
    changes.append((slug if isinstance(slug, str) else "?", FIELD, old_label, new_label))
    return 1


def _store(model: dict[str, Any], value: dict[str, Any]) -> None:
    """Set the field, placing a new one after the creator like add.py does."""
    if FIELD in model or "creator" not in model:
        model[FIELD] = value
        return
    items = list(model.items())
    model.clear()
    for key, item in items:
        model[key] = item
        if key == "creator":
            model[FIELD] = value


# Hugging Face licence ids (the card's `license:` tag) a reader would rather
# see spelled out, with the canonical text where one exists. A repo's own
# LICENSE file is preferred as the link wherever the repo has one: it is the
# text the weights actually ship under.
_HF_LICENSES: dict[str, tuple[str, str | None]] = {
    "apache-2.0": ("Apache 2.0", "https://www.apache.org/licenses/LICENSE-2.0"),
    "mit": ("MIT", "https://opensource.org/license/mit"),
    "bsd-2-clause": ("BSD 2-Clause", "https://opensource.org/license/bsd-2-clause"),
    "bsd-3-clause": ("BSD 3-Clause", "https://opensource.org/license/bsd-3-clause"),
    "gpl-3.0": ("GPL 3.0", "https://www.gnu.org/licenses/gpl-3.0.html"),
    "lgpl-3.0": ("LGPL 3.0", "https://www.gnu.org/licenses/lgpl-3.0.html"),
    "agpl-3.0": ("AGPL 3.0", "https://www.gnu.org/licenses/agpl-3.0.html"),
    "mpl-2.0": ("MPL 2.0", "https://www.mozilla.org/en-US/MPL/2.0/"),
    "cc-by-4.0": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "cc-by-sa-4.0": ("CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/"),
    "cc-by-nc-4.0": ("CC BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/"),
    "cc-by-nc-sa-4.0": ("CC BY-NC-SA 4.0", "https://creativecommons.org/licenses/by-nc-sa/4.0/"),
    "cc-by-nc-nd-4.0": ("CC BY-NC-ND 4.0", "https://creativecommons.org/licenses/by-nc-nd/4.0/"),
    "openrail": ("OpenRAIL", None),
    "openrail++": ("OpenRAIL++", None),
    "llama2": ("Llama 2 Community License", None),
    "llama3": ("Llama 3 Community License", None),
    "llama3.1": ("Llama 3.1 Community License", None),
    "llama3.2": ("Llama 3.2 Community License", None),
    "llama3.3": ("Llama 3.3 Community License", None),
    "llama4": ("Llama 4 Community License", None),
    "gemma": ("Gemma Terms of Use", "https://ai.google.dev/gemma/terms"),
    "openmdw-1.0": ("OpenMDW-1.0", "https://openmdw.ai/license/1-0/"),
    "openmdw-1.1": ("OpenMDW-1.1", "https://openmdw.ai/license/1-1/"),
    "nvidia-open-model-license": ("NVIDIA Open Model License", None),
}

# Words a licence id spells in lower case that read as acronyms.
_ACRONYMS = {"mit", "bsd", "gpl", "lgpl", "agpl", "mpl", "cc", "by", "nc", "sa", "nd", "ai", "glm"}


def _pretty_license_id(value: str) -> str:
    """'modified-mit' -> 'Modified MIT', 'deepseek' -> 'Deepseek'."""
    words = [w for w in re.split(r"[-_\s]+", value.strip()) if w]
    out = []
    for word in words:
        if word.lower() in _ACRONYMS:
            out.append(word.upper())
        elif re.match(r"^[a-z]{2,4}\d", word):
            # A product prefix with its version run on: 'lfm1.0' -> 'LFM1.0'.
            letters = re.match(r"^[a-z]+", word).group(0)
            out.append(letters.upper() + word[len(letters):])
        elif word.islower():
            out.append(word.capitalize())
        else:
            out.append(word)
    return " ".join(out)


def _custom_name(value: str) -> str:
    """A licence id the table does not know, as a name: 'deepseek' -> 'Deepseek License'."""
    name = _pretty_license_id(value)
    return name if "licen" in name.lower() else f"{name} License"


_LICENSE_FILE_RE = re.compile(r"^(?:LICEN[CS]E|COPYING)(?:[._-][A-Za-z0-9._-]*)?$", re.IGNORECASE)


def license_from_hf_payload(repo: str, payload: Any) -> dict[str, Any] | None:
    """The licence a Hugging Face API record states, or None.

    The card's ``license`` tag names it; "other" defers to ``license_name``.
    The link is the card's ``license_link`` (resolved against the repo when
    relative), else the repo's own LICENSE file, else the canonical text for a
    well-known id.
    """
    if not isinstance(payload, dict):
        return None
    card = payload.get("cardData") if isinstance(payload.get("cardData"), dict) else {}
    license_id = card.get("license")
    if isinstance(license_id, list):
        license_id = next((x for x in license_id if isinstance(x, str) and x), None)
    license_id = _text(license_id)
    if not license_id:
        tags = payload.get("tags") if isinstance(payload.get("tags"), list) else []
        license_id = next(
            (t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")),
            None,
        )
        license_id = _text(license_id)
    if not license_id:
        return None

    known_name, known_url = _HF_LICENSES.get(license_id.lower(), (None, None))
    if license_id.lower() == "other":
        custom = _text(card.get("license_name"))
        if custom:
            known_name, known_url = _HF_LICENSES.get(custom.lower(), (None, None))
            name = known_name or _custom_name(custom)
        else:
            # "other" and nothing more: a licence of the creator's own, named
            # only by the file the repo ships. Without that file there is
            # nothing a reader could follow, so nothing is stated.
            name = CUSTOM_LICENSE
    else:
        name = known_name or _custom_name(license_id)

    repo_url = f"https://huggingface.co/{repo}"
    link = None
    raw_link = _text(card.get("license_link"))
    if raw_link:
        if re.match(r"^https?://", raw_link):
            link = raw_link
        else:
            link = f"{repo_url}/blob/main/{raw_link.lstrip('./')}"
    if link is None:
        siblings = payload.get("siblings") if isinstance(payload.get("siblings"), list) else []
        # Top-level files only; a repo splitting code and weights licences
        # (LICENSE-CODE, LICENSE-MODEL) is pointed at the weights'.
        files = sorted(
            (s.get("rfilename") for s in siblings
             if isinstance(s, dict) and isinstance(s.get("rfilename"), str)
             and _LICENSE_FILE_RE.match(s["rfilename"])),
            key=lambda f: ("MODEL" not in f.upper(), "CODE" in f.upper(), len(f), f),
        )
        if files:
            link = f"{repo_url}/blob/main/{files[0]}"
    if link is None:
        link = known_url
    if name == CUSTOM_LICENSE and link is None:
        return None
    return make_license(name, link, repo_url)


def fetch_hf_license(url: Any, timeout: int = 15) -> dict[str, Any] | None:
    """The licence the Hugging Face repo at ``url`` states, or None."""
    repo = _hf_repo(url)
    if not repo:
        return None
    request = urllib.request.Request(HF_API_URL.format(repo), headers=_auth_headers())
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return license_from_hf_payload(repo, payload)


def needs_repo_license(model: dict[str, Any]) -> bool:
    """Whether the repo should be read: no licence yet, or one it may replace."""
    if model.get("reference"):
        return False
    current = model.get(FIELD)
    if not isinstance(current, dict) or not _text(current.get("name")):
        return True
    return license_rank(current.get("source")) >= RANK_REPO
