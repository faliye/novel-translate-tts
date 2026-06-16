"""Fetch the Japanese Wikipedia "登場人物" (characters) section — a web prior for
the character roster.

Chain: work title -> Wikipedia search for the best page -> plain-text extract ->
regex out the "登場人物" (or synonymous) section -> return the raw section text.
Name/gender parsing is **not** done here (that is left to the LLM; see
translate/qwen_cot.py's roster_from_wiki); this module only fetches that block.

Everything is best-effort: any network/parse failure returns None, and the roster
can still fall back to whole-book extraction. Well-known (e.g. public-domain
classic) works hit often; obscure works may have no page.
"""
from __future__ import annotations

import re
from typing import Optional

import requests

_API = "https://ja.wikipedia.org/w/api.php"
_UA = "novel-translate-tts/0.1 (roster builder)"
# Match only character sections "登場人物 / 主要人物 / キャラクター" — deliberately NOT
# the bare "人物", which would catch an author page's biographical "人物" section.
_SECTION_RE = re.compile(
    r"==+\s*(?:主な|おもな|主要)?\s*(?:登場人物|キャラクター)\s*(?:一覧)?\s*==+"
    r"(.*?)(?:\n==+\s*[^=\n]+?\s*==+|\Z)",
    re.DOTALL,
)


def _search_page(title_ja: str, author: Optional[str]) -> Optional[str]:
    """Search Wikipedia, return the best page title (None on zero hits). The
    author, if given, narrows ambiguity."""
    q = title_ja if not author else f"{title_ja} {author}"
    try:
        r = requests.get(_API, params={
            "action": "query", "list": "search", "srsearch": q,
            "format": "json", "srlimit": 3,
        }, headers={"User-Agent": _UA}, timeout=15)
        r.raise_for_status()
        hits = r.json().get("query", {}).get("search", [])
        return hits[0]["title"] if hits else None
    except (requests.RequestException, ValueError, KeyError):
        return None


def _extract_plaintext(page: str) -> str:
    """Fetch the page's plain-text extract (following redirects). Empty on failure."""
    try:
        r = requests.get(_API, params={
            "action": "query", "prop": "extracts", "explaintext": 1,
            "titles": page, "redirects": 1, "format": "json",
        }, headers={"User-Agent": _UA}, timeout=20)
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        return next(iter(pages.values()), {}).get("extract", "") if pages else ""
    except (requests.RequestException, ValueError, KeyError, StopIteration):
        return ""


def fetch_character_section(title_ja: str, author: Optional[str] = None,
                            max_len: int = 4000) -> Optional[str]:
    """Return the raw "登場人物" section text of the work's Wikipedia page (capped at
    max_len); None if any step fails or the section is missing."""
    title_ja = (title_ja or "").strip()
    if not title_ja:
        return None
    page = _search_page(title_ja, author)
    if not page:
        return None
    txt = _extract_plaintext(page)
    if not txt:
        return None
    m = _SECTION_RE.search(txt)
    if not m:
        return None
    sec = m.group(1).strip()
    return sec[:max_len] if sec else None
