"""Generic web-page source (zero third-party deps beyond requests).

Given a URL, fetch the HTML and extract readable body text with the standard
-library html.parser: drop <script>/<style>/<head>, drop <rt>/<rp> furigana
readings, treat <br> as a line break and block elements as paragraph breaks.
The text is then handed to segment.japanese to split into chapters/paragraphs/
sentences.

There is no built-in site catalog: you pass a URL (the docs use ``demo.com`` as
a placeholder). Pages differ, so the extraction is heuristic (the whole page is
treated as a single chapter); adjust the block-tag set below for a given site if
needed.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from html.parser import HTMLParser
from typing import List, Optional

import requests

from config import CONFIG
from segment.japanese import build_chapter
from sources.base import SourceAdapter, Work, WorkMeta

# Tags whose open/close marks a paragraph break; <br> marks a single line break.
_BLOCK_TAGS = {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "h5",
               "h6", "li", "tr", "blockquote", "figcaption"}
# Tags whose text content we never want in the output.
_DROP_TAGS = {"script", "style", "head", "noscript", "rt", "rp"}
_CHARSET_RE = re.compile(rb'charset=["\']?\s*([\w\-]+)', re.IGNORECASE)


class _BodyTextExtractor(HTMLParser):
    """Extract readable text from <body>: skip dropped tags, keep block/line breaks,
    and capture the page <title> separately."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0          # inside a _DROP_TAGS subtree
        self.parts: List[str] = []
        self.in_title = False
        self.title: List[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in _DROP_TAGS:
            self.skip_depth += 1
            if tag == "title":
                self.in_title = True
            return
        if tag == "title":
            self.in_title = True
            return
        if tag == "br":
            self.parts.append("\n")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        if tag in _DROP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
        if tag == "title":
            self.in_title = False
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if self.in_title:
            self.title.append(data)
        if not self.skip_depth:
            self.parts.append(data)


def _decode(raw: bytes) -> str:
    """Decode page bytes, honoring a declared charset; default UTF-8."""
    m = _CHARSET_RE.search(raw[:4096])
    if m:
        try:
            return raw.decode(m.group(1).decode("ascii"), errors="replace")
        except (LookupError, UnicodeDecodeError):
            pass
    return raw.decode("utf-8", errors="replace")


def _url_id(url: str) -> str:
    """Stable short id derived from the URL (used for output/state folder names)."""
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def meta_for_url(url: str, title: Optional[str] = None,
                 author: Optional[str] = None) -> WorkMeta:
    """Build a WorkMeta for a URL. title/author are optional overrides; if title
    is omitted it is filled from the page <title> at fetch time."""
    return WorkMeta(source="web", source_id=_url_id(url),
                    title_ja=(title or "").strip(), author_name=author, url=url)


class WebSource(SourceAdapter):
    name = "web"

    def __init__(self) -> None:
        self.cache_dir = CONFIG.source_cache_dir
        self.delay = CONFIG.source_request_delay
        self.user_agent = CONFIG.source_user_agent
        os.makedirs(self.cache_dir, exist_ok=True)

    def _get(self, url: str, cache_name: str) -> bytes:
        path = os.path.join(self.cache_dir, cache_name)
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
        time.sleep(self.delay)
        resp = requests.get(url, timeout=60, headers={"User-Agent": self.user_agent})
        resp.raise_for_status()
        with open(path, "wb") as f:
            f.write(resp.content)
        return resp.content

    def fetch_work(self, meta: WorkMeta) -> Work:
        assert meta.url, "WorkMeta.url is empty"
        html = _decode(self._get(meta.url, cache_name=f"work_{meta.source_id}.html"))
        parser = _BodyTextExtractor()
        parser.feed(html)
        title_ja = ("".join(parser.title).strip()) or meta.title_ja or meta.source_id
        text = "".join(parser.parts)
        # Paragraphs: split on blank lines (produced by block tags / <br><br>).
        raw_paras: List[str] = []
        cur: List[str] = []
        for line in text.split("\n"):
            line = line.strip()
            if line:
                cur.append(line)
            elif cur:
                raw_paras.append(" ".join(cur))
                cur = []
        if cur:
            raw_paras.append(" ".join(cur))
        chap = build_chapter(title_ja, raw_paras)
        chapters = [chap] if chap.sentence_count else []
        # Backfill the discovered title so downstream (state/output) shows it.
        if not meta.title_ja:
            meta.title_ja = title_ja
        return Work(meta=meta, chapters=chapters)
