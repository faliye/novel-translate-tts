"""Source adapter abstraction. Adding a new source only requires implementing
this interface (see sources/web.py for the generic web-page adapter)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Protocol

from segment.japanese import Chapter


@dataclass
class WorkMeta:
    """Metadata for one work (identifies it and names its output/state folder)."""
    source: str                      # source id, e.g. "web"
    source_id: str                   # stable id within the source (e.g. a URL hash)
    title_ja: str
    author_name: Optional[str] = None
    url: Optional[str] = None
    description: Optional[str] = None

    @property
    def key(self) -> str:
        """Stable key for resume/state: source + source_id."""
        return f"{self.source}:{self.source_id}"


@dataclass
class Work:
    meta: WorkMeta
    chapters: List[Chapter] = field(default_factory=list)


class SourceAdapter(Protocol):
    name: str

    def fetch_work(self, meta: WorkMeta) -> Work:
        """Download and structure a work into chapters -> paragraphs -> sentences."""
        ...
