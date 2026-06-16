"""Japanese text cleaning + chapter/paragraph/sentence segmentation.

The cleaning rules match common TTS text-cleaning expectations (strip furigana/ruby
and control chars), ensuring the uploaded "textJa" is suitable both for display and
for future TTS.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

from config import CONFIG

# DemoSite Bunko annotations: ［＃...］ (headers / illustrations / page breaks, etc.), removed entirely
_DemoSite_ANNOTATION = re.compile(r"［＃[^］]*］")
# Ruby (furigana): ｜漢字《かんじ》 or 漢字《かんじ》 -- remove 《...》 and strip the ruby start marker ｜
_RUBY = re.compile(r"《[^》]*》")
_RUBY_MARK = "｜"
# Sentence-ending punctuation (only break a sentence when not inside 「」『』（）)
_SENTENCE_END = "。！？"
_OPEN = "「『（〔【"
_CLOSE = "」』）〕】"
# Forced splitting of oversized sentences: primary break points = sentence-ending punctuation + closing brackets
# (break after them so each segment is a complete sub-clause);
# commas "should not split in principle" and are only a fallback break point when a single sub-clause is still too long;
# a hard cut is used only when neither is available.
_FORCE_BOUNDARY = _SENTENCE_END + _CLOSE
_COMMA_FALLBACK = "、，,；;"


def _break_oversized(atom: str, max_chars: int) -> List[str]:
    """Sub-clause with no sentence-end/closing-bracket boundary and length > max_chars: first fall back to splitting on commas, then hard-cut, ensuring every segment is <= max_chars."""
    pieces: List[str] = []
    buf: List[str] = []
    for ch in atom:
        buf.append(ch)
        if ch in _COMMA_FALLBACK:
            pieces.append("".join(buf))
            buf = []
    if buf:
        pieces.append("".join(buf))
    out: List[str] = []
    cur = ""
    for p in pieces:
        while len(p) > max_chars:           # single comma-piece still too long -> hard cut
            if cur:
                out.append(cur)
                cur = ""
            out.append(p[:max_chars])
            p = p[max_chars:]
        if cur and len(cur) + len(p) > max_chars:
            out.append(cur)
            cur = p
        else:
            cur += p
    if cur:
        out.append(cur)
    return out


def force_split(s: str, max_chars: int) -> List[str]:
    """Cut an oversized sentence into segments each <= max_chars: prefer breaking after [sentence-ending punctuation / closing bracket]
    (every segment is a complete sub-clause; a long monologue inside 「」 is also broken at its internal 。 ); only fall back to commas, then a hard cut, when a single sub-clause is still too long. Sentences within the limit are returned unchanged."""
    if max_chars <= 0 or len(s) <= max_chars:
        return [s]
    # 1) Split into "atoms" at primary break points (each atom ends with a sentence-ending punctuation / closing bracket and is a complete sub-clause)
    atoms: List[str] = []
    buf: List[str] = []
    for ch in s:
        buf.append(ch)
        if ch in _FORCE_BOUNDARY:
            atoms.append("".join(buf))
            buf = []
    if buf:
        atoms.append("".join(buf))
    # 2) Greedily pack forward up to <= max_chars; a single oversized atom -> break it up
    out: List[str] = []
    cur = ""
    for atom in atoms:
        if len(atom) > max_chars:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(_break_oversized(atom, max_chars))
        elif cur and len(cur) + len(atom) > max_chars:
            out.append(cur)
            cur = atom
        else:
            cur += atom
    if cur:
        out.append(cur)
    return [p for p in (x.strip() for x in out) if p]


def clean_text(text: str) -> str:
    """Strip annotations, strip furigana, normalize whitespace."""
    if not text:
        return ""
    text = _DemoSite_ANNOTATION.sub("", text)
    text = _RUBY.sub("", text)
    text = text.replace(_RUBY_MARK, "")
    text = text.replace("　", " ")  # full-width space -> half-width
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def split_sentences(paragraph: str) -> List[str]:
    """Split into sentences at sentence-ending punctuation; punctuation inside brackets/quotes does not break. Keep the sentence-ending punctuation."""
    para = clean_text(paragraph)
    if not para:
        return []
    out: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in para:
        buf.append(ch)
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE and depth > 0:
            depth -= 1
        elif ch in _SENTENCE_END and depth == 0:
            s = "".join(buf).strip()
            if s:
                out.append(s)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    # Force oversized sentences (including long monologues inside 「」) down to <= limit: keeps them suitable for TTS/display; commas are not a primary break point
    capped: List[str] = []
    for s in out:
        capped.extend(force_split(s, CONFIG.segment_max_chars))
    return capped


@dataclass
class Chapter:
    title_ja: str
    paragraphs: List[List[str]] = field(default_factory=list)  # paragraph -> list of sentences

    @property
    def sentence_count(self) -> int:
        return sum(len(p) for p in self.paragraphs)


def build_chapter(title_ja: str, raw_paragraphs: List[str]) -> Chapter:
    """Cut several raw paragraph texts into a paragraph->sentence structure."""
    chap = Chapter(title_ja=clean_text(title_ja) or title_ja)
    for raw in raw_paragraphs:
        sents = split_sentences(raw)
        if sents:
            chap.paragraphs.append(sents)
    return chap
