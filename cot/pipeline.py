"""Main orchestration: process one work as a chain of steps, with resume.

    fetch -> describe -> glossary -> roster -> translate -> write (+ TTS)

Progress is persisted to state/<source>_<safe_title>_<source_id>.json (translated
sentences, glossary, roster); a failed run resumes from there. The source_id is
the stable key for resume matching — the title is only for readability, so a
changed title still resumes.
"""
from __future__ import annotations

import glob
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

from config import CONFIG
from sources.base import SourceAdapter, Work, WorkMeta
from sources.wikipedia import fetch_character_section
from translate.qwen_cot import QwenCotTranslator

STATE_DIR = "state"


def _safe_title(title_ja: Optional[str]) -> str:
    """Title -> filename-safe fragment: strip path separators/control chars/space,
    truncate to 30 chars. Readability only; not used for matching."""
    t = re.sub(r'[\\/:*?"<>|\x00-\x1f\s]+', "", title_ja or "")
    return t[:30] or "untitled"


def _state_path(meta: WorkMeta) -> str:
    """Canonical state path: state/{source}_{safe_title}_{source_id}.json
    (source_id is the stable key; the title is only for readability)."""
    return os.path.join(STATE_DIR, f"{meta.source}_{_safe_title(meta.title_ja)}_{meta.source_id}.json")


def _existing_state_path(meta: WorkMeta) -> Optional[str]:
    """Find an existing state file by (source, source_id) — the title is not part of
    the match (a changed title still resumes). None if not found."""
    canonical = _state_path(meta)
    if os.path.exists(canonical):
        return canonical
    suffix = f"_{meta.source_id}.json"
    for p in sorted(glob.glob(os.path.join(STATE_DIR, f"{meta.source}_*{suffix}"))):
        if p.endswith(suffix):
            return p
    return None


def _load_state(meta: WorkMeta) -> dict:
    p = _existing_state_path(meta)
    if p:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {"meta": meta.__dict__, "translations": {}}


def _save_state(meta: WorkMeta, state: dict) -> None:
    os.makedirs(STATE_DIR, exist_ok=True)
    canonical = _state_path(meta)
    old = _existing_state_path(meta)
    if old and os.path.abspath(old) != os.path.abspath(canonical):
        try:           # title changed -> migrate to the canonical name, keep progress
            os.replace(old, canonical)
        except OSError:
            pass
    with open(canonical, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _cn_num(n: int) -> str:
    """Integer -> CJK numeral (for unnamed chapter numbers, up to 99)."""
    cn = "零一二三四五六七八九"
    if n < 10:
        return cn[n]
    if n < 20:
        return "十" + (cn[n - 10] if n > 10 else "")
    if n < 100:
        return cn[n // 10] + "十" + (cn[n % 10] if n % 10 else "")
    return str(n)


class Pipeline:
    def __init__(self, source: SourceAdapter, translator: Optional[QwenCotTranslator] = None):
        self.source = source
        self.translator = translator or QwenCotTranslator()
        self.tts_enabled = CONFIG.tts_provider != "stub"
        self.tts_mode = CONFIG.tts_mode      # inline | queue
        self._tts = None                     # inline provider (lazy)
        self.queue = None                    # queue handle (lazy)

    def _get_queue(self):
        if self.queue is None:
            from tts.queue import TtsQueue
            self.queue = TtsQueue()
            self.queue.ensure_group()
        return self.queue

    def _inline_tts(self):
        if self._tts is None:
            from tts.stub import get_tts
            self._tts = get_tts(CONFIG.tts_provider)
        return self._tts

    def _work_dir(self, meta: WorkMeta) -> str:
        return os.path.join(CONFIG.output_dir,
                            f"{meta.source}_{_safe_title(meta.title_ja)}_{meta.source_id}")

    # ---------- roster: speaker gender for TTS voice routing ----------
    def build_roster(self, all_sents: List[str], meta: WorkMeta, state: dict) -> Dict[str, dict]:
        """Build the character roster: a web prior (Japanese Wikipedia "登場人物") plus
        whole-book chunk extraction with cross-chunk voting, consolidated by the LLM.
        Built once and cached in state['roster']; injected into every translation so
        gender detection is accurate and consistent book-wide. All best-effort: a
        failing web/chunk/merge step is non-fatal (worst case: majority vote or empty)."""
        if not CONFIG.roster_enabled:
            return {}
        if state.get("roster"):
            return state["roster"]
        print("[roster] web prior + whole-book chunk extraction + voting…")
        tally: Dict[str, dict] = {}

        def _vote(name: str, g: str) -> None:
            t = tally.setdefault(name, {"male": 0, "female": 0, "unknown": 0, "web": None})
            if g in ("male", "female", "unknown"):
                t[g] += 1

        # 1) web prior: Japanese Wikipedia "登場人物" section -> LLM extracts {name: gender}
        if CONFIG.roster_use_web:
            try:
                sec = fetch_character_section(meta.title_ja, meta.author_name)
                web = self.translator.roster_from_wiki(sec) if sec else {}
                for name, g in web.items():
                    t = tally.setdefault(name, {"male": 0, "female": 0, "unknown": 0, "web": None})
                    t["web"] = g if g in ("male", "female") else None
                print(f"        web {'hit '+str(len(web))+' characters' if web else 'no characters section'}")
            except Exception as e:
                print(f"        [warn] web prior failed: {e}")

        # 2) whole-book chunk extraction; a name seen across chunks gets repeated votes
        cs = max(1, CONFIG.roster_chunk_size)
        chunks = [all_sents[i:i + cs] for i in range(0, len(all_sents), cs)]
        for ci, chunk in enumerate(chunks, 1):
            try:
                for name, g in self.translator.extract_characters(chunk).items():
                    _vote(name, g)
            except Exception as e:
                print(f"        [warn] chunk {ci}/{len(chunks)} extraction failed: {e}")
            if ci % 5 == 0 or ci == len(chunks):
                print(f"        chunk extraction {ci}/{len(chunks)}…")

        # 3) consolidate (fall back to plain majority vote on failure)
        try:
            roster = self.translator.consolidate_roster(tally, max_chars=CONFIG.roster_max_chars)
        except Exception as e:
            print(f"        [warn] consolidation failed, falling back to majority vote: {e}")
            roster = self._roster_majority(tally)
        # 4) second-pass dedup: merge aliases/honorifics/role-names (longer books -> more variants)
        n0 = len(roster)
        try:
            roster = self.translator.merge_aliases(roster)
            print(f"        alias merge {n0} -> {len(roster)} characters")
        except Exception as e:
            print(f"        [warn] alias merge failed, keeping unmerged table: {e}")
            roster = {k: {**v, "aliases": v.get("aliases", [])} for k, v in roster.items()}
        state["roster"] = roster
        _save_state(meta, state)
        preview = ", ".join(f"{k}({v['gender']})" for k, v in list(roster.items())[:12])
        print(f"[roster] final {len(roster)} characters: {preview}")
        return roster

    @staticmethod
    def _roster_majority(tally: Dict[str, dict]) -> Dict[str, dict]:
        """Consolidation fallback: plain majority vote (web counts as 2), dropping
        web-only noise that never appears in the text."""
        out: Dict[str, dict] = {}
        for name, t in tally.items():
            m, f = t.get("male", 0), t.get("female", 0)
            if m == 0 and f == 0:
                continue  # never appears in the text (e.g. wrong wiki page) -> drop
            if t.get("web") == "male":
                m += 2
            elif t.get("web") == "female":
                f += 2
            out[name] = {"gender": "male" if m >= f else "female", "zh": ""}
        return out

    # ---------- translate (glossary + context + resume) ----------
    def translate_work(self, work: Work, state: dict, max_sentences: Optional[int] = None) -> None:
        all_sents = [s for ch in work.chapters for p in ch.paragraphs for s in p]
        glossary = state.get("glossary")
        if not glossary:
            # in pilot mode (max_sentences) the glossary only covers the first N sentences
            sample = all_sents[:max_sentences] if max_sentences else all_sents
            glossary = self.translator.build_glossary(sample)
            state["glossary"] = glossary
            _save_state(work.meta, state)
        # The roster is always built over the WHOLE book (character coverage must be
        # complete); max_sentences only limits how many sentences get translated/written.
        roster = self.build_roster(all_sents, work.meta, state)

        # Per-sentence translation: sentences are independent (context is the preceding
        # n sentences of source text, all known up front), so a thread pool runs them
        # concurrently (concurrency = TRANSLATE_CONCURRENCY; align with the ollama
        # server's OLLAMA_NUM_PARALLEL or the surplus just queues there). Output is
        # identical to the serial version.
        n = CONFIG.translate_context_window
        limit = min(len(all_sents), max_sentences) if max_sentences else len(all_sents)
        todo = [i for i in range(limit) if str(i) not in state["translations"]]
        if not todo:
            _save_state(work.meta, state)
            return

        def _translate_one(i: int):
            ja = all_sents[i]
            ctx = all_sents[max(0, i - n):i]   # preceding n sentences of source text
            res = self.translator.translate_voted(ja, context=ctx, glossary=glossary, roster=roster)
            en = self.translator.translate_to_english(ja, context=ctx)
            return i, {"ja": ja, "zh": res.get("translation", ""), "en": en,
                       "conf": res.get("confidence", 0.0),
                       "emotion": res.get("emotion", "neutral"),
                       "gender": res.get("gender", "narration")}

        workers = max(1, CONFIG.translate_concurrency)
        lock = threading.Lock()
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_translate_one, i): i for i in todo}
            for fut in as_completed(futures):
                try:
                    idx, rec = fut.result()
                except Exception as e:  # one failed sentence doesn't sink the batch (re-tried on resume)
                    print(f"        [warn] sentence {futures[fut]} failed, skipping (resumable): {e}")
                    continue
                with lock:
                    state["translations"][str(idx)] = rec
                    done += 1
                    if done % 20 == 0:
                        _save_state(work.meta, state)
                        print(f"        translated {done}/{len(todo)}…")
        _save_state(work.meta, state)

    # ---------- write outputs (book.json + book.md + per-sentence audio) ----------
    def write_work(self, work: Work, state: dict, max_sentences: Optional[int] = None) -> str:
        meta = work.meta
        work_dir = self._work_dir(meta)
        os.makedirs(work_dir, exist_ok=True)
        if state.get("title_zh") is None:
            state["title_zh"] = self.translator.translate_title(meta.title_ja)
            state["title_en"] = self.translator.translate_title_en(meta.title_ja)
            _save_state(meta, state)
        if self.tts_enabled:
            os.makedirs(os.path.join(work_dir, "audio"), exist_ok=True)
            if self.tts_mode == "queue":
                self._get_queue()

        book: dict = {
            "meta": {
                "source": meta.source, "source_id": meta.source_id, "url": meta.url,
                "title_ja": meta.title_ja, "title_zh": state.get("title_zh"),
                "title_en": state.get("title_en"), "author_name": meta.author_name,
                "description": state.get("description"),
            },
            "chapters": [],
        }
        total = sum(c.sentence_count for c in work.chapters)
        limit = min(total, max_sentences) if max_sentences else total
        flat_idx = 0
        for ci, ch in enumerate(work.chapters, start=1):
            if flat_idx >= limit:
                break
            if (ch.title_ja or "").strip():
                t_ja = ch.title_ja.strip()
                t_zh = self.translator.translate_title(t_ja)
                t_en = self.translator.translate_title_en(t_ja)
            else:
                t_ja = _cn_num(ci)   # unnamed chapter -> CJK numeral
                t_zh, t_en = t_ja, str(ci)
            chap = {"chapter_no": ci, "title_ja": t_ja, "title_zh": t_zh,
                    "title_en": t_en, "paragraphs": []}
            for pi, para in enumerate(ch.paragraphs, start=1):
                if flat_idx >= limit:
                    break
                p_out = {"paragraph_no": pi, "sentences": []}
                for si, ja in enumerate(para, start=1):
                    if flat_idx >= limit:
                        break
                    tr = state["translations"].get(str(flat_idx), {})
                    audio_rel = f"audio/{flat_idx:05d}.wav"
                    audio_abs = os.path.join(work_dir, audio_rel)
                    p_out["sentences"].append({
                        "sentence_no": si, "flat_index": flat_idx, "ja": ja,
                        "zh": tr.get("zh", ""), "en": tr.get("en", ""),
                        "confidence": tr.get("conf", 0.0),
                        "emotion": tr.get("emotion", "neutral"),
                        "gender": tr.get("gender", "narration"),
                        "audio": audio_rel if self.tts_enabled else None,
                    })
                    if self.tts_enabled and not (os.path.exists(audio_abs) and os.path.getsize(audio_abs) > 0):
                        self._synth_or_enqueue(audio_abs, ja, tr.get("gender"), tr.get("emotion"))
                    flat_idx += 1
                if p_out["sentences"]:
                    chap["paragraphs"].append(p_out)
            if chap["paragraphs"]:
                book["chapters"].append(chap)

        self._write_outputs(work_dir, book)
        return work_dir

    @staticmethod
    def _write_outputs(work_dir: str, book: dict) -> None:
        """Write the structured book.json and a human-readable book.md."""
        with open(os.path.join(work_dir, "book.json"), "w", encoding="utf-8") as f:
            json.dump(book, f, ensure_ascii=False, indent=2)
        m = book["meta"]
        lines: List[str] = [f"# {m.get('title_ja') or ''}"]
        sub = " / ".join(x for x in (m.get("title_zh"), m.get("title_en")) if x)
        if sub:
            lines.append(f"_{sub}_")
        if m.get("author_name"):
            lines.append(f"\n**Author:** {m['author_name']}")
        if m.get("url"):
            lines.append(f"**Source:** {m['url']}")
        if m.get("description"):
            lines.append(f"\n{m['description']}")
        for ch in book["chapters"]:
            head = " / ".join(x for x in (ch.get("title_ja"), ch.get("title_zh")) if x)
            lines.append(f"\n## {head}")
            for p in ch["paragraphs"]:
                for s in p["sentences"]:
                    lines.append(f"\n- JA: {s['ja']}")
                    if s.get("zh"):
                        lines.append(f"  - ZH: {s['zh']}")
                    if s.get("en"):
                        lines.append(f"  - EN: {s['en']}")
        with open(os.path.join(work_dir, "book.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    # ---------- per-sentence audio: route voice + synthesize or enqueue ----------
    @staticmethod
    def _voice_params(gender: Optional[str], emotion: Optional[str]) -> dict:
        """Route voice + synthesis params by per-sentence gender/emotion. Dialogue
        (male/female) -> the female/male model + per-sentence emotion->style; narration/
        unknown -> the narration model + a fixed style. Returns
        {model_name, style, style_weight, sdp_ratio}."""
        g = (gender or "").strip()
        if g in ("male", "female"):
            model_name = CONFIG.sbv2_model_male if g == "male" else CONFIG.sbv2_model_female
            s = (emotion or "").strip().capitalize()
            style = s if s in {"Neutral", "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise"} else None
            weight, sdp = CONFIG.sbv2_weight_dialog, CONFIG.sbv2_sdp_dialog
        else:
            model_name = CONFIG.sbv2_model_narration
            style = CONFIG.sbv2_style_narration or None
            weight, sdp = CONFIG.sbv2_weight_narration, CONFIG.sbv2_sdp_narration
        return {"model_name": model_name, "style": style, "style_weight": weight, "sdp_ratio": sdp}

    def _synth_or_enqueue(self, audio_path: str, text_ja: str,
                          gender: Optional[str], emotion: Optional[str]) -> None:
        """Inline mode: synthesize now. Queue mode: enqueue a generic job (text + voice
        + sink) for a worker to synthesize asynchronously."""
        vp = self._voice_params(gender, emotion)
        if self.tts_mode == "queue":
            job = {
                "v": 1, "text": text_ja, "lang": CONFIG.sbv2_language, "voice": vp,
                "sink": {"type": "local_audio", "path": os.path.abspath(audio_path)},
            }
            self._get_queue().enqueue(job)
        else:
            tmp = audio_path + ".part"  # write atomically: only a complete file at the final path
            out = self._inline_tts().synthesize(
                text_ja, tmp, style=vp["style"], model_name=vp["model_name"],
                style_weight=vp["style_weight"], sdp_ratio=vp["sdp_ratio"])
            if out:
                os.replace(out, audio_path)

    # ---------- main entry ----------
    def process(self, meta: WorkMeta, max_sentences: Optional[int] = None) -> dict:
        state = _load_state(meta)
        print(f"[1/fetch] {meta.title_ja or meta.url}")
        work = self.source.fetch_work(meta)
        total = sum(c.sentence_count for c in work.chapters)
        if total == 0:
            print("[warn] no sentences extracted from the page — check the URL / page structure")
        print(f"        chapters={len(work.chapters)} sentences={total}"
              + (f" (pilot limit {max_sentences})" if max_sentences else ""))
        if not state.get("description"):
            print("[desc] generating a description via the LLM…")
            sample = [s for ch in work.chapters for p in ch.paragraphs for s in p]
            state["description"] = self.translator.generate_description(
                meta.title_ja, meta.author_name, sample)
            _save_state(meta, state)
            print("        desc:", (state["description"] or "")[:60], "…")
        print("[2/translate] chain-of-thought translation (glossary/context/roster, resumable)…")
        self.translate_work(work, state, max_sentences=max_sentences)
        tts_note = f" + TTS({self.tts_mode})" if self.tts_enabled else ""
        print(f"[3/write] writing output files{tts_note}…")
        work_dir = self.write_work(work, state, max_sentences=max_sentences)
        if not max_sentences:
            state["completed"] = True
            _save_state(meta, state)
        print("[done]", work_dir)
        return state
