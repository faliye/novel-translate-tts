"""QwQ chain-of-thought translator (JA→ZH), backed by local ollama.

QwQ is a reasoning model whose output looks like ``<think>…reasoning…</think> final answer``. We:
1. First let it "think before producing" — the chain of thought lives here;
2. Strip the <think> block and take the final JSON answer {translation, confidence, notes};
3. The glossary (unified renderings of personal names / proper nouns) spans the whole book and is injected into every sentence's prompt to guarantee consistency.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import requests

from config import CONFIG

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON_OBJ = re.compile(r"\{.*\}", re.DOTALL)
# CJK characters (kanji / kana / full-width symbols). Used to remove whitespace that a collapsed
# line break left between two CJK characters.
_CJK = "　-〿぀-ヿ㐀-䶿一-鿿豈-﫿＀-￯"
_SPACE_BETWEEN_CJK = re.compile(rf"(?<=[{_CJK}]) +(?=[{_CJK}])")
# Clause boundary (split right after it): sentence-final punctuation + ideographic/Chinese comma
# + semicolon + closing quote/bracket. Used to segment overly long sentences.
_CLAUSE_BOUNDARY = re.compile(r"(?<=[。！？、，,；;」』）)])")


def _split_long(text: str, max_chars: int) -> List[str]:
    """Greedily split overly long input at clause boundaries into chunks of ≤max_chars chars
    (a single clause that is still too long is hard-cut).
    When ≤ the limit, or the limit is <=0, return as-is (single element); used to segment for
    chunk-by-chunk translation."""
    text = text or ""
    if max_chars <= 0 or len(text) <= max_chars:
        return [text] if text else []
    chunks: List[str] = []
    cur = ""
    for c in _CLAUSE_BOUNDARY.split(text):
        if not c:
            continue
        while len(c) > max_chars:                 # single clause still too long → hard cut
            if cur:
                chunks.append(cur); cur = ""
            chunks.append(c[:max_chars]); c = c[max_chars:]
        if cur and len(cur) + len(c) > max_chars:
            chunks.append(cur); cur = c
        else:
            cur += c
    if cur:
        chunks.append(cur)
    return chunks


# ---- Post-translation quality checks (deterministic, zero model cost): defective → translate_voted forces a re-translation ----
_KANA = re.compile(r"[ぁ-ゖァ-ヺ]")                  # hiragana/katakana letters (excluding long-vowel/middle-dot marks)
_EN_JP_RESIDUE = re.compile(r"[ぁ-ゖァ-ヺ㐀-鿿]")    # kana/kanji in an English translation = untranslated residue
# A high-frequency, common subset of Traditional-only characters (those with a distinct Simplified form) —
# they should not appear in a Simplified translation (a hit means Traditional). Not exhaustive,
# just a deterministic quick filter; any Traditional that slips through is caught by the model's review (verify_translation checks for "Traditional characters").
_TRAD_CHARS = set(
    "們國對應這來會說沒愛學實發當從後個麼樣東車馬鳥魚門問間聞陽過達遠邊進運連遊導黨亂"
    "體戀灣舊歲屬聯話畫圖團專轉壞號電腦時關開氣兒點熱動務勝聲歡樂裡裏萬與舉處頭歸盡韓"
    "臺險陳爾覺懷樓據變遞釋圓嚴聽響爺溫為惡殘經決購買賣費資貴質趙軟較輛輸認語讀請課調"
    "談謝議護譯讓紅細給結網練組終約級羅願順須項額顏類顯飛飯飲館駐駛驗驚騎鮮龍龜齊齒繼"
    "續豐興糧礎準斷觸譽鬥鬧麗黃齡膚臟興艱艷蘇藥蘭蟲衆襪覽訪診評誤課誰諸謀講謠謹證譙"
)


def _zh_defects(zh: str) -> List[str]:
    """Deterministic defects of a Simplified-Chinese translation: empty / kana residue / Traditional characters / runaway output (same char repeated wildly). Returns a list of defect names (empty = clean)."""
    zh = zh or ""
    if not zh.strip():
        return ["空译文"]
    out: List[str] = []
    if _KANA.search(zh):
        out.append("假名残留")
    if any(c in _TRAD_CHARS for c in zh):
        out.append("繁体字")
    if re.search(r"(.)\1{14,}", zh):       # the same character ≥15 times in a row → runaway/repeat loop
        out.append("乱发")
    return out


def _en_has_jp_residue(en: str) -> bool:
    """Kana or kanji appearing in an English translation → not fully translated, Japanese residue remains."""
    return bool(_EN_JP_RESIDUE.search(en or ""))


_SYS_TRANSLATE = (
    "あなたは日本語→中国語の文芸翻訳者です。"
    "訳文は必ず【中国大陆の簡体字】で書くこと。繁体字や台湾用語を禁止（例：驚訝→惊讶、聖誕老公公→圣诞老人）。"
    "日本語の漢字・単語をそのまま残さず、必ず中国語に訳しきること。"
    "原文の語気・人称・時代感を保ち、原作者の文体・リズム・修辞・雰囲気に寄り添い、原作の風格を再現すること。"
    "固有名詞は与えられた用語集に厳密に従ってください。"
    "【前文】は文脈把握のための参考にすぎず、絶対に訳出しないこと。必ず【翻訳対象】の一文だけを訳す。"
    "訳文に改行・段落区切りを入れず、1行の連続したテキストとして出力すること。"
    "【厳守】translation フィールドには訳文本体のみを入れること。"
    "「译文：」「翻译：」「注：」「説明：」等の接頭辞、【】（）で囲む注釈・補足、"
    "メタ的なコメントや原文の引用を一切付けないこと（解説が必要なら notes フィールドにのみ書く）。"
    "さらにこの文の朗読に適した感情を emotion（neutral/happy/sad/angry/fear/disgust/surprise から1つ）、"
    "話者の性別を gender（台詞なら male か female、地の文・ナレーションは narration）で判定すること。"
    "【登場人物】表が与えられ、話者がその表にいれば、必ず表の性別に従うこと。"
    "まず<think>で文法・多義・語気・文体・感情・話者を分析し、その後に**JSONのみ**を出力："
    '{"translation":"简体中文译文","confidence":0.0〜1.0,"notes":"注记","emotion":"neutral","gender":"narration"}'
)


class QwenCotTranslator:
    def __init__(self, model: Optional[str] = None):
        self.model = model or CONFIG.ollama_model
        self.base = CONFIG.ollama_base
        self.timeout = CONFIG.ollama_timeout

    def _chat(self, system: str, user: str) -> str:
        resp = requests.post(
            f"{self.base}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"temperature": 0.3, "num_ctx": CONFIG.ollama_num_ctx},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    @staticmethod
    def _strip_think(text: str) -> str:
        return _THINK.sub("", text).strip()

    @staticmethod
    def _clean_text(text: str) -> str:
        """Remove paragraph control characters: collapse line breaks / tabs / runs of whitespace into a single space, and trim both ends.

        The translation (ZH/EN) is assumed to be treated as one continuous single-paragraph text, so we must not carry over paragraph controls such as \\n.
        """
        if not text:
            return text
        collapsed = re.sub(r"\s+", " ", text).strip()
        # Whitespace wedged between two CJK characters is inherently unnecessary (a byproduct of collapsing line breaks). Whitespace on the Latin side is preserved.
        return _SPACE_BETWEEN_CJK.sub("", collapsed)

    @classmethod
    def _parse_json(cls, text: str) -> dict:
        cleaned = cls._strip_think(text)
        m = _JSON_OBJ.search(cleaned)
        if not m:
            return {"translation": cleaned, "confidence": 0.0, "notes": "未能解析JSON"}
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return {"translation": cleaned, "confidence": 0.0, "notes": "JSON解析失败"}

    # ---------- Glossary ----------
    def build_glossary(self, sample_sentences: List[str]) -> Dict[str, str]:
        """Read through the sample and extract personal names / place names / proper nouns and their unified Chinese renderings."""
        joined = "\n".join(sample_sentences[:80])
        system = (
            "あなたは翻訳用語集の作成者です。以下の日本語から、人名・地名・固有名詞を抽出し、"
            '統一した中国語訳を与えてください。<think>で検討後、**JSONのみ**出力：'
            '{"用語1":"译名1","用語2":"译名2"}'
        )
        raw = self._chat(system, joined)
        data = self._parse_json(raw)
        # build_glossary expects a flat {ja:zh}; if the model stuffs it into the translation field, degrade to an empty table
        return {k: v for k, v in data.items() if isinstance(v, str) and k not in ("translation", "confidence", "notes")}

    # ---------- Character roster ----------
    def extract_characters(self, sentences: List[str]) -> Dict[str, str]:
        """From a span of continuous body text, extract the "characters" and infer gender; return a flat {character name (Japanese): gender}.
        gender ∈ male/female/unknown (judged from role language / honorifics / context; if unclear, unknown, decided later by cross-chunk voting)."""
        joined = "\n".join(sentences)
        if not joined.strip():
            return {}
        system = (
            "あなたは小説本文から登場人物を抽出する係です。以下の日本語本文に、"
            "【話者または人物として登場する人名】を抽出し、それぞれの性別を判定してください。"
            "地名・物・概念・一般名詞は除外。性別は台詞の口調（俺/僕/わ/かしら 等の役割語）・"
            "敬称・文脈から male / female、判断できなければ unknown とする。"
            "<think>で検討後、**JSONのみ**出力（人名をキー、性別を値の平らな辞書）："
            '{"人名1":"male","人名2":"female","人名3":"unknown"}'
        )
        data = self._parse_json(self._chat(system, joined))
        return {k: v for k, v in data.items()
                if isinstance(v, str) and v in ("male", "female", "unknown")
                and k not in ("translation", "confidence", "notes")}

    def roster_from_wiki(self, wiki_text: str) -> Dict[str, str]:
        """From the text of a wiki "Characters" section, extract {character name (Japanese): gender} (same format as extract_characters)."""
        if not (wiki_text or "").strip():
            return {}
        system = (
            "次はある小説の Wikipedia「登場人物」節の抜粋です。各登場人物の【日本語の人名】と"
            "性別（male/female、説明から判断できなければ unknown）を抽出してください。"
            "<think>で検討後、**JSONのみ**：{\"人名\":\"male\", ...}"
        )
        data = self._parse_json(self._chat(system, wiki_text[:4000]))
        return {k: v for k, v in data.items()
                if isinstance(v, str) and v in ("male", "female", "unknown")
                and k not in ("translation", "confidence", "notes")}

    def consolidate_roster(self, tally: Dict[str, dict], max_chars: int = 40) -> Dict[str, Dict[str, str]]:
        """Synthesize the candidates from "whole-book per-chunk voting + web prior" into a final roster.
        tally: {name: {"male":int,"female":int,"unknown":int,"web":"male"/"female"/None}}.
        Returns {name: {"gender":"male/female","zh":"Simplified-Chinese name"}}: merges aliases/honorifics, drops non-characters, fixes gender."""
        if not tally:
            return {}
        lines = []
        for name, t in tally.items():
            web = t.get("web") or "-"
            lines.append(f'{name}: 票 male={t.get("male", 0)} female={t.get("female", 0)} '
                         f'unknown={t.get("unknown", 0)} / web={web}')
        listing = "\n".join(lines)
        system = (
            "あなたは小説の登場人物名簿の編集者です。各人物に、本文を分割抽出した性別の票数"
            "（male/female/unknown）と Wikipedia 由来の性別(web)が与えられます。総合して最終名簿を作る。"
            "規則：①同一人物の別名・敬称違い（里子／お里／奥さん 等）は一人に統合し票を合算。"
            "②人物でないもの（地名・概念）は除外。③本文の票(male/female)を主とし、web は同名の裏付け／"
            "拮抗時の決め手。本文に male も female も 0（=本文に実在しない）名は採用しない。"
            "④性別は多数決、なお不明なら役割・文脈で male/female に決め、unknown は残さない。"
            f"⑤主要人物を最大 {max_chars} 名。⑥各人名に簡体中文の訳名を付ける。"
            "<think>で検討後、**JSONのみ**："
            '{"日本語名":{"gender":"male","zh":"中文名"}, ...}'
        )
        data = self._parse_json(self._chat(system, listing))
        out: Dict[str, Dict[str, str]] = {}
        for k, v in data.items():
            if isinstance(v, dict) and v.get("gender") in ("male", "female") \
                    and k not in ("translation", "confidence", "notes"):
                out[k] = {"gender": v["gender"], "zh": str(v.get("zh", ""))}
        return out

    def merge_aliases(self, roster: Dict[str, dict]) -> Dict[str, Dict]:
        """Second-pass dedup (a dedicated focused task, more reliable than doing it all at once in consolidate): merge the different writings of the same character
        (honorific 姉/姉さん, nickname, role name ディオニス＝王, spelling variants かおる子＝かほる) into a single entry.
        In: {name:{gender,zh}}; out: {representative name:{gender,zh,aliases:[alias...]}}. On failure/empty, return the original table with empty aliases added."""
        def _passthru():
            return {k: {"gender": v.get("gender"), "zh": v.get("zh", ""),
                        "aliases": list(v.get("aliases", []))} for k, v in roster.items()}
        if len(roster) <= 1:
            return _passthru()
        listing = "\n".join(f'{n}（{v.get("gender")}/{v.get("zh", "")}）' for n, v in roster.items())
        system = (
            "次は同一小説の登場人物リスト（名前・性別・中国語訳）です。この中で【同一人物】を"
            "指す項目を一つに統合してください。判断材料：敬称違い（姉／姉さん）、愛称・通称、"
            "役割名と本名（ディオニス＝王、ジョバンニの母＝お母さん）、表記揺れ（かおる子＝かほる）。"
            "代表名は最も情報量の多い本名を選び、残りを aliases に列挙する。"
            "【重要】別人を1人にまとめる誤りは、まとめ漏れより有害。確信が持てない統合は行わず、"
            "別エントリのまま残すこと（例：同じ『博士』でも別人なら統合しない）。"
            "統合した名前は必ず代表項目の aliases に入れ、独立項目としては残さないこと。"
            "性別・中国語訳は統合先の代表値を採用。"
            "<think>で検討後、**JSONのみ**："
            '{"代表名":{"gender":"male","zh":"中文名","aliases":["別名1","別名2"]}, ...}'
        )
        data = self._parse_json(self._chat(system, listing))
        out: Dict[str, Dict] = {}
        for k, v in data.items():
            if isinstance(v, dict) and v.get("gender") in ("male", "female") \
                    and k not in ("translation", "confidence", "notes"):
                al = v.get("aliases") or []
                out[k] = {"gender": v["gender"], "zh": str(v.get("zh", "")),
                          "aliases": [str(a) for a in al if isinstance(a, str)]}
        if not out:
            return _passthru()  # model produced no valid result → fall back to the original table (lose no characters)
        # Deterministic cleanup: a name listed as an alias must no longer exist as a standalone top-level entry (fixes the model "listing an alias but keeping the original entry")
        aliased = {a for v in out.values() for a in v["aliases"]}
        deduped = {k: v for k, v in out.items() if k not in aliased}
        return deduped or out

    # ---------- Sentence-by-sentence translation ----------
    def translate_sentence(self, text_ja: str, context: Optional[List[str]] = None,
                           glossary: Optional[Dict[str, str]] = None,
                           roster: Optional[Dict[str, dict]] = None) -> dict:
        """Entry point for sentence-by-sentence translation. Input of ≤TRANSLATE_MAX_CHARS chars uses a single call;
        if too long, split at clause boundaries into chunks, use the already-translated chunk's Japanese original as context for the later chunks, translate chunk by chunk, then concatenate zh (keeps each single input bounded, leaving headroom for think/VRAM)."""
        chunks = _split_long(text_ja, CONFIG.translate_max_chars)
        if len(chunks) <= 1:
            return self._translate_call(text_ja, context, glossary, roster)
        n = CONFIG.translate_context_window
        ctx = list(context or [])
        outs = []
        for c in chunks:
            outs.append(self._translate_call(c, ctx[-n:], glossary, roster))
            ctx.append(c)
        return {
            "translation": self._clean_text(" ".join(o.get("translation", "") for o in outs)),
            "confidence": min((o.get("confidence", 0.0) for o in outs), default=0.0),
            "emotion": outs[0].get("emotion", "neutral"),
            "gender": outs[0].get("gender", "narration"),
            "notes": f"超长句({len(text_ja)}字)分{len(chunks)}段翻译",
        }

    def _translate_call(self, text_ja: str, context: Optional[List[str]] = None,
                        glossary: Optional[Dict[str, str]] = None,
                        roster: Optional[Dict[str, dict]] = None) -> dict:
        parts = []
        if glossary:
            gl = "、".join(f"{k}→{v}" for k, v in list(glossary.items())[:50])
            parts.append(f"【用語集】{gl}")
        if roster:
            items: List[str] = []
            for k, v in list(roster.items())[:40]:
                g = "男" if (v or {}).get("gender") == "male" else "女"
                items.append(f"{k}={g}")
                for a in ((v or {}).get("aliases") or [])[:6]:  # tag aliases with gender too, so the model recognizes the character even when an alias appears
                    items.append(f"{a}={g}")
            parts.append(f"【登場人物（話者の性別判定用）】{'、'.join(items)}")
        if context:
            parts.append("【前文（参考のみ・訳出禁止）】" + " ".join(context))
        parts.append("【翻訳対象（この一文だけを訳す）】" + text_ja)
        result = self._parse_json(self._chat(_SYS_TRANSLATE, "\n".join(parts)))
        result.setdefault("translation", "")
        result.setdefault("confidence", 0.0)
        result.setdefault("emotion", "neutral")
        result.setdefault("gender", "narration")
        result["translation"] = self._clean_text(result.get("translation", ""))
        return result

    # ---------- Review + low-confidence voting (requirement B) ----------
    def verify_translation(self, text_ja: str, text_zh: str,
                           context: Optional[List[str]] = None,
                           glossary: Optional[Dict[str, str]] = None) -> dict:
        """Review the translation: collate against the original, check for mistranslation/omission/Traditional characters/Japanese residue/tone deviation, return {confidence, issues}."""
        system = (
            "あなたは日中翻訳の校閲者です。原文と訳文を照合し、誤訳・訳抜け・"
            "繁体字や日本語の残留・語気のズレがないか厳しく評価してください。"
            "<think>で検討後、**JSONのみ**出力："
            '{"confidence":0.0〜1.0,"issues":"問題点（なければ空）"}'
        )
        parts: List[str] = []
        if context:
            parts.append("【前文】" + " ".join(context))
        parts.append("【原文】" + text_ja)
        parts.append("【訳文】" + text_zh)
        data = self._parse_json(self._chat(system, "\n".join(parts)))
        return {"confidence": data.get("confidence", 0.0), "issues": data.get("issues", "")}

    def finalize_vote(self, text_ja: str, candidates: List[str],
                      context: Optional[List[str]] = None) -> dict:
        """Given multiple candidate translations, have the model synthesize the final Simplified-Chinese version (voted finalization)."""
        system = (
            "あなたは日本語→中国語文芸翻訳の編集長です。同一原文への複数の中国語訳候補を"
            "比較し、最も正確で原作の風格に合う【簡体字】の最終訳を一つにまとめてください。"
            "誤訳・繁体字・日本語残留を排除。<think>で検討後、**JSONのみ**出力："
            '{"translation":"最终简体中文译文","confidence":0.0〜1.0}'
        )
        parts: List[str] = []
        if context:
            parts.append("【前文】" + " ".join(context))
        parts.append("【原文】" + text_ja)
        for i, c in enumerate(candidates, 1):
            parts.append(f"【候选{i}】{c}")
        data = self._parse_json(self._chat(system, "\n".join(parts)))
        if "translation" in data:
            data["translation"] = self._clean_text(data["translation"])
        return data

    def translate_voted(self, text_ja: str, context: Optional[List[str]] = None,
                        glossary: Optional[Dict[str, str]] = None,
                        roster: Optional[Dict[str, dict]] = None) -> dict:
        """Translate once → quality-check/review; if defective (kana residue/Traditional/empty/runaway) or both the translation and review are low-confidence, gather VOTE_N
        candidates — prefer the highest confidence among the defect-free ones, otherwise have the model synthesize a final version (with one more fallback check).
        roster = character roster, injected so gender determination defers to the roster (see translate_sentence)."""
        low = CONFIG.translate_low_conf
        gate = CONFIG.translate_quality_gate
        r1 = self.translate_sentence(text_ja, context=context, glossary=glossary, roster=roster)
        c1 = r1.get("confidence", 0.0)
        d1 = _zh_defects(r1.get("translation", "")) if gate else []
        # defect-free and the first translation is high-confidence → skip the review and accept directly (saves one inference; does not change accuracy)
        if not d1 and c1 >= CONFIG.translate_skip_verify_conf:
            return r1
        # defect-free → review; if either the translation or the review is not low, accept the first translation (with the review comments attached)
        if not d1:
            v = self.verify_translation(text_ja, r1.get("translation", ""), context, glossary)
            c2 = v.get("confidence", 0.0)
            if c1 >= low or c2 >= low:
                if v.get("issues"):
                    r1["notes"] = (str(r1.get("notes", "")) + " | 校阅:" + str(v["issues"])).strip(" |")
                return r1
        # at this point: defective, or both translation + review are low → re-translate to gather VOTE_N candidates (including the first translation)
        cands = [r1]
        for _ in range(max(0, CONFIG.translate_vote_n - 1)):
            cands.append(self.translate_sentence(text_ja, context=context, glossary=glossary, roster=roster))
        reason = "质检重译" if d1 else "低置信投票"
        # prefer: if a defect-free candidate exists → take the highest-confidence one among them (saves one finalize_vote)
        clean = [c for c in cands if not _zh_defects(c.get("translation", ""))] if gate else cands
        if clean:
            best = dict(max(clean, key=lambda c: c.get("confidence", 0.0)))
            best["notes"] = (str(best.get("notes", "")) + f" | {reason}（{len(cands)}候选取净）").strip(" |")
            return best
        # all candidates are defective → synthesize a final version, then do one more fallback check: if still defective, lower the confidence and flag it as doubtful in notes
        fin = self.finalize_vote(text_ja, [c.get("translation", "") for c in cands], context)
        dfin = _zh_defects(fin.get("translation", "")) if gate else []
        conf = fin.get("confidence", c1)
        return {
            "translation": fin.get("translation", r1.get("translation", "")),
            "confidence": min(conf, 0.5) if dfin else conf,
            "notes": f"{reason}定稿（{len(cands)}候选" + ("，仍疑" + "/".join(dfin) if dfin else "") + "）",
            "emotion": r1.get("emotion", "neutral"),
            "gender": r1.get("gender", "narration"),
        }

    # ---------- Title translation (requirement F) ----------
    def translate_title(self, title_ja: str) -> str:
        """Translate the work/chapter title into Simplified Chinese (titles are short, so output the translation directly, without the emotion/voting path)."""
        t = (title_ja or "").strip()
        if not t:
            return ""
        system = (
            "あなたは日本語→中国語の翻訳者です。作品名・章タイトルを【中国大陆の簡体字】で"
            "自然に訳してください。繁体字・日本語の残留・余計な説明を禁止。"
            "<think>で検討後、訳文のみを出力（JSON不要、引用符不要）。"
        )
        return self._clean_text(self._strip_think(self._chat(system, t)))

    def translate_title_en(self, title_ja: str) -> str:
        """Translate the work/chapter title into English."""
        t = (title_ja or "").strip()
        if not t:
            return ""
        system = (
            "Translate the Japanese work/chapter title into natural English. "
            "Output only the English title (no quotes, no explanation). You may think in <think> first."
        )
        return self._clean_text(self._strip_think(self._chat(system, t)))

    def translate_to_english(self, text_ja: str, context: Optional[List[str]] = None) -> str:
        """Standalone JA→EN translation (parallel to Chinese, translated directly from the Japanese original, requirement A).
        Overly long sentences behave as in translate_sentence: split at clause boundaries into ≤TRANSLATE_MAX_CHARS-char chunks, translate chunk by chunk, then concatenate."""
        t = (text_ja or "").strip()
        if not t:
            return ""
        chunks = _split_long(t, CONFIG.translate_max_chars)
        if len(chunks) <= 1:
            return self._en_with_retry(t, context)
        n = CONFIG.translate_context_window
        ctx = list(context or [])
        outs = []
        for c in chunks:
            outs.append(self._en_with_retry(c, ctx[-n:]))
            ctx.append(c)
        return self._clean_text(" ".join(o for o in outs if o))

    def _en_with_retry(self, text_ja: str, context: Optional[List[str]] = None) -> str:
        """English-translation quality check: if Japanese residue is detected (kana/kanji), re-translate, up to 2 times. With the quality gate off, return in a single pass."""
        out = self._translate_en_call(text_ja, context)
        if not CONFIG.translate_quality_gate:
            return out
        tries = 0
        while _en_has_jp_residue(out) and tries < 2:
            out = self._translate_en_call(text_ja, context)
            tries += 1
        return out

    def _translate_en_call(self, text_ja: str, context: Optional[List[str]] = None) -> str:
        system = (
            "You are a literary Japanese→English translator. Any context given is background for "
            "disambiguation only — DO NOT translate it. Translate ONLY the target sentence into "
            "natural, fluent English, preserving the original tone and the author's style. "
            "Think in <think> first, then output ONLY the English translation of the target sentence "
            "as a single line (no JSON, no quotes, no line breaks). "
            "Do NOT add any prefix or label (e.g. 'Translation:', 'Note:'), bracketed annotations, "
            "or meta commentary — output the translation text only."
        )
        parts: List[str] = []
        if context:
            parts.append("[Context — for reference only, do NOT translate]\n" + " ".join(context))
        parts.append("[Target sentence — translate this only]\n" + text_ja)
        return self._clean_text(self._strip_think(self._chat(system, "\n".join(parts))))

    # ---------- Synopsis (book description) ----------
    def generate_description(self, title_ja: str, author: Optional[str],
                             sample_sentences: List[str]) -> str:
        """Generate a 2~3-sentence Chinese synopsis from the work's body text (used for Book.description)."""
        system = (
            "你是中文图书编辑。阅读下面的日文作品片段，用【简体中文】写 2~3 句简介（网站书籍介绍用）。"
            "硬性要求：① 必须用简体中文，严禁输出任何日文——作者名、人名、专有名词都要译成中文"
            "（如 アーヴィングワシントン→华盛顿·欧文）；② 只给简介正文，不要解释、不要 JSON、不要日文原文。"
            "可在 <think> 内思考，思考后仅输出中文简介。"
        )
        user = (f"作品名（日文原题）：{title_ja}\n作者：{author or '未知'}\n日文片段：\n"
                + "\n".join(sample_sentences[:40]))
        return self._strip_think(self._chat(system, user)).strip()

    def same_work(self, title: str, author: Optional[str], desc_a: str, desc_b: str) -> bool:
        """For two books with the same title and same author, decide whether they are the same work based on the synopsis: same piece (differing only in edition/translation) → True;
        clearly different stories → False. If a synopsis is missing or cannot be parsed → conservatively return True (treat as a duplicate, do not ingest twice)."""
        a, b = (desc_a or "").strip(), (desc_b or "").strip()
        if not a or not b:
            return True  # no synopsis to compare → conservatively treat as duplicate
        system = (
            "同じ題名・同じ著者の二つの作品の【あらすじ】が与えられます。両者が【同一の作品】"
            "（同じ物語。版や訳の違いだけなら同一作品とみなす）か、別の作品かを判定してください。"
            "<think>で検討後、**JSONのみ**：{\"same\": true}（同一作品）/ {\"same\": false}（別作品）"
        )
        user = f"題名：{title}\n著者：{author or '不明'}\n【あらすじA】{a}\n【あらすじB】{b}"
        val = self._parse_json(self._chat(system, user)).get("same")
        return val if isinstance(val, bool) else True

    def unload(self) -> None:
        """Unload the ollama model to free VRAM (called during the TTS stage to avoid competing with the TTS engine for VRAM, which would OOM on long sentences)."""
        import time
        try:
            requests.post(f"{self.base}/api/generate",
                          json={"model": self.model, "keep_alive": 0}, timeout=30)
            time.sleep(5)  # wait for ollama to actually release the VRAM
        except requests.RequestException:
            pass

    def ping(self) -> bool:
        """Connectivity self-test: one minimal translation."""
        r = self.translate_sentence("こんにちは。")
        return bool(r.get("translation"))
