# novel-translate-tts

A fully local pipeline that turns a page of Japanese prose into **bilingual text + per-sentence speech**:

> fetch a URL → clean & segment the Japanese → translate **JA→ZH and JA→EN** with a local LLM (chain-of-thought) → synthesize Japanese audio per sentence with **Style-Bert-VITS2**, routed by speaker emotion/gender → write `book.json` + `book.md` + `audio/*.wav`.

Everything runs on your own machine: text generation via [Ollama](https://ollama.com), speech via a local [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) server. No cloud APIs, no per-call cost.

Read this in Japanese: [README.ja.md](README.ja.md).

## Why it is more than "call an LLM in a loop"

Literary translation breaks on *consistency*, not on single sentences. This pipeline spends its effort there:

- **Chain-of-thought translation.** A reasoning model (e.g. Qwen QwQ) thinks in `<think>` first, then emits structured JSON `{translation, confidence, emotion, gender, notes}`.
- **Glossary + character roster.** Proper nouns get one fixed rendering across the whole book. A character roster is built once (Japanese-Wikipedia "登場人物" prior + whole-book chunk extraction with cross-chunk gender voting + alias/honorific merging) and injected into every sentence so speaker gender is stable.
- **Deterministic quality gate, then model fallback.** Each translation is screened with zero model cost for kana residue, traditional-Chinese characters, empty output, and runaway repetition; only suspect sentences escalate to review and multi-candidate voting. Confident-and-clean sentences skip the extra passes.
- **Emotion/gender-routed TTS.** The per-sentence `emotion`/`gender` from translation drive voice selection: dialogue → a male/female voice with emotion-mapped style; narration → a fixed narration voice.
- **Resumable.** Progress (translations, glossary, roster) is checkpointed per work in `state/`; re-running continues from where it stopped and never re-translates.
- **Inline or queued TTS.** Synthesize in-process by default (no extra services), or scale out with a Redis-Streams queue and a self-healing pool of Style-Bert-VITS2 workers.

## Architecture

```
URL
 │  sources/web.py        fetch HTML, drop scripts/furigana, extract body text
 ▼
raw text
 │  segment/japanese.py   clean ruby/annotations, split into chapters→paragraphs→sentences
 ▼                        (oversized sentences force-split on clause boundaries)
sentences
 │  translate/qwen_cot.py glossary + roster (sources/wikipedia.py web prior)
 │  (Ollama LLM)          per-sentence CoT translate JA→ZH / JA→EN, quality gate + vote
 ▼
translated sentences  (+ emotion, gender)
 │  tts/  (Style-Bert-VITS2)   voice routing → synthesize JA speech per sentence
 ▼                             inline, or via Redis queue + worker pool
out/<work>/
 ├── book.json   structured: meta + chapters/paragraphs/sentences {ja, zh, en, emotion, gender, audio}
 ├── book.md     human-readable
 └── audio/NNNNN.wav
```

## Requirements

- **Python 3.9+** and `requests` (the only hard dependency).
- **[Ollama](https://ollama.com)** running locally with a model pulled. A reasoning model works best:
  ```bash
  ollama pull qwq:32b      # or any instruction model you prefer; set OLLAMA_MODEL
  ```
- **Optional — TTS:** a local [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) install with voice models under `model_assets/`. Only needed when `TTS_PROVIDER=sbv2`.
- **Optional — queue mode:** a Redis server and `pip install redis`. Only needed when `TTS_MODE=queue`.

A 32B reasoning model and a separate TTS GPU are comfortable but not required — use any Ollama model your hardware can run, and leave TTS disabled (`stub`) to get bilingual text only.

## Install

```bash
git clone <your-fork-url> novel-translate-tts
cd novel-translate-tts
pip install -r requirements.txt      # or just: pip install requests
cp .env.example .env                 # then edit to taste
```

## Usage

```bash
# Translate one page → ./out (TTS follows TTS_PROVIDER / TTS_MODE in .env)
python scripts/run.py process --url https://demo.com/some-novel

# Quick sample: only the first 20 sentences
python scripts/run.py process --url https://demo.com/some-novel --max-sentences 20

# Help the roster prior by naming the author
python scripts/run.py process --url https://demo.com/some-novel --author "夏目漱石"

# Many URLs (one per line; lines starting with # ignored)
python scripts/run.py batch --urls-file urls.txt

# Test TTS on a single line
python scripts/run.py tts "こんにちは" --out sample.wav

# Connectivity / environment check (ollama, SBV2, Wikipedia)
python scripts/run.py selftest
```

Output for each work lands in `out/<source>_<title>_<id>/` as `book.json`, `book.md`, and `audio/`.

> `demo.com` is only a placeholder. Point `--url` at any page whose body is Japanese prose. Extraction is heuristic (the whole page is treated as one chapter); for a specific site you may want to adjust the block-tag set in `sources/web.py`.

## TTS: inline vs. queue

| Mode | Set | Needs Redis? | Best for |
|---|---|---|---|
| `inline` (default) | `TTS_MODE=inline` | no | getting audio with zero extra setup |
| `queue` | `TTS_MODE=queue` | yes | parallel synthesis across multiple SBV2 instances |

For queue mode, start the pool (it launches N Style-Bert-VITS2 instances + N workers, each on its own port/cwd, and restarts crashed children):

```bash
TTS_PROVIDER=sbv2 TTS_MODE=queue python scripts/tts_pool.py
# then run `process` / `batch` in another shell; sentences are enqueued and synthesized in parallel.
```

Both modes are idempotent: a sentence whose `.wav` already exists is skipped, so reruns only fill gaps.

## Configuration

Everything is environment-driven; see [.env.example](.env.example) for the full annotated list. The knobs you are most likely to touch:

- `OLLAMA_MODEL` — which Ollama model to translate with.
- `TTS_PROVIDER` (`stub`|`sbv2`) and `TTS_MODE` (`inline`|`queue`).
- `SBV2_MODEL_NARRATION` / `SBV2_MODEL_FEMALE` / `SBV2_MODEL_MALE` — the `model_assets` directory names used for voice routing.
- `SBV2_CUDA_DEVICE` — pin TTS to a separate GPU so it does not contend with the LLM for VRAM.
- `TRANSLATE_CONCURRENCY` — keep it aligned with the Ollama server's `OLLAMA_NUM_PARALLEL`.

## Licensing & responsible use

The source code in this repository is MIT-licensed (see [LICENSE](LICENSE)). The things it talks to are **not** covered by that license and have their own terms you must follow separately:

- **Style-Bert-VITS2** (the local TTS server) is AGPL-3.0. This project only calls its HTTP API; it does not bundle or modify its code.
- **Voice models** you load into SBV2 (e.g. the JVNV corpus) carry their own terms, often CC BY-SA. If you distribute the synthesized audio, follow the attribution / share-alike terms of the voice you used.
- **The LLM** you run via Ollama has its own model license.
- **The text you fetch** may be copyrighted. Only process content you have the right to use — public-domain works or your own texts.

## Acknowledgements

- [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) for high-quality local Japanese TTS with pitch-accent control.
- [Ollama](https://ollama.com) for painless local LLM serving.
