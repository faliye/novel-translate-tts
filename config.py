"""Central configuration: read from environment variables / a local .env file.
Every module pulls its settings from here so nothing is hard-coded inline.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _load_dotenv_fallback() -> None:
    """Standard-library .env loader (used when python-dotenv is not installed).

    Parses the project-root .env: KEY=VALUE per line, skipping blanks/comments,
    stripping matching surrounding quotes. Existing environment variables are not
    overwritten. Works on a bare Python with no third-party dependency.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                val = val[1:-1]
            os.environ.setdefault(key, val)


try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv not installed: fall back to the std-lib parser
    _load_dotenv_fallback()


def _bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Config:
    # ----- ollama / LLM translation -----
    ollama_base: str = os.getenv("OLLAMA_BASE", "http://localhost:11434").rstrip("/")
    # Any instruction-following model served by Ollama. A reasoning model with a
    # native <think> phase (e.g. Qwen QwQ) suits the chain-of-thought prompts best.
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwq:32b")
    ollama_timeout: int = int(os.getenv("OLLAMA_TIMEOUT", "300"))
    # Context window (tokens). The 4096 default truncates long <think> traces on
    # reasoning models; raise it (e.g. 16384) when the model has spare VRAM
    # (architecture max is 131072; 16384 is ~4G KV, plenty for one sentence).
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "4096"))

    # ----- source (generic web page) -----
    # The input is a URL given on the command line. source_base is only an example
    # base used in help text; there is no built-in site catalog.
    source_base: str = os.getenv("SOURCE_BASE", "https://demo.com").rstrip("/")
    source_cache_dir: str = os.getenv("SOURCE_CACHE_DIR", "./.cache/source")
    source_request_delay: float = float(os.getenv("SOURCE_REQUEST_DELAY", "1.0"))
    source_user_agent: str = os.getenv("SOURCE_USER_AGENT", "novel-translate-tts/0.1")

    # ----- output -----
    # Where book.json / book.md / audio/*.wav are written, one folder per work.
    output_dir: str = os.getenv("OUTPUT_DIR", "./out")

    # ----- tts -----
    tts_provider: str = os.getenv("TTS_PROVIDER", "stub")  # stub | sbv2
    # inline = synthesize in-process (no Redis); queue = Redis Streams + worker pool.
    tts_mode: str = os.getenv("TTS_MODE", "inline")  # inline | queue
    # Style-Bert-VITS2 (local FastAPI server: GET /voice on server_fastapi.py)
    sbv2_api_base: str = os.getenv("SBV2_API_BASE", "http://localhost:5000").rstrip("/")
    sbv2_model_id: int = int(os.getenv("SBV2_MODEL_ID", "0"))
    sbv2_speaker_id: int = int(os.getenv("SBV2_SPEAKER_ID", "0"))
    sbv2_style: str = os.getenv("SBV2_STYLE", "Neutral")  # default style (unlabeled sentences)
    sbv2_style_weight: float = float(os.getenv("SBV2_STYLE_WEIGHT", "2.0"))  # default strength (synthesize fallback)
    sbv2_sdp_ratio: float = float(os.getenv("SBV2_SDP_RATIO", "0.2"))        # default intonation (synthesize fallback)
    sbv2_length: float = float(os.getenv("SBV2_LENGTH", "1.1"))  # reading speed: >1 slower, <1 faster
    sbv2_language: str = os.getenv("SBV2_LANGUAGE", "JP")
    # === Voice routing: speaker role -> voice model + synthesis params (pipeline
    #     routes per-sentence by gender; values are model_assets directory names). ===
    # Narration: a fixed voice + fixed style (not emotion-driven). Tune to a model
    # you actually have under model_assets.
    sbv2_model_narration: str = os.getenv("SBV2_MODEL_NARRATION", "koharune-ami")
    sbv2_style_narration: str = os.getenv("SBV2_STYLE_NARRATION", "Neutral")
    sbv2_weight_narration: float = float(os.getenv("SBV2_WEIGHT_NARRATION", "3.0"))
    sbv2_sdp_narration: float = float(os.getenv("SBV2_SDP_NARRATION", "0.2"))
    # Dialogue: female / male model; per-sentence emotion picks the style (7 emotions).
    # weight/sdp are toned down to avoid over-acting.
    sbv2_model_female: str = os.getenv("SBV2_MODEL_FEMALE", "jvnv-F2-jp")
    sbv2_model_male: str = os.getenv("SBV2_MODEL_MALE", "jvnv-M2-jp")
    sbv2_weight_dialog: float = float(os.getenv("SBV2_WEIGHT_DIALOG", "2.0"))
    sbv2_sdp_dialog: float = float(os.getenv("SBV2_SDP_DIALOG", "0.15"))
    sbv2_timeout: int = int(os.getenv("SBV2_TIMEOUT", "120"))
    # Autostart: when using sbv2, launch the local server automatically (reuse if
    # already running); no need to start the process by hand.
    sbv2_autostart: bool = _bool("SBV2_AUTOSTART", True)
    sbv2_dir: str = os.path.expanduser(os.getenv("SBV2_DIR", "~/Style-Bert-VITS2"))
    sbv2_python: str = os.getenv("SBV2_PYTHON", "")  # empty = {SBV2_DIR}/.venv/bin/python
    sbv2_autostart_timeout: int = int(os.getenv("SBV2_AUTOSTART_TIMEOUT", "90"))
    # Pin SBV2 to one GPU (sets CUDA_VISIBLE_DEVICES for the server). On a multi-GPU
    # box, give TTS one card and the LLM another so they don't contend for VRAM.
    # Empty = use the default device (cuda:0).
    sbv2_cuda_device: str = os.getenv("SBV2_CUDA_DEVICE", "")

    # ----- pipeline / translation -----
    translate_context_window: int = int(os.getenv("TRANSLATE_CONTEXT_WINDOW", "3"))
    # Force-split sentences longer than this (long quoted monologues included). The
    # primary split points are sentence-final punctuation + closing brackets; commas
    # are only a fallback. SBV2 returns HTTP 500 on very long input, so keep bounded.
    segment_max_chars: int = int(os.getenv("SEGMENT_MAX_CHARS", "380"))
    # Quality: if both the translation and the review score below this, vote.
    translate_low_conf: float = float(os.getenv("TRANSLATE_LOW_CONF", "0.7"))
    translate_vote_n: int = int(os.getenv("TRANSLATE_VOTE_N", "5"))
    # Per-sentence translation concurrency (sentences are independent; see
    # pipeline.translate_work). Align with the ollama server's OLLAMA_NUM_PARALLEL;
    # excess requests only queue on the ollama side and add no throughput.
    translate_concurrency: int = int(os.getenv("TRANSLATE_CONCURRENCY", "4"))
    # Skip the review when the first translation's confidence is >= this value
    # (then c1>=low always takes the first translation; review only adds a note).
    # Must be >= translate_low_conf, so only already-confident sentences skip it.
    translate_skip_verify_conf: float = float(os.getenv("TRANSLATE_SKIP_VERIFY_CONF", "0.85"))
    # Max input characters per translation call; longer sentences are split on clause
    # boundaries, translated per chunk, then re-joined (leaves room for think/VRAM).
    translate_max_chars: int = int(os.getenv("TRANSLATE_MAX_CHARS", "500"))
    # Post-translation quality gate: re-translate on detected defects (kana residue /
    # traditional Chinese chars / empty / runaway repetition). Off = legacy behavior.
    translate_quality_gate: bool = _bool("TRANSLATE_QUALITY_GATE", True)
    # Character roster: built once and cached in state, injected into every
    # translation so speaker-gender detection is accurate and consistent book-wide.
    # web prior = the Japanese Wikipedia "登場人物" section; the whole book is also
    # chunk-scanned, and a name seen across chunks gets multiple confidence votes.
    roster_enabled: bool = _bool("ROSTER_ENABLED", True)
    roster_use_web: bool = _bool("ROSTER_USE_WEB", True)
    roster_chunk_size: int = int(os.getenv("ROSTER_CHUNK_SIZE", "50"))  # sentences per extraction chunk
    roster_max_chars: int = int(os.getenv("ROSTER_MAX_CHARS", "40"))    # max characters kept in the roster

    # === TTS async queue (queue mode only: Redis Streams + consumer group + ack) ===
    # When TTS_MODE=queue, the pipeline enqueues a job per sentence; SBV2 instances
    # plus workers started by scripts/tts_pool.py consume them asynchronously.
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    tts_stream: str = os.getenv("TTS_STREAM", "tts:jobs")
    tts_group: str = os.getenv("TTS_GROUP", "tts-workers")
    tts_dead_stream: str = os.getenv("TTS_DEAD_STREAM", "tts:dead")
    # TTS pool: N SBV2 instances (ports increment from sbv2_api_base's port) + N
    # workers. Process-isolated parallel synthesis, audio identical to one instance.
    # N is bounded by the dedicated GPU's VRAM (~1.5-3G per instance).
    sbv2_pool_size: int = int(os.getenv("SBV2_POOL_SIZE", "2"))


CONFIG = Config()
