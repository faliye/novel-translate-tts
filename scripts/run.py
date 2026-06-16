"""CLI entry point.

  # Translate one page and write output to ./out (TTS per TTS_PROVIDER/TTS_MODE)
  python scripts/run.py process --url https://demo.com/some-novel

  # Pilot: only the first N sentences (quick sampling)
  python scripts/run.py process --url https://demo.com/some-novel --max-sentences 20

  # Batch: one URL per line in a file (lines starting with # are ignored)
  python scripts/run.py batch --urls-file urls.txt

  # Synthesize one Japanese line to test the local TTS
  python scripts/run.py tts "こんにちは" --out sample.wav

  # Check connectivity (ollama / SBV2 / Wikipedia) and the environment
  python scripts/run.py selftest
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CONFIG  # noqa: E402


def cmd_process(args) -> None:
    from cot.pipeline import Pipeline
    from sources.web import WebSource, meta_for_url
    meta = meta_for_url(args.url, title=args.title, author=args.author)
    print(f"source=web | tts={CONFIG.tts_provider}/{CONFIG.tts_mode} | out={CONFIG.output_dir}")
    Pipeline(WebSource()).process(meta, max_sentences=args.max_sentences)


def cmd_batch(args) -> None:
    from cot.runner import run_urls
    with open(args.urls_file, encoding="utf-8") as f:
        urls = [ln.strip() for ln in f]
    run_urls(urls, sleep_between=args.sleep, max_sentences=args.max_sentences)


def cmd_tts(args) -> None:
    from tts.stub import get_tts
    provider = get_tts(CONFIG.tts_provider)
    if not provider.enabled:
        sys.exit(f"TTS_PROVIDER={CONFIG.tts_provider} synthesizes nothing (stub). "
                 f"Set TTS_PROVIDER=sbv2 and try again.")
    out = args.out or f"tts_sample{provider.ext}"
    print(f"[tts] provider={provider.name} -> {out}")
    path = provider.synthesize(args.text, out)
    print("  written:", path) if path else print("  no audio produced (empty text?)")


def cmd_selftest(args) -> None:
    from cot.runlog import init_logger, log_environment
    log_environment(init_logger("selftest"))


def main() -> None:
    ap = argparse.ArgumentParser(prog="novel-translate-tts")
    sub = ap.add_subparsers(required=True)

    p_proc = sub.add_parser("process", help="fetch -> translate -> write one work from a URL")
    p_proc.add_argument("--url", required=True, help="page URL to fetch and translate")
    p_proc.add_argument("--title", default=None, help="override the title (else taken from the page)")
    p_proc.add_argument("--author", default=None, help="author name (helps the Wikipedia roster prior)")
    p_proc.add_argument("--max-sentences", type=int, default=None, help="pilot/sampling: only the first N sentences")
    p_proc.set_defaults(func=cmd_process)

    p_batch = sub.add_parser("batch", help="process many URLs from a file (one per line)")
    p_batch.add_argument("--urls-file", required=True)
    p_batch.add_argument("--max-sentences", type=int, default=None)
    p_batch.add_argument("--sleep", type=float, default=2.0, help="seconds between works")
    p_batch.set_defaults(func=cmd_batch)

    p_tts = sub.add_parser("tts", help="synthesize one Japanese line to test local TTS")
    p_tts.add_argument("text", help="Japanese text to synthesize")
    p_tts.add_argument("--out", default=None, help="output audio path (default tts_sample.<ext>)")
    p_tts.set_defaults(func=cmd_tts)

    p_self = sub.add_parser("selftest", help="check ollama/SBV2/Wikipedia connectivity + environment")
    p_self.set_defaults(func=cmd_selftest)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
