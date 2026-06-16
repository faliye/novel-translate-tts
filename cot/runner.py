"""Batch runner: process a list of URLs one by one through the full pipeline
(fetch -> translate -> write + TTS).

- Robust: a single URL failing is logged and skipped; it does not stop the batch.
- Resumable: relies on Pipeline + state/, so an interrupted batch resumes from
  where it left off when re-run.
"""
from __future__ import annotations

import time
import traceback
from typing import List, Optional

from cot.pipeline import Pipeline, _load_state
from sources.web import WebSource, meta_for_url


def run_urls(urls: List[str], sleep_between: float = 2.0,
             max_sentences: Optional[int] = None) -> None:
    src = WebSource()
    pipe = Pipeline(src)
    done = 0
    for url in urls:
        url = url.strip()
        if not url or url.startswith("#"):
            continue
        meta = meta_for_url(url)
        if _load_state(meta).get("completed"):
            print(f"[runner] already completed, skipping: {url}")
            continue
        try:
            pipe.process(meta, max_sentences=max_sentences)
            done += 1
        except Exception as e:  # one URL failing must not sink the batch
            print(f"[runner][error] {url}: {e}")
            traceback.print_exc()
        time.sleep(sleep_between)
    print(f"[runner] finished, processed {done} URL(s)")
