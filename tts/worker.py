"""TTS worker: consume jobs from Redis Streams -> SBV2 synthesis -> write the WAV
to the local path named in the job's sink -> ack.

Idempotent: before synthesizing, if the target file already exists and is
non-empty, the job is acked without work. Failures stay pending and are
re-delivered via XAUTOCLAIM; a job that fails up to the in-process retry limit is
moved to the dead-letter stream (tts:dead) and acked (so a poison job cannot loop
forever).

Separate process, multiple allowed (the consumer group shares work); other
services can also push generic jobs (text + voice + sink) to the same stream.
Usage: python3 scripts/tts_worker.py [--provider sbv2] [--consumer name]
"""
from __future__ import annotations

import os
import traceback
from typing import Optional

from tts.queue import TtsQueue
from tts.stub import get_tts

_TMP = os.path.join(".cache", "tts")
_MAX_ATTEMPTS = 3


def _process(job: dict, tts) -> None:
    """Process one job. Raising = failure (caller applies the retry policy); a
    normal return = done/discardable (caller acks)."""
    sink = job.get("sink") or {}
    if sink.get("type") != "local_audio":
        print(f"[worker] skipping unknown sink type: {sink.get('type')!r}")
        return
    path = sink.get("path")
    text = (job.get("text") or "").strip()
    if not path or not text:
        print("[worker] skipping empty job (missing path/text)")
        return
    # Idempotent: a non-empty output file means it is already done.
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    voice = job.get("voice") or {}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    os.makedirs(_TMP, exist_ok=True)
    tmp = os.path.join(_TMP, f"{os.path.basename(path)}.part")
    out = tts.synthesize(text, tmp, style=voice.get("style"), model_name=voice.get("model_name"),
                         style_weight=voice.get("style_weight"), sdp_ratio=voice.get("sdp_ratio"))
    if not out:
        print(f"[worker] synthesis returned nothing (provider={tts.name} disabled?) path={path}")
        return
    os.replace(out, path)  # atomic: only a complete file appears at the final path


def _handle(q: TtsQueue, mid: str, job: dict, tts, attempts: dict) -> None:
    try:
        _process(job, tts)
        q.ack(mid)
        attempts.pop(mid, None)
    except Exception as e:  # failure: count retries, dead-letter+ack at the limit, else leave pending
        attempts[mid] = attempts.get(mid, 0) + 1
        print(f"[worker][error] job {mid} failed (attempt {attempts[mid]}): {e}")
        traceback.print_exc()
        if attempts[mid] >= _MAX_ATTEMPTS:
            q.deadletter(job, str(e))
            q.ack(mid)
            attempts.pop(mid, None)
            print(f"[worker] job {mid} exhausted retries -> dead-letter {q.dead_stream} and ack")


def run(consumer: Optional[str] = None, provider: str = "sbv2", block_ms: int = 5000,
        claim_idle_ms: int = 60000) -> None:
    consumer = consumer or f"worker-{os.getpid()}"
    q = TtsQueue()
    q.ensure_group()
    tts = get_tts(provider)
    attempts: dict = {}
    print(f"[worker] {consumer} provider={provider} stream={q.stream} group={q.group} started")
    while True:
        # First reclaim pending jobs left by crashed workers (idle past the threshold),
        # then read new ones.
        for mid, job in q.claim_stale(consumer, min_idle_ms=claim_idle_ms):
            _handle(q, mid, job, tts, attempts)
        for mid, job in q.read(consumer, count=1, block_ms=block_ms):
            _handle(q, mid, job, tts, attempts)
