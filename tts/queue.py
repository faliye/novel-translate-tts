"""TTS job queue: redis Streams + consumer group + ack.

The producer (pipeline queue mode) enqueues jobs with `XADD`; a TTS worker consumes
them via `XREADGROUP`, synthesizes and uploads, then `XACK`s. When a worker crashes, its
pending entries are reclaimed and redelivered to another worker via `XAUTOCLAIM`
(at-least-once, paired with the worker's idempotency check that skips a job if the target
output file already exists). The job body is generic JSON (text + voice + sink), so other
services can reuse the same stream.
"""
from __future__ import annotations

import json
from typing import List, Optional, Tuple

import redis

from config import CONFIG


class TtsQueue:
    def __init__(self, url: Optional[str] = None, stream: Optional[str] = None,
                 group: Optional[str] = None, dead_stream: Optional[str] = None):
        self.r = redis.from_url(url or CONFIG.redis_url, decode_responses=True)
        self.stream = stream or CONFIG.tts_stream
        self.group = group or CONFIG.tts_group
        self.dead_stream = dead_stream or CONFIG.tts_dead_stream

    def ensure_group(self) -> None:
        """Create the consumer group (mkstream); ignore BUSYGROUP if it already exists."""
        try:
            self.r.xgroup_create(self.stream, self.group, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    def enqueue(self, job: dict) -> str:
        """XADD one job (JSON goes into the data field). Returns the message id."""
        return self.r.xadd(self.stream, {"data": json.dumps(job, ensure_ascii=False)})

    @staticmethod
    def _parse(entries) -> List[Tuple[str, dict]]:
        out: List[Tuple[str, dict]] = []
        for mid, fields in entries or []:
            try:
                out.append((mid, json.loads(fields["data"])))
            except (KeyError, TypeError, json.JSONDecodeError):
                out.append((mid, {}))   # bad job: let the worker ack and drop it
        return out

    def read(self, consumer: str, count: int = 1, block_ms: int = 5000) -> List[Tuple[str, dict]]:
        """XREADGROUP to fetch new jobs ('>'). If none, block for block_ms then return empty."""
        resp = self.r.xreadgroup(self.group, consumer, {self.stream: ">"},
                                 count=count, block=block_ms)
        if not resp:
            return []
        return self._parse(resp[0][1])

    def claim_stale(self, consumer: str, min_idle_ms: int = 60000,
                    count: int = 10) -> List[Tuple[str, dict]]:
        """XAUTOCLAIM pending entries idle longer than min_idle_ms (left by crashed workers) and redeliver them to self."""
        try:
            res = self.r.xautoclaim(self.stream, self.group, consumer,
                                    min_idle_time=min_idle_ms, start_id="0-0", count=count)
        except redis.ResponseError:
            return []
        # redis-py: [next_cursor, [(id, fields)...], [deleted_ids]] (older versions lack the third item)
        entries = res[1] if isinstance(res, (list, tuple)) and len(res) >= 2 else []
        return self._parse(entries)

    def ack(self, message_id: str) -> None:
        self.r.xack(self.stream, self.group, message_id)

    def deadletter(self, job: dict, error: str) -> None:
        """Send a bad job whose retries are exhausted to the dead-letter stream (for manual triage); the caller then acks the original job."""
        self.r.xadd(self.dead_stream, {"data": json.dumps(job, ensure_ascii=False),
                                       "error": str(error)[:500]})
