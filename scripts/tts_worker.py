"""TTS worker process entry (queue mode only).

Usage:
  python3 scripts/tts_worker.py                  # provider=sbv2, consumer=worker-<pid>
  python3 scripts/tts_worker.py --provider stub  # exercise the queue without real synthesis
  python3 scripts/tts_worker.py --consumer w1     # name each instance when running several

Requires REDIS_URL to be set (see .env); usually launched by scripts/tts_pool.py.
Ctrl-C to exit.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tts.worker import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="sbv2", help="sbv2 | stub")
    ap.add_argument("--consumer", default=None, help="consumer name (distinguish multiple instances)")
    ap.add_argument("--block-ms", type=int, default=5000)
    ap.add_argument("--claim-idle-ms", type=int, default=60000)
    a = ap.parse_args()
    try:
        run(consumer=a.consumer, provider=a.provider,
            block_ms=a.block_ms, claim_idle_ms=a.claim_idle_ms)
    except KeyboardInterrupt:
        print("\n[worker] exit")
