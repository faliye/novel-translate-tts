"""Run logging: environment snapshot + stage timing + full error capture (with
GPU/network classification) written to logs/<tag>_<ts>.log.

Usage:
    from cot.runlog import init_logger, log_environment, stage
    log = init_logger("run")             # writes logs/run_<ts>.log and console
    log_environment(log)                 # print the environment before starting
    with stage(log, "translate"):        # logs enter/finish/fail, errors carry GPU state
        ...

Design: every probe is best-effort (a failing probe only logs WARN, never breaks
the main flow); an exception raised inside a stage is classified into
network/GPU/timeout/other and annotated with the GPU state at that moment, then
re-raised unchanged (never swallowed).
"""
from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager

import requests

from config import CONFIG

_LOGGER_NAME = "novel-translate-tts"


def init_logger(tag: str = "run", logdir: str = "logs") -> logging.Logger:
    """Create (or reuse) a logger: file logs/<tag>_<ts>.log + console, both
    timestamped. Installs a global exception hook."""
    os.makedirs(logdir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(logdir, f"{tag}_{ts}.log")
    log = logging.getLogger(_LOGGER_NAME)
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)-5s %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(ch)

    def _hook(et, ev, tb):  # uncaught exceptions also go to the log (with traceback)
        log.error("uncaught exception: %s: %s", getattr(et, "__name__", et), ev)
        log.debug("".join(traceback.format_exception(et, ev, tb)))

    sys.excepthook = _hook
    log.info("log file -> %s", path)
    return log


def gpu_snapshot() -> str:
    """One nvidia-smi line: name/memory/util/temp. Returns the reason on no GPU/failure."""
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15)
        if r.returncode == 0:
            return " | ".join(line.strip() for line in r.stdout.strip().splitlines())
        return f"nvidia-smi exited {r.returncode}: {r.stderr.strip()[:160]}"
    except FileNotFoundError:
        return "no nvidia-smi (probably no NVIDIA GPU)"
    except Exception as e:  # noqa: BLE001
        return f"GPU query failed: {type(e).__name__}: {e}"


def _probe(url: str, name: str, timeout: float = 6.0) -> str:
    try:
        code = requests.get(url, timeout=timeout,
                            headers={"User-Agent": CONFIG.source_user_agent}).status_code
        return f"{name} {'OK' if code < 400 else 'reachable but refused'} (HTTP {code})"
    except requests.RequestException as e:
        return f"{name} unreachable: {type(e).__name__}: {e}"


def log_environment(log: logging.Logger) -> None:
    """Pre-run environment snapshot: platform/GPU/ollama (incl. loaded models)/
    SBV2/Wikipedia reachability/key config."""
    log.info("=" * 66)
    log.info("env  | %s | Python %s", platform.platform(), platform.python_version())
    log.info("GPU  | %s", gpu_snapshot())
    # ollama: reachability + installed models + currently resident
    try:
        tags = requests.get(f"{CONFIG.ollama_base}/api/tags", timeout=6).json()
        log.info("ollama | %s OK | installed %s", CONFIG.ollama_base,
                 [m.get("name") for m in tags.get("models", [])])
        ps = requests.get(f"{CONFIG.ollama_base}/api/ps", timeout=6).json()
        loaded = [(m.get("name"), f"{round(m.get('size', 0) / 1e9, 1)}GB") for m in ps.get("models", [])]
        log.info("ollama | resident %s", loaded or "(none; first call cold-loads)")
    except requests.RequestException as e:
        log.error("ollama unreachable @ %s: %s: %s", CONFIG.ollama_base, type(e).__name__, e)
    # SBV2 / Wikipedia reachability
    log.info("probe | %s", _probe(f"{CONFIG.sbv2_api_base}/docs", "SBV2"))
    log.info("probe | %s", _probe(
        "https://ja.wikipedia.org/w/api.php?action=query&meta=siteinfo&format=json", "Wikipedia"))
    log.info("config | LLM=%s timeout=%ss tts=%s/%s",
             CONFIG.ollama_model, CONFIG.ollama_timeout, CONFIG.tts_provider, CONFIG.tts_mode)
    log.info("config | roster(enabled=%s web=%s chunk=%s max=%s)",
             CONFIG.roster_enabled, CONFIG.roster_use_web,
             CONFIG.roster_chunk_size, CONFIG.roster_max_chars)
    log.info("=" * 66)


def classify_error(exc: BaseException) -> str:
    """Coarsely classify an exception into network/GPU/timeout/other."""
    s = f"{type(exc).__name__} {exc}".lower()
    if any(k in s for k in ("cuda", "gpu", "out of memory", "oom", "device-side", "nvml")):
        return "GPU"
    if any(k in s for k in ("timeout", "timed out")):
        return "timeout"
    if any(k in s for k in ("connection", "network", "resolve", "unreachable",
                            "refused", "dns", "ssl", "httpconnection")):
        return "network"
    return "other"


@contextmanager
def stage(log: logging.Logger, name: str, swallow: bool = False):
    """Stage-timing context: ▶ on enter, ✔(elapsed) on success, ✗(class+GPU+traceback)
    on error. swallow=False re-raises (never swallowed); True logs and continues."""
    log.info("▶ %s", name)
    t0 = time.monotonic()
    try:
        yield
    except BaseException as e:  # noqa: BLE001
        kind = classify_error(e)
        log.error("✗ %s failed [%s error] %s: %s (%.1fs)",
                  name, kind, type(e).__name__, e, time.monotonic() - t0)
        log.error("  GPU at failure: %s", gpu_snapshot())
        log.debug(traceback.format_exc())
        if not swallow:
            raise
    else:
        log.info("✔ %s (%.1fs)", name, time.monotonic() - t0)
