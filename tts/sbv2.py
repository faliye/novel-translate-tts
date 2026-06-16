"""Style-Bert-VITS2 TTS provider (TTS_PROVIDER=sbv2).

Calls the local SBV2 FastAPI server (the GET /voice endpoint exposed by its server_fastapi.py)
to synthesize Japanese into WAV. SBV2 uses Japanese BERT to understand context and attaches
pitch-accent (アクセント) information to phonemes, making it a top-tier local option for
Japanese naturalness within 16GB; VRAM usage is only about 2GB, so it can coexist with an
LLM on the same card, or be bound to a dedicated GPU via SBV2_CUDA_DEVICE so that TTS and
the LLM don't contend for VRAM.

You don't have to start the server manually: when `SBV2_AUTOSTART=true` (the default), this
module will auto-launch the server in SBV2_DIR using its own .venv, wait until it's ready,
and shut it down on process exit; if the server is already running it is reused directly.
Manual start also works:
    cd $SBV2_DIR && .venv/bin/python server_fastapi.py   # defaults to :5000
"""
from __future__ import annotations

import atexit
import os
import subprocess
import time
from typing import Optional

import requests

from config import CONFIG

# The server launched by this process (stays None if a health check shows one is already alive -- we neither take over nor shut down someone else's)
_server_proc: Optional[subprocess.Popen] = None


def _alive(base: str, timeout: float = 2.0) -> bool:
    try:
        return requests.get(f"{base}/docs", timeout=timeout).status_code == 200
    except requests.RequestException:
        return False


def _stop_server() -> None:
    global _server_proc
    if _server_proc and _server_proc.poll() is None:
        _server_proc.terminate()
        try:
            _server_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _server_proc.kill()


def ensure_server(base: str) -> None:
    """Make sure the SBV2 server is available: reuse it directly if already running; otherwise decide whether to auto-launch based on SBV2_AUTOSTART."""
    global _server_proc
    if _alive(base):
        return
    if _server_proc is not None and _server_proc.poll() is None:
        return  # launched by this process, still loading
    if not CONFIG.sbv2_autostart:
        raise RuntimeError(f"SBV2 server not running @ {base}, and SBV2_AUTOSTART=false -- start it manually or enable autostart.")

    sbv2_dir = CONFIG.sbv2_dir
    python = CONFIG.sbv2_python or os.path.join(sbv2_dir, ".venv", "bin", "python")
    script = os.path.join(sbv2_dir, "server_fastapi.py")
    if not os.path.exists(script):
        raise RuntimeError(f"SBV2 server script not found: {script} (check SBV2_DIR)")
    if not os.path.exists(python):
        raise RuntimeError(f"SBV2 Python not found: {python} (check SBV2_PYTHON / .venv)")

    log_path = os.path.join(sbv2_dir, "sbv2-autostart.log")
    # GPU binding: if SBV2_CUDA_DEVICE is set, inject CUDA_VISIBLE_DEVICES into the child process so SBV2 gets a dedicated card
    env = os.environ.copy()
    gpu = CONFIG.sbv2_cuda_device.strip()
    if gpu != "":
        env["CUDA_VISIBLE_DEVICES"] = gpu
    print(f"[sbv2] autostarting server: {python} server_fastapi.py (cwd={sbv2_dir}, "
          f"GPU={'CUDA_VISIBLE_DEVICES='+gpu if gpu else 'default'}, log {log_path})")
    log = open(log_path, "ab")
    _server_proc = subprocess.Popen([python, "server_fastapi.py"], cwd=sbv2_dir,
                                    stdout=log, stderr=log, env=env)
    atexit.register(_stop_server)

    deadline = time.monotonic() + CONFIG.sbv2_autostart_timeout
    while time.monotonic() < deadline:
        if _server_proc.poll() is not None:
            raise RuntimeError(
                f"SBV2 server exited immediately (exit={_server_proc.returncode}) -- see {log_path}")
        if _alive(base):
            print("[sbv2] server ready")
            return
        time.sleep(1.5)
    raise RuntimeError(f"SBV2 server not ready within {CONFIG.sbv2_autostart_timeout}s -- see {log_path}")


class StyleBertVITS2TTS:
    name = "sbv2"
    enabled = True
    ext = ".wav"          # SBV2 /voice natively returns WAV
    mime = "audio/wav"

    def __init__(self) -> None:
        self.base = CONFIG.sbv2_api_base.rstrip("/")
        self.timeout = CONFIG.sbv2_timeout
        ensure_server(self.base)  # on instantiation, ensure the server is available (auto-launch or reuse)

    def synthesize(self, text_ja: str, out_path: str,
                   voice: Optional[str] = None, *,
                   style: Optional[str] = None,
                   model_name: Optional[str] = None,
                   style_weight: Optional[float] = None,
                   sdp_ratio: Optional[float] = None) -> Optional[str]:
        """Synthesize text_ja to out_path (WAV). style=emotion, model_name=voice,
        style_weight=emotion strength, sdp_ratio=intonation (None falls back to CONFIG).
        Returns the path; empty text returns None, failure raises RuntimeError."""
        text = (text_ja or "").strip()
        if not text:
            return None
        params: dict = {
            "text": text,
            "language": CONFIG.sbv2_language,
            "length": CONFIG.sbv2_length,   # >1 reads slower, <1 faster
            "style": style or CONFIG.sbv2_style,
            "style_weight": style_weight if style_weight is not None else CONFIG.sbv2_style_weight,
            "sdp_ratio": sdp_ratio if sdp_ratio is not None else CONFIG.sbv2_sdp_ratio,
            "speaker_id": CONFIG.sbv2_speaker_id,  # jvnv: each model has a single speaker=0
        }
        # Voice: model_name (pick jvnv-F/M by gender) takes priority, otherwise the default model_id
        if model_name:
            params["model_name"] = model_name
        else:
            params["model_id"] = CONFIG.sbv2_model_id

        try:
            resp = requests.get(f"{self.base}/voice", params=params, timeout=self.timeout)
        except requests.RequestException as e:
            raise RuntimeError(f"SBV2 request failed @ {self.base}/voice: {e}") from e
        if resp.status_code != 200 or not resp.content:
            raise RuntimeError(f"SBV2 synthesis failed HTTP {resp.status_code}: {resp.text[:200]}")
        if "audio" not in resp.headers.get("Content-Type", ""):
            raise RuntimeError(
                f"SBV2 returned non-audio (Content-Type={resp.headers.get('Content-Type')}): {resp.text[:200]}")
        with open(out_path, "wb") as f:
            f.write(resp.content)
        return out_path
