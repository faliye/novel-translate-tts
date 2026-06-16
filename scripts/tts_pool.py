"""TTS pool supervisor process: start N SBV2 instances (each with its own cwd/port, pinned to
a dedicated GPU via SBV2_CUDA_DEVICE) + N workers, monitor them, and auto-restart crashed children.
Running it as a single systemd unit gives you both 'restart on crash' and 'start on boot'.

Why each instance needs its own cwd: SBV2's `get_config()` only reads the **config.yml under cwd**
to pick the port (no env/CLI override), so each instance gets a `{SBV2_DIR}/.pool/p{port}/`:
holding a config.yml with the port edited + a symlink to configs; it is launched with that cwd +
`PYTHONPATH={SBV2_DIR}` running `server_fastapi.py --dir {abs model_assets}`. Each worker points at
one instance (`SBV2_API_BASE`), and the consumer group splits the jobs -> parallel synthesis
(process isolation, audio quality identical to a single instance).

If a port is already running (e.g. :5000 from an old autostart) -> reuse it without restarting; if it
dies, the pool takes over and restarts it. Usage: python3 scripts/tts_pool.py
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests  # noqa: E402

from config import CONFIG  # noqa: E402

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SBV2_DIR = CONFIG.sbv2_dir
SBV2_PY = CONFIG.sbv2_python or os.path.join(SBV2_DIR, ".venv", "bin", "python")
POOL_ROOT = os.path.join(SBV2_DIR, ".pool")
RESTART_BACKOFF = 5.0   # minimum restart interval (seconds) after a child crashes, to prevent crash storms


def _base_port() -> int:
    return urlparse(CONFIG.sbv2_api_base).port or 5000


def _alive(port: int) -> bool:
    try:
        return requests.get(f"http://localhost:{port}/docs", timeout=2).status_code == 200
    except requests.RequestException:
        return False


def _write_instance_config(port: int) -> str:
    """Create/update {SBV2_DIR}/.pool/p{port}/: a config.yml with the port set to port + a symlink to configs. Returns that cwd."""
    cwd = os.path.join(POOL_ROOT, f"p{port}")
    os.makedirs(cwd, exist_ok=True)
    # config.yml: copy line by line, changing only the first port: under the server: block (keep comments/the rest)
    with open(os.path.join(SBV2_DIR, "config.yml"), encoding="utf-8") as f:
        lines = f.readlines()
    out, in_server, done = [], False, False
    for ln in lines:
        if ln and not ln[0].isspace() and not ln.lstrip().startswith("#"):
            in_server = ln.split(":", 1)[0].strip() == "server"
        if in_server and not done and ln.lstrip().startswith("port:"):
            indent = ln[: len(ln) - len(ln.lstrip())]
            out.append(f"{indent}port: {port}\n")
            done = True
        else:
            out.append(ln)
    with open(os.path.join(cwd, "config.yml"), "w", encoding="utf-8") as f:
        f.writelines(out)
    # symlink configs (get_path_config reads configs/paths.yml under cwd)
    link = os.path.join(cwd, "configs")
    if not os.path.exists(link):
        os.symlink(os.path.join(SBV2_DIR, "configs"), link)
    return cwd


def _spawn_sbv2(port: int) -> subprocess.Popen:
    cwd = _write_instance_config(port)
    env = dict(os.environ, PYTHONPATH=SBV2_DIR)
    if CONFIG.sbv2_cuda_device:
        env["CUDA_VISIBLE_DEVICES"] = CONFIG.sbv2_cuda_device
    log = open(os.path.join(cwd, "server.log"), "a")
    print(f"[pool] starting SBV2 instance :{port} (cwd={cwd})")
    return subprocess.Popen(
        [SBV2_PY, os.path.join(SBV2_DIR, "server_fastapi.py"), "--dir",
         os.path.join(SBV2_DIR, "model_assets")],
        cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)


def _spawn_worker(port: int) -> subprocess.Popen:
    env = dict(os.environ, SBV2_API_BASE=f"http://localhost:{port}", SBV2_AUTOSTART="false")
    print(f"[pool] starting worker -> :{port}")
    return subprocess.Popen(
        [sys.executable, os.path.join(PROJECT, "scripts", "tts_worker.py"),
         "--provider", "sbv2", "--consumer", f"w{port}"],
        env=env)


class Pool:
    def __init__(self):
        n = max(1, CONFIG.sbv2_pool_size)
        self.ports = [_base_port() + i for i in range(n)]
        self.sbv2: dict[int, subprocess.Popen] = {}      # instances started by the pool (reused external instances are not included)
        self.workers: dict[int, subprocess.Popen] = {}
        self.last_start: dict[str, float] = {}
        self._stop = False

    def _due(self, key: str) -> bool:
        return time.monotonic() - self.last_start.get(key, 0.0) >= RESTART_BACKOFF

    def _ensure_sbv2(self, port: int) -> None:
        if _alive(port):                       # a service is already up (started by the pool or an external autostart) -> leave it alone
            return
        proc = self.sbv2.get(port)
        if proc and proc.poll() is None:       # process is up but not ready yet -> wait
            return
        if self._due(f"sbv2:{port}"):
            self.sbv2[port] = _spawn_sbv2(port)
            self.last_start[f"sbv2:{port}"] = time.monotonic()

    def _ensure_worker(self, port: int) -> None:
        if not _alive(port):                   # don't start the worker before the instance is ready (avoids it crashing because it can't connect)
            return
        proc = self.workers.get(port)
        if proc and proc.poll() is None:
            return
        if self._due(f"worker:{port}"):
            self.workers[port] = _spawn_worker(port)
            self.last_start[f"worker:{port}"] = time.monotonic()

    def run(self) -> None:
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)
        print(f"[pool] started: {len(self.ports)} instance(s) ports={self.ports} gpu={CONFIG.sbv2_cuda_device or 'default'}")
        while not self._stop:
            for port in self.ports:
                self._ensure_sbv2(port)
            for port in self.ports:
                self._ensure_worker(port)
            time.sleep(3)
        self._shutdown()

    def _on_signal(self, *_):
        self._stop = True

    def _shutdown(self) -> None:
        print("[pool] stop signal received, shutting down all child processes…")
        for proc in list(self.workers.values()) + list(self.sbv2.values()):
            if proc and proc.poll() is None:
                proc.terminate()
        t0 = time.monotonic()
        for proc in list(self.workers.values()) + list(self.sbv2.values()):
            try:
                proc.wait(timeout=max(0.1, 10 - (time.monotonic() - t0)))
            except (subprocess.TimeoutExpired, Exception):
                try:
                    proc.kill()
                except OSError:
                    pass
        print("[pool] exited")


if __name__ == "__main__":
    Pool().run()
