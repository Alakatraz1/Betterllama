"""Auto-spawning background daemon client for BetterOllama.

Mirrors Ollama's seamless client-daemon UX: commands like `betterollama run`,
`betterollama ps`, and `betterollama stop` communicate over HTTP with a persistent
background `betterollama serve` daemon (`127.0.0.1:11435` by default), starting it
automatically in the background on first use if not already running.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Tuple


def get_daemon_url() -> str:
    raw = os.environ.get("BETTEROLLAMA_HOST", "http://127.0.0.1:11435").strip()
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def parse_host_port(url: str) -> Tuple[str, int]:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11435
    return host, port


def state_dir() -> str:
    d = os.path.expanduser("~/.betterollama")
    os.makedirs(d, exist_ok=True)
    return d


def is_daemon_running(base_url: Optional[str] = None) -> bool:
    url = base_url or get_daemon_url()
    try:
        req = urllib.request.Request(f"{url}/api/version", method="GET")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("version", "")).startswith("betterollama")
    except Exception:
        pass
    return False


def ensure_daemon_running(base_url: Optional[str] = None) -> str:
    url = base_url or get_daemon_url()
    if is_daemon_running(url):
        return url

    host, port = parse_host_port(url)
    sdir = state_dir()
    log_path = os.path.join(sdir, "daemon.log")
    pid_path = os.path.join(sdir, "daemon.pid")

    src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}:{existing_pp}" if existing_pp else src_dir

    log_fh = open(log_path, "a", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "betterollama.cli",
            "serve",
            "--host",
            host,
            "--port",
            str(port),
        ],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    with open(pid_path, "w", encoding="utf-8") as pfh:
        pfh.write(str(proc.pid))

    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"BetterOllama daemon exited prematurely (code {proc.returncode}). Check {log_path}."
            )
        if is_daemon_running(url):
            return url
        time.sleep(0.15)

    raise RuntimeError(f"Timed out waiting for BetterOllama daemon at {url}. Check {log_path}.")


def request_json(
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    base_url: Optional[str] = None,
    timeout: float = 300.0,
    auto_start: bool = True,
) -> Dict[str, Any]:
    url = ensure_daemon_running(base_url) if auto_start else (base_url or get_daemon_url())
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{url}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def shutdown_daemon(base_url: Optional[str] = None) -> bool:
    url = base_url or get_daemon_url()
    if is_daemon_running(url):
        try:
            req = urllib.request.Request(
                f"{url}/api/betterollama/shutdown", data=b"{}", method="POST"
            )
            with urllib.request.urlopen(req, timeout=3.0) as _:
                pass
            return True
        except Exception:
            pass

    pid_path = os.path.join(state_dir(), "daemon.pid")
    if os.path.isfile(pid_path):
        try:
            with open(pid_path, "r", encoding="utf-8") as fh:
                pid = int(fh.read().strip())
            os.kill(pid, signal.SIGTERM)
            os.unlink(pid_path)
            return True
        except Exception:
            pass
    return False
