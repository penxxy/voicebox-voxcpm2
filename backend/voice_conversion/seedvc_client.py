"""Persistent process client for Seed-VC V2 inference."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .model_manager import get_seedvc_cache_dir, resolve_seedvc_runtime, resolve_seedvc_source
from .model_manager import is_seedvc_cached


class SeedVCClient:
    def __init__(self) -> None:
        self._process: subprocess.Popen | None = None
        self._port: int | None = None
        self._log_handle = None
        self._lock = asyncio.Lock()
        self._load_lock = asyncio.Lock()
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return bool(self._loaded and self._process and self._process.poll() is None)

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    @staticmethod
    def _worker_command(port: int) -> list[str]:
        if explicit := os.getenv("VOICEBOX_SEEDVC_WORKER"):
            return [explicit, "--port", str(port), "--parent-pid", str(os.getpid())]
        if getattr(sys, "frozen", False):
            return [
                str(Path(sys.executable).resolve()),
                "--seedvc-worker",
                "--port",
                str(port),
                "--parent-pid",
                str(os.getpid()),
            ]
        worker = Path(__file__).resolve().parents[1] / "workers" / "seedvc_worker.py"
        if worker.exists():
            return [sys.executable, str(worker), "--port", str(port), "--parent-pid", str(os.getpid())]
        raise RuntimeError("Seed-VC worker executable is missing")

    def _request(self, payload: dict, timeout: float | None = None) -> dict:
        if self._port is None:
            raise RuntimeError("Seed-VC worker is not running")
        timeout = timeout or float(os.getenv("VOICEBOX_SEEDVC_TIMEOUT", "1800"))
        with socket.create_connection(("127.0.0.1", self._port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            stream = sock.makefile("rwb")
            stream.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            stream.flush()
            response = json.loads(stream.readline().decode("utf-8"))
        if not response.get("ok"):
            detail = response.get("traceback") or response.get("error") or "Unknown worker error"
            raise RuntimeError(f"Seed-VC worker failed:\n{detail}")
        return response["result"]

    def _start(self) -> None:
        if self._process and self._process.poll() is None:
            return
        self._port = self._free_port()
        log_path = Path(tempfile.gettempdir()) / "voicebox-seedvc-worker.log"
        self._log_handle = log_path.open("a", encoding="utf-8")
        env = os.environ.copy()
        env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
        if runtime := resolve_seedvc_runtime():
            env["VOICEBOX_SEEDVC_RUNTIME"] = str(runtime)
        self._process = subprocess.Popen(
            self._worker_command(self._port),
            stdin=subprocess.DEVNULL,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(f"Seed-VC worker exited early. See {log_path}")
            try:
                self._request({"action": "ping"}, timeout=2)
                return
            except Exception:
                time.sleep(0.25)
        raise RuntimeError(f"Seed-VC worker did not start. See {log_path}")

    async def ensure_loaded(self) -> None:
        if self.loaded:
            return
        async with self._load_lock:
            if self.loaded:
                return
            self._start()
            from ..backends.base import model_load_progress

            with model_load_progress("seed-vc-v2", is_seedvc_cached()):
                await asyncio.to_thread(
                    self._request,
                    {
                        "action": "load",
                        "source_dir": str(resolve_seedvc_source()),
                        "cache_dir": str(get_seedvc_cache_dir()),
                    },
                )
            self._loaded = True

    async def convert(self, payload: dict) -> dict:
        async with self._lock:
            await self.ensure_loaded()
            return await asyncio.to_thread(self._request, {"action": "convert", **payload})

    def stop(self) -> None:
        if self._process and self._process.poll() is None:
            try:
                self._request({"action": "shutdown"}, timeout=3)
                self._process.wait(timeout=5)
            except Exception:
                self._process.terminate()
        self._process = None
        self._port = None
        self._loaded = False
        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None


_client: SeedVCClient | None = None


def get_seedvc_client() -> SeedVCClient:
    global _client
    if _client is None:
        _client = SeedVCClient()
    return _client
