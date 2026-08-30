"""IndexTTS 2.5 backend using an isolated persistent worker process."""

import asyncio
import json
import logging
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from .base import combine_voice_prompts as _combine_voice_prompts, is_model_cached, model_load_progress

logger = logging.getLogger(__name__)

INDEXTTS_HF_REPO = "IndexTeam/IndexTTS-2.5"


class IndexTTS25Backend:
    """Voice cloning and text-guided emotion control with IndexTTS 2.5."""

    def __init__(self):
        self.model = None
        self.model_size = "2.5"
        self._model_load_lock = asyncio.Lock()
        self._process: subprocess.Popen | None = None
        self._port: int | None = None
        self._log_handle = None

    def is_loaded(self) -> bool:
        return bool(self.model and self._process and self._process.poll() is None)

    def _get_model_path(self) -> str:
        return os.getenv("VOICEBOX_INDEXTTS_MODEL_DIR", INDEXTTS_HF_REPO)

    def _is_model_cached(self) -> bool:
        model_path = Path(self._get_model_path())
        if model_path.is_dir():
            return (model_path / "config.yaml").exists() and (model_path / "gpt.pth").exists()
        return is_model_cached(
            INDEXTTS_HF_REPO,
            required_files=["config.yaml", "gpt.pth", "codec.pth", "s2mel.pth"],
        )

    def _resolve_model_path(self) -> str:
        configured = Path(self._get_model_path())
        if configured.is_dir():
            return str(configured.resolve())

        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id=INDEXTTS_HF_REPO)

    @staticmethod
    def _find_free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    @staticmethod
    def _worker_command(port: int) -> list[str]:
        explicit = os.getenv("VOICEBOX_INDEXTTS_WORKER")
        if explicit:
            return [explicit, "--port", str(port), "--parent-pid", str(os.getpid())]

        executable_dir = Path(sys.executable).resolve().parent
        packaged = executable_dir / "indextts-worker" / "indextts-worker.exe"
        if packaged.exists():
            return [
                str(packaged),
                "--port",
                str(port),
                "--parent-pid",
                str(os.getpid()),
            ]

        repo_root = Path(__file__).resolve().parents[2]
        worker = repo_root / "backend" / "workers" / "indextts_worker.py"
        private_runtime = repo_root / ".indextts-runtime"
        if worker.exists() and private_runtime.exists():
            return [
                sys.executable,
                str(worker),
                "--port",
                str(port),
                "--parent-pid",
                str(os.getpid()),
            ]

        raise RuntimeError(
            "IndexTTS 2.5 worker runtime is not installed. Run the IndexTTS worker setup step first."
        )

    def _request(self, payload: dict, timeout: float | None = None) -> dict:
        if self._port is None:
            raise RuntimeError("IndexTTS 2.5 worker is not running")
        timeout = timeout or float(os.getenv("VOICEBOX_INDEXTTS_TIMEOUT", "900"))
        with socket.create_connection(("127.0.0.1", self._port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            stream = sock.makefile("rwb")
            stream.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            stream.flush()
            response = json.loads(stream.readline().decode("utf-8"))
        if not response.get("ok"):
            detail = response.get("traceback") or response.get("error") or "Unknown worker error"
            raise RuntimeError(f"IndexTTS 2.5 worker failed:\n{detail}")
        return response["result"]

    def _start_worker(self) -> None:
        if self._process and self._process.poll() is None:
            return

        self._port = self._find_free_port()
        log_path = Path(tempfile.gettempdir()) / "voicebox-indextts-worker.log"
        self._log_handle = log_path.open("a", encoding="utf-8")
        worker_env = os.environ.copy()
        worker_env["PYTHONIOENCODING"] = "utf-8"
        worker_env["PYTHONUTF8"] = "1"
        self._process = subprocess.Popen(
            self._worker_command(self._port),
            stdin=subprocess.DEVNULL,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            env=worker_env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        deadline = time.monotonic() + 60
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(f"IndexTTS worker exited early. See {log_path}")
            try:
                self._request({"action": "ping"}, timeout=2)
                return
            except (OSError, RuntimeError, json.JSONDecodeError) as exc:
                last_error = exc
                time.sleep(0.25)
        raise RuntimeError(f"IndexTTS worker did not start: {last_error}. See {log_path}")

    async def load_model(self) -> None:
        if self.is_loaded():
            return
        async with self._model_load_lock:
            if self.is_loaded():
                return
            await asyncio.to_thread(self._load_model_sync)

    def _load_model_sync(self) -> None:
        with model_load_progress("indextts-2.5", self._is_model_cached()):
            model_path = self._resolve_model_path()
            self._start_worker()
            self._request({"action": "load", "model_dir": model_path})
        self.model = True
        logger.info("IndexTTS 2.5 loaded in isolated CUDA worker")

    def unload_model(self) -> None:
        if self._process and self._process.poll() is None:
            try:
                self._request({"action": "shutdown"}, timeout=5)
                self._process.wait(timeout=10)
            except Exception:
                self._process.terminate()
        self._process = None
        self._port = None
        self.model = None
        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None
        logger.info("IndexTTS 2.5 worker unloaded")

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> tuple[dict, bool]:
        return {
            "voice_type": "cloned",
            "ref_audio": str(audio_path),
            "ref_text": reference_text.strip(),
        }, False

    async def combine_voice_prompts(
        self,
        audio_paths: list[str],
        reference_texts: list[str],
    ) -> tuple[np.ndarray, str]:
        return await _combine_voice_prompts(audio_paths, reference_texts, sample_rate=24000)

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "zh",
        seed: int | None = None,
        instruct: str | None = None,
    ) -> tuple[np.ndarray, int]:
        await self.load_model()
        ref_audio = voice_prompt.get("ref_audio")
        if not ref_audio:
            raise ValueError("IndexTTS 2.5 requires a cloned voice profile with reference audio")
        if not Path(ref_audio).exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_audio}")

        fd, output_path = tempfile.mkstemp(prefix="voicebox-indextts-", suffix=".wav")
        os.close(fd)
        Path(output_path).unlink(missing_ok=True)
        try:
            result = await asyncio.to_thread(
                self._request,
                {
                    "action": "generate",
                    "text": text,
                    "reference_audio": str(ref_audio),
                    "language": language,
                    "instruct": instruct,
                    "seed": seed,
                    "output_path": output_path,
                },
            )
            audio, sample_rate = sf.read(result["output_path"], dtype="float32", always_2d=False)
            return np.asarray(audio, dtype=np.float32).squeeze(), int(sample_rate)
        finally:
            Path(output_path).unlink(missing_ok=True)
