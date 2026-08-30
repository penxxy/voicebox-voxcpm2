"""Persistent JSON-over-TCP worker for Seed-VC V2 voice conversion."""

import argparse
import ctypes
import json
import os
import socketserver
import sys
import threading
import time
import traceback
from pathlib import Path

_model = None
_device = None
_dtype = None
_lock = threading.Lock()


def _configure_runtime() -> None:
    # Import Voicebox's CUDA stack first; the optional private runtime only
    # fills small source-development dependencies.
    import torch  # noqa: F401
    import torchaudio  # noqa: F401
    import transformers  # noqa: F401
    import numpy  # noqa: F401
    import scipy  # noqa: F401
    import librosa  # noqa: F401

    if runtime := os.getenv("VOICEBOX_SEEDVC_RUNTIME"):
        path = Path(runtime)
        if path.exists():
            sys.path.append(str(path))


_configure_runtime()


def _process_exists(pid: int) -> bool:
    if os.name == "nt":
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _load(payload: dict) -> dict:
    global _model, _device, _dtype
    with _lock:
        if _model is not None:
            return {"loaded": True}
        import torch
        import yaml
        from hydra.utils import instantiate
        from omegaconf import DictConfig

        if not torch.cuda.is_available():
            raise RuntimeError("Seed-VC V2 requires an NVIDIA GPU with CUDA")
        source_dir = Path(payload["source_dir"]).resolve()
        config_path = source_dir / "configs" / "v2" / "vc_wrapper.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"Seed-VC config not found: {config_path}")
        sys.path.insert(0, str(source_dir))
        cache_dir = Path(payload["cache_dir"]).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(cache_dir)

        cfg = DictConfig(yaml.safe_load(config_path.read_text(encoding="utf-8")))
        model = instantiate(cfg)
        model.load_checkpoints()
        _device = torch.device("cuda")
        _dtype = torch.float16
        model.to(_device)
        model.eval()
        model.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=_dtype, device=_device)
        _model = model
    return {"loaded": True}


def _convert(payload: dict) -> dict:
    if _model is None:
        raise RuntimeError("Seed-VC model is not loaded")
    import soundfile as sf

    output_path = Path(payload["output_path"]).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "source_audio_path": str(Path(payload["source_audio_path"]).resolve()),
        "target_audio_path": str(Path(payload["target_audio_path"]).resolve()),
        "diffusion_steps": int(payload.get("diffusion_steps", 30)),
        "length_adjust": float(payload.get("length_adjust", 1.0)),
        "intelligebility_cfg_rate": float(payload.get("intelligibility", 0.0)),
        "similarity_cfg_rate": float(payload.get("similarity", 0.7)),
        "top_p": float(payload.get("top_p", 0.9)),
        "temperature": float(payload.get("temperature", 1.0)),
        "repetition_penalty": float(payload.get("repetition_penalty", 1.0)),
        "convert_style": bool(payload.get("convert_style", False)),
        "anonymization_only": False,
        "device": _device,
        "dtype": _dtype,
        "stream_output": True,
    }
    full_audio = None
    with _lock:
        for _, full_audio in _model.convert_voice_with_streaming(**kwargs):
            pass
    if full_audio is None:
        raise RuntimeError("Seed-VC produced no audio")
    sample_rate, audio = full_audio
    sf.write(str(output_path), audio, int(sample_rate), subtype="PCM_16")
    return {"output_path": str(output_path), "sample_rate": int(sample_rate)}


def _dispatch(payload: dict) -> dict:
    action = payload.get("action")
    if action == "ping":
        return {"ready": True, "loaded": _model is not None}
    if action == "load":
        return _load(payload)
    if action == "convert":
        return _convert(payload)
    if action == "shutdown":
        return {"shutdown": True}
    raise ValueError(f"Unknown action: {action}")


class _Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        raw = self.rfile.readline(8 * 1024 * 1024)
        try:
            result = _dispatch(json.loads(raw.decode("utf-8")))
            response = {"ok": True, "result": result}
            if result.get("shutdown"):
                self.server.shutdown_requested = True
        except Exception as exc:
            response = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        self.wfile.write((json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8"))


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    shutdown_requested = False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--parent-pid", type=int)
    args = parser.parse_args()
    with _Server(("127.0.0.1", args.port), _Handler) as server:
        if args.parent_pid:
            def watch_parent() -> None:
                while not server.shutdown_requested:
                    if not _process_exists(args.parent_pid):
                        server.shutdown_requested = True
                        try:
                            with __import__("socket").create_connection(("127.0.0.1", args.port), timeout=1):
                                pass
                        except OSError:
                            pass
                        return
                    time.sleep(2)
            threading.Thread(target=watch_parent, daemon=True).start()
        while not server.shutdown_requested:
            server.handle_request()


if __name__ == "__main__":
    main()
