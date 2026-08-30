"""Persistent JSON-over-TCP worker for IndexTTS 2.5.

IndexTTS 2.5 pins Python, Transformers, NumPy, and Numba versions that conflict
with Voicebox's other engines. Keeping it in a separate process preserves the
official runtime without destabilizing the main server.
"""

import argparse
import ctypes
import importlib.machinery
import json
import os
import socketserver
import sys
import threading
import time
import traceback
import types
from enum import Enum
from pathlib import Path

_model = None
_model_lock = threading.Lock()


def _configure_utf8_stdio() -> None:
    """Keep upstream diagnostic prints from failing on Windows code pages."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def _configure_runtime_paths() -> None:
    if getattr(sys, "frozen", False):
        shared_runtime = Path(sys.executable).resolve().parents[1] / "_internal"
        if shared_runtime.exists():
            sys.path.append(str(shared_runtime))
            if os.name == "nt":
                os.add_dll_directory(str(shared_runtime))
        return

    repo_root = Path(__file__).resolve().parents[2]
    private_runtime = repo_root / ".indextts-runtime"
    if private_runtime.exists():
        sys.path.insert(0, str(private_runtime))


_configure_utf8_stdio()
_configure_runtime_paths()


def _install_torchvision_shim() -> None:
    """Satisfy Transformers' image enum probe without loading TorchVision."""
    if "torchvision" in sys.modules:
        return

    class InterpolationMode(Enum):
        NEAREST = "nearest"
        NEAREST_EXACT = "nearest-exact"
        BOX = "box"
        BILINEAR = "bilinear"
        HAMMING = "hamming"
        BICUBIC = "bicubic"
        LANCZOS = "lanczos"

    torchvision = types.ModuleType("torchvision")
    transforms = types.ModuleType("torchvision.transforms")
    torchvision_io = types.ModuleType("torchvision.io")
    torchvision.__spec__ = importlib.machinery.ModuleSpec("torchvision", loader=None)
    transforms.__spec__ = importlib.machinery.ModuleSpec(
        "torchvision.transforms", loader=None
    )
    torchvision_io.__spec__ = importlib.machinery.ModuleSpec(
        "torchvision.io", loader=None
    )
    transforms.InterpolationMode = InterpolationMode
    torchvision.transforms = transforms
    torchvision.io = torchvision_io
    sys.modules.update(
        {
            "torchvision": torchvision,
            "torchvision.transforms": transforms,
            "torchvision.io": torchvision_io,
        }
    )


def _install_modelscope_shim() -> None:
    """Provide the one ModelScope API used by IndexTTS without bundling it."""
    if "modelscope" in sys.modules:
        return
    from transformers import AutoModelForCausalLM

    module = types.ModuleType("modelscope")
    module.AutoModelForCausalLM = AutoModelForCausalLM
    sys.modules["modelscope"] = module


_install_torchvision_shim()
_install_modelscope_shim()


def _patch_transformers_lazy_mapping() -> None:
    """Skip unrelated model families omitted from the frozen worker.

    Transformers 4.52 implements ``_LazyAutoMapping.keys()`` by importing the
    configuration module for every registered model family. A normal Python
    installation contains all of them; the compact IndexTTS worker only ships
    the families it uses. Without this guard, loading Qwen3 can fail first on
    an unrelated family such as DeepSeek-V3.
    """
    from transformers.models.auto.auto_factory import _LazyAutoMapping

    if getattr(_LazyAutoMapping.keys, "_voicebox_safe", False):
        return

    def safe_keys(self):
        mapping_keys = []
        for key, name in self._config_mapping.items():
            if key not in self._model_mapping:
                continue
            try:
                mapping_keys.append(self._load_attr_from_module(key, name))
            except (ImportError, ModuleNotFoundError):
                continue
        return mapping_keys + list(self._extra_content.keys())

    safe_keys._voicebox_safe = True
    _LazyAutoMapping.keys = safe_keys


_patch_transformers_lazy_mapping()


def _install_inference_only_dac_namespaces() -> None:
    """Load IndexTTS' quantizer without importing DAC's training toolchain.

    The vendored DAC package eagerly imports ``audiotools`` from both package
    initializers, although IndexTTS inference only needs ``nn.quantize`` and
    ``nn.layers``. Register lightweight namespace packages so Python can load
    those modules directly without TensorBoard and other training-only extras.
    """
    import indextts

    package_root = Path(indextts.__file__).resolve().parent / "s2mel" / "dac"
    for name, path in (
        ("indextts.s2mel.dac", package_root),
        ("indextts.s2mel.dac.nn", package_root / "nn"),
    ):
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        module.__package__ = name
        module.__spec__ = importlib.machinery.ModuleSpec(
            name, loader=None, is_package=True
        )
        sys.modules[name] = module


def _patch_pcm_wav_writer() -> None:
    """Write IndexTTS output with SoundFile instead of TorchCodec.

    Torchaudio 2.9 delegates saving to the optional TorchCodec package. The
    shared Voicebox CUDA runtime already ships SoundFile, which can write the
    same 16-bit PCM WAV without adding another binary codec dependency.
    """
    import soundfile as sf
    import torch
    import indextts.infer_v2_5 as infer_v2_5

    def save_pcm_wav(path, wav, sampling_rate):
        audio = (
            wav.detach()
            .to(device="cpu", dtype=torch.float32)
            .div(32767.0)
            .clamp_(-1.0, 1.0)
            .numpy()
        )
        if audio.ndim == 2:
            audio = audio.T
        sf.write(str(path), audio, sampling_rate, subtype="PCM_16")

    infer_v2_5.save_pcm_wav = save_pcm_wav


def _process_exists(pid: int) -> bool:
    if os.name == "nt":
        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            process_query_limited_information, False, pid
        )
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _load_model(payload: dict) -> dict:
    global _model
    with _model_lock:
        if _model is not None:
            return {"loaded": True}

        import torch
        _install_inference_only_dac_namespaces()
        from huggingface_hub import hf_hub_download
        from indextts.infer_v2_5 import IndexTTS2
        from indextts.utils.model_download import ensure_models_available

        _patch_pcm_wav_writer()

        if not torch.cuda.is_available():
            raise RuntimeError("IndexTTS 2.5 requires an NVIDIA GPU with CUDA")

        model_dir = Path(payload["model_dir"]).resolve()
        config_path = model_dir / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"IndexTTS config not found: {config_path}")

        # IndexTTS keeps W2V-BERT, CAMPPlus, the semantic codec, and BigVGAN
        # outside the main checkpoint repository. Its helper only checks whether
        # the W2V directory is non-empty, so explicitly resume an interrupted
        # weight download before asking it to prepare the remaining dependencies.
        w2v_dir = model_dir / "hf_cache" / "w2v-bert-2.0"
        w2v_weights = (w2v_dir / "model.safetensors", w2v_dir / "pytorch_model.bin")
        if not any(path.is_file() for path in w2v_weights):
            for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
                hf_hub_download(
                    "facebook/w2v-bert-2.0",
                    filename=filename,
                    local_dir=str(w2v_dir),
                )
        ensure_models_available(str(model_dir))

        _model = IndexTTS2(
            cfg_path=str(config_path),
            model_dir=str(model_dir),
            use_bf16=True,
            device="cuda:0",
            use_cuda_kernel=False,
            use_deepspeed=False,
            use_accel=False,
            use_torch_compile=False,
            use_qwen_emo=True,
        )
    return {"loaded": True}


def _generate(payload: dict) -> dict:
    if _model is None:
        raise RuntimeError("IndexTTS 2.5 is not loaded")

    import torch

    seed = payload.get("seed")
    if seed is not None:
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))

    output_path = str(Path(payload["output_path"]).resolve())
    instruct = (payload.get("instruct") or "").strip()
    kwargs = {
        "spk_audio_prompt": payload["reference_audio"],
        "text": payload["text"],
        "output_path": output_path,
        "lang": (payload.get("language") or "ZH").upper(),
        "verbose": False,
        "text_normalization": True,
        "duration_factor": 1.0,
    }
    if instruct:
        kwargs.update({"use_emo_text": True, "emo_text": instruct, "emo_alpha": 0.6})

    with _model_lock:
        result = _model.infer(**kwargs)
    actual_path = result if isinstance(result, str) else output_path
    if not Path(actual_path).exists():
        raise RuntimeError("IndexTTS 2.5 did not create an output file")
    return {"output_path": actual_path}


def _dispatch(payload: dict) -> dict:
    action = payload.get("action")
    if action == "ping":
        return {"ready": True, "loaded": _model is not None}
    if action == "runtime_info":
        import numpy
        import transformers
        from indextts.infer_v2_5 import IndexTTS2

        return {
            "numpy": numpy.__version__,
            "transformers": transformers.__version__,
            "indextts_imported": IndexTTS2 is not None,
        }
    if action == "load":
        return _load_model(payload)
    if action == "generate":
        return _generate(payload)
    if action == "shutdown":
        return {"shutdown": True}
    raise ValueError(f"Unknown action: {action}")


class _RequestHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        raw = self.rfile.readline(8 * 1024 * 1024)
        try:
            payload = json.loads(raw.decode("utf-8"))
            result = _dispatch(payload)
            response = {"ok": True, "result": result}
            if result.get("shutdown"):
                self.server.shutdown_requested = True
        except Exception as exc:
            response = {
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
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

    with _Server(("127.0.0.1", args.port), _RequestHandler) as server:
        if args.parent_pid:
            def _watch_parent() -> None:
                while not server.shutdown_requested:
                    if not _process_exists(args.parent_pid):
                        server.shutdown_requested = True
                        try:
                            with __import__("socket").create_connection(
                                ("127.0.0.1", args.port), timeout=1
                            ):
                                pass
                        except OSError:
                            pass
                        return
                    time.sleep(2)

            threading.Thread(target=_watch_parent, daemon=True).start()
        while not server.shutdown_requested:
            server.handle_request()


if __name__ == "__main__":
    main()
