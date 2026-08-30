"""dots.tts SOAR backend for the Windows CUDA edition of Voicebox."""

import asyncio
from contextlib import contextmanager
import logging
import os
import platform
import sys
import types
from pathlib import Path

import numpy as np

from .base import (
    combine_voice_prompts as _combine_voice_prompts,
    empty_device_cache,
    is_model_cached,
    model_load_progress,
)

logger = logging.getLogger(__name__)

DOTS_TTS_HF_REPO = "dots-studio/dots.tts-soar"


@contextmanager
def _disable_eager_torch_compile():
    """Prevent dots.tts from compiling flex attention while being imported.

    dots.tts creates a compiled helper at module import time even when runtime
    optimization is disabled. Voicebox's frozen CUDA backend deliberately
    stubs torch._dynamo for compatibility with the other engines, so entering
    torch.compile here fails before the model can load. The uncompiled helper
    is the intended path for the default ``optimize=False`` configuration.
    """
    import torch

    original_compile = torch.compile
    torch.compile = lambda function, *args, **kwargs: function
    try:
        yield
    finally:
        torch.compile = original_compile


def _install_windows_text_normalizer_shim() -> None:
    """Expose wetext's Windows runtime under dots.tts' ``tn`` import path."""
    try:
        from tn.chinese.normalizer import Normalizer

        return
    except ImportError:
        from wetext import Normalizer

    tn = types.ModuleType("tn")
    chinese = types.ModuleType("tn.chinese")
    english = types.ModuleType("tn.english")
    chinese_normalizer = types.ModuleType("tn.chinese.normalizer")
    english_normalizer = types.ModuleType("tn.english.normalizer")
    chinese_normalizer.Normalizer = Normalizer
    english_normalizer.Normalizer = Normalizer
    sys.modules.update(
        {
            "tn": tn,
            "tn.chinese": chinese,
            "tn.english": english,
            "tn.chinese.normalizer": chinese_normalizer,
            "tn.english.normalizer": english_normalizer,
        }
    )


class DotsTTSBackend:
    """Zero-shot voice cloning with dots.tts SOAR."""

    def __init__(self):
        self.model = None
        self.model_size = "SOAR"
        self._device = "cuda"
        self._model_load_lock = asyncio.Lock()

    def is_loaded(self) -> bool:
        return self.model is not None

    def _get_model_path(self) -> str:
        return os.getenv("VOICEBOX_DOTS_TTS_MODEL_DIR", DOTS_TTS_HF_REPO)

    def _is_model_cached(self) -> bool:
        model_path = Path(self._get_model_path())
        if model_path.is_dir():
            return (model_path / "config.json").exists() and (model_path / "model.safetensors").exists()
        return is_model_cached(
            DOTS_TTS_HF_REPO,
            required_files=["config.json", "model.safetensors", "vocoder.safetensors"],
        )

    @staticmethod
    def _check_platform() -> None:
        import torch

        if platform.system() != "Windows":
            raise RuntimeError("This dots.tts build currently supports Windows only")
        if not torch.cuda.is_available():
            raise RuntimeError("dots.tts requires an NVIDIA GPU with CUDA in this Voicebox build")

    async def load_model(self) -> None:
        if self.model is not None:
            return
        async with self._model_load_lock:
            if self.model is not None:
                return
            await asyncio.to_thread(self._load_model_sync)

    def _load_model_sync(self) -> None:
        self._check_platform()
        optimize = os.getenv("VOICEBOX_DOTS_TTS_COMPILE", "0") == "1"
        max_generate_length = int(os.getenv("VOICEBOX_DOTS_TTS_MAX_PATCHES", "500"))

        with model_load_progress("dots-tts-soar", self._is_model_cached()):
            _install_windows_text_normalizer_shim()
            with _disable_eager_torch_compile():
                from dots_tts.runtime import DotsTtsRuntime

                self.model = DotsTtsRuntime.from_pretrained(
                    self._get_model_path(),
                    precision="bfloat16",
                    optimize=optimize,
                    max_generate_length=max_generate_length,
                )

        logger.info("dots.tts SOAR loaded on CUDA")

    def unload_model(self) -> None:
        if self.model is None:
            return
        del self.model
        self.model = None
        empty_device_cache(self._device)
        logger.info("dots.tts SOAR unloaded")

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
        ref_text = (voice_prompt.get("ref_text") or "").strip()
        if not ref_audio:
            raise ValueError("dots.tts requires a cloned voice profile with reference audio")
        if not Path(ref_audio).exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_audio}")

        def _generate_sync() -> tuple[np.ndarray, int]:
            if seed is not None:
                import torch

                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)

            result = self.model.generate(
                text=text,
                prompt_audio_path=ref_audio,
                prompt_text=ref_text or None,
                language=language.upper() if language else "auto_detect",
                normalize_text=True,
            )
            raw_audio = result["audio"]
            if hasattr(raw_audio, "detach"):
                import torch

                raw_audio = raw_audio.detach().to(device="cpu", dtype=torch.float32).numpy()
            audio = np.asarray(raw_audio, dtype=np.float32).squeeze()
            return audio, int(result["sample_rate"])

        return await asyncio.to_thread(_generate_sync)
