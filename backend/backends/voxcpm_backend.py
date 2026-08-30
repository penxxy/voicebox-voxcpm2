"""VoxCPM2 backend for the Windows CUDA edition of Voicebox."""

import asyncio
import logging
import os
import platform
from pathlib import Path

import numpy as np

from .base import (
    combine_voice_prompts as _combine_voice_prompts,
    empty_device_cache,
    is_model_cached,
    model_load_progress,
)

logger = logging.getLogger(__name__)

VOXCPM_HF_REPO = "openbmb/VoxCPM2"


class VoxCPM2Backend:
    """VoxCPM2 voice cloning and voice-design backend."""

    def __init__(self):
        self.model = None
        self.model_size = "2B"
        self._device = "cuda"
        self._model_load_lock = asyncio.Lock()

    def is_loaded(self) -> bool:
        return self.model is not None

    def _get_model_path(self, model_size: str = "2B") -> str:
        return os.getenv("VOICEBOX_VOXCPM_MODEL_DIR", VOXCPM_HF_REPO)

    def _is_model_cached(self) -> bool:
        model_path = Path(self._get_model_path())
        if model_path.is_dir():
            return (model_path / "config.json").exists() and (model_path / "model.safetensors").exists()
        return is_model_cached(
            VOXCPM_HF_REPO,
            required_files=["config.json", "model.safetensors"],
        )

    @staticmethod
    def _check_platform() -> None:
        import torch

        if platform.system() != "Windows":
            raise RuntimeError("This VoxCPM2 build currently supports Windows only")
        if not torch.cuda.is_available():
            raise RuntimeError("VoxCPM2 requires an NVIDIA GPU with CUDA in this Voicebox build")

    async def load_model(self, model_size: str = "2B") -> None:
        if self.model is not None:
            return
        async with self._model_load_lock:
            if self.model is not None:
                return
            await asyncio.to_thread(self._load_model_sync)

    def _load_model_sync(self) -> None:
        self._check_platform()
        compile_model = os.getenv("VOICEBOX_VOXCPM_COMPILE", "0") == "1"

        with model_load_progress("voxcpm2", self._is_model_cached()):
            from voxcpm import VoxCPM

            self.model = VoxCPM.from_pretrained(
                self._get_model_path(),
                load_denoiser=False,
                optimize=compile_model,
                device="cuda",
            )

        logger.info("VoxCPM2 loaded on CUDA")

    def unload_model(self) -> None:
        if self.model is None:
            return
        del self.model
        self.model = None
        empty_device_cache(self._device)
        logger.info("VoxCPM2 unloaded")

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

        voice_type = voice_prompt.get("voice_type", "cloned")
        ref_audio = voice_prompt.get("ref_audio")
        ref_text = (voice_prompt.get("ref_text") or "").strip()
        control = (instruct or "").strip()

        if voice_type == "designed":
            design = (voice_prompt.get("design_prompt") or control).strip()
            if design:
                text = f"({design}){text}"
            ref_audio = None
            ref_text = ""
        elif control:
            text = f"({control}){text}"

        if ref_audio and not Path(ref_audio).exists():
            raise FileNotFoundError(f"Reference audio not found: {ref_audio}")

        def _generate_sync() -> tuple[np.ndarray, int]:
            kwargs = {
                "text": text,
                "cfg_value": 2.0,
                "inference_timesteps": 10,
                "seed": seed,
            }
            if ref_audio:
                kwargs["reference_wav_path"] = ref_audio
                # VoxCPM2 exposes controllable cloning and continuation-based
                # high-fidelity cloning as separate modes. Its official CLI
                # rejects --control together with --prompt-text. Combining
                # them can make the control prefix audible while dropping the
                # target text, so prompt continuation is only used when no
                # delivery instruction is present.
                if ref_text and not control:
                    kwargs["prompt_wav_path"] = ref_audio
                    kwargs["prompt_text"] = ref_text

            wav = self.model.generate(**kwargs)
            audio = np.asarray(wav, dtype=np.float32).squeeze()
            sample_rate = int(self.model.tts_model.sample_rate)
            return audio, sample_rate

        return await asyncio.to_thread(_generate_sync)
