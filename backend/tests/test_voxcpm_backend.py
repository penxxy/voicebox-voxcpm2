from types import SimpleNamespace

import numpy as np
import pytest

from backend.backends import get_model_config
from backend.backends.voxcpm_backend import VoxCPM2Backend
from backend.services.profiles import _validate_profile_fields


class FakeVoxCPM:
    def __init__(self):
        self.tts_model = SimpleNamespace(sample_rate=48000)
        self.last_kwargs = None

    def generate(self, **kwargs):
        self.last_kwargs = kwargs
        return np.zeros(480, dtype=np.float32)


@pytest.mark.asyncio
async def test_designed_voice_prepends_design_prompt():
    backend = VoxCPM2Backend()
    backend.model = FakeVoxCPM()

    audio, sample_rate = await backend.generate(
        "Hello",
        {"voice_type": "designed", "design_prompt": "warm and calm"},
    )

    assert backend.model.last_kwargs["text"] == "(warm and calm)Hello"
    assert "reference_wav_path" not in backend.model.last_kwargs
    assert sample_rate == 48000
    assert audio.shape == (480,)


@pytest.mark.asyncio
async def test_cloned_voice_passes_reference_and_delivery_instruction(tmp_path):
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"placeholder")
    backend = VoxCPM2Backend()
    backend.model = FakeVoxCPM()

    await backend.generate(
        "Hello",
        {
            "voice_type": "cloned",
            "ref_audio": str(reference),
            "ref_text": "Reference words",
        },
        instruct="speak slowly",
    )

    kwargs = backend.model.last_kwargs
    assert kwargs["text"] == "(speak slowly)Hello"
    assert kwargs["reference_wav_path"] == str(reference)
    assert "prompt_wav_path" not in kwargs
    assert "prompt_text" not in kwargs


@pytest.mark.asyncio
async def test_cloned_voice_uses_hifi_continuation_without_instruction(tmp_path):
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"placeholder")
    backend = VoxCPM2Backend()
    backend.model = FakeVoxCPM()

    await backend.generate(
        "Hello",
        {
            "voice_type": "cloned",
            "ref_audio": str(reference),
            "ref_text": "Reference words",
        },
    )

    kwargs = backend.model.last_kwargs
    assert kwargs["text"] == "Hello"
    assert kwargs["reference_wav_path"] == str(reference)
    assert kwargs["prompt_wav_path"] == str(reference)
    assert kwargs["prompt_text"] == "Reference words"


def test_voxcpm_model_registry_exposes_full_language_set_and_instruct():
    config = get_model_config("voxcpm2")

    assert config is not None
    assert config.engine == "voxcpm"
    assert config.supports_instruct is True
    assert len(config.languages) == 30
    assert {"zh", "en", "my", "km", "lo", "tl", "th", "vi"}.issubset(config.languages)


def test_designed_profile_requires_prompt_and_voxcpm_engine():
    assert (
        _validate_profile_fields(
            voice_type="designed",
            preset_engine=None,
            preset_voice_id=None,
            design_prompt=None,
            default_engine="voxcpm",
        )
        == "Designed profiles require a design_prompt"
    )
    assert (
        _validate_profile_fields(
            voice_type="designed",
            preset_engine=None,
            preset_voice_id=None,
            design_prompt="a clear documentary narrator",
            default_engine="voxcpm",
        )
        is None
    )
    assert (
        _validate_profile_fields(
            voice_type="designed",
            preset_engine=None,
            preset_voice_id=None,
            design_prompt="a clear documentary narrator",
            default_engine="qwen",
        )
        == "Designed profiles must use VoxCPM2 as default_engine"
    )
