from types import SimpleNamespace

import numpy as np
import pytest

from backend.backends import get_model_config
from backend.backends.dots_tts_backend import DotsTTSBackend, _disable_eager_torch_compile


class FakeDotsRuntime:
    def __init__(self):
        self.last_kwargs = None

    def generate(self, **kwargs):
        self.last_kwargs = kwargs
        return {"audio": np.zeros(240, dtype=np.float32), "sample_rate": 24000}


@pytest.mark.asyncio
async def test_dots_tts_passes_reference_text_language_and_seed(tmp_path, monkeypatch):
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"placeholder")
    backend = DotsTTSBackend()
    backend.model = FakeDotsRuntime()

    fake_torch = SimpleNamespace(
        manual_seed=lambda value: None,
        cuda=SimpleNamespace(manual_seed_all=lambda value: None),
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    audio, sample_rate = await backend.generate(
        "你好",
        {"ref_audio": str(reference), "ref_text": "参考文本"},
        language="zh",
        seed=7,
    )

    assert backend.model.last_kwargs == {
        "text": "你好",
        "prompt_audio_path": str(reference),
        "prompt_text": "参考文本",
        "language": "ZH",
        "normalize_text": True,
    }
    assert sample_rate == 24000
    assert audio.shape == (240,)


def test_dots_tts_model_registry():
    config = get_model_config("dots-tts-soar")
    assert config is not None
    assert config.engine == "dots_tts"
    assert len(config.languages) == 24


def test_dots_tts_temporarily_disables_torch_compile(monkeypatch):
    original_compile = object()
    fake_torch = SimpleNamespace(compile=original_compile)
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    with _disable_eager_torch_compile():
        marker = object()
        assert fake_torch.compile(marker, dynamic=False) is marker

    assert fake_torch.compile is original_compile
