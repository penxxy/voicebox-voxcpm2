import numpy as np
import pytest
import soundfile as sf
from unittest.mock import MagicMock

from backend.backends import get_model_config
from backend.backends.indextts_backend import IndexTTS25Backend


@pytest.mark.asyncio
async def test_indextts_generate_uses_worker_and_emotion_instruction(tmp_path, monkeypatch):
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"placeholder")
    backend = IndexTTS25Backend()
    backend.model = True
    backend._process = type("Process", (), {"poll": lambda self: None})()

    captured = {}

    def fake_request(payload, timeout=None):
        captured.update(payload)
        sf.write(payload["output_path"], np.zeros(320, dtype=np.float32), 32000)
        return {"output_path": payload["output_path"]}

    monkeypatch.setattr(backend, "_request", fake_request)

    audio, sample_rate = await backend.generate(
        "你好",
        {"ref_audio": str(reference), "ref_text": "参考文本"},
        language="zh",
        seed=11,
        instruct="克制而好奇",
    )

    assert captured["action"] == "generate"
    assert captured["text"] == "你好"
    assert captured["language"] == "zh"
    assert captured["instruct"] == "克制而好奇"
    assert captured["seed"] == 11
    assert sample_rate == 32000
    assert audio.shape == (320,)


def test_indextts_model_registry():
    config = get_model_config("indextts-2.5")
    assert config is not None
    assert config.engine == "indextts"
    assert config.supports_instruct is True
    assert config.languages == ["zh", "en", "ja", "es", "ar"]


def test_indextts_worker_is_started_in_utf8_mode(tmp_path, monkeypatch):
    backend = IndexTTS25Backend()
    backend._port = None
    process = MagicMock()
    process.poll.return_value = None
    captured = {}

    def fake_popen(*args, **kwargs):
        captured.update(kwargs)
        return process

    monkeypatch.setattr("backend.backends.indextts_backend.subprocess.Popen", fake_popen)
    monkeypatch.setattr(backend, "_find_free_port", lambda: 54321)
    monkeypatch.setattr(backend, "_worker_command", lambda port: ["worker.exe"])
    monkeypatch.setattr(backend, "_request", lambda payload, timeout=None: {"result": "pong"})

    backend._start_worker()

    assert captured["env"]["PYTHONIOENCODING"] == "utf-8"
    assert captured["env"]["PYTHONUTF8"] == "1"
    backend._log_handle.close()
