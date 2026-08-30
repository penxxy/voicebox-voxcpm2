import asyncio

import numpy as np
import pytest
import soundfile as sf

from backend import config
from backend.database import init_db
from backend.database import session
from backend.voice_conversion import service


class FakeSeedVCClient:
    loaded = True

    async def ensure_loaded(self):
        return None

    async def convert(self, payload):
        sf.write(payload["output_path"], np.zeros(2205, dtype=np.float32), 22050)
        return {"output_path": payload["output_path"], "sample_rate": 22050}

    def stop(self):
        return None


def make_wav(path, seconds=2):
    sf.write(path, np.zeros(int(22050 * seconds), dtype=np.float32), 22050)


@pytest.mark.asyncio
async def test_voice_conversion_is_persisted_and_completed(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config.set_data_dir(data_dir)
    init_db()
    source = tmp_path / "source.wav"
    target = tmp_path / "target.wav"
    make_wav(source)
    make_wav(target, seconds=3)

    fake = FakeSeedVCClient()
    monkeypatch.setattr(service, "get_seedvc_client", lambda: fake)
    monkeypatch.setattr(service, "unload_all_tts_backends", lambda: None)

    db = session.SessionLocal()
    result = service.create_conversion(
        db=db,
        source_upload=(source.name, source.read_bytes()),
        source_kind="upload",
        source_id=None,
        target_upload=(target.name, target.read_bytes()),
        target_sample_id=None,
        mode="timbre",
        quality="balanced",
        similarity=0.7,
        intelligibility=0.7,
        length_adjust=1.0,
    )
    db.close()

    task = service._tasks[result.id]
    await asyncio.wait_for(task, timeout=5)

    db = session.SessionLocal()
    row = service.get_conversion(result.id, db)
    assert row.status == "completed"
    assert row.progress == 100
    output = config.resolve_storage_path(row.output_audio_path)
    assert output is not None and output.is_file()
    db.close()


@pytest.mark.asyncio
async def test_target_reference_must_be_between_one_and_thirty_seconds(tmp_path, monkeypatch):
    config.set_data_dir(tmp_path / "data")
    init_db()
    source = tmp_path / "source.wav"
    target = tmp_path / "short.wav"
    make_wav(source)
    make_wav(target, seconds=0.5)

    monkeypatch.setattr(service, "get_seedvc_client", lambda: FakeSeedVCClient())
    db = session.SessionLocal()
    with pytest.raises(ValueError, match="at least 1 second"):
        service.create_conversion(
            db=db,
            source_upload=(source.name, source.read_bytes()),
            source_kind="upload",
            source_id=None,
            target_upload=(target.name, target.read_bytes()),
            target_sample_id=None,
            mode="timbre",
            quality="fast",
            similarity=0.7,
            intelligibility=0.7,
            length_adjust=1.0,
        )
    db.close()


def test_seedvc_is_registered_as_conversion_model_not_tts():
    from backend.backends import get_model_config, get_tts_model_configs

    model = get_model_config("seed-vc-v2")
    assert model is not None
    assert model.engine == "seedvc"
    assert all(item.engine != "seedvc" for item in get_tts_model_configs())
