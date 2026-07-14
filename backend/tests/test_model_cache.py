from huggingface_hub import constants as hf_constants

from backend.backends.base import is_model_cached


def test_complete_snapshot_wins_over_stale_incomplete_blob(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--openbmb--VoxCPM2"
    snapshot = repo / "snapshots" / "revision"
    blobs = repo / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"complete")
    (blobs / "old-download.incomplete").write_bytes(b"partial")

    assert is_model_cached("openbmb/VoxCPM2") is True


def test_incomplete_blob_without_snapshot_weights_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    blobs = tmp_path / "models--openbmb--VoxCPM2" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "active-download.incomplete").write_bytes(b"partial")

    assert is_model_cached("openbmb/VoxCPM2") is False
