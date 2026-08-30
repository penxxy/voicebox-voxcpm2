"""File storage and audio validation for voice conversion."""

import shutil
from pathlib import Path

import librosa

from .. import config

ALLOWED_AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".webm"}
MAX_UPLOAD_BYTES = 300 * 1024 * 1024


def conversion_dir(conversion_id: str) -> Path:
    path = config.get_voice_conversions_dir() / conversion_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def validate_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        raise ValueError(f"Unsupported audio format: {suffix or 'unknown'}")
    return suffix


def save_upload(conversion_id: str, role: str, filename: str, content: bytes) -> Path:
    if not content:
        raise ValueError(f"{role.capitalize()} audio is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Audio file exceeds the 300 MB limit")
    suffix = validate_suffix(filename)
    path = conversion_dir(conversion_id) / f"{role}{suffix}"
    path.write_bytes(content)
    return path


def copy_audio(conversion_id: str, role: str, source: Path) -> Path:
    if not source.is_file():
        raise FileNotFoundError(f"Audio file not found: {source}")
    suffix = validate_suffix(source.name)
    destination = conversion_dir(conversion_id) / f"{role}{suffix}"
    shutil.copy2(source, destination)
    return destination


def output_path(conversion_id: str) -> Path:
    return conversion_dir(conversion_id) / "converted.wav"


def duration_seconds(path: Path) -> float:
    duration = float(librosa.get_duration(path=str(path)))
    if duration <= 0:
        raise ValueError(f"Could not read audio duration: {path.name}")
    return duration


def remove_conversion_files(conversion_id: str) -> None:
    shutil.rmtree(config.get_voice_conversions_dir() / conversion_id, ignore_errors=True)
