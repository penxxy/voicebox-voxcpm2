"""Application service for Seed-VC conversion jobs."""

import asyncio
import logging
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from .. import config, models
from ..backends import unload_all_tts_backends
from ..database import (
    Capture,
    Generation,
    ProfileSample,
    VoiceConversion,
)
from ..database import session as database_session
from ..services.task_queue import create_background_task
from . import storage
from .seedvc_client import get_seedvc_client

logger = logging.getLogger(__name__)

_tasks: dict[str, asyncio.Task] = {}
_active_conversion_id: str | None = None


def _response(row: VoiceConversion) -> models.VoiceConversionResponse:
    return models.VoiceConversionResponse.model_validate(row)


def _resolve_existing_source(kind: str, source_id: str, db: Session) -> Path:
    if kind == "capture":
        row = db.query(Capture).filter(Capture.id == source_id).first()
    elif kind == "generation":
        row = db.query(Generation).filter(Generation.id == source_id).first()
    else:
        raise ValueError("source_kind must be upload, capture, or generation")
    if row is None or not row.audio_path:
        raise ValueError(f"Selected {kind} audio was not found")
    path = config.resolve_storage_path(row.audio_path)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Selected {kind} audio file is missing")
    return path


def _resolve_sample(sample_id: str, db: Session) -> tuple[Path, ProfileSample]:
    sample = db.query(ProfileSample).filter(ProfileSample.id == sample_id).first()
    if sample is None:
        raise ValueError("Selected voice sample was not found")
    path = config.resolve_storage_path(sample.audio_path)
    if path is None or not path.is_file():
        raise FileNotFoundError("Selected voice sample file is missing")
    return path, sample


def create_conversion(
    *,
    db: Session,
    source_upload: tuple[str, bytes] | None,
    source_kind: str,
    source_id: str | None,
    target_upload: tuple[str, bytes] | None,
    target_sample_id: str | None,
    mode: str,
    quality: str,
    similarity: float,
    intelligibility: float,
    length_adjust: float,
) -> models.VoiceConversionResponse:
    if mode not in {"timbre", "timbre_and_style"}:
        raise ValueError("mode must be timbre or timbre_and_style")
    quality_steps = {"fast": 10, "balanced": 30, "fine": 50}
    if quality not in quality_steps:
        raise ValueError("quality must be fast, balanced, or fine")
    conversion_id = str(uuid.uuid4())
    try:
        if source_upload:
            source_path = storage.save_upload(conversion_id, "source", *source_upload)
            resolved_source_kind = "upload"
        elif source_id:
            source_path = storage.copy_audio(
                conversion_id,
                "source",
                _resolve_existing_source(source_kind, source_id, db),
            )
            resolved_source_kind = source_kind
        else:
            raise ValueError("Choose or upload source audio")

        target_profile_id = None
        if target_upload:
            target_path = storage.save_upload(conversion_id, "target", *target_upload)
            resolved_target_kind = "upload"
        elif target_sample_id:
            sample_path, sample = _resolve_sample(target_sample_id, db)
            target_path = storage.copy_audio(conversion_id, "target", sample_path)
            target_profile_id = sample.profile_id
            resolved_target_kind = "profile_sample"
        else:
            raise ValueError("Choose a voice sample or upload target audio")

        source_duration = storage.duration_seconds(source_path)
        target_duration = storage.duration_seconds(target_path)
        if target_duration < 1:
            raise ValueError("Target voice sample must be at least 1 second")
        if target_duration > 30:
            raise ValueError("Target voice sample must be 30 seconds or shorter")
        if source_duration > 30 * 60:
            raise ValueError("Source audio must be 30 minutes or shorter")

        parameters = {
            "quality": quality,
            "diffusion_steps": quality_steps[quality],
            "similarity": similarity,
            "intelligibility": intelligibility,
            "length_adjust": length_adjust,
        }
        row = VoiceConversion(
            id=conversion_id,
            source_kind=resolved_source_kind,
            source_id=source_id,
            source_audio_path=config.to_storage_path(source_path),
            target_kind=resolved_target_kind,
            target_profile_id=target_profile_id,
            target_sample_id=target_sample_id,
            target_audio_path=config.to_storage_path(target_path),
            mode=mode,
            parameters=parameters,
            status="queued",
            stage="queued",
            progress=0,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    except Exception:
        storage.remove_conversion_files(conversion_id)
        raise

    task = create_background_task(run_conversion(conversion_id))
    _tasks[conversion_id] = task
    task.add_done_callback(lambda _: _tasks.pop(conversion_id, None))
    return _response(row)


async def run_conversion(conversion_id: str) -> None:
    global _active_conversion_id
    db = database_session.SessionLocal()
    row = db.query(VoiceConversion).filter(VoiceConversion.id == conversion_id).first()
    if row is None:
        db.close()
        return
    try:
        row.status, row.stage, row.progress = "running", "loading_model", 10
        db.commit()
        unload_all_tts_backends()
        client = get_seedvc_client()
        await client.ensure_loaded()
        row.stage, row.progress = "converting", 45
        db.commit()

        source = config.resolve_storage_path(row.source_audio_path)
        target = config.resolve_storage_path(row.target_audio_path)
        if source is None or target is None:
            raise FileNotFoundError("Conversion input is missing")
        destination = storage.output_path(conversion_id)
        params = row.parameters or {}
        _active_conversion_id = conversion_id
        try:
            await client.convert(
                {
                    "source_audio_path": str(source),
                    "target_audio_path": str(target),
                    "output_path": str(destination),
                    "diffusion_steps": params.get("diffusion_steps", 30),
                    "similarity": params.get("similarity", 0.7),
                    "intelligibility": params.get("intelligibility", 0.0),
                    "length_adjust": params.get("length_adjust", 1.0),
                    "convert_style": row.mode == "timbre_and_style",
                }
            )
        finally:
            if _active_conversion_id == conversion_id:
                _active_conversion_id = None
        row.output_audio_path = config.to_storage_path(destination)
        row.duration = storage.duration_seconds(destination)
        row.status, row.stage, row.progress, row.error = "completed", "completed", 100, None
        db.commit()
    except asyncio.CancelledError:
        row.status, row.stage, row.error = "cancelled", "cancelled", None
        db.commit()
        raise
    except Exception as exc:
        logger.exception("Voice conversion %s failed", conversion_id)
        row.status, row.stage, row.error = "failed", "failed", str(exc)
        db.commit()
    finally:
        db.close()


def list_conversions(db: Session, limit: int, offset: int) -> models.VoiceConversionListResponse:
    total = db.query(VoiceConversion).count()
    rows = (
        db.query(VoiceConversion)
        .order_by(VoiceConversion.created_at.desc())
        .limit(limit)
        .offset(offset)
        .all()
    )
    return models.VoiceConversionListResponse(items=[_response(row) for row in rows], total=total)


def get_conversion(conversion_id: str, db: Session) -> VoiceConversion | None:
    return db.query(VoiceConversion).filter(VoiceConversion.id == conversion_id).first()


def cancel_conversion(conversion_id: str, db: Session) -> bool:
    row = get_conversion(conversion_id, db)
    if row is None or row.status not in {"queued", "running"}:
        return False
    if task := _tasks.get(conversion_id):
        task.cancel()
    if _active_conversion_id == conversion_id:
        get_seedvc_client().stop()
    row.status, row.stage, row.error = "cancelled", "cancelled", None
    db.commit()
    return True


def delete_conversion(conversion_id: str, db: Session) -> bool:
    row = get_conversion(conversion_id, db)
    if row is None:
        return False
    if row.status in {"queued", "running"}:
        cancel_conversion(conversion_id, db)
    db.delete(row)
    db.commit()
    storage.remove_conversion_files(conversion_id)
    return True
