"""HTTP API for Seed-VC voice conversion."""

import asyncio
import json
import mimetypes

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from .. import config, models
from ..database import get_db
from ..database import session as database_session
from ..voice_conversion import service, storage

router = APIRouter(prefix="/voice-conversions", tags=["voice-conversion"])


async def _read_upload(file: UploadFile | None) -> tuple[str, bytes] | None:
    if file is None:
        return None
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(1024 * 1024):
        total += len(chunk)
        if total > storage.MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio file exceeds the 300 MB limit")
        chunks.append(chunk)
    return file.filename or "audio.wav", b"".join(chunks)


@router.post("", response_model=models.VoiceConversionResponse, status_code=202)
async def create_voice_conversion(
    source_file: UploadFile | None = File(None),
    source_kind: str = Form("upload"),
    source_id: str | None = Form(None),
    target_file: UploadFile | None = File(None),
    target_sample_id: str | None = Form(None),
    mode: str = Form("timbre"),
    quality: str = Form("balanced"),
    similarity: float = Form(0.7),
    intelligibility: float = Form(0.0),
    length_adjust: float = Form(1.0),
    db: Session = Depends(get_db),
):
    if not 0 <= similarity <= 1 or not 0 <= intelligibility <= 1:
        raise HTTPException(status_code=400, detail="CFG values must be between 0 and 1")
    if not 0.5 <= length_adjust <= 2:
        raise HTTPException(status_code=400, detail="length_adjust must be between 0.5 and 2")
    try:
        return service.create_conversion(
            db=db,
            source_upload=await _read_upload(source_file),
            source_kind=source_kind,
            source_id=source_id,
            target_upload=await _read_upload(target_file),
            target_sample_id=target_sample_id,
            mode=mode,
            quality=quality,
            similarity=similarity,
            intelligibility=intelligibility,
            length_adjust=length_adjust,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("", response_model=models.VoiceConversionListResponse)
async def list_voice_conversions(
    limit: int = 30,
    offset: int = 0,
    db: Session = Depends(get_db),
):
    if not 1 <= limit <= 100 or offset < 0:
        raise HTTPException(status_code=400, detail="Invalid pagination")
    return service.list_conversions(db, limit, offset)


@router.get("/{conversion_id}", response_model=models.VoiceConversionResponse)
async def get_voice_conversion(conversion_id: str, db: Session = Depends(get_db)):
    row = service.get_conversion(conversion_id, db)
    if row is None:
        raise HTTPException(status_code=404, detail="Voice conversion not found")
    return models.VoiceConversionResponse.model_validate(row)


@router.get("/{conversion_id}/events")
async def voice_conversion_events(conversion_id: str):
    async def events():
        last = None
        while True:
            db = database_session.SessionLocal()
            try:
                row = service.get_conversion(conversion_id, db)
                if row is None:
                    yield "event: error\ndata: {\"detail\":\"not found\"}\n\n"
                    return
                payload = models.VoiceConversionResponse.model_validate(row).model_dump(mode="json")
            finally:
                db.close()
            encoded = json.dumps(payload, ensure_ascii=False)
            if encoded != last:
                yield f"data: {encoded}\n\n"
                last = encoded
            if payload["status"] in {"completed", "failed", "cancelled"}:
                return
            await asyncio.sleep(0.4)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _audio_response(conversion_id: str, role: str, db: Session):
    row = service.get_conversion(conversion_id, db)
    if row is None:
        raise HTTPException(status_code=404, detail="Voice conversion not found")
    stored = {
        "source": row.source_audio_path,
        "target": row.target_audio_path,
        "output": row.output_audio_path,
    }[role]
    path = config.resolve_storage_path(stored)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail=f"{role.capitalize()} audio not found")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type, filename=f"{conversion_id}-{role}{path.suffix}")


@router.get("/{conversion_id}/source")
async def get_source_audio(conversion_id: str, db: Session = Depends(get_db)):
    return _audio_response(conversion_id, "source", db)


@router.get("/{conversion_id}/target")
async def get_target_audio(conversion_id: str, db: Session = Depends(get_db)):
    return _audio_response(conversion_id, "target", db)


@router.get("/{conversion_id}/audio")
async def get_converted_audio(conversion_id: str, db: Session = Depends(get_db)):
    return _audio_response(conversion_id, "output", db)


@router.post("/{conversion_id}/cancel")
async def cancel_voice_conversion(conversion_id: str, db: Session = Depends(get_db)):
    if not service.cancel_conversion(conversion_id, db):
        raise HTTPException(status_code=409, detail="Voice conversion is not active")
    return {"message": "Voice conversion cancelled"}


@router.delete("/{conversion_id}")
async def delete_voice_conversion(conversion_id: str, db: Session = Depends(get_db)):
    if not service.delete_conversion(conversion_id, db):
        raise HTTPException(status_code=404, detail="Voice conversion not found")
    return {"message": "Voice conversion deleted"}
