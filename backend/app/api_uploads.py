"""Resumable project-video uploads, persisted under DATA_DIR/upload_sessions."""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.requests import ClientDisconnect

from backend.app.api import VideoUploadResponse, _options, _register_video, _store
from backend.app.config import ALLOWED_VIDEO_EXTENSIONS, MixMode, TranslationEngine
from backend.app.jobs import JobOptionsModel
from backend.services.dialogue_import import HindiDialogueImport
from backend.services.media import MediaError
from backend.services.storage import atomic_write_json, new_id, now, read_json, require_entity_id

log = logging.getLogger("dubbing.uploads")
router = APIRouter(prefix="/api/v1")

CHUNK_BYTES = 8 * 1024 * 1024
MAX_CHUNK_BYTES = 32 * 1024 * 1024
SESSION_TTL_SECONDS = 24 * 60 * 60
_MIN_FREE_BYTES = 1024 * 1024 * 1024

_state_lock = threading.Lock()
_in_flight: set[str] = set()
_completing: set[str] = set()
_abort_requested: set[str] = set()


class UploadInit(BaseModel):
    filename: str = Field(..., min_length=1, max_length=1024)
    size_bytes: int = Field(..., gt=0)
    title: Optional[str] = Field(None, max_length=200)
    source_language: Optional[str] = None
    mix_mode: Optional[MixMode] = None
    translation_engine: Optional[TranslationEngine] = None
    min_speakers: Optional[int] = Field(None, ge=1, le=20)
    max_speakers: Optional[int] = Field(None, ge=1, le=20)
    episode_number: Optional[int] = Field(None, ge=0, le=10000)
    dialogue_import: Optional[HindiDialogueImport] = None


def _session_root(request: Request) -> Path:
    return request.app.state.settings.data_dir / "upload_sessions"


def _session_key(path: Path) -> str:
    return os.fspath(path.resolve())


def _is_active(key: str) -> bool:
    with _state_lock:
        return key in _in_flight or key in _completing


def _sweep_sessions(root: Path) -> None:
    if not root.is_dir():
        return
    cutoff = time.time() - SESSION_TTL_SECONDS
    for path in root.iterdir():
        if not path.is_dir():
            continue
        key = _session_key(path)
        if _is_active(key):
            continue
        metadata = path / "meta.json"
        try:
            modified = metadata.stat().st_mtime if metadata.is_file() else path.stat().st_mtime
            if modified < cutoff:
                shutil.rmtree(path)
        except OSError as exc:
            log.warning("Could not sweep expired upload session %s: %s", path.name, exc)


def _read_session(request: Request, project_id: str, upload_id: str) -> tuple[Path, dict]:
    project_id = require_entity_id(project_id, "Project")
    upload_id = require_entity_id(upload_id, "Upload")
    project = _store(request).get_project(project_id)
    directory = _session_root(request) / upload_id
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        raise HTTPException(404, "Upload session not found")
    metadata = read_json(meta_path)
    if metadata.get("project_id") != project.project_id:
        raise HTTPException(404, "Upload session not found")
    return directory, metadata


def _reconcile_part(request: Request, directory: Path, metadata: dict) -> int:
    """Discard uncommitted bytes left by a process exit during a chunk write."""
    part = directory / "data.part"
    expected = max(0, min(int(metadata.get("received", 0)), int(metadata["size_bytes"])))
    if not part.exists() and metadata.get("video_id"):
        moved_file = (_store(request).video_dir(metadata["project_id"], metadata["video_id"]) / "original" /
                      f"input{Path(metadata['filename']).suffix.lower()}")
        if moved_file.is_file():
            if moved_file.stat().st_size != int(metadata["size_bytes"]):
                raise HTTPException(500, "Reserved upload file has an unexpected size")
            return int(metadata["size_bytes"])
    if not part.exists():
        part.touch()
    actual = part.stat().st_size
    if actual != expected:
        with part.open("r+b") as output:
            received = min(actual, expected)
            output.truncate(received)
            output.flush()
            os.fsync(output.fileno())
        if actual < expected:
            metadata["received"] = actual
            atomic_write_json(directory / "meta.json", metadata)
            expected = actual
    return expected


def _session_response(metadata: dict, received: int) -> dict:
    return {
        "upload_id": metadata["upload_id"],
        "project_id": metadata["project_id"],
        "filename": metadata["filename"],
        "size_bytes": metadata["size_bytes"],
        "received": received,
        "chunk_bytes": CHUNK_BYTES,
    }


@router.post("/projects/{project_id}/uploads", status_code=status.HTTP_201_CREATED)
def init_upload(project_id: str, body: UploadInit, request: Request) -> dict:
    project_id = require_entity_id(project_id, "Project")
    store = _store(request)
    project = store.get_project(project_id)
    settings = request.app.state.settings

    filename = body.filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not filename or filename in {".", ".."}:
        raise HTTPException(422, "filename must include a file name")
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(415, f"Unsupported file type '{extension}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}")
    if body.size_bytes > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"Upload exceeds MAX_UPLOAD_MB={settings.max_upload_mb}")

    options = _options(project, settings, body.source_language, body.mix_mode, body.translation_engine,
                       body.min_speakers, body.max_speakers)

    root = _session_root(request)
    _sweep_sessions(root)
    root.mkdir(parents=True, exist_ok=True)
    required = body.size_bytes * 1.2 + _MIN_FREE_BYTES
    if shutil.disk_usage(root).free < required:
        raise HTTPException(507, "Insufficient disk space for this upload session")

    upload_id = new_id()
    directory = root / upload_id
    directory.mkdir(exist_ok=False)
    (directory / "data.part").touch()
    metadata = {
        "upload_id": upload_id,
        "project_id": project_id,
        "filename": filename,
        "size_bytes": body.size_bytes,
        "received": 0,
        "title": body.title,
        "episode_number": body.episode_number,
        "options": options.model_dump(mode="json"),
    }
    if body.dialogue_import is not None:
        metadata["dialogue_import"] = body.dialogue_import.model_dump(mode="json")
    try:
        atomic_write_json(directory / "meta.json", metadata)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return _session_response(metadata, 0)


@router.get("/projects/{project_id}/uploads/{upload_id}")
def get_upload(project_id: str, upload_id: str, request: Request) -> dict:
    directory, metadata = _read_session(request, project_id, upload_id)
    done_path = directory / "done.json"
    if done_path.is_file():
        received = int(metadata["size_bytes"])
    elif _is_active(_session_key(directory)):
        received = int(metadata.get("received", 0))
    else:
        received = _reconcile_part(request, directory, metadata)
    return _session_response(metadata, received)


@router.put("/projects/{project_id}/uploads/{upload_id}")
async def put_upload(project_id: str, upload_id: str, request: Request, offset: int = Query(..., ge=0)) -> Response:
    directory, metadata = _read_session(request, project_id, upload_id)
    key = _session_key(directory)
    if (directory / "done.json").is_file():
        return JSONResponse(status_code=409, content={"received": int(metadata["size_bytes"])})
    with _state_lock:
        if key in _in_flight or key in _completing:
            return JSONResponse(status_code=409, content={"received": int(metadata.get("received", 0))})
        _in_flight.add(key)

    part = directory / "data.part"
    received = int(metadata.get("received", 0))
    written = 0
    try:
        received = _reconcile_part(request, directory, metadata)
        if not part.is_file():
            return JSONResponse(status_code=409, content={"received": received})
        if offset != received:
            return JSONResponse(status_code=409, content={"received": received})
        with part.open("r+b") as output:
            output.seek(received)
            async for data in request.stream():
                if not data:
                    continue
                written += len(data)
                if written > MAX_CHUNK_BYTES:
                    raise HTTPException(413, f"Chunk exceeds {MAX_CHUNK_BYTES} bytes")
                if received + written > int(metadata["size_bytes"]):
                    raise HTTPException(422, "Chunk exceeds the declared upload size")
                count = output.write(data)
                if count != len(data):
                    raise OSError("Incomplete write to upload session")
            if written == 0:
                raise HTTPException(422, "Chunk must not be empty")
            with _state_lock:
                if key in _abort_requested:
                    raise HTTPException(409, "Upload session was aborted")
            output.flush()
            os.fsync(output.fileno())
        metadata["received"] = received + written
        atomic_write_json(directory / "meta.json", metadata)
        return JSONResponse({"received": metadata["received"], "size_bytes": metadata["size_bytes"]})
    except ClientDisconnect:
        if part.is_file():
            with part.open("r+b") as output:
                output.truncate(received)
                output.flush()
                os.fsync(output.fileno())
        log.info("Upload chunk disconnected; rolled back session %s to byte %d", upload_id, received)
        return JSONResponse(status_code=499, content={"detail": "Client disconnected"})
    except BaseException:
        if part.is_file():
            with part.open("r+b") as output:
                output.truncate(received)
                output.flush()
                os.fsync(output.fileno())
        raise
    finally:
        with _state_lock:
            _in_flight.discard(key)
            abort_requested = key in _abort_requested
            _abort_requested.discard(key)
        if abort_requested:
            shutil.rmtree(directory, ignore_errors=True)


@router.post("/projects/{project_id}/uploads/{upload_id}/complete", status_code=status.HTTP_202_ACCEPTED,
             response_model=VideoUploadResponse)
async def complete_upload(project_id: str, upload_id: str, request: Request) -> VideoUploadResponse:
    directory, metadata = _read_session(request, project_id, upload_id)
    done_path = directory / "done.json"
    if done_path.is_file():
        return VideoUploadResponse.model_validate(read_json(done_path))
    store = _store(request)
    jobs = request.app.state.jobs
    project = store.get_project(project_id)
    key = _session_key(directory)
    with _state_lock:
        if key in _in_flight or key in _completing:
            received = int(metadata.get("received", 0))
            return JSONResponse(status_code=409, content={"received": received})
        _completing.add(key)

    part = directory / "data.part"
    destination: Optional[Path] = None
    video_id: Optional[str] = metadata.get("video_id")
    job_id: Optional[str] = metadata.get("job_id")
    moved = False
    try:
        received = _reconcile_part(request, directory, metadata)
        if received != int(metadata["size_bytes"]):
            return JSONResponse(status_code=409, content={"received": received})

        if video_id:
            destination = store.video_dir(project_id, video_id) / "original" / f"input{Path(metadata['filename']).suffix.lower()}"
            if destination.is_file() and part.is_file():
                raise HTTPException(409, "Upload session has conflicting source files")
        source_in_destination = destination is not None and destination.is_file() and not part.is_file()
        source = destination if destination is not None and destination.is_file() else part
        try:
            info = await run_in_threadpool(request.app.state.ffmpeg.probe, source)
        except MediaError as exc:
            shutil.rmtree(directory, ignore_errors=True)
            raise HTTPException(422, f"Invalid media: {exc}") from exc

        if video_id is None:
            video_id, destination = store.new_video_slot(project_id, Path(metadata["filename"]).suffix.lower())
        if destination is None:
            raise RuntimeError("Could not determine the destination for the uploaded video")
        job_id = job_id or jobs.new_job_id()
        metadata.update({"video_id": video_id, "job_id": job_id})
        atomic_write_json(directory / "meta.json", metadata)
        if part.is_file():
            part.replace(destination)
            moved = True
        elif source_in_destination:
            moved = True

        options = JobOptionsModel.model_validate(metadata["options"])
        response = _register_video(request, project, video_id, metadata["filename"], destination,
                                   int(metadata["size_bytes"]), info, options, metadata.get("title"),
                                   metadata.get("episode_number"), job_id,
                                   dialogue_import=metadata.get("dialogue_import"))
        atomic_write_json(done_path, response)
        return response
    except BaseException:
        if moved and destination is not None and destination.is_file() and not part.exists():
            destination.replace(part)
        if video_id and destination is not None and not (directory / "done.json").exists():
            if jobs.get(job_id) is not None:
                jobs.delete_records([job_id])
            store.discard_video_slot(project_id, video_id)
            metadata.pop("video_id", None)
            metadata.pop("job_id", None)
            if directory.is_dir():
                atomic_write_json(directory / "meta.json", metadata)
        raise
    finally:
        with _state_lock:
            _completing.discard(key)


@router.delete("/projects/{project_id}/uploads/{upload_id}", status_code=status.HTTP_204_NO_CONTENT)
def abort_upload(project_id: str, upload_id: str, request: Request) -> Response:
    directory, _ = _read_session(request, project_id, upload_id)
    key = _session_key(directory)
    with _state_lock:
        if key in _completing:
            raise HTTPException(409, "Upload session is being completed")
        if key in _in_flight:
            _abort_requested.add(key)
            return Response(status_code=status.HTTP_204_NO_CONTENT)
    shutil.rmtree(directory)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
