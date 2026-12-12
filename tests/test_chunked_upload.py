from __future__ import annotations

import os
import shutil
from types import SimpleNamespace

import pytest

import backend.app.api_uploads as uploads
from backend.app.jobs import JobManager
from backend.services.storage import atomic_write_json, read_json
from test_projects import client, settings, video

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


@pytest.fixture()
def disable_job_scheduling(monkeypatch):
    monkeypatch.setattr(JobManager, "_schedule", lambda self, job_id: None)


def _project(client, name: str = "Chunk uploads") -> str:
    response = client.post("/api/v1/projects", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()["project_id"]


def _init(client, project_id: str, filename: str, size: int, **options) -> dict:
    response = client.post(
        f"/api/v1/projects/{project_id}/uploads",
        json={"filename": filename, "size_bytes": size, **options},
    )
    return response.json() if response.is_success else {"response": response}


def _put(client, project_id: str, upload_id: str, offset: int, data: bytes):
    return client.put(
        f"/api/v1/projects/{project_id}/uploads/{upload_id}",
        params={"offset": offset},
        content=data,
        headers={"content-type": "application/octet-stream"},
    )


def test_chunked_upload_resume_wrong_offset_and_idempotent_complete(client, video, disable_job_scheduling):
    project_id = _project(client)
    source = video.read_bytes()
    session = _init(client, project_id, video.name, len(source), source_language="en", mix_mode="dub_only")
    assert session["received"] == 0 and session["chunk_bytes"] == uploads.CHUNK_BYTES
    upload_id = session["upload_id"]

    midpoint = len(source) // 2
    first = _put(client, project_id, upload_id, 0, source[:midpoint])
    assert first.status_code == 200 and first.json()["received"] == midpoint
    wrong_offset = _put(client, project_id, upload_id, 0, source[midpoint:midpoint + 1])
    assert wrong_offset.status_code == 409 and wrong_offset.json()["received"] == midpoint
    assert client.get(f"/api/v1/projects/{project_id}/uploads/{upload_id}").json()["received"] == midpoint

    last = _put(client, project_id, upload_id, midpoint, source[midpoint:])
    assert last.status_code == 200 and last.json()["received"] == len(source)
    complete_url = f"/api/v1/projects/{project_id}/uploads/{upload_id}/complete"
    completed = client.post(complete_url)
    assert completed.status_code == 202, completed.text
    repeated = client.post(complete_url)
    assert repeated.status_code == 202 and repeated.json() == completed.json()

    body = completed.json()
    assert set(body) == {"project_id", "video_id", "job_id", "status", "video"}
    assert body["project_id"] == project_id
    original = client.app.state.projects.video_dir(project_id, body["video_id"]) / "original" / "input.mp4"
    assert original.read_bytes() == source
    stored_video = client.app.state.projects.get_video(project_id, body["video_id"])
    assert stored_video.job_ids == [body["job_id"]]
    assert len(client.app.state.jobs.list(project_id)) == 1
    assert len(client.app.state.projects.list_videos(project_id)) == 1


def test_incomplete_upload_cannot_be_completed(client):
    project_id = _project(client)
    session = _init(client, project_id, "episode.mp4", 10)
    response = client.post(f"/api/v1/projects/{project_id}/uploads/{session['upload_id']}/complete")
    assert response.status_code == 409 and response.json()["received"] == 0


def test_status_discards_uncommitted_bytes_after_restart(client):
    project_id = _project(client)
    session = _init(client, project_id, "episode.mp4", 10)
    upload_id = session["upload_id"]
    assert _put(client, project_id, upload_id, 0, b"abcd").status_code == 200
    part = client.app.state.settings.data_dir / "upload_sessions" / upload_id / "data.part"
    with part.open("ab") as output:
        output.write(b"unfinished")

    status = client.get(f"/api/v1/projects/{project_id}/uploads/{upload_id}")
    assert status.status_code == 200 and status.json()["received"] == 4
    assert part.read_bytes() == b"abcd"


def test_registration_failure_moves_video_back_for_retry(client, video, disable_job_scheduling, monkeypatch):
    project_id = _project(client)
    source = video.read_bytes()
    session = _init(client, project_id, video.name, len(source))
    upload_id = session["upload_id"]
    assert _put(client, project_id, upload_id, 0, source).status_code == 200

    def fail_registration(*args, **kwargs):
        raise RuntimeError("registration failed")

    monkeypatch.setattr(uploads, "_register_video", fail_registration)
    with pytest.raises(RuntimeError, match="registration failed"):
        client.post(f"/api/v1/projects/{project_id}/uploads/{upload_id}/complete")

    session_dir = client.app.state.settings.data_dir / "upload_sessions" / upload_id
    assert (session_dir / "data.part").read_bytes() == source
    assert client.get(f"/api/v1/projects/{project_id}/uploads/{upload_id}").json()["received"] == len(source)
    assert client.app.state.projects.list_videos(project_id) == []
    assert client.app.state.jobs.list(project_id) == []


def test_complete_recovers_after_file_move_before_registration(client, video, disable_job_scheduling):
    project_id = _project(client)
    source = video.read_bytes()
    session = _init(client, project_id, video.name, len(source))
    upload_id = session["upload_id"]
    assert _put(client, project_id, upload_id, 0, source).status_code == 200

    video_id, destination = client.app.state.projects.new_video_slot(project_id, ".mp4")
    job_id = client.app.state.jobs.new_job_id()
    session_dir = client.app.state.settings.data_dir / "upload_sessions" / upload_id
    metadata = read_json(session_dir / "meta.json")
    metadata.update({"video_id": video_id, "job_id": job_id})
    atomic_write_json(session_dir / "meta.json", metadata)
    (session_dir / "data.part").replace(destination)

    status = client.get(f"/api/v1/projects/{project_id}/uploads/{upload_id}")
    assert status.status_code == 200 and status.json()["received"] == len(source)
    completed = client.post(f"/api/v1/projects/{project_id}/uploads/{upload_id}/complete")
    assert completed.status_code == 202, completed.text
    assert completed.json()["video_id"] == video_id and completed.json()["job_id"] == job_id
    assert destination.read_bytes() == source


def test_bad_chunks_are_rolled_back(client, monkeypatch):
    project_id = _project(client)
    session = _init(client, project_id, "episode.mp4", 10)
    upload_id = session["upload_id"]
    part = client.app.state.settings.data_dir / "upload_sessions" / upload_id / "data.part"

    monkeypatch.setattr(uploads, "MAX_CHUNK_BYTES", 4)
    oversized = _put(client, project_id, upload_id, 0, b"12345")
    assert oversized.status_code == 413
    assert part.stat().st_size == 0
    assert client.get(f"/api/v1/projects/{project_id}/uploads/{upload_id}").json()["received"] == 0

    empty = _put(client, project_id, upload_id, 0, b"")
    assert empty.status_code == 422
    assert part.stat().st_size == 0

    monkeypatch.setattr(uploads, "MAX_CHUNK_BYTES", 32 * 1024 * 1024)
    beyond_declared_size = _put(client, project_id, upload_id, 0, b"12345678901")
    assert beyond_declared_size.status_code == 422
    assert part.stat().st_size == 0


def test_upload_init_validates_extension_size_and_options_before_creating_session(client):
    project_id = _project(client)
    unsupported = client.post(
        f"/api/v1/projects/{project_id}/uploads", json={"filename": "notes.txt", "size_bytes": 100}
    )
    assert unsupported.status_code == 415

    too_large = client.post(
        f"/api/v1/projects/{project_id}/uploads",
        json={"filename": "episode.mp4", "size_bytes": client.app.state.settings.max_upload_mb * 1024 * 1024 + 1},
    )
    assert too_large.status_code == 413

    bad_options = client.post(
        f"/api/v1/projects/{project_id}/uploads",
        json={"filename": "episode.mp4", "size_bytes": 100, "min_speakers": 5, "max_speakers": 2},
    )
    assert bad_options.status_code == 422
    root = client.app.state.settings.data_dir / "upload_sessions"
    assert not root.exists() or not list(root.iterdir())


def test_upload_init_rejects_invalid_hindi_dialogue_import_before_receiving_video(client):
    project_id = _project(client)
    response = client.post(
        f"/api/v1/projects/{project_id}/uploads",
        json={
            "filename": "episode.mp4",
            "size_bytes": 100,
            "dialogue_import": {
                "format": "hindi-dialogue-import",
                "version": 1,
                "language": "hi",
                "timebase": "srt_timecode",
                "segments": [{"index": 1, "start": 1, "end": 2, "translated_text": "नमस्ते"}],
            },
        },
    )
    assert response.status_code == 422
    root = client.app.state.settings.data_dir / "upload_sessions"
    assert not root.exists() or not list(root.iterdir())


def test_disk_space_shortage_is_reported_before_session_creation(client, monkeypatch):
    project_id = _project(client)
    monkeypatch.setattr(uploads.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    response = client.post(
        f"/api/v1/projects/{project_id}/uploads", json={"filename": "episode.mp4", "size_bytes": 100}
    )
    assert response.status_code == 507
    assert list((client.app.state.settings.data_dir / "upload_sessions").iterdir()) == []


def test_invalid_media_removes_session(client):
    project_id = _project(client)
    data = b"not a video"
    session = _init(client, project_id, "invalid.mp4", len(data))
    assert _put(client, project_id, session["upload_id"], 0, data).status_code == 200
    response = client.post(f"/api/v1/projects/{project_id}/uploads/{session['upload_id']}/complete")
    assert response.status_code == 422 and response.json()["detail"].startswith("Invalid media:")
    assert client.get(f"/api/v1/projects/{project_id}/uploads/{session['upload_id']}").status_code == 404


def test_upload_session_is_project_scoped(client):
    project_id = _project(client, "Owner")
    other_project = _project(client, "Other")
    session = _init(client, project_id, "episode.mp4", 10)
    upload_id = session["upload_id"]
    assert client.get(f"/api/v1/projects/{other_project}/uploads/{upload_id}").status_code == 404
    assert _put(client, other_project, upload_id, 0, b"x").status_code == 404


def test_abort_and_stale_session_sweep(client):
    project_id = _project(client)
    aborted = _init(client, project_id, "aborted.mp4", 10)
    abort_response = client.delete(f"/api/v1/projects/{project_id}/uploads/{aborted['upload_id']}")
    assert abort_response.status_code == 204
    assert client.get(f"/api/v1/projects/{project_id}/uploads/{aborted['upload_id']}").status_code == 404

    stale = _init(client, project_id, "stale.mp4", 10)
    stale_dir = client.app.state.settings.data_dir / "upload_sessions" / stale["upload_id"]
    old = 1
    os.utime(stale_dir / "meta.json", (old, old))
    fresh = _init(client, project_id, "fresh.mp4", 10)
    assert client.get(f"/api/v1/projects/{project_id}/uploads/{stale['upload_id']}").status_code == 404
    assert client.get(f"/api/v1/projects/{project_id}/uploads/{fresh['upload_id']}").status_code == 200


def test_legacy_video_upload_still_works(client, video, disable_job_scheduling):
    project_id = _project(client, "Legacy")
    with video.open("rb") as source:
        response = client.post(
            f"/api/v1/projects/{project_id}/videos",
            files={"file": (video.name, source, "video/mp4")},
            data={"source_language": "en", "mix_mode": "dub_only"},
        )
    assert response.status_code == 202, response.text
    assert set(response.json()) == {"project_id", "video_id", "job_id", "status", "video"}
    assert len(client.app.state.projects.list_videos(project_id)) == 1
    assert len(client.app.state.jobs.list(project_id)) == 1
