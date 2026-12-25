from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from backend.services.tts.chatterbox import ChatterboxEngine
from backend.services.tts.base import TTSEngineError, VoiceSpec
from backend.app.config import Settings, TTSEngine
from backend.services.media import FFmpeg
from backend.services.voice_library import VoiceLibrary
from backend.services.voices import ReferenceReport
from backend.services.storage import ValidationFailed


class FakeTensor:
    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.ones((1, 1, 2400), dtype=np.float32)


def test_chatterbox_model_loads_lazily_and_normalizes_trailing_danda(monkeypatch, tmp_path: Path):
    calls = {}

    class FakeModel:
        sr = 24000

        def generate(self, **kwargs):
            calls["generate"] = kwargs
            return FakeTensor()

    class FakeChatterbox:
        @classmethod
        def from_pretrained(cls, *, device):
            calls["device"] = device
            return FakeModel()

    chatterbox = ModuleType("chatterbox")
    chatterbox.__path__ = []
    mtl_tts = ModuleType("chatterbox.mtl_tts")
    mtl_tts.ChatterboxMultilingualTTS = FakeChatterbox
    monkeypatch.setitem(sys.modules, "chatterbox", chatterbox)
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts", mtl_tts)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(manual_seed=lambda seed: None))

    settings = Settings(_env_file=None, data_dir=tmp_path)
    engine = ChatterboxEngine(settings, "cuda")
    assert engine._model is None

    reference = tmp_path / "reference.wav"
    reference.touch()
    audio = engine.synthesize(
        "नमस्ते।  ",
        VoiceSpec(TTSEngine.CHATTERBOX, reference_path=reference),
        seed=7,
    )

    assert calls["device"] == "cuda"
    assert calls["generate"] == {
        "text": "नमस्ते.",
        "language_id": "hi",
        "audio_prompt_path": str(reference),
        "exaggeration": 0.5,
        "cfg_weight": 0.5,
    }
    assert audio.size == 2400


def test_chatterbox_availability_reports_missing_runtime_modules(monkeypatch, tmp_path: Path):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    monkeypatch.setattr(
        "backend.services.tts.chatterbox.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(stdout="MISSING=perth\n", returncode=0),
    )

    status = ChatterboxEngine.check_model_availability(settings)

    assert status["available"] is False
    assert "perth" in status["reason"]


def test_chatterbox_availability_does_not_require_torchvision(monkeypatch, tmp_path: Path):
    settings = Settings(_env_file=None, data_dir=tmp_path)

    def probe_worker(command, **kwargs):
        assert "torchvision" not in command[2]
        return SimpleNamespace(stdout="", returncode=0)

    monkeypatch.setattr("backend.services.tts.chatterbox.subprocess.run", probe_worker)

    status = ChatterboxEngine.check_model_availability(settings)

    assert status["available"] is True


def test_chatterbox_cpu_preflight_rejects_low_windows_memory(monkeypatch, tmp_path: Path):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    engine = ChatterboxEngine(settings, "cpu")
    monkeypatch.setattr("backend.services.tts.chatterbox.sys.platform", "win32")
    monkeypatch.setattr(
        "backend.services.tts.chatterbox._available_windows_commit_bytes",
        lambda: 5 * 1024**3,
    )

    with pytest.raises(TTSEngineError, match="at least 6 GiB") as error:
        engine._load_model()
    assert "increase the Windows pagefile" in str(error.value)


def test_chatterbox_model_memory_error_has_actionable_guidance(monkeypatch, tmp_path: Path):
    class FailingChatterbox:
        @classmethod
        def from_pretrained(cls, *, device):
            raise MemoryError("not enough memory")

    chatterbox = ModuleType("chatterbox")
    chatterbox.__path__ = []
    mtl_tts = ModuleType("chatterbox.mtl_tts")
    mtl_tts.ChatterboxMultilingualTTS = FailingChatterbox
    monkeypatch.setitem(sys.modules, "chatterbox", chatterbox)
    monkeypatch.setitem(sys.modules, "chatterbox.mtl_tts", mtl_tts)
    monkeypatch.setattr("backend.services.tts.chatterbox.sys.platform", "linux")

    engine = ChatterboxEngine(Settings(_env_file=None, data_dir=tmp_path), "cpu")

    with pytest.raises(TTSEngineError, match="ran out of memory") as error:
        engine._load_model()
    assert "Colab or Kaggle" in str(error.value)


def test_chatterbox_voice_reference_requires_clean_six_to_twelve_second_wav(monkeypatch, tmp_path: Path):
    settings = Settings(_env_file=None, data_dir=tmp_path, tts_engines_enabled="chatterbox")
    library = VoiceLibrary(
        settings,
        FFmpeg(settings.ffmpeg_bin, settings.ffprobe_bin, settings.ffmpeg_timeout_seconds),
    )
    voice = library.create(voice_name="Hindi reference", engine=TTSEngine.CHATTERBOX)
    source = tmp_path / "source.wav"
    source.touch()

    def fake_normalize(ff, src, dst, settings):
        dst.touch()
        return ReferenceReport(8.0, 5.9, 22050, 1, -1.0)

    monkeypatch.setattr("backend.services.voice_library.normalize_reference", fake_normalize)
    try:
        library.set_reference(voice.voice_id, source, transcript=None, replace=False)
    except ValidationFailed as exc:
        assert "at least 6 seconds of clean speech" in str(exc)
    else:
        raise AssertionError("Chatterbox should reject references with less than 6 seconds of speech")

    source = tmp_path / "source.mp3"
    source.touch()
    try:
        library.set_reference(voice.voice_id, source, transcript=None, replace=False)
    except ValidationFailed as exc:
        assert "must be a WAV" in str(exc)
    else:
        raise AssertionError("Chatterbox should reject non-WAV references")
