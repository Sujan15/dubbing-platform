from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from backend.app.config import TTSEngine
from backend.services import pipeline
from backend.services.tts.base import VoiceSpec


def test_segment_emotion_routes_to_parler_and_chatterbox_parameters():
    parler = VoiceSpec(TTSEngine.PARLER, voice_prompt="Base voice. Studio quality.")
    conditioned_parler = pipeline._condition_segment_voice(parler, {"emotion": "angry"})
    assert conditioned_parler.voice_prompt == (
        "Base voice. Studio quality. speaking angrily with intense energy and raised pitch"
    )
    assert parler.voice_prompt == "Base voice. Studio quality."

    chatterbox = VoiceSpec(TTSEngine.CHATTERBOX, generation_parameters={"temperature": 0.8})
    conditioned_chatterbox = pipeline._condition_segment_voice(
        chatterbox, {"emotion": "desperate", "parler_cue": "ignored"}
    )
    assert conditioned_chatterbox.generation_parameters == {
        "temperature": 0.8,
        "chatterbox_exaggeration": 1.0,
        "chatterbox_cfg": 0.4,
    }
    stern = pipeline._condition_segment_voice(chatterbox, {"emotion": "stern"})
    assert stern.generation_parameters["chatterbox_cfg"] == 0.4

    explicit = pipeline._condition_segment_voice(
        chatterbox,
        {"emotion": "neutral", "chatterbox_exaggeration": 0.9, "chatterbox_cfg": 0.7},
    )
    assert explicit.generation_parameters["chatterbox_exaggeration"] == 0.9
    assert explicit.generation_parameters["chatterbox_cfg"] == 0.7


def test_indicf5_ignores_emotion_metadata():
    spec = VoiceSpec(TTSEngine.INDICF5, reference_transcript="नमस्ते")
    assert pipeline._condition_segment_voice(
        spec,
        {"emotion": "angry", "parler_cue": "ignored", "chatterbox_exaggeration": 1.2},
    ) is spec


def test_emotion_metadata_changes_only_the_matching_segment_cache_key(tmp_path: Path):
    class FakeEngine:
        engine = TTSEngine.PARLER
        fingerprint = {"model": "fake"}
        sample_rate = 24000

        def __init__(self):
            self.calls = 0

        def synthesize(self, text, spec, seed, **kwargs):
            self.calls += 1
            return np.full(self.sample_rate, 0.1, dtype=np.float32)

        def validate_output(self, wav, text):
            return []

    instance = object.__new__(pipeline.DubbingPipeline)
    instance._lock = threading.Lock()
    instance._digests = {}
    engine = FakeEngine()
    cache = tmp_path / "cache"
    cache.mkdir()
    spec = VoiceSpec(TTSEngine.PARLER, voice_prompt="Base")

    first, first_hit = instance._tts_cached(
        engine, cache, "नमस्ते", spec, "seg_1", cache_context={"emotion": "neutral", "parler_cue": None}
    )
    repeated, repeated_hit = instance._tts_cached(
        engine, cache, "नमस्ते", spec, "seg_2", cache_context={"emotion": "neutral", "parler_cue": None}
    )
    changed, changed_hit = instance._tts_cached(
        engine, cache, "नमस्ते", spec, "seg_1", cache_context={"emotion": "angry", "parler_cue": None}
    )

    assert not first_hit
    assert repeated_hit and repeated == first
    assert not changed_hit and changed != first
    assert engine.calls == 2
