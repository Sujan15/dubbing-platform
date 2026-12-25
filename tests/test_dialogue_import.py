from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.services.dialogue_import import HindiDialogueImport, apply_dialogue_import


def _payload() -> dict:
    return {
        "format": "hindi-dialogue-import",
        "version": 1,
        "language": "hi",
        "timebase": "seconds",
        "source": "Subtitle Edit",
        "segments": [
            {"index": 1, "start": 0.501, "end": 2.701, "translated_text": "नमस्ते दुनिया"},
            {"index": 2, "start": 3.08, "end": 4.0, "translated_text": "मैं ठीक हूँ"},
        ],
    }


def test_import_validates_seconds_and_preserves_millisecond_precision():
    imported = HindiDialogueImport.model_validate(_payload())

    assert imported.timebase == "seconds"
    assert imported.segments[0].start == 0.501
    assert imported.segments[1].start == 3.08


def test_import_accepts_other_integer_versions_and_segment_emotion_metadata():
    payload = _payload()
    payload["version"] = 2
    payload["segments"] = [{
        "index": 1,
        "start": 1.0,
        "end": 2.0,
        "translated_text": "नमस्ते",
        "emotion": "angry",
        "parler_cue": "speaking with intensity",
        "chatterbox_exaggeration": 1.1,
        "chatterbox_cfg": 0.4,
    }]

    imported = HindiDialogueImport.model_validate(payload)
    blocks, _, _, _ = apply_dialogue_import([], imported, 3.0)

    assert imported.version == 2
    assert blocks[0]["emotion"] == "angry"
    assert blocks[0]["parler_cue"] == "speaking with intensity"
    assert blocks[0]["chatterbox_exaggeration"] == 1.1
    assert blocks[0]["chatterbox_cfg"] == 0.4


def test_import_defaults_emotion_fields_and_rejects_out_of_range_chatterbox_values():
    imported = HindiDialogueImport.model_validate(_payload())
    assert imported.segments[0].emotion == "neutral"
    assert imported.segments[0].parler_cue is None
    assert imported.segments[0].chatterbox_exaggeration is None
    assert imported.segments[0].chatterbox_cfg is None

    payload = _payload()
    payload["segments"][0]["chatterbox_exaggeration"] = 1.6
    with pytest.raises(ValidationError):
        HindiDialogueImport.model_validate(payload)


@pytest.mark.parametrize(
    "update",
    [
        {"timebase": "srt_timecode"},
        {"segments": [{"index": 1, "start": 1, "end": 1, "translated_text": "नमस्ते"}]},
        {"segments": [{"index": 1, "start": 1.0001, "end": 2, "translated_text": "नमस्ते"}]},
        {
            "segments": [
                {"index": 1, "start": 1, "end": 2, "translated_text": "नमस्ते"},
                {"index": 1, "start": 2, "end": 3, "translated_text": "दुनिया"},
            ]
        },
        {"segments": [{"index": 0, "start": 1, "end": 2, "translated_text": "नमस्ते"}]},
    ],
)
def test_import_rejects_invalid_timebase_timestamps_and_indexes(update):
    payload = {**_payload(), **update}

    with pytest.raises(ValidationError):
        HindiDialogueImport.model_validate(payload)


def test_import_replaces_asr_rows_with_exact_json_data_even_without_time_matches():
    payload = _payload()
    payload["segments"] = [
        {
            "index": index,
            "start": float(index * 2),
            "end": float(index * 2 + 1),
            "translated_text": f"हिन्दी पंक्ति {index}",
        }
        for index in range(1, 39)
    ]
    blocks = [
        {"id": f"seg_{index:05d}", "start": 90.0 + index, "end": 90.5 + index,
         "speaker": "SPEAKER_00", "text": "unrelated ASR text"}
        for index in range(1, 26)
    ]
    updated, translations, imported_ids, warnings = apply_dialogue_import(
        blocks, HindiDialogueImport.model_validate(payload), 100.0
    )

    assert len(updated) == 38
    assert [block["id"] for block in updated] == [f"seg_{index:05d}" for index in range(1, 39)]
    assert [(block["start"], block["end"]) for block in updated] == [
        (float(index * 2), float(index * 2 + 1)) for index in range(1, 39)
    ]
    assert [block["text"] for block in updated] == [""] * 38
    assert {block["speaker"] for block in updated} == {"SPEAKER_00"}
    assert imported_ids == {f"seg_{index:05d}" for index in range(1, 39)}
    assert translations == {
        f"seg_{index:05d}": f"हिन्दी पंक्ति {index}" for index in range(1, 39)
    }
    assert "38 imported segments instead of 25" in warnings[0]
    assert "one default speaker (SPEAKER_00)" in warnings[1]


def test_import_rejects_out_of_duration_data_without_partial_application():
    payload = _payload()
    payload["segments"][1]["end"] = 8.0
    imported = HindiDialogueImport.model_validate(payload)
    blocks = [{"id": "seg_00001", "start": 0.5, "end": 2.8, "speaker": "SPEAKER_00", "text": "Hello"}]

    with pytest.raises(ValueError, match="index 2 ends at 8.000s"):
        apply_dialogue_import(blocks, imported, 7.0)


def test_import_uses_default_speaker_for_a_single_segment():
    payload = _payload()
    payload["segments"] = [
        {"index": 10, "start": 1.0, "end": 2.0, "translated_text": "समीक्षा करें"}
    ]

    updated, _, _, warnings = apply_dialogue_import(
        [], HindiDialogueImport.model_validate(payload), 7.0
    )

    assert updated[0]["speaker"] == "SPEAKER_00"
    assert any("one default speaker" in warning for warning in warnings)
