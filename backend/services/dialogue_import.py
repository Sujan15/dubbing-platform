from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ImportedDialogueSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(..., strict=True, ge=1)
    start: float = Field(..., strict=True, ge=0)
    end: float = Field(..., strict=True, ge=0)
    translated_text: str = Field(..., min_length=1, max_length=10000)
    emotion: str = "neutral"
    parler_cue: Optional[str] = Field(None, max_length=1000)
    chatterbox_exaggeration: Optional[float] = Field(None, ge=0.25, le=1.5)
    chatterbox_cfg: Optional[float] = Field(None, ge=0.3, le=0.8)

    @field_validator("start", "end")
    @classmethod
    def validate_millisecond_precision(cls, value: float) -> float:
        try:
            seconds = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError("timestamps must be finite seconds") from exc
        if not seconds.is_finite() or seconds < 0:
            raise ValueError("timestamps must be finite non-negative seconds")
        if seconds.as_tuple().exponent < -3:
            raise ValueError("timestamps may have at most millisecond precision")
        return round(float(seconds), 3)

    @field_validator("translated_text")
    @classmethod
    def non_empty_hindi_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("translated_text must not be empty")
        return value

    @model_validator(mode="after")
    def end_after_start(self) -> "ImportedDialogueSegment":
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        return self


class HindiDialogueImport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["hindi-dialogue-import"]
    version: int = Field(..., strict=True)
    language: Literal["hi"]
    timebase: Literal["seconds"]
    source: Optional[str] = Field(None, max_length=120)
    segments: list[ImportedDialogueSegment] = Field(..., min_length=1, max_length=99999)

    @model_validator(mode="after")
    def ordered_segments(self) -> "HindiDialogueImport":
        previous_index = 0
        previous_start = -1.0
        for segment in self.segments:
            if segment.index <= previous_index:
                raise ValueError("segment indexes must be unique and strictly increasing")
            if segment.start < previous_start:
                raise ValueError("segments must be ordered by start time")
            previous_index, previous_start = segment.index, segment.start
        return self


def apply_dialogue_import(
    blocks: list[dict], imported: HindiDialogueImport, duration: float
) -> tuple[list[dict], dict[str, str], set[str], list[str]]:
    """Replace analyzed dialogue rows with the authoritative imported timing and Hindi text."""
    invalid = [segment for segment in imported.segments if segment.end > duration + 0.01]
    if invalid:
        details = ", ".join(
            f"index {segment.index} ends at {segment.end:.3f}s" for segment in invalid[:10]
        )
        remaining = len(invalid) - 10
        if remaining > 0:
            details += f", and {remaining} more"
        raise ValueError(
            f"Hindi dialogue import exceeds video duration ({duration:.3f}s): {details}."
        )

    updated = []
    translations: dict[str, str] = {}
    imported_ids: set[str] = set()
    for position, segment in enumerate(imported.segments, start=1):
        segment_id = f"seg_{position:05d}"
        updated.append({
            "id": segment_id,
            "start": segment.start,
            "end": segment.end,
            "speaker": "SPEAKER_00",
            "text": "",
            "emotion": segment.emotion or "neutral",
            "parler_cue": segment.parler_cue,
            "chatterbox_exaggeration": segment.chatterbox_exaggeration,
            "chatterbox_cfg": segment.chatterbox_cfg,
        })
        translations[segment_id] = segment.translated_text
        imported_ids.add(segment_id)

    warnings = [
        f"Hindi dialogue JSON is authoritative: using {len(updated)} imported segments instead of "
        f"{len(blocks)} analyzed dialogue blocks.",
        "Imported dialogue uses one default speaker (SPEAKER_00); split or reassign speakers in Human Review "
        "as needed.",
    ]
    return updated, translations, imported_ids, warnings
