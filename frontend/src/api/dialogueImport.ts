export interface HindiDialogueSegmentImport {
  index: number;
  start: number;
  end: number;
  translated_text: string;
  emotion?: string;
  parler_cue?: string | null;
  chatterbox_exaggeration?: number | null;
  chatterbox_cfg?: number | null;
}

export interface HindiDialogueImport {
  format: "hindi-dialogue-import";
  version: number;
  language: "hi";
  timebase: "seconds";
  source?: string;
  segments: HindiDialogueSegmentImport[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function atMillisecondPrecision(value: number): boolean {
  return Math.abs(value * 1000 - Math.round(value * 1000)) < 1e-7;
}

export function parseHindiDialogueImport(text: string): HindiDialogueImport {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new Error("Enter valid JSON.");
  }
  if (!isRecord(value)
    || value.format !== "hindi-dialogue-import"
    || typeof value.version !== "number"
    || !Number.isInteger(value.version)
    || value.language !== "hi"
    || value.timebase !== "seconds"
    || (value.source !== undefined && (typeof value.source !== "string" || value.source.length > 120))
    || !Array.isArray(value.segments)
    || value.segments.length === 0
    || value.segments.length > 100000
    || Object.keys(value).some((key) => !["format", "version", "language", "timebase", "source", "segments"].includes(key))) {
    throw new Error('Expected format "hindi-dialogue-import", an integer version, language "hi", timebase "seconds", and at least one segment.');
  }

  const segments: HindiDialogueSegmentImport[] = [];
  let previousIndex = 0;
  let previousStart = -1;
  for (const [position, raw] of value.segments.entries()) {
    if (!isRecord(raw)) {
      throw new Error(`Segment ${position + 1} has an invalid index, timestamp, or Hindi translation.`);
    }
    const index = raw.index;
    const start = raw.start;
    const end = raw.end;
    const translatedText = raw.translated_text;
    const emotion = raw.emotion === undefined ? "neutral" : raw.emotion;
    const parlerCue = raw.parler_cue === undefined ? null : raw.parler_cue;
    const chatterboxExaggeration = raw.chatterbox_exaggeration === undefined ? null : raw.chatterbox_exaggeration;
    const chatterboxCfg = raw.chatterbox_cfg === undefined ? null : raw.chatterbox_cfg;
    if (typeof index !== "number"
      || !Number.isInteger(index)
      || index < 1
      || typeof start !== "number"
      || typeof end !== "number"
      || !Number.isFinite(start)
      || !Number.isFinite(end)
      || start < 0
      || end <= start
      || !atMillisecondPrecision(start)
      || !atMillisecondPrecision(end)
      || typeof translatedText !== "string"
      || !translatedText.trim()
      || typeof emotion !== "string"
      || (parlerCue !== null && typeof parlerCue !== "string")
      || (chatterboxExaggeration !== null && (typeof chatterboxExaggeration !== "number"
        || !Number.isFinite(chatterboxExaggeration) || chatterboxExaggeration < 0.25 || chatterboxExaggeration > 1.5))
      || (chatterboxCfg !== null && (typeof chatterboxCfg !== "number"
        || !Number.isFinite(chatterboxCfg) || chatterboxCfg < 0.3 || chatterboxCfg > 0.8))) {
      throw new Error(`Segment ${position + 1} has an invalid index, timestamp, or Hindi translation.`);
    }
    if (index <= previousIndex) {
      throw new Error("Segment indexes must be unique and strictly increasing.");
    }
    if (start < previousStart) {
      throw new Error("Segments must be ordered by start time.");
    }
    if (Object.keys(raw).some((key) => ![
      "index", "start", "end", "translated_text", "emotion", "parler_cue",
      "chatterbox_exaggeration", "chatterbox_cfg",
    ].includes(key))) {
      throw new Error(`Segment ${position + 1} contains unsupported fields.`);
    }
    segments.push({
      index,
      start: Math.round(start * 1000) / 1000,
      end: Math.round(end * 1000) / 1000,
      translated_text: translatedText.trim(),
      emotion: emotion.trim() || "neutral",
      parler_cue: typeof parlerCue === "string" ? parlerCue.trim() || null : null,
      chatterbox_exaggeration: typeof chatterboxExaggeration === "number" ? chatterboxExaggeration : null,
      chatterbox_cfg: typeof chatterboxCfg === "number" ? chatterboxCfg : null,
    });
    previousIndex = index;
    previousStart = start;
  }

  return {
    format: "hindi-dialogue-import",
    version: value.version,
    language: "hi",
    timebase: "seconds",
    ...(typeof value.source === "string" ? { source: value.source } : {}),
    segments,
  };
}
