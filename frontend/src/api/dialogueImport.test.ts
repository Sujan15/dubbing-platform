import { describe, expect, it } from "vitest";
import { parseHindiDialogueImport } from "./dialogueImport";

const valid = {
  format: "hindi-dialogue-import",
  version: 1,
  language: "hi",
  timebase: "seconds",
  source: "Subtitle Edit",
  segments: [
    { index: 1, start: 11.219, end: 12.219, translated_text: "गीत और संगीत जोनाथन ली" },
    { index: 2, start: 66.08, end: 74.08, translated_text: "ज्ञान भी उलझन में है, प्रेम और घृणा मिट चुके हैं।" },
  ],
};

describe("Hindi dialogue import parser", () => {
  it("accepts the seconds format and keeps millisecond precision", () => {
    const parsed = parseHindiDialogueImport(JSON.stringify(valid));

    expect(parsed.timebase).toBe("seconds");
    expect(parsed.segments.map((segment) => [segment.index, segment.start, segment.end])).toEqual([
      [1, 11.219, 12.219],
      [2, 66.08, 74.08],
    ]);
  });

  it("accepts any integer version and defaults optional emotion metadata", () => {
    const parsed = parseHindiDialogueImport(JSON.stringify({
      ...valid,
      version: 2,
      segments: [{ index: 1, start: 1, end: 2, translated_text: "नमस्ते" }],
    }));

    expect(parsed.version).toBe(2);
    expect(parsed.segments[0]).toMatchObject({
      emotion: "neutral",
      parler_cue: null,
      chatterbox_exaggeration: null,
      chatterbox_cfg: null,
    });
  });

  it.each([
    [{ ...valid, timebase: "srt_timecode" }],
    { ...valid, segments: [{ index: 1, start: 1.0001, end: 2, translated_text: "नमस्ते" }] },
    { ...valid, segments: [{ index: 1, start: 2, end: 1, translated_text: "नमस्ते" }] },
    { ...valid, segments: [
      { index: 1, start: 1, end: 2, translated_text: "नमस्ते" },
      { index: 1, start: 2, end: 3, translated_text: "दुनिया" },
    ] },
  ])("rejects malformed schemas, timings, or indexes", (input) => {
    expect(() => parseHindiDialogueImport(JSON.stringify(input))).toThrow();
  });
});
