import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "./client";
import type { HindiDialogueImport } from "./dialogueImport";
import { uploadResumable } from "./resumableUpload";

class FakeXHR {
  static instances: FakeXHR[] = [];
  static onSend: ((xhr: FakeXHR) => void) | undefined;

  readonly upload = {
    onprogress: null as ((event: { lengthComputable: boolean; loaded: number; total: number }) => void) | null,
  };
  method = "";
  url = "";
  status = 0;
  statusText = "";
  responseText = "";
  body: Document | XMLHttpRequestBodyInit | null = null;
  aborted = false;
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onabort: (() => void) | null = null;

  constructor() {
    FakeXHR.instances.push(this);
  }

  open(method: string, url: string) {
    this.method = method;
    this.url = url;
  }

  setRequestHeader() {}

  send(body: Document | XMLHttpRequestBodyInit | null = null) {
    this.body = body;
    FakeXHR.onSend?.(this);
  }

  abort() {
    this.aborted = true;
    this.onabort?.();
  }

  progress(loaded: number) {
    this.upload.onprogress?.({ lengthComputable: true, loaded, total: loaded });
  }

  respond(status: number, body?: unknown) {
    this.status = status;
    this.statusText = status >= 400 ? "Request failed" : "OK";
    this.responseText = body === undefined ? "" : JSON.stringify(body);
    this.onload?.();
  }

  fail() {
    this.onerror?.();
  }

  static reset() {
    FakeXHR.instances = [];
    FakeXHR.onSend = undefined;
  }
}

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status >= 400 ? "Request failed" : "OK",
    text: async () => (status === 204 ? "" : JSON.stringify(body)),
  } as Response;
}

function installBackend(fileSize: number, completeResponse?: () => Response) {
  let received = 0;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    if (method === "POST" && url.endsWith("/uploads")) {
      return jsonResponse({
        upload_id: "u".repeat(32),
        project_id: "p".repeat(32),
        filename: "episode.mp4",
        size_bytes: fileSize,
        received,
        chunk_bytes: 3,
      }, 201);
    }
    if (method === "GET") {
      return jsonResponse({
        upload_id: "u".repeat(32),
        project_id: "p".repeat(32),
        filename: "episode.mp4",
        size_bytes: fileSize,
        received,
        chunk_bytes: 3,
      });
    }
    if (method === "DELETE") return jsonResponse(undefined, 204);
    if (method === "POST" && url.endsWith("/complete")) {
      if (completeResponse) return completeResponse();
      return jsonResponse({ project_id: "p", video_id: "v", job_id: "j", status: "queued", video: {} }, 202);
    }
    throw new Error(`Unexpected fetch: ${method} ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return {
    fetchMock,
    get received() {
      return received;
    },
    set received(value: number) {
      received = value;
    },
  };
}

function offsetOf(xhr: FakeXHR): number {
  return Number(new URL(xhr.url, "http://localhost").searchParams.get("offset"));
}

const file = (length = 7) => new File(["x".repeat(length)], "episode.mp4", { type: "video/mp4" });

beforeEach(() => {
  vi.stubGlobal("XMLHttpRequest", FakeXHR);
});

afterEach(() => {
  vi.unstubAllGlobals();
  FakeXHR.reset();
});

describe("resumable video upload", () => {
  it("sends sequential chunks and reports monotonic progress", async () => {
    const backend = installBackend(7);
    const sent: { offset: number; size: number }[] = [];
    FakeXHR.onSend = (xhr) => {
      const body = xhr.body as Blob;
      const offset = offsetOf(xhr);
      sent.push({ offset, size: body.size });
      xhr.progress(body.size);
      backend.received = offset + body.size;
      xhr.respond(200, { received: backend.received, size_bytes: 7 });
    };
    const progress: number[] = [];
    const handle = uploadResumable("p".repeat(32), file(), {}, (value) => progress.push(value), undefined, {
      chunkBytes: 3,
    });

    await expect(handle.promise).resolves.toMatchObject({ job_id: "j" });
    expect(sent).toEqual([{ offset: 0, size: 3 }, { offset: 3, size: 3 }, { offset: 6, size: 1 }]);
    expect(progress).toEqual([...progress].sort((a, b) => a - b));
    expect(backend.fetchMock.mock.calls.map((call) => call[1]?.method ?? "GET")).toEqual(["POST", "POST"]);
  });

  it("sends confirmed dialogue import metadata with upload initialization", async () => {
    const backend = installBackend(3);
    const dialogueImport: HindiDialogueImport = {
      format: "hindi-dialogue-import",
      version: 1,
      language: "hi",
      timebase: "seconds",
      segments: [{ index: 1, start: 0.5, end: 2.5, translated_text: "नमस्ते दुनिया" }],
    };
    FakeXHR.onSend = (xhr) => {
      const body = xhr.body as Blob;
      const offset = offsetOf(xhr);
      backend.received = offset + body.size;
      xhr.respond(200, { received: backend.received, size_bytes: 3 });
    };
    const handle = uploadResumable("p".repeat(32), file(3), {}, undefined, undefined, { chunkBytes: 3 }, dialogueImport);

    await expect(handle.promise).resolves.toMatchObject({ job_id: "j" });
    const initBody = JSON.parse(String(backend.fetchMock.mock.calls[0][1]?.body)) as Record<string, unknown>;
    expect(initBody.dialogue_import).toEqual(dialogueImport);
  });

  it("resynchronizes after a network reset", async () => {
    const backend = installBackend(6);
    FakeXHR.onSend = (xhr) => {
      if (FakeXHR.instances.length === 1) {
        xhr.fail();
        return;
      }
      const body = xhr.body as Blob;
      backend.received = offsetOf(xhr) + body.size;
      xhr.respond(200, { received: backend.received, size_bytes: 6 });
    };
    const handle = uploadResumable("p".repeat(32), file(6), {}, undefined, undefined, {
      chunkBytes: 3,
      sleep: async () => undefined,
    });

    await expect(handle.promise).resolves.toMatchObject({ job_id: "j" });
    expect(FakeXHR.instances).toHaveLength(3);
    expect(backend.fetchMock.mock.calls.some((call) => call[1]?.method === undefined)).toBe(true);
  });

  it("resynchronizes from the server after a 409 offset conflict", async () => {
    const backend = installBackend(5);
    FakeXHR.onSend = (xhr) => {
      const offset = offsetOf(xhr);
      if (FakeXHR.instances.length === 1) {
        backend.received = 2;
        xhr.respond(409, { received: 2 });
        return;
      }
      const body = xhr.body as Blob;
      backend.received = offset + body.size;
      xhr.respond(200, { received: backend.received, size_bytes: 5 });
    };
    const handle = uploadResumable("p".repeat(32), file(5), {}, undefined, undefined, {
      chunkBytes: 2,
      sleep: async () => undefined,
    });

    await expect(handle.promise).resolves.toMatchObject({ job_id: "j" });
    expect(offsetOf(FakeXHR.instances[1])).toBe(2);
  });

  it("does not retry final 413 validation errors", async () => {
    const backend = installBackend(3);
    FakeXHR.onSend = (xhr) => xhr.respond(413, { detail: "Chunk too large" });
    const handle = uploadResumable("p".repeat(32), file(3), {}, undefined, undefined, {
      chunkBytes: 3,
      sleep: async () => undefined,
    });

    await expect(handle.promise).rejects.toMatchObject({ status: 413, message: "Chunk too large" });
    expect(FakeXHR.instances).toHaveLength(1);
    expect(backend.fetchMock).toHaveBeenCalledTimes(1);
  });

  it("stops after the configured consecutive failure limit", async () => {
    installBackend(3);
    FakeXHR.onSend = (xhr) => xhr.fail();
    const handle = uploadResumable("p".repeat(32), file(3), {}, undefined, undefined, {
      chunkBytes: 3,
      maxRetries: 2,
      sleep: async () => undefined,
    });

    await expect(handle.promise).rejects.toBeInstanceOf(ApiError);
    expect(FakeXHR.instances).toHaveLength(2);
  });

  it("retries transient completion errors", async () => {
    let attempts = 0;
    installBackend(3, () => {
      attempts += 1;
      return attempts === 1
        ? jsonResponse({ detail: "temporarily unavailable" }, 503)
        : jsonResponse({ project_id: "p", video_id: "v", job_id: "j", status: "queued", video: {} }, 202);
    });
    FakeXHR.onSend = (xhr) => {
      const body = xhr.body as Blob;
      const offset = offsetOf(xhr);
      xhr.respond(200, { received: offset + body.size, size_bytes: 3 });
    };
    const sleep = vi.fn(async () => undefined);
    const handle = uploadResumable("p".repeat(32), file(3), {}, undefined, undefined, {
      chunkBytes: 3,
      sleep,
    });

    await expect(handle.promise).resolves.toMatchObject({ job_id: "j" });
    expect(attempts).toBe(2);
    expect(sleep).toHaveBeenCalledWith(1000, expect.any(AbortSignal));
  });

  it("aborts an in-flight chunk and deletes the server session", async () => {
    const backend = installBackend(3);
    FakeXHR.onSend = () => undefined;
    const handle = uploadResumable("p".repeat(32), file(3), {}, undefined, undefined, { chunkBytes: 3 });
    await vi.waitFor(() => expect(FakeXHR.instances).toHaveLength(1));
    handle.abort();

    await expect(handle.promise).rejects.toMatchObject({ message: "Upload cancelled" });
    await vi.waitFor(() => expect(FakeXHR.instances[0].aborted).toBe(true));
    await vi.waitFor(() => {
      expect(backend.fetchMock.mock.calls.some((call) => call[1]?.method === "DELETE")).toBe(true);
    });
  });
});
