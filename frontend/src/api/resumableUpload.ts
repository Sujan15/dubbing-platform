import { ApiError, putBlob, request, type UploadHandle } from "./client";
import type { HindiDialogueImport } from "./dialogueImport";
import type { UploadOptions } from "./index";
import type { VideoUploadResponse } from "./types";

interface UploadSession {
  upload_id: string;
  project_id: string;
  filename: string;
  size_bytes: number;
  received: number;
  chunk_bytes: number;
}

export interface ResumableUploadConfig {
  chunkBytes?: number;
  maxRetries?: number;
  sleep?: (milliseconds: number, signal: AbortSignal) => Promise<void>;
}

const encode = encodeURIComponent;
const sessionPath = (projectId: string, uploadId: string) =>
  `/projects/${encode(projectId)}/uploads/${encode(uploadId)}`;

function isTransient(error: unknown): boolean {
  if (error instanceof ApiError) {
    return error.status === 0 || error.status >= 500 || [408, 409, 429].includes(error.status);
  }
  return error instanceof TypeError;
}

function wait(milliseconds: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const cleanup = () => signal.removeEventListener("abort", onAbort);
    const timer = window.setTimeout(() => {
      cleanup();
      resolve();
    }, milliseconds);
    const onAbort = () => {
      window.clearTimeout(timer);
      cleanup();
      reject(new DOMException("Upload cancelled", "AbortError"));
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

export function uploadResumable(
  projectId: string,
  file: File,
  opts: UploadOptions,
  onProgress?: (fraction: number) => void,
  onRetrying?: (retrying: boolean) => void,
  config: ResumableUploadConfig = {},
  dialogueImport?: HindiDialogueImport,
): UploadHandle<VideoUploadResponse> {
  const controller = new AbortController();
  const maxRetries = config.maxRetries ?? 6;
  const sleep = config.sleep ?? wait;
  let uploadId: string | undefined;
  let chunkRequest: UploadHandle<{ received: number; size_bytes: number }> | undefined;
  let rejectUpload: ((reason: unknown) => void) | undefined;
  let aborted = false;
  let lastProgress = 0;

  const report = (value: number) => {
    const bounded = Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : lastProgress;
    lastProgress = Math.max(lastProgress, bounded);
    onProgress?.(lastProgress);
  };
  const checkCancelled = () => {
    if (aborted) throw new ApiError(0, "Upload cancelled");
  };

  const promise = new Promise<VideoUploadResponse>((resolve, reject) => {
    rejectUpload = reject;
    void (async () => {
      const base = `/projects/${encode(projectId)}/uploads`;
      const session = await request<UploadSession>(base, {
        method: "POST",
        json: {
          filename: file.name,
          size_bytes: file.size,
          ...opts,
          ...(dialogueImport ? { dialogue_import: dialogueImport } : {}),
        },
      });
      uploadId = session.upload_id;
      if (aborted) {
        void request<void>(sessionPath(projectId, uploadId), { method: "DELETE" }).catch(() => undefined);
        checkCancelled();
      }
      let confirmed = session.received;
      const chunkBytes = config.chunkBytes ?? session.chunk_bytes;
      if (!Number.isInteger(chunkBytes) || chunkBytes <= 0) {
        throw new ApiError(502, "Server returned an invalid upload chunk size");
      }
      report(confirmed / file.size);

      let failures = 0;
      while (confirmed < file.size) {
        checkCancelled();
        const end = Math.min(file.size, confirmed + chunkBytes);
        const chunk = file.slice(confirmed, end);
        while (true) {
          checkCancelled();
          try {
            chunkRequest = putBlob<{ received: number; size_bytes: number }>(
              `${sessionPath(projectId, session.upload_id)}?offset=${confirmed}`,
              chunk,
              (fraction) => report((confirmed + fraction * chunk.size) / file.size),
            );
            const result = await chunkRequest.promise;
            chunkRequest = undefined;
            if (result.size_bytes !== file.size || result.received < confirmed || result.received > file.size) {
              throw new ApiError(502, "Server returned an invalid upload byte count");
            }
            confirmed = result.received;
            report(confirmed / file.size);
            failures = 0;
            onRetrying?.(false);
            break;
          } catch (error) {
            chunkRequest = undefined;
            checkCancelled();
            if (!isTransient(error) || ++failures >= maxRetries) throw error;
            onRetrying?.(true);
            await sleep(Math.min(1000 * 2 ** (failures - 1), 15000), controller.signal);
            const status = await request<UploadSession>(sessionPath(projectId, session.upload_id), {
              signal: controller.signal,
            });
            if (status.size_bytes !== file.size || status.received < 0 || status.received > file.size) {
              throw new ApiError(502, "Server returned an invalid upload resume point");
            }
            if (status.received > confirmed) failures = 0;
            confirmed = status.received;
            report(confirmed / file.size);
            break;
          }
        }
      }

      let completionFailures = 0;
      while (true) {
        checkCancelled();
        try {
          const result = await request<VideoUploadResponse>(`${sessionPath(projectId, session.upload_id)}/complete`, {
            method: "POST",
            signal: controller.signal,
          });
          report(1);
          onRetrying?.(false);
          resolve(result);
          return;
        } catch (error) {
          checkCancelled();
          if (!isTransient(error) || ++completionFailures >= maxRetries) throw error;
          onRetrying?.(true);
          await sleep(Math.min(1000 * 2 ** (completionFailures - 1), 15000), controller.signal);
        }
      }
    })().catch(reject);
  });

  return {
    promise,
    abort: () => {
      if (aborted) return;
      aborted = true;
      controller.abort();
      chunkRequest?.abort();
      if (uploadId) {
        void request<void>(sessionPath(projectId, uploadId), { method: "DELETE" }).catch(() => undefined);
      }
      rejectUpload?.(new ApiError(0, "Upload cancelled"));
    },
  };
}
