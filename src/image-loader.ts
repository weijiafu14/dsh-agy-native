import type {
  AttachmentStore,
  ImageAttachmentRef,
  ImageRequestTarget,
} from '@deepseek-ai/dsh-attachment';
import type { ImageBytesLoader } from './session-sync.js';

/**
 * Antigravity CLI (`agy`) caps `CallToolResult` stored on a trajectory step at 1 MiB.
 * Keeping raw image bytes <= 700 KB (~933 KB base64) and total base64 across all images
 * in a single MCP tool result <= 940 KB leaves comfortable headroom for JSON framing and text.
 */
export const AGY_MAX_REQUEST_IMAGE_BYTES = 700_000;
export const AGY_MAX_MCP_TOOL_IMAGE_BASE64_BYTES = 940_000;

/** Default 2048x2048 total-pixel budget matching DSH's multimodal request projection policy. */
export const AGY_MAX_REQUEST_IMAGE_PIXELS = 4_194_304;

export function isAbortFailure(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true;
  return err instanceof Error && err.name === 'AbortError';
}

function isProjectionUnsupportedError(err: unknown): boolean {
  return (
    err instanceof Error &&
    'code' in err &&
    (err as { code?: unknown }).code === 'ATTACHMENT_PROJECTION_UNSUPPORTED'
  );
}

/**
 * Compute aspect-preserving integer target dimensions matching `@deepseek-ai/dsh-attachment`
 * `requestImageDimensions` (floor long edge, round short edge, inward `<= maxPixels` clamp)
 * so target-keyed `AttachmentStore` projection caches hit without needing a runtime peer import.
 */
export function computeProjectedImageTarget(
  ref: Pick<ImageAttachmentRef, 'width' | 'height'>,
  maxBytes = AGY_MAX_REQUEST_IMAGE_BYTES,
  maxPixels = AGY_MAX_REQUEST_IMAGE_PIXELS,
): ImageRequestTarget {
  const width = Math.trunc(ref.width);
  const height = Math.trunc(ref.height);
  if (!(width > 0 && height > 0)) {
    throw new RangeError(`Invalid image dimensions: ${String(ref.width)}x${String(ref.height)}`);
  }
  const scale = Math.min(1, Math.sqrt(maxPixels / (width * height)));
  if (scale === 1) {
    return { width, height, maxBytes };
  }
  if (width >= height) {
    let projectedWidth = Math.max(1, Math.floor(width * scale));
    let projectedHeight = Math.max(1, Math.round((projectedWidth * height) / width));
    while (projectedWidth * projectedHeight > maxPixels && projectedWidth > 1) {
      projectedWidth -= 1;
      projectedHeight = Math.max(1, Math.round((projectedWidth * height) / width));
    }
    return { width: projectedWidth, height: projectedHeight, maxBytes };
  }
  let projectedHeight = Math.max(1, Math.floor(height * scale));
  let projectedWidth = Math.max(1, Math.round((projectedHeight * width) / height));
  while (projectedWidth * projectedHeight > maxPixels && projectedHeight > 1) {
    projectedHeight -= 1;
    projectedWidth = Math.max(1, Math.round((projectedHeight * width) / height));
  }
  return { width: projectedWidth, height: projectedHeight, maxBytes };
}

/**
 * Create a resilient `ImageBytesLoader` backed by DSH's `ctx.attachments` service:
 * - Fast-paths small images via `attachments.readImage(ref, signal)`.
 * - Projects oversized images (`> effectiveMaxBytes` or `> 4.19 MP`) via `attachments.readImageRequest(...)`
 *   so base64 tool/prompt payloads fit within `agy`'s 1 MiB `CallToolResult` cap.
 * - Degrades missing/corrupt attachment errors to `undefined` (`[Image unavailable: ...]`)
 *   instead of crashing the entire turn, while still propagating `AbortSignal` cancellations.
 */
export function createAttachmentImageLoader(
  getAttachments: () => AttachmentStore | undefined,
  opts?: { maxBytes?: number; maxPixels?: number },
): ImageBytesLoader {
  const defaultMaxBytes = opts?.maxBytes ?? AGY_MAX_REQUEST_IMAGE_BYTES;
  const maxPixels = opts?.maxPixels ?? AGY_MAX_REQUEST_IMAGE_PIXELS;

  return async (ref: ImageAttachmentRef, signal?: AbortSignal, maxBytesOverride?: number) => {
    if (signal?.aborted) {
      throw signal.reason ?? new Error('Image load aborted');
    }
    const attachments = getAttachments();
    if (!attachments) return undefined;

    const effectiveMaxBytes =
      typeof maxBytesOverride === 'number' && maxBytesOverride > 0
        ? Math.min(defaultMaxBytes, Math.trunc(maxBytesOverride))
        : defaultMaxBytes;
    const hasValidDimensions = ref.width > 0 && ref.height > 0;
    const needsProjection =
      hasValidDimensions &&
      ((typeof ref.bytes === 'number' && ref.bytes > effectiveMaxBytes) ||
        ref.width * ref.height > maxPixels);

    if (needsProjection && typeof attachments.readImageRequest === 'function') {
      try {
        const target = computeProjectedImageTarget(ref, effectiveMaxBytes, maxPixels);
        const projected = await attachments.readImageRequest(ref, target, signal);
        return {
          base64: Buffer.from(projected.data).toString('base64'),
          mimeType: projected.mediaType,
        };
      } catch (err) {
        if (isAbortFailure(err, signal)) throw err;
        if (!isProjectionUnsupportedError(err)) return undefined;
      }
    }

    if (typeof attachments.readImage !== 'function') return undefined;
    try {
      const stored = await attachments.readImage(ref, signal);
      return {
        base64: Buffer.from(stored.data).toString('base64'),
        mimeType: stored.ref.mediaType,
      };
    } catch (err) {
      if (isAbortFailure(err, signal)) throw err;
      return undefined;
    }
  };
}
