import test from 'node:test';
import assert from 'node:assert/strict';

import {
  AGY_MAX_MCP_TOOL_IMAGE_BASE64_BYTES,
  buildIncrementalPromptParts,
  buildMcpToolResultContent,
  computeProjectedImageTarget,
  createAttachmentImageLoader,
  planSessionSync,
} from '../dist/core.js';

test('createAttachmentImageLoader projects oversized images (<1 MiB MCP CallToolResult cap), fast-paths small images, and degrades missing attachments without crashing', async () => {
  const calls = [];
  const fakeAttachments = {
    async readImage(ref, signal) {
      signal?.throwIfAborted?.();
      calls.push({ method: 'readImage', id: ref.attachmentId });
      if (ref.attachmentId === 'missing-sha') {
        const err = new Error('Attachment object is missing.');
        err.code = 'ATTACHMENT_NOT_FOUND';
        throw err;
      }
      return {
        ref,
        data: Buffer.from(`RAW:${ref.attachmentId}`),
      };
    },
    async readImageRequest(ref, target, signal) {
      signal?.throwIfAborted?.();
      calls.push({ method: 'readImageRequest', id: ref.attachmentId, target });
      if (ref.attachmentId === 'no-proj-sha') {
        const err = new Error('Projection unsupported');
        err.code = 'ATTACHMENT_PROJECTION_UNSUPPORTED';
        throw err;
      }
      return {
        attachment: ref,
        data: Buffer.from(`PROJECTED:${ref.attachmentId}:${target.width}x${target.height}:${target.maxBytes}`),
        mediaType: 'image/jpeg',
        bytes: 48,
        width: target.width,
        height: target.height,
      };
    },
  };

  const loadImage = createAttachmentImageLoader(() => fakeAttachments);

  // 1. Small image (31 KB, 792x345, like WeChat inbound table): uses readImage directly
  const small = await loadImage({
    attachmentId: 'small-sha',
    mediaType: 'image/png',
    bytes: 31_820,
    width: 792,
    height: 345,
    name: '648333d1-image.png',
  });
  assert.deepEqual(small, {
    base64: Buffer.from('RAW:small-sha').toString('base64'),
    mimeType: 'image/png',
  });

  // 2. Oversized byte/pixel image (2.4 MB, 4000x2000 > 4,194,304 px & > 700,000 bytes): projects via readImageRequest
  const large = await loadImage({
    attachmentId: 'large-sha',
    mediaType: 'image/png',
    bytes: 2_400_000,
    width: 4000,
    height: 2000,
    name: 'fullpage.png',
  });
  assert.ok(large);
  assert.equal(large.mimeType, 'image/jpeg');
  const projCall = calls.find((c) => c.id === 'large-sha');
  assert.equal(projCall.method, 'readImageRequest');
  assert.ok(projCall.target.width * projCall.target.height <= 4_194_304);
  assert.ok(projCall.target.maxBytes <= 700_000);

  // 3. Backend without projection support falls back to readImage cleanly
  const fallback = await loadImage({
    attachmentId: 'no-proj-sha',
    mediaType: 'image/png',
    bytes: 1_200_000,
    width: 1600,
    height: 1200,
  });
  assert.deepEqual(fallback, {
    base64: Buffer.from('RAW:no-proj-sha').toString('base64'),
    mimeType: 'image/png',
  });

  // 4. Pruned/missing attachment returns undefined (triggering [Image unavailable: ...] instead of crashing turn)
  const missing = await loadImage({
    attachmentId: 'missing-sha',
    mediaType: 'image/png',
    bytes: 1024,
    width: 100,
    height: 100,
  });
  assert.equal(missing, undefined);

  // 5. Aborted signal still rejects promptly
  const ac = new AbortController();
  ac.abort(new Error('turn-cancelled'));
  await assert.rejects(
    () =>
      loadImage(
        {
          attachmentId: 'small-sha',
          mediaType: 'image/png',
          bytes: 100,
          width: 10,
          height: 10,
        },
        ac.signal,
      ),
    /turn-cancelled/,
  );
});

test('buildIncrementalPromptParts preserves live image blocks inside incremental tool results', async () => {
  const parts = await buildIncrementalPromptParts({
    tailMessages: [
      {
        id: 'tool-img-1',
        role: 'tool',
        toolCallId: 'agy_call_6_5540f09e',
        isError: false,
        content: [
          {
            type: 'text',
            text: '<path>/Users/test/.dsh/weixin/media/inbound/648333d1-image.png</path>\nimage/png, 792x345',
          },
          {
            type: 'image',
            attachment: {
              attachmentId: 'sha256:28e14d5d',
              mediaType: 'image/png',
              bytes: 31_820,
              width: 792,
              height: 345,
              name: '648333d1-image.png',
            },
          },
        ],
      },
      {
        id: 'u-follow-1',
        role: 'user',
        content: [{ type: 'text', text: 'Use exact program rows from that image.' }],
      },
    ],
    loadImage: async (ref) => ({
      base64: Buffer.from(`IMG:${ref.attachmentId}`).toString('base64'),
      mimeType: ref.mediaType,
    }),
  });

  const imageParts = parts.filter((p) => p.type === 'image');
  assert.equal(imageParts.length, 1);
  assert.deepEqual(imageParts[0], {
    type: 'image',
    data: Buffer.from('IMG:sha256:28e14d5d').toString('base64'),
    mimeType: 'image/png',
  });
  const combinedText = parts
    .filter((p) => p.type === 'text')
    .map((p) => p.text)
    .join('\n');
  assert.match(combinedText, /<tool_result id="agy_call_6_5540f09e" status="ok">/);
  assert.doesNotMatch(combinedText, /\[Image attached:/);
});

test('planSessionSync + buildMcpToolResultContent preserve image blocks attached to mid-turn user messages during pending tool resolution', async () => {
  const messages = [
    {
      id: 'u-1',
      role: 'user',
      content: [{ type: 'text', text: 'Inspect directory' }],
    },
    {
      id: 'a-1',
      role: 'assistant',
      content: [{ type: 'tool-call', id: 'call_1', name: 'glob', arguments: '{}' }],
      source: {
        provider: 'agy-acp',
        model: 'gemini-4-carbon',
        replayState: {
          response: {
            version: 1,
            acpSessionId: 'sess-mid-img',
            rawModelId: 'gemini-4-carbon-medium',
            syncedMessageCount: 2,
            toolsFingerprint: 'fp-1',
          },
        },
      },
    },
    {
      id: 't-1',
      role: 'tool',
      toolCallId: 'call_1',
      isError: false,
      content: [{ type: 'text', text: 'inbound/648333d1-image.png' }],
    },
    {
      id: 'u-mid-steer',
      role: 'user',
      content: [
        { type: 'text', text: 'Also check this second schedule photo:' },
        {
          type: 'image',
          attachment: {
            attachmentId: 'sha256:mid-turn-photo',
            mediaType: 'image/jpeg',
            bytes: 42_000,
            width: 800,
            height: 600,
            name: 'schedule-2.jpg',
          },
        },
      ],
    },
  ];

  const decision = planSessionSync({
    messages,
    activeAcpSessionId: 'sess-mid-img',
    lastToolsFingerprint: 'fp-1',
    currentToolsFingerprint: 'fp-1',
    pendingToolCallIds: new Set(['call_1']),
    allowResumeFromReplay: true,
  });

  assert.equal(decision.kind, 'resolve-pending-tools');
  const res = decision.resolutions[0];
  const mcpContent = await buildMcpToolResultContent({
    content: res.content,
    trailingNotes: res.trailingNotes,
    trailingBlocks: res.trailingBlocks,
    loadImage: async (ref) => ({
      base64: Buffer.from(`MID:${ref.attachmentId}`).toString('base64'),
      mimeType: ref.mediaType,
    }),
  });

  const imgItems = mcpContent.filter((item) => item.type === 'image');
  assert.equal(imgItems.length, 1);
  assert.deepEqual(imgItems[0], {
    type: 'image',
    data: Buffer.from('MID:sha256:mid-turn-photo').toString('base64'),
    mimeType: 'image/jpeg',
  });
  const noteItems = mcpContent.filter(
    (item) => item.type === 'text' && item.text.includes('<dsh_context_note>'),
  );
  assert.equal(noteItems.length, 1);
  assert.match(noteItems[0].text, /Also check this second schedule photo:/);
});

test('computeProjectedImageTarget matches dsh-attachment requestImageDimensions rounding and buildMcpToolResultContent enforces cumulative <1 MiB base64 budget across multi-image tool results', async () => {
  // Exact rounding parity with @deepseek-ai/dsh-attachment requestImageDimensions(3000, 1999, 4_194_304)
  const target = computeProjectedImageTarget({ width: 3000, height: 1999 }, 700_000, 4_194_304);
  assert.deepEqual(target, { width: 2508, height: 1671, maxBytes: 700_000 });

  // Multi-image tool result (e.g. document_render 2 pages) scales per-image maxBytes and enforces cumulative cap
  const observedMaxBytes = [];
  const loadImage = createAttachmentImageLoader(() => ({
    async readImage(ref) {
      return { ref, data: Buffer.alloc(720_000, 0x41) }; // ~960 KB base64 (> 940 KB cap)
    },
    async readImageRequest(ref, reqTarget) {
      observedMaxBytes.push(reqTarget.maxBytes);
      if (ref.attachmentId === 'uncompressible-page-2') {
        const err = new Error('Projection unsupported');
        err.code = 'ATTACHMENT_PROJECTION_UNSUPPORTED';
        throw err;
      }
      return {
        attachment: ref,
        data: Buffer.alloc(100_000, 0x42),
        mediaType: 'image/jpeg',
        bytes: 100_000,
        width: reqTarget.width,
        height: reqTarget.height,
      };
    },
  }));

  const items = await buildMcpToolResultContent({
    content: [
      { type: 'text', text: 'Rendered 2 pages' },
      {
        type: 'image',
        attachment: { attachmentId: 'page-1', mediaType: 'image/png', bytes: 900_000, width: 1600, height: 1200, name: 'p1.png' },
      },
      {
        type: 'image',
        attachment: { attachmentId: 'uncompressible-page-2', mediaType: 'image/png', bytes: 900_000, width: 1600, height: 1200, name: 'p2.png' },
      },
    ],
    loadImage,
  });

  // 2 live images -> per-image target maxBytes scaled down to <= 350_000
  assert.deepEqual(observedMaxBytes, [350_000, 350_000]);
  const imageItems = items.filter((i) => i.type === 'image');
  assert.equal(imageItems.length, 1);
  const totalB64 = imageItems.reduce((sum, i) => sum + i.data.length, 0);
  assert.ok(totalB64 <= AGY_MAX_MCP_TOOL_IMAGE_BASE64_BYTES);
  const omittedNotice = items.find((i) => i.type === 'text' && i.text.includes('p2.png'));
  assert.ok(omittedNotice, 'Expected oversized fallback second image to degrade cleanly to text notice');
});
