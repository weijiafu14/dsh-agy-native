import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { Context, Service } from '@deepseek-ai/cordis';
import LlmRuntime, { ReasoningEffortId } from '@deepseek-ai/dsh-llm';
import AgyAcpPlugin from '../dist/index.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FAKE_AGY_PATH = path.join(__dirname, 'fixtures', 'fake-agy.mjs');

class FakeAttachmentsService extends Service {
  calls = [];
  constructor(ctx) {
    super(ctx, 'attachments', true);
  }
  async readImage(ref, signal) {
    signal?.throwIfAborted?.();
    this.calls.push({ method: 'readImage', id: ref.attachmentId });
    return {
      ref,
      data: Buffer.from(`CORDIS_RAW:${ref.attachmentId}`),
    };
  }
  async readImageRequest(ref, target, signal) {
    signal?.throwIfAborted?.();
    this.calls.push({ method: 'readImageRequest', id: ref.attachmentId, target });
    return {
      attachment: ref,
      data: Buffer.from(`CORDIS_PROJ:${ref.attachmentId}:${target.maxBytes}`),
      mediaType: 'image/jpeg',
      bytes: 40,
      width: target.width,
      height: target.height,
    };
  }
}

test('dsh-agy-native mounts cleanly in real Cordis + @deepseek-ai/dsh-llm LlmRuntime and unloads cleanly', async (t) => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-cordis-test-'));
  const ctx = new Context();
  t.after(async () => {
    await ctx.fiber.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  });

  const llmFiber = ctx.plugin(LlmRuntime);
  await llmFiber.inertia;

  const pluginFiber = ctx.plugin(AgyAcpPlugin, {
    agyPath: FAKE_AGY_PATH,
    cacheDir: tmpCache,
  });
  await pluginFiber.inertia;

  const providers = ctx.llm.listProviders();
  assert.equal(providers.length, 1);
  assert.equal(providers[0].id, 'agy-acp');

  const configurable = ctx.llm.listConfigurableProviders();
  assert.equal(configurable.length, 1);
  assert.equal(configurable[0].provider, 'agy-acp');
  assert.equal(configurable[0].nativeAuth?.oauth, true);

  const models = await ctx.llm.listModels('agy-acp');
  assert.equal(models.length, 2);
  assert.equal(models[0].id, 'gemini-4-carbon');
  assert.equal(models[1].id, 'gemini-4-hydrogen');

  // After discovery, provider name reflects discovered subscription tier
  const updatedProviders = ctx.llm.listProviders();
  assert.equal(updatedProviders[0].name, 'Antigravity (Google AI Ultra)');

  const prepared = await ctx.llm.prepareCall({
    provider: 'agy-acp',
    model: 'gemini-4-hydrogen',
    reasoningEffort: ReasoningEffortId('xhigh'),
  });
  assert.equal(prepared.config.model, 'gemini-4-hydrogen');
  assert.equal(prepared.config.reasoningEffort, 'xhigh');

  const chunks = [];
  for await (const chunk of prepared.stream({
    ...prepared.config,
    messages: [{ role: 'user', content: [{ type: 'text', text: 'Hello via LlmRuntime' }] }],
  })) {
    chunks.push(chunk);
  }

  const textEnd = chunks.find((c) => c.type === 'block-end' && c.block.type === 'text');
  assert.match(textEnd.block.text, /Model=gemini-4-hydrogen-xhigh/);

  // Unload plugin fiber and verify provider route is cleanly released
  await pluginFiber.dispose();
  assert.equal(ctx.llm.listProviders().length, 0);
  assert.equal(ctx.llm.listConfigurableProviders().length, 0);
});

function createCordisStepRunner(ctx, sessionId, tools) {
  return async (messages) => {
    const prepared = await ctx.llm.prepareCall({
      provider: 'agy-acp',
      model: 'gemini-4-carbon',
    });
    const out = [];
    for await (const c of prepared.stream({
      ...prepared.config,
      sessionId,
      messages,
      tools,
    })) {
      out.push(c);
    }
    return out;
  };
}

test('dsh-agy-native plugin delivers projected tool images and mid-turn user images through Cordis ctx.attachments', async (t) => {
  const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-cordis-img-'));
  const ctx = new Context();
  t.after(async () => {
    await ctx.fiber.dispose();
    fs.rmSync(tmpCache, { recursive: true, force: true });
  });

  await ctx.plugin(LlmRuntime).inertia;
  await ctx.plugin(FakeAttachmentsService).inertia;
  await ctx.plugin(AgyAcpPlugin, {
    agyPath: FAKE_AGY_PATH,
    batchWindowMs: 20,
    cacheDir: tmpCache,
  }).inertia;

  const tools = [
    { name: 'get_left', description: 'Left', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    { name: 'get_right', description: 'Right', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
  ];
  const nextStep = createCordisStepRunner(ctx, 'cordis-img-1', tools);

  const u1 = {
    id: 'u-cordis-1',
    role: 'user',
    content: [{ type: 'text', text: 'Run CALL_STRAGGLER_TOOLS now' }],
  };
  const s1 = await nextStep([u1]);
  const call1 = s1.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block;
  const fin1 = s1.find((c) => c.type === 'finish');

  await new Promise((r) => setTimeout(r, 70));

  const a1 = { id: 'a-c-1', role: 'assistant', content: [call1], source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: fin1.replayState } };
  const tr1 = { id: 'tr-c-1', role: 'tool', toolCallId: call1.id, content: [{ type: 'text', text: 'LEFT_DONE' }] };

  const s2 = await nextStep([u1, a1, tr1]);
  const call2 = s2.find((c) => c.type === 'block-end' && c.block.type === 'tool-call').block;
  const fin2 = s2.find((c) => c.type === 'finish');

  const a2 = { id: 'a-c-2', role: 'assistant', content: [call2], source: { provider: 'agy-acp', model: 'gemini-4-carbon', replayState: fin2.replayState } };
  const tr2 = {
    id: 'tr-c-2',
    role: 'tool',
    toolCallId: call2.id,
    content: [
      { type: 'text', text: 'DOC_PAGE' },
      {
        type: 'image',
        attachment: {
          attachmentId: 'oversized-render',
          mediaType: 'image/png',
          bytes: 2_100_000,
          width: 2400,
          height: 1800,
        },
      },
    ],
  };
  const midUserImg = {
    id: 'u-mid-img',
    role: 'user',
    content: [
      { type: 'text', text: 'Compare with this WeChat table:' },
      {
        type: 'image',
        attachment: {
          attachmentId: 'small-wx-table',
          mediaType: 'image/png',
          bytes: 31_820,
          width: 792,
          height: 345,
        },
      },
    ],
  };

  const s3 = await nextStep([u1, a1, tr1, a2, tr2, midUserImg]);
  const finalReply = s3.find((c) => c.type === 'block-end' && c.block.type === 'text').block.text;
  assert.match(finalReply, /DOC_PAGE\|BLOCK\|\[mcp-img:image\/jpeg:\d+\]\|BLOCK\|<dsh_context_note>[\s\S]*Compare with this WeChat table:[\s\S]*\|BLOCK\|\[mcp-img:image\/png:\d+\]/);
  assert.equal(ctx.attachments.calls.find((c) => c.id === 'oversized-render')?.method, 'readImageRequest');
  assert.equal(ctx.attachments.calls.find((c) => c.id === 'small-wx-table')?.method, 'readImage');
});
