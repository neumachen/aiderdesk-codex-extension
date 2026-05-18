import { describe, expect, it, vi } from 'vitest';

import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3FinishReason,
  LanguageModelV3StreamPart,
  LanguageModelV3Usage,
} from '@ai-sdk/provider';

import { formatStreamError, wrapStreamOnly } from '../stream-only-adapter';

const stubCallOptions: LanguageModelV3CallOptions = {
  prompt: [],
} as unknown as LanguageModelV3CallOptions;

// V3 usage requires every sub-field to be set (not optional). These helpers
// keep the per-test fixtures readable by hiding the cacheRead/noCache/raw
// fields the adapter doesn't care about. These fixtures describe what the
// INNER (V3) model emits on the stream; result assertions use the *expected*
// helpers below, which model the flattened V2 shape the adapter returns.
const mkUsage = (inputTotal: number, outputTotal: number): LanguageModelV3Usage => ({
  inputTokens: { total: inputTotal, noCache: inputTotal, cacheRead: undefined, cacheWrite: undefined },
  outputTokens: { total: outputTotal, text: outputTotal, reasoning: undefined },
});

const mkFinish = (unified: LanguageModelV3FinishReason['unified']): LanguageModelV3FinishReason => ({
  unified,
  raw: unified,
});

// The adapter flattens V3 structured usage/finishReason to V2 scalar/string
// shapes (see stream-only-adapter.ts header). These helpers describe what
// `doGenerate`'s return value should look like for a given V3 input.
const expectedUsage = (inputTotal: number | undefined, outputTotal: number | undefined) => ({
  inputTokens: inputTotal,
  outputTokens: outputTotal,
  totalTokens:
    typeof inputTotal === 'number' || typeof outputTotal === 'number'
      ? (inputTotal ?? 0) + (outputTotal ?? 0)
      : undefined,
  reasoningTokens: undefined,
  cachedInputTokens: undefined,
});

const expectedFinish = (unified: LanguageModelV3FinishReason['unified']) => unified;

const mkStream = (parts: LanguageModelV3StreamPart[]): ReadableStream<LanguageModelV3StreamPart> =>
  new ReadableStream<LanguageModelV3StreamPart>({
    start(controller) {
      for (const p of parts) controller.enqueue(p);
      controller.close();
    },
  });

const mkModel = (
  parts: LanguageModelV3StreamPart[],
  extras: { request?: { body?: unknown }; response?: { headers?: Record<string, string> } } = {},
): LanguageModelV3 => ({
  specificationVersion: 'v3',
  provider: 'codex-auth',
  modelId: 'gpt-5.5',
  supportedUrls: {},
  doStream: vi.fn().mockResolvedValue({ stream: mkStream(parts), ...extras }),
  doGenerate: vi.fn().mockRejectedValue(new Error('doGenerate should not be called')),
});

describe('wrapStreamOnly', () => {
  it('routes doGenerate through doStream and never invokes the underlying doGenerate', async () => {
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'text-start', id: 't1' },
      { type: 'text-delta', id: 't1', delta: 'Hello, ' },
      { type: 'text-delta', id: 't1', delta: 'world!' },
      { type: 'text-end', id: 't1' },
      {
        type: 'finish',
        finishReason: mkFinish('stop'),
        usage: mkUsage(5, 3),
      },
    ]);

    const wrapped = wrapStreamOnly(inner);
    const result = await wrapped.doGenerate(stubCallOptions);

    expect(inner.doStream).toHaveBeenCalledTimes(1);
    expect(inner.doGenerate).not.toHaveBeenCalled();
    expect(result.content).toEqual([{ type: 'text', text: 'Hello, world!', providerMetadata: undefined }]);
    expect(result.finishReason).toEqual(expectedFinish('stop'));
    expect(result.usage).toEqual(expectedUsage(5, 3));
  });

  it('preserves stream-emission order across reasoning and text parts', async () => {
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'reasoning-start', id: 'r1' },
      { type: 'reasoning-delta', id: 'r1', delta: 'thinking...' },
      { type: 'reasoning-end', id: 'r1' },
      { type: 'text-start', id: 't1' },
      { type: 'text-delta', id: 't1', delta: 'answer' },
      { type: 'text-end', id: 't1' },
      {
        type: 'finish',
        finishReason: mkFinish('stop'),
        usage: mkUsage(1, 1),
      },
    ]);

    const result = await wrapStreamOnly(inner).doGenerate(stubCallOptions);

    expect(result.content.map((c) => c.type)).toEqual(['reasoning', 'text']);
    expect((result.content[0] as { text: string }).text).toBe('thinking...');
    expect((result.content[1] as { text: string }).text).toBe('answer');
  });

  it('captures warnings from stream-start and response-metadata fields', async () => {
    const ts = new Date('2026-05-13T03:20:13.000Z');
    const inner = mkModel([
      { type: 'stream-start', warnings: [{ type: 'other', message: 'unsupported foo' }] },
      { type: 'response-metadata', id: 'resp_1', timestamp: ts, modelId: 'gpt-5.5' },
      { type: 'text-start', id: 't1' },
      { type: 'text-delta', id: 't1', delta: 'ok' },
      { type: 'text-end', id: 't1' },
      {
        type: 'finish',
        finishReason: mkFinish('stop'),
        usage: mkUsage(1, 1),
      },
    ]);

    const result = await wrapStreamOnly(inner).doGenerate(stubCallOptions);

    expect(result.warnings).toEqual([{ type: 'other', message: 'unsupported foo' }]);
    expect(result.response).toMatchObject({ id: 'resp_1', timestamp: ts, modelId: 'gpt-5.5' });
  });

  it('appends tool-call parts as-is in stream order', async () => {
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'tool-call', toolCallId: 'tc_1', toolName: 'do_thing', input: '{"a":1}' },
      {
        type: 'finish',
        finishReason: mkFinish('tool-calls'),
        usage: mkUsage(1, 1),
      },
    ]);

    const result = await wrapStreamOnly(inner).doGenerate(stubCallOptions);

    expect(result.content).toEqual([{ type: 'tool-call', toolCallId: 'tc_1', toolName: 'do_thing', input: '{"a":1}' }]);
    expect(result.finishReason).toEqual(expectedFinish('tool-calls'));
  });

  it('passes doStream through to the inner model so streamText keeps its native streaming path', async () => {
    const inner = mkModel([]);
    const wrapped = wrapStreamOnly(inner);

    const opts = { foo: 'bar' } as unknown as LanguageModelV3CallOptions;
    await wrapped.doStream(opts);

    expect(inner.doStream).toHaveBeenCalledTimes(1);
    expect(inner.doStream).toHaveBeenCalledWith(expect.objectContaining({ foo: 'bar' }));
  });

  it('flattens V3 finish chunks on the stream so AiderDesk gets V2-shaped usage/finishReason', async () => {
    // Regression for React #31: AiderDesk reads usage.outputTokens off the
    // 'finish' chunk as it arrives. Leaving it as the V3 structured object
    // ({total, text, reasoning}) crashes the live token-usage UI mid-stream.
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'text-start', id: 't1' },
      { type: 'text-delta', id: 't1', delta: 'hi' },
      { type: 'text-end', id: 't1' },
      {
        type: 'finish',
        finishReason: mkFinish('stop'),
        usage: mkUsage(7, 4),
      },
    ]);

    const { stream } = await wrapStreamOnly(inner).doStream(stubCallOptions);
    const parts: LanguageModelV3StreamPart[] = [];
    const reader = stream.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) parts.push(value);
    }
    reader.releaseLock();

    const finish = parts.find((p) => p.type === 'finish');
    if (!finish || finish.type !== 'finish') throw new Error('expected a finish chunk');
    expect(finish.usage).toEqual(expectedUsage(7, 4));
    expect(finish.finishReason).toEqual(expectedFinish('stop'));
  });

  it('leaves non-finish chunks alone on the stream path', async () => {
    const inner = mkModel([
      { type: 'stream-start', warnings: [{ type: 'other', message: 'noted' }] },
      { type: 'text-start', id: 't1' },
      { type: 'text-delta', id: 't1', delta: 'hi' },
      { type: 'text-end', id: 't1' },
      {
        type: 'finish',
        finishReason: mkFinish('stop'),
        usage: mkUsage(1, 1),
      },
    ]);

    const { stream } = await wrapStreamOnly(inner).doStream(stubCallOptions);
    const parts: LanguageModelV3StreamPart[] = [];
    const reader = stream.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) parts.push(value);
    }
    reader.releaseLock();

    expect(parts.map((p) => p.type)).toEqual(['stream-start', 'text-start', 'text-delta', 'text-end', 'finish']);
    const streamStart = parts[0];
    if (streamStart?.type !== 'stream-start') throw new Error('expected stream-start');
    expect(streamStart.warnings).toEqual([{ type: 'other', message: 'noted' }]);
  });

  it('strips maxOutputTokens before calling doStream (Codex rejects it as Unsupported parameter)', async () => {
    const inner = mkModel([]);
    const wrapped = wrapStreamOnly(inner);

    const opts = { prompt: [], maxOutputTokens: 128000 } as unknown as LanguageModelV3CallOptions;
    await wrapped.doStream(opts);

    const forwarded = (inner.doStream as ReturnType<typeof vi.fn>).mock.calls[0]?.[0];
    expect(forwarded.maxOutputTokens).toBeUndefined();
  });

  it('strips maxOutputTokens on the doGenerate path too', async () => {
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'text-start', id: 't1' },
      { type: 'text-delta', id: 't1', delta: 'ok' },
      { type: 'text-end', id: 't1' },
      {
        type: 'finish',
        finishReason: mkFinish('stop'),
        usage: mkUsage(1, 1),
      },
    ]);
    const wrapped = wrapStreamOnly(inner);

    const opts = { prompt: [], maxOutputTokens: 128000 } as unknown as LanguageModelV3CallOptions;
    await wrapped.doGenerate(opts);

    const forwarded = (inner.doStream as ReturnType<typeof vi.fn>).mock.calls[0]?.[0];
    expect(forwarded.maxOutputTokens).toBeUndefined();
  });

  it('does not mutate the caller-supplied options object', async () => {
    const inner = mkModel([]);
    const wrapped = wrapStreamOnly(inner);

    const opts = { prompt: [], maxOutputTokens: 128000 } as unknown as LanguageModelV3CallOptions & {
      maxOutputTokens: number;
    };
    await wrapped.doStream(opts);

    expect(opts.maxOutputTokens).toBe(128000);
  });

  it('throws when the stream emits an error part', async () => {
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'error', error: new Error('upstream blew up') },
    ]);

    await expect(wrapStreamOnly(inner).doGenerate(stubCallOptions)).rejects.toThrow('upstream blew up');
  });

  it('wraps non-Error error payloads from the error part', async () => {
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'error', error: 'string error' },
    ]);

    await expect(wrapStreamOnly(inner).doGenerate(stubCallOptions)).rejects.toThrow('string error');
  });

  it('forwards request/response metadata from doStream onto the doGenerate result', async () => {
    const inner = mkModel(
      [
        { type: 'stream-start', warnings: [] },
        { type: 'text-start', id: 't1' },
        { type: 'text-delta', id: 't1', delta: 'hi' },
        { type: 'text-end', id: 't1' },
        {
          type: 'finish',
          finishReason: mkFinish('stop'),
          usage: mkUsage(1, 1),
        },
      ],
      { request: { body: { foo: 'bar' } }, response: { headers: { 'x-request-id': 'abc' } } },
    );

    const result = await wrapStreamOnly(inner).doGenerate(stubCallOptions);

    expect(result.request).toEqual({ body: { foo: 'bar' } });
    expect(result.response?.headers).toEqual({ 'x-request-id': 'abc' });
  });

  it('forwards provider, modelId, specificationVersion, and supportedUrls from the inner model', () => {
    const inner = mkModel([]);
    const wrapped = wrapStreamOnly(inner);

    expect(wrapped.specificationVersion).toBe('v3');
    expect(wrapped.provider).toBe('codex-auth');
    expect(wrapped.modelId).toBe('gpt-5.5');
    expect(wrapped.supportedUrls).toBe(inner.supportedUrls);
  });

  it('handles deltas that arrive before their text-start (defensive)', async () => {
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'text-delta', id: 't1', delta: 'a' },
      { type: 'text-delta', id: 't1', delta: 'b' },
      {
        type: 'finish',
        finishReason: mkFinish('stop'),
        usage: mkUsage(1, 1),
      },
    ]);

    const result = await wrapStreamOnly(inner).doGenerate(stubCallOptions);

    expect(result.content).toEqual([{ type: 'text', text: 'ab', providerMetadata: undefined }]);
  });

  it('formats Codex inner error shape with code, message, param, and model id', async () => {
    const codexErr = {
      type: 'invalid_request_error',
      code: 'context_length_exceeded',
      message: 'Your input exceeds the context window of this model.',
      param: 'input',
    };
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'error', error: codexErr },
    ]);

    await expect(wrapStreamOnly(inner).doGenerate(stubCallOptions)).rejects.toMatchObject({
      message: expect.stringMatching(/Codex API error \(context_length_exceeded\).*model=gpt-5\.5.*param=input/),
      cause: codexErr,
    });
  });

  it('unwraps the {error: {...}} envelope shape that wire-format error chunks carry', async () => {
    const payload = {
      type: 'error',
      sequence_number: 2,
      error: {
        type: 'invalid_request_error',
        code: 'context_length_exceeded',
        message: 'Your input exceeds the context window of this model.',
        param: 'input',
      },
    };
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'error', error: payload },
    ]);

    await expect(wrapStreamOnly(inner).doGenerate(stubCallOptions)).rejects.toThrow(
      /Codex API error \(context_length_exceeded\).*model=gpt-5\.5.*param=input/,
    );
  });

  it('parses JSON-encoded string error payloads', async () => {
    const json = JSON.stringify({
      error: { code: 'context_length_exceeded', message: 'too big', param: 'input' },
    });
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'error', error: json },
    ]);

    await expect(wrapStreamOnly(inner).doGenerate(stubCallOptions)).rejects.toThrow(
      'Codex API error (context_length_exceeded): too big',
    );
  });

  it('appends a hint for context_length_exceeded so users know to compact', async () => {
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      {
        type: 'error',
        error: { code: 'context_length_exceeded', message: 'too big' },
      },
    ]);

    await expect(wrapStreamOnly(inner).doGenerate(stubCallOptions)).rejects.toThrow(/needs compaction or handoff/);
  });

  it('falls back to JSON.stringify for unrecognised error shapes', async () => {
    const weird = { weird: true, n: 1 };
    const inner = mkModel([
      { type: 'stream-start', warnings: [] },
      { type: 'error', error: weird },
    ]);

    await expect(wrapStreamOnly(inner).doGenerate(stubCallOptions)).rejects.toMatchObject({
      message: JSON.stringify(weird),
      cause: weird,
    });
  });
});

describe('formatStreamError', () => {
  it('returns the original Error when its message is plain text', () => {
    const original = new Error('plain message');
    expect(formatStreamError(original, 'gpt-5.5')).toBe(original);
  });

  it('enriches an Error whose message is a JSON-encoded Codex payload', () => {
    const original = new Error(JSON.stringify({ code: 'rate_limited', message: 'slow down' }));
    const formatted = formatStreamError(original, 'gpt-5.5');
    expect(formatted).not.toBe(original);
    expect(formatted.message).toContain('Codex API error (rate_limited): slow down');
    expect(formatted.message).toContain('model=gpt-5.5');
    expect(formatted.cause).toBe(original);
  });

  it('produces a readable message for the bare inner Codex shape', () => {
    const formatted = formatStreamError(
      { code: 'context_length_exceeded', message: 'too big', param: 'input' },
      'gpt-5.5',
    );
    expect(formatted.message).toBe(
      "Codex API error (context_length_exceeded): too big advertised maxInputTokens may exceed the model's effective context; the conversation likely needs compaction or handoff [model=gpt-5.5, param=input]",
    );
  });

  it('uses error.type when no code is present', () => {
    const formatted = formatStreamError({ type: 'invalid_request_error', message: 'bad input' }, 'gpt-5.5');
    expect(formatted.message).toContain('Codex API error (invalid_request_error)');
  });
});
