/**
 * Wiring tests against a real Cordis context, a real `llm/stream` waterfall and
 * a real `dsh-llm` runtime with a stub adapter.
 *
 * What these prove:
 *  - the listener is reached by a real dispatch (the `inject` gate and the
 *    `prepend` placement both allow it);
 *  - a fitting request is dispatched as the identical object;
 *  - an over-budget `timeline-report` request reaches the adapter trimmed to
 *    its budget, the original request is untouched (including a deep-frozen
 *    one), and every other listener sees exactly one dispatch;
 *  - the prepared-call path `dsh-timeline` actually uses (`llm.prepareCall()` →
 *    `prepared.stream()`) passes through this waterfall;
 *  - an untrimmable request never reaches the adapter and produces a local
 *    `CONTEXT_WINDOW_EXCEEDED` finish with no usage;
 *  - non-matching purposes and requests without a purpose pass untouched;
 *  - observeOnly, warnLimit and bad-config validation hold at mount.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { LlmAdapter } from '@deepseek-ai/dsh-llm'
import * as plugin from '../lib/index.js'

const SCRIPT = [
  { type: 'text-delta', index: 0, text: 'ok' },
  { type: 'finish', reason: { kind: 'stop' } },
]

class BudgetAdapter extends LlmAdapter {
  seen = []

  constructor({ contextWindow, maxTokens } = {}) {
    super()
    this.contextWindow = contextWindow
    this.maxTokens = maxTokens
  }

  async resolveModel(provider, model) {
    return {
      provider,
      id: model,
      name: model,
      ...(this.contextWindow === undefined ? {} : { context: { contextWindow: this.contextWindow } }),
      ...(this.maxTokens === undefined ? {} : { defaultMaxTokens: this.maxTokens }),
    }
  }

  async * stream(options) {
    this.seen.push(options)
    yield * SCRIPT
  }
}

async function mount(config = {}, adapterOptions = { contextWindow: 600 }) {
  const ctx = new Context()
  await ctx.plugin(LlmRuntime)
  const warnings = []
  ctx.logger.exporter({
    levels: { default: 3 },
    export: (message) => {
      if (message.type === 'warn') warnings.push(message.args.map(String).join(' '))
    },
  })
  const observed = []
  ctx.on('llm/stream', (options, next) => {
    observed.push(options)
    return next()
  })
  await ctx.plugin({ name: plugin.name, inject: plugin.inject, apply: plugin.apply, Config: plugin.Config }, config)
  const adapter = new BudgetAdapter(adapterOptions)
  ctx.llm.registerAdapter(['probe'], adapter)
  return { ctx, adapter, observed, warnings }
}

const collect = async (stream) => {
  const chunks = []
  for await (const chunk of stream) chunks.push(chunk)
  return chunks
}

const text = (value) => [{ type: 'text', text: value }]
const user = (value) => ({ role: 'user', content: text(value), source: { kind: 'user' } })
const assistant = (content) => ({
  role: 'assistant',
  content,
  source: { kind: 'model', provider: 'probe', model: 'm' },
})
const toolCall = (id, args = '{}') => assistant([{ type: 'tool-call', id, name: 'read', arguments: args }])
const toolResult = (callId, value) => ({
  role: 'tool',
  content: text(value),
  source: { kind: 'tool', callId },
  toolCallId: callId,
})
// The trimming cases run against tiny windows that cannot host the shipped
// 1024-token output floor, so floor and proportional reserve are zeroed there.
const TIGHT = { safetyTokens: 0, minOutputTokens: 0, safetyRatio: 0, charsPerToken: 4 }
const timeline = (messages, extra = {}) => ({
  provider: 'probe',
  model: 'm',
  purpose: 'timeline-report',
  sessionId: 'session-1',
  maxTokens: 100,
  messages,
  ...extra,
})

test('a timeline report that fits is dispatched as the identical object', async () => {
  const { ctx, adapter, warnings } = await mount({}, { contextWindow: 10000 })
  const req = timeline([user('hello'), user('Write a Timeline report')])
  await collect(ctx.llm.stream(req))
  assert.equal(adapter.seen.length, 1)
  assert.equal(adapter.seen[0], req)
  assert.deepEqual(warnings, [])
})

test('an over-window timeline report reaches the adapter trimmed to its budget', async () => {
  const { ctx, adapter, observed, warnings } = await mount(
    TIGHT,
    { contextWindow: 1000 },
  )
  const messages = [
    { role: 'system', content: text('system prompt'), source: { kind: 'system-prompt' } },
    user('o'.repeat(2000)),
    toolCall('c1', '{"path":"' + 'x'.repeat(2000) + '"}'),
    toolResult('c1', 'r'.repeat(2000)),
    user('recent message'),
    user('Write a Timeline report for this period'),
  ]
  const req = timeline(messages)
  const chunks = await collect(ctx.llm.stream(req))
  assert.equal(adapter.seen.length, 1, 'exactly one adapter call')
  const dispatched = adapter.seen[0]
  assert.notEqual(dispatched, req, 'trimmed request is a new object')
  assert.equal(adapter.seen[0].purpose, 'timeline-report', 'purpose is preserved')
  assert.equal(adapter.seen[0].sessionId, 'session-1', 'session identity is preserved')
  assert.equal(adapter.seen[0].provider, 'probe')
  assert.equal(adapter.seen[0].model, 'm')
  assert.ok(dispatched.messages.length < messages.length, 'older messages were dropped')
  assert.equal(dispatched.messages.at(-1), messages.at(-1), 'the report instruction is kept')
  assert.equal(dispatched.messages[0].role, 'system', 'the leading system message is kept')
  assert.ok(dispatched.messages.some((m) => m.role === 'user'), 'the suffix starts at a user message')
  assert.equal(dispatched.messages.find((m) => m.role !== 'system').role, 'user')
  assert.equal(messages.length, 6, 'the original request array is untouched')
  assert.equal(req.messages, messages, 'the original request still holds its own array')
  assert.equal(observed.length, 1, 'every other listener sees exactly one dispatch')
  assert.equal(observed[0], dispatched, 'and it is the request actually sent')
  assert.equal(chunks.at(-1).type, 'finish')
  assert.equal(chunks.at(-1).reason.kind, 'stop')
  assert.equal(warnings.length, 1)
  assert.match(warnings[0], /side-request-budget: trimmed/)
  assert.ok(plugin.estimateRequestTokens({ messages: dispatched.messages }) <= 900, 'fits contextWindow - maxTokens')
})

test('the prepared-call path Timeline uses passes through the waterfall and is trimmed', async () => {
  const { ctx, adapter, observed } = await mount(
    TIGHT,
    { contextWindow: 1000 },
  )
  const prepared = await ctx.llm.prepareCall(
    { provider: 'probe', model: 'm' },
    undefined,
    () => ({ maxTokens: 100 }),
  )
  const options = {
    ...prepared.config,
    purpose: 'timeline-report',
    sessionId: 'session-1',
    messages: [user('o'.repeat(4000)), user('Write a Timeline report for this period')],
  }
  const chunks = await collect(prepared.stream(options))
  assert.equal(adapter.seen.length, 1)
  assert.ok(adapter.seen[0].messages.length < options.messages.length)
  assert.equal(adapter.seen[0].messages.at(-1), options.messages.at(-1))
  assert.equal(observed.length, 1, 'exactly one dispatch reaches other listeners')
  assert.equal(observed[0], adapter.seen[0])
  assert.equal(chunks.at(-1).reason.kind, 'stop')
})

test('a deep-frozen request is trimmed without mutating it', async () => {
  const { ctx, adapter } = await mount(TIGHT, { contextWindow: 300 })
  const messages = [user('x'.repeat(2000)), user('Write a Timeline report')]
  for (const message of messages) Object.freeze(message.content), Object.freeze(message)
  Object.freeze(messages)
  const req = Object.freeze(timeline(messages))
  await collect(ctx.llm.stream(req))
  assert.equal(adapter.seen.length, 1)
  assert.ok(adapter.seen[0].messages.length < messages.length)
  assert.equal(messages.length, 2, 'the frozen original still has both messages')
  assert.equal(adapter.seen[0].messages.at(-1), messages[1])
})

test('a request that cannot be trimmed is rejected locally with no adapter call and no usage', async () => {
  const { ctx, adapter, warnings } = await mount({ safetyTokens: 0 }, { contextWindow: 200 })
  const req = timeline([user('x'.repeat(4000))])
  const chunks = await collect(ctx.llm.stream(req))
  assert.equal(adapter.seen.length, 0, 'no provider call was made')
  assert.equal(chunks.length, 1)
  assert.equal(chunks[0].type, 'finish')
  assert.equal(chunks[0].reason.kind, 'error')
  assert.equal(chunks[0].reason.failure.code, 'CONTEXT_WINDOW_EXCEEDED')
  assert.match(chunks[0].reason.failure.message, /rejected locally before dispatch/)
  assert.ok(!chunks.some((chunk) => chunk.type === 'usage'), 'no usage chunk is booked')
  assert.equal(warnings.length, 1)
})

test('onOverBudget reject refuses to trim and rejects locally', async () => {
  const { ctx, adapter } = await mount(
    { ...TIGHT, onOverBudget: 'reject' },
    { contextWindow: 300 },
  )
  const req = timeline([user('o'.repeat(2000)), user('Write a Timeline report')])
  const chunks = await collect(ctx.llm.stream(req))
  assert.equal(adapter.seen.length, 0)
  assert.equal(chunks[0].reason.kind, 'error')
  assert.equal(chunks[0].reason.failure.code, 'CONTEXT_WINDOW_EXCEEDED')
})

test('main requests without a purpose and other purposes are never touched', async () => {
  const { ctx, adapter } = await mount(TIGHT, { contextWindow: 200 })
  const big = [user('x'.repeat(4000))]
  const main = { provider: 'probe', model: 'm', messages: big }
  await collect(ctx.llm.stream(main))
  assert.equal(adapter.seen[0], main, 'a main request is dispatched as the identical object')
  const compaction = { provider: 'probe', model: 'm', purpose: 'compaction', messages: big }
  await collect(ctx.llm.stream(compaction))
  assert.equal(adapter.seen[1], compaction, 'a non-target purpose is dispatched as the identical object')
  const report = timeline([user('y'.repeat(4000))])
  const chunks = await collect(ctx.llm.stream(report))
  assert.equal(adapter.seen.length, 2, 'the matching purpose is the only one rejected locally')
  assert.equal(chunks[0].reason.failure.code, 'CONTEXT_WINDOW_EXCEEDED')
})

test('a custom purposes list selects which auxiliary requests are budgeted', async () => {
  const { ctx, adapter } = await mount(
    { ...TIGHT, purposes: ['other-purpose'] },
    { contextWindow: 200 },
  )
  const report = timeline([user('x'.repeat(4000))])
  await collect(ctx.llm.stream(report))
  assert.equal(adapter.seen[0], report, 'timeline-report is no longer targeted')
  const other = { ...report, purpose: 'other-purpose' }
  const chunks = await collect(ctx.llm.stream(other))
  assert.equal(chunks[0].reason.kind, 'error')
})

test('an unresolved model context window leaves the request untouched unless maxInputTokens is set', async () => {
  const { ctx, adapter } = await mount(TIGHT, {})
  const req = timeline([user('x'.repeat(4000)), user('Write a Timeline report')])
  await collect(ctx.llm.stream(req))
  assert.equal(adapter.seen[0], req, 'no window known: unchanged')
  const capped = await mount({ ...TIGHT, maxInputTokens: 200 }, {})
  const req2 = timeline([user('x'.repeat(4000)), user('Write a Timeline report')])
  await collect(capped.ctx.llm.stream(req2))
  assert.ok(capped.adapter.seen.length === 1)
  assert.ok(capped.adapter.seen[0].messages.length < req2.messages.length, 'maxInputTokens alone drives trimming')
})

test('observeOnly reports both outcomes without changing what is sent', async () => {
  const { ctx, adapter, warnings } = await mount(
    { ...TIGHT, observeOnly: true },
    { contextWindow: 600 },
  )
  const trimmable = timeline([user('o'.repeat(2000)), user('Write a Timeline report')])
  await collect(ctx.llm.stream(trimmable))
  assert.equal(adapter.seen[0], trimmable, 'trimmable request sent as assembled')
  assert.equal(adapter.seen[0].messages.length, 2)
  assert.match(warnings[0], /observeOnly, request left unchanged/)

  const untrimmable = timeline([user('x'.repeat(4000))])
  const chunks = await collect(ctx.llm.stream(untrimmable))
  assert.equal(adapter.seen[1], untrimmable, 'untrimmable request sent as assembled')
  assert.equal(chunks.at(-1).reason.kind, 'stop', 'and the adapter answered, no local error')
  assert.match(warnings[1], /observeOnly, request left unchanged/)
})

test('a bounded warnLimit stops the log from growing per request', async () => {
  const { ctx, warnings } = await mount(
    { ...TIGHT, warnLimit: 1 },
    { contextWindow: 600 },
  )
  for (let round = 0; round < 3; round += 1) {
    await collect(ctx.llm.stream(timeline([user('o'.repeat(2000)), user('Write a report')])))
  }
  assert.equal(warnings.length, 1)
})

test('warnLimit 0 silences diagnostics while still trimming', async () => {
  const { ctx, adapter, warnings } = await mount(
    { ...TIGHT, warnLimit: 0 },
    { contextWindow: 600 },
  )
  const req = timeline([user('o'.repeat(2000)), user('Write a Timeline report')])
  await collect(ctx.llm.stream(req))
  assert.ok(adapter.seen[0].messages.length < req.messages.length)
  assert.deepEqual(warnings, [])
})

test('trimming preserves the tool-call/result pairing in the dispatched request', async () => {
  const { ctx, adapter } = await mount(
    TIGHT,
    { contextWindow: 1000 },
  )
  const call = toolCall('c1', '{"path":"' + 'x'.repeat(1000) + '"}')
  const result = toolResult('c1', 'r'.repeat(1000))
  const req = timeline([user('old'), call, result, user('Write a Timeline report')])
  await collect(ctx.llm.stream(req))
  const sent = adapter.seen[0].messages
  const callIndex = sent.findIndex((m) => m.role === 'assistant')
  const resultIndex = sent.findIndex((m) => m.role === 'tool')
  assert.ok(callIndex === -1 && resultIndex === -1 || callIndex !== -1 && resultIndex !== -1, 'call and result travel together')
})

test('a trimmed report below the output floor is dispatched with maxTokens raised to the floor', async () => {
  const { ctx, adapter, warnings } = await mount(
    { safetyTokens: 0, safetyRatio: 0, charsPerToken: 4 },
    { contextWindow: 4000 },
  )
  const messages = [user('o'.repeat(20000)), user('Write a Timeline report for this period')]
  const req = timeline(messages)
  await collect(ctx.llm.stream(req))
  assert.equal(adapter.seen.length, 1)
  const dispatched = adapter.seen[0]
  assert.notEqual(dispatched, req, 'the trimmed request is a new object')
  assert.equal(req.maxTokens, 100, 'the original request keeps its own maxTokens')
  assert.equal(dispatched.maxTokens, 1024, 'the dispatched copy asks for the output floor')
  assert.ok(dispatched.messages.length < messages.length, 'older messages were dropped')
  assert.equal(warnings.length, 2)
  assert.match(warnings[0], /side-request-budget: trimmed/)
  assert.match(warnings[1], /below the 1024-token floor; raised to 1024/)
})

test('a report that asks for less than the output floor but fits is dispatched unchanged', async () => {
  const { ctx, adapter, warnings } = await mount(
    { safetyTokens: 0, safetyRatio: 0, charsPerToken: 4 },
    { contextWindow: 4000 },
  )
  const req = timeline([user('hello'), user('Write a Timeline report')])
  await collect(ctx.llm.stream(req))
  assert.equal(adapter.seen.length, 1)
  assert.equal(adapter.seen[0], req, 'identical object, maxTokens not raised')
  assert.equal(adapter.seen[0].maxTokens, 100)
  assert.deepEqual(warnings, [])
})

test('a bad mount config is rejected at load time, naming the key', async () => {
  await assert.rejects(async () => {
    await mount({ nope: true })
  }, /unknown config key "nope"/)
})
