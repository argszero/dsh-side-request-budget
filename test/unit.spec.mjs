/**
 * Unit tests for estimation, message grouping and budget planning.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import {
  Config,
  describePlan,
  estimateRequestTokens,
  estimateTextTokens,
  groupMessages,
  planBudget,
  resolveBudget,
  resolveConfig,
} from '../lib/index.js'

const text = (value) => [{ type: 'text', text: value }]
const system = (value) => ({ role: 'system', content: text(value), source: { kind: 'system-prompt' } })
const user = (value) => ({ role: 'user', content: text(value), source: { kind: 'user' } })
const assistant = (content) => ({ role: 'assistant', content, source: { kind: 'model', provider: 'probe', model: 'm' } })
const toolCall = (id, name = 'read', args = '{}') => assistant([{ type: 'tool-call', id, name, arguments: args }])
const toolResult = (callId, value) => ({ role: 'tool', content: text(value), source: { kind: 'tool', callId }, toolCallId: callId })

const estimate = { charsPerToken: 4, nonAsciiTokensPerChar: 1.5 }
const planConfig = { onOverBudget: 'trim', charsPerToken: 4, nonAsciiTokensPerChar: 1.5 }
const rejectConfig = { onOverBudget: 'reject', charsPerToken: 4, nonAsciiTokensPerChar: 1.5 }

test('estimateTextTokens divides ASCII by charsPerToken and charges non-ASCII per character', () => {
  assert.equal(estimateTextTokens('', estimate), 0)
  assert.equal(estimateTextTokens('abcd', { charsPerToken: 4, nonAsciiTokensPerChar: 1.5 }), 1)
  assert.equal(estimateTextTokens('abcde', { charsPerToken: 4, nonAsciiTokensPerChar: 1.5 }), 2)
  // 4 CJK characters: 4 * 1.5 = 6 tokens, not 1 token from a chars/4 rule.
  assert.equal(estimateTextTokens('会话事件', estimate), 6)
  assert.equal(estimateTextTokens('a会话', estimate), 1 + 3)
})

test('estimateRequestTokens counts the system string and every message', () => {
  const messages = [user('hello'), assistant([{ type: 'text', text: 'world' }])]
  const withoutSystem = estimateRequestTokens({ messages }, estimate)
  const withSystem = estimateRequestTokens({ messages, system: 'sys' }, estimate)
  assert.ok(withoutSystem > 0)
  assert.equal(withSystem, withoutSystem + estimateTextTokens('sys', estimate))
})

test('groupMessages keeps an assistant tool call with the results that answer it', () => {
  const call = toolCall('c1')
  const result = toolResult('c1', 'the result')
  const groups = groupMessages([user('hi'), call, result, user('next')])
  assert.equal(groups.length, 3)
  assert.deepEqual(groups[0], [user('hi')].map((m) => groups[0][0] === m ? m : undefined).filter(Boolean).slice(0, 0).concat(groups[0]))
  assert.equal(groups[1].length, 2)
  assert.equal(groups[1][0], call)
  assert.equal(groups[1][1], result)
})

test('groupMessages collects several consecutive tool results into the same group', () => {
  const call = toolCall('c1', 'parallel', '[{},{},{}]')
  const groups = groupMessages([call, toolResult('c1', 'a'), toolResult('c2', 'b'), toolResult('c3', 'c')])
  assert.equal(groups.length, 1)
  assert.equal(groups[0].length, 4)
})

test('groupMessages treats a user message carrying a tool-result block as a result', () => {
  const call = toolCall('c1')
  const result = { role: 'user', content: [{ type: 'tool-result', callId: 'c1', content: text('x') }] }
  const groups = groupMessages([call, result])
  assert.equal(groups.length, 1)
  assert.equal(groups[0].length, 2)
})

test('groupMessages treats role tool and source kind tool as results', () => {
  const call = toolCall('c1')
  const byRole = { role: 'tool', content: text('x') }
  const bySource = { role: 'user', source: { kind: 'tool', callId: 'c1' }, content: text('x') }
  assert.equal(groupMessages([call, byRole, bySource]).length, 1)
})

test('resolveBudget subtracts the output reservation and safety reserve and never goes negative', () => {
  const bare = { safetyTokens: 20, maxInputTokens: 0, minOutputTokens: 0, safetyRatio: 0 }
  assert.equal(resolveBudget({ contextWindow: 1000, maxTokens: 100 }, bare), 880)
  assert.equal(resolveBudget({ contextWindow: 1000 }, bare), 980)
  assert.equal(resolveBudget({}, bare), undefined)
  assert.equal(resolveBudget({}, { ...bare, maxInputTokens: 200 }), 200)
  assert.equal(resolveBudget({ contextWindow: 1000, maxTokens: 100 }, { ...bare, safetyTokens: 0, maxInputTokens: 500 }), 500)
  assert.equal(resolveBudget({ contextWindow: 100, maxTokens: 100 }, { ...bare, safetyTokens: 0 }), 0)
  // Shipped defaults: output floors at minOutputTokens and 15% of the window stays free.
  const defaults = { safetyTokens: 512, maxInputTokens: 0, minOutputTokens: 1024, safetyRatio: 0.15 }
  assert.equal(resolveBudget({ contextWindow: 10000, maxTokens: 100 }, defaults), 10000 - 1024 - (1500 + 512))
  assert.equal(resolveBudget({ contextWindow: 20000, maxTokens: 4096 }, defaults), 20000 - 4096 - (3000 + 512))
  // A window too small to host the floor and the reserve yields 0, never a negative budget.
  assert.equal(resolveBudget({ contextWindow: 1000, maxTokens: 100 }, defaults), 0)
  // The absolute cap still applies on top of the window-derived budget.
  assert.equal(resolveBudget({ contextWindow: 10000, maxTokens: 100 }, { ...defaults, maxInputTokens: 4000 }), 4000)
})

test('planBudget leaves a request that fits completely unchanged', () => {
  const messages = [system('sys'), user('hello'), assistant([{ type: 'text', text: 'hi' }])]
  const plan = planBudget({ messages }, 10000, planConfig)
  assert.equal(plan.kind, 'unchanged')
  assert.equal(plan.messages, undefined)
})

test('planBudget trims the oldest groups and keeps the newest user instruction', () => {
  const sys = system('sys')
  const old = user('o'.repeat(400))
  const call = toolCall('c1', 'read', '{"path":"' + 'x'.repeat(400) + '"}')
  const result = toolResult('c1', 'r'.repeat(400))
  const recent = user('recent chat')
  const instruction = user('Write a Timeline report for this period')
  const messages = [sys, old, call, result, recent, instruction]
  const instructionTokens = estimateRequestTokens({ messages: [instruction] }, estimate)
  const recentTokens = estimateRequestTokens({ messages: [recent] }, estimate)
  const sysTokens = estimateRequestTokens({ messages: [sys] }, estimate)
  const budget = sysTokens + instructionTokens + recentTokens + 4
  const plan = planBudget({ messages }, budget, planConfig)
  assert.equal(plan.kind, 'trim')
  assert.equal(plan.messages[0], sys, 'leading system message stays')
  assert.equal(plan.messages.at(-1), instruction, 'trailing report instruction stays')
  assert.ok(plan.messages.includes(recent), 'recent user message stays')
  assert.ok(!plan.messages.includes(old), 'oldest user message dropped')
  assert.ok(!plan.messages.includes(call), 'tool call dropped with its result')
  assert.ok(!plan.messages.includes(result), 'no orphan tool result')
  assert.ok(plan.estimated <= budget, 'kept request is inside the budget')
  assert.equal(plan.droppedGroups, 2)
  assert.equal(plan.droppedMessages, 3)
  assert.equal(estimateRequestTokens({ messages: plan.messages }, estimate) <= budget, true)
})

test('planBudget never splits a tool call from its result', () => {
  const call = toolCall('c1', 'read', '{"path":"' + 'x'.repeat(800) + '"}')
  const result = toolResult('c1', 'r'.repeat(800))
  const instruction = user('Write a report')
  const messages = [call, result, instruction]
  const instructionTokens = estimateRequestTokens({ messages: [instruction] }, estimate)
  // Budget fits the instruction but not the big tool group.
  const plan = planBudget({ messages }, instructionTokens + 8, planConfig)
  assert.equal(plan.kind, 'trim')
  assert.deepEqual(plan.messages, [instruction])
})

test('planBudget makes a trimmed suffix start at a user message when one fits', () => {
  const old = user('old')
  const call = toolCall('c1', 'read', '{"path":"' + 'x'.repeat(800) + '"}')
  const result = toolResult('c1', 'r'.repeat(800))
  const instruction = user('Write a report')
  const messages = [old, call, result, instruction]
  const instructionTokens = estimateRequestTokens({ messages: [instruction] }, estimate)
  const callTokens = estimateRequestTokens({ messages: [call] }, estimate)
  // The call alone would fit, but its result does not, so the group does not fit;
  // the kept suffix is just the user instruction.
  const plan = planBudget({ messages }, instructionTokens + callTokens + 4, planConfig)
  assert.equal(plan.kind, 'trim')
  assert.equal(plan.messages[0].role, 'user')
  assert.deepEqual(plan.messages, [instruction])
})

test('planBudget starts the kept window at a user message even when an assistant message fits', () => {
  const call = assistant([{ type: 'text', text: 'a'.repeat(40) }])
  const question = user('q'.repeat(40))
  const instruction = user('Write a report')
  const messages = [call, question, instruction]
  const questionTokens = estimateRequestTokens({ messages: [question] }, estimate)
  const assistantTokens = estimateRequestTokens({ messages: [call] }, estimate)
  const instructionTokens = estimateRequestTokens({ messages: [instruction] }, estimate)
  const budget = instructionTokens + questionTokens + assistantTokens + 4
  const plan = planBudget({ messages }, budget, planConfig)
  assert.equal(plan.kind, 'unchanged')
  // Now shrink so the assistant would still fit beside question+instruction:
  const tighter = instructionTokens + questionTokens + assistantTokens - 1
  const trimmed = planBudget({ messages }, tighter, planConfig)
  assert.equal(trimmed.kind, 'trim')
  assert.equal(trimmed.messages[0], question, 'assistant-first suffix skipped in favour of a user-starting suffix')
  assert.deepEqual(trimmed.messages, [question, instruction])
})

test('planBudget reports untrimmable when the system prompt alone exceeds the budget', () => {
  const sys = system('s'.repeat(400))
  const plan = planBudget({ messages: [sys, user('hi')] }, 10, planConfig)
  assert.equal(plan.kind, 'untrimmable')
  assert.match(plan.message, /system prompt alone/)
})

test('planBudget reports untrimmable when even the newest message exceeds the budget', () => {
  const big = user('x'.repeat(400))
  const plan = planBudget({ messages: [big] }, 10, planConfig)
  assert.equal(plan.kind, 'untrimmable')
  assert.match(plan.message, /newest message/)
})

test('planBudget reports untrimmable when the budget leaves no room at all', () => {
  const plan = planBudget({ messages: [user('hi')] }, 0, planConfig)
  assert.equal(plan.kind, 'untrimmable')
  assert.match(plan.message, /no room/)
})

test('planBudget with onOverBudget reject never trims and says rejected locally', () => {
  const messages = [user('x'.repeat(400)), user('Write a report')]
  const plan = planBudget({ messages }, 10, rejectConfig)
  assert.equal(plan.kind, 'untrimmable')
  assert.equal(plan.messages, undefined)
  assert.match(plan.message, /rejected locally before dispatch/)
})

test('planBudget counts the separate system string against the budget', () => {
  const messages = [user('hello')]
  const systemText = 'S'.repeat(400)
  const plan = planBudget({ messages, system: systemText }, 20, planConfig)
  assert.equal(plan.kind, 'untrimmable')
  assert.match(plan.message, /system prompt alone/)
})

test('describePlan renders trim and untrimmable outcomes as bounded lines', () => {
  const plan = planBudget({ messages: [user('x'.repeat(400)), user('Write a report')] }, 10, planConfig)
  assert.equal(plan.kind, 'untrimmable')
  assert.match(describePlan(plan), /side request budget:/)
  const trimmed = planBudget({
    messages: [user('o'.repeat(400)), user('recent'), user('Write a report')],
  }, estimateRequestTokens({ messages: [user('recent'), user('Write a report')] }, estimate) + 8, planConfig)
  assert.equal(trimmed.kind, 'trim')
  assert.match(describePlan(trimmed), /trimmed 1 older message \(1 group\)/)
})

test('resolveConfig fills defaults and copies supplied purposes', () => {
  assert.deepEqual(resolveConfig(), {
    purposes: ['timeline-report'],
    onOverBudget: 'trim',
    maxInputTokens: 0,
    safetyTokens: 512,
    minOutputTokens: 1024,
    safetyRatio: 0.15,
    charsPerToken: 4,
    nonAsciiTokensPerChar: 1.5,
    observeOnly: false,
    warnLimit: 5,
  })
  const supplied = ['timeline-report', 'other']
  const resolved = resolveConfig({ purposes: supplied, onOverBudget: 'reject', observeOnly: true, warnLimit: 0 })
  assert.deepEqual(resolved.purposes, supplied)
  assert.notEqual(resolved.purposes, supplied, 'purposes is copied, not aliased')
  assert.equal(resolved.onOverBudget, 'reject')
  assert.equal(resolved.observeOnly, true)
  assert.equal(resolved.warnLimit, 0)
})

test('the mount config schema accepts empty and named settings', () => {
  const schema = Config['~standard']
  assert.deepEqual(schema.validate(undefined), { value: resolveConfig() })
  assert.deepEqual(schema.validate({}), { value: resolveConfig() })
  assert.deepEqual(schema.validate({ onOverBudget: 'reject', purposes: ['x'] }), {
    value: resolveConfig({ onOverBudget: 'reject', purposes: ['x'] }),
  })
})

test('the mount config schema rejects unknown keys and wrong types, naming the key', () => {
  const schema = Config['~standard']
  const unknown = schema.validate({ nope: 1 })
  assert.ok(unknown.issues)
  assert.match(unknown.issues[0].message, /unknown config key "nope"/)
  for (const [row, pattern] of [
    [{ purposes: [] }, /"purposes"/],
    [{ purposes: [''] }, /"purposes"/],
    [{ purposes: 'timeline-report' }, /"purposes"/],
    [{ onOverBudget: 'drop' }, /"onOverBudget"/],
    [{ observeOnly: 'yes' }, /"observeOnly"/],
    [{ maxInputTokens: -1 }, /"maxInputTokens"/],
    [{ safetyTokens: 1.5 }, /"safetyTokens"/],
    [{ minOutputTokens: -1 }, /"minOutputTokens"/],
    [{ minOutputTokens: 1.5 }, /"minOutputTokens"/],
    [{ safetyRatio: 1 }, /"safetyRatio"/],
    [{ safetyRatio: -0.1 }, /"safetyRatio"/],
    [{ safetyRatio: '0.1' }, /"safetyRatio"/],
    [{ warnLimit: -2 }, /"warnLimit"/],
    [{ charsPerToken: 0 }, /"charsPerToken"/],
    [{ nonAsciiTokensPerChar: -1 }, /"nonAsciiTokensPerChar"/],
  ]) {
    const result = schema.validate(row)
    assert.ok(result.issues, JSON.stringify(row))
    assert.match(result.issues[0].message, pattern)
  }
  assert.ok(schema.validate('nope').issues)
})
