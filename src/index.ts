/**
 * Side-request budget — keep over-window auxiliary requests inside the model
 * context window instead of re-sending a frozen oversized snapshot forever.
 *
 * ## The gap this closes (dsh discussions #15703 and #15651)
 *
 * `dsh-timeline` builds a base report by re-sending the main request's model
 * and **full** message list, then appending a report instruction
 * (`packages/experimental/timeline/src/summary.ts`). Side requests bypass
 * context compaction by design. On a long session that payload exceeds the
 * model's effective context window, so the report request fails — and because
 * a failure does not advance Timeline's covered-tool-call watermark, the same
 * frozen snapshot is due again one minute later
 * (`packages/experimental/timeline/src/reports.ts`, `retryAt`). In #15703 that
 * ran 368 times in 7 h, every call booked usage and none saved a report.
 *
 * ## What this plugin does
 *
 * It sits on the public `llm/stream` waterfall — the same seam every request
 * passes through before an adapter serializes it — and acts only on requests
 * that carry a declared `purpose` matching `purposes` (default
 * `['timeline-report']`). Ordinary conversation requests (`purpose` absent)
 * and compaction requests are never touched.
 *
 * For a matching request it resolves the exact model metadata
 * (`ctx.llm.resolveModelInfo`) to read `context.contextWindow`, computes the
 * input budget as
 * `contextWindow - max(maxTokens, minOutputTokens) - (ceil(contextWindow * safetyRatio) + safetyTokens)`
 * (optionally clamped by `maxInputTokens`), and estimates the request's token
 * count from its text (ASCII at `charsPerToken` characters per token, non-ASCII
 * at `nonAsciiTokensPerChar` tokens per character — conservative for CJK).
 *
 * The output reservation floors at `minOutputTokens` and the reserve scales
 * with the window because a provider clamps its own output when the input it
 * counts fills the window: pi-ai reduces `maxTokens` to `1` there, the report
 * ends after a handful of tokens, and Timeline's `max-tokens` finish is a
 * deterministic failure. Reserving a share of the window absorbs the drift
 * between this plugin's estimator and the provider's tokenizer; the floor
 * keeps room for an answer once the oldest groups are dropped.
 *
 * - **Fits:** the identical request object is dispatched (`next()`), no copy,
 *   no re-dispatch, no diagnostic, and `maxTokens` is never raised.
 * - **Over budget (`onOverBudget: 'trim'`, default):** the oldest complete
 *   message groups are dropped until the rest fits. Leading system messages
 *   are always kept; an assistant tool-call message and the tool results that
 *   answer it stay or go as one group, so no orphan call or result is left
 *   behind; when a trimmed suffix can start at a user message, it does. The
 *   newest messages — including Timeline's trailing report instruction — are
 *   kept. When the request asks for less than `minOutputTokens`, the
 *   dispatched copy raises `maxTokens` to the floor. The trimmed request is
 *   re-dispatched through `ctx.llm.stream()` and registered in a `WeakSet` so
 *   the listener recognises its own re-dispatch and terminates.
 * - **Still over budget (`untrimmable`, or `onOverBudget: 'reject'`):** the
 *   plugin yields a terminal `finish` chunk with code
 *   `CONTEXT_WINDOW_EXCEEDED` and a message saying the request was rejected
 *   locally before dispatch. No adapter runs, no provider call is made, and no
 *   usage is booked. Timeline still records its failure and retries a minute
 *   later, but each retry is answered locally at zero cost.
 *
 * ## Why a re-dispatch, not an in-place edit
 *
 * `llm/stream`'s last argument is the innermost `next`, and cordis closes over
 * the listener's argument list, so a listener cannot substitute the options
 * object for the rest of the chain. Loop-built requests are also deep-frozen.
 * The rewritten request is therefore dispatched as a **new** object through
 * `ctx.llm.stream()`, and registered in a `WeakSet` before it is sent so the
 * listener recognises its own re-dispatch on the way back through the
 * waterfall and terminates. The listener registers with `prepend: true` so
 * every other `llm/stream` listener sees exactly one dispatch per request —
 * the one actually sent.
 *
 * ## What it does not do
 *
 * - It does not change the session log or Timeline's stored request; the
 *   durable record keeps the full snapshot Timeline wrote (see #15334).
 * - It does not pause Timeline's scheduler while a question is pending, and it
 *   does not stop the one-minute retry loop; the trimmed request succeeds so
 *   coverage advances, and an untrimmable one is answered locally with no
 *   provider usage.
 * - Token counts are estimates, not a tokenizer. The estimator intentionally
 *   leans high so trimming errs toward a smaller request.
 *
 * @module @argszero/dsh-side-request-budget
 */

import type { Context } from '@deepseek-ai/cordis'
import type { GenerateOptions, StreamChunk } from '@deepseek-ai/dsh-llm'

/** Plugin settings supplied by the mount row. */
export interface Config {
  /** Declared request purposes this plugin budgets. Default `['timeline-report']`. */
  purposes?: string[]
  /** What to do when a matching request exceeds its input budget. Default `'trim'`. */
  onOverBudget?: 'trim' | 'reject'
  /** Absolute input-token cap; `0` uses the resolved model context window only. Default `0`. */
  maxInputTokens?: number
  /** Tokens kept free below the window in addition to the request's maxTokens. Default `512`. */
  safetyTokens?: number
  /** Minimum output reservation counted against the window; a trimmed request asking for less has its `maxTokens` raised to it. Default `1024`. */
  minOutputTokens?: number
  /** Fraction of the context window kept free for provider token-counting drift. Default `0.15`. */
  safetyRatio?: number
  /** ASCII characters per token in the estimator. Default `4`. */
  charsPerToken?: number
  /** Estimated tokens per non-ASCII character. Default `1.5`. */
  nonAsciiTokensPerChar?: number
  /** Report what would happen and send the request unchanged. Default `false`. */
  observeOnly?: boolean
  /** Upper bound on emitted diagnostics over the plugin's lifetime; `0` silences them. Default `5`. */
  warnLimit?: number
}

/** Settings after defaults are filled. */
export interface ResolvedConfig {
  readonly purposes: readonly string[]
  readonly onOverBudget: 'trim' | 'reject'
  readonly maxInputTokens: number
  readonly safetyTokens: number
  readonly minOutputTokens: number
  readonly safetyRatio: number
  readonly charsPerToken: number
  readonly nonAsciiTokensPerChar: number
  readonly observeOnly: boolean
  readonly warnLimit: number
}

/** The estimate knobs the pure budget planner reads. */
export interface EstimateOptions {
  readonly charsPerToken: number
  readonly nonAsciiTokensPerChar: number
}

/** The minimal message shape the planner reads. */
export interface BudgetMessage {
  readonly role?: unknown
  readonly content?: unknown
  readonly source?: unknown
}

/** Outcome of planning one matching request against its input budget. */
export type BudgetPlan =
  | { readonly kind: 'unchanged'; readonly estimated: number; readonly budget: number }
  | {
    readonly kind: 'trim'
    readonly messages: BudgetMessage[]
    readonly estimated: number
    readonly budget: number
    readonly before: number
    readonly keptGroups: number
    readonly droppedGroups: number
    readonly droppedMessages: number
  }
  | {
    readonly kind: 'untrimmable'
    readonly message: string
    readonly estimated: number
    readonly budget: number
    readonly before: number
  }

/** The plugin name used by the mount patch. */
export const name = 'side-request-budget'

/** This plugin resolves model metadata and re-dispatches through the `llm` service. */
export const inject = ['llm']

/** Fill every default so the planner can be driven without Cordis. */
export function resolveConfig(config: Config = {}): ResolvedConfig {
  return {
    purposes: config.purposes === undefined ? ['timeline-report'] : [...config.purposes],
    onOverBudget: config.onOverBudget ?? 'trim',
    maxInputTokens: config.maxInputTokens ?? 0,
    safetyTokens: config.safetyTokens ?? 512,
    minOutputTokens: config.minOutputTokens ?? 1024,
    safetyRatio: config.safetyRatio ?? 0.15,
    charsPerToken: config.charsPerToken ?? 4,
    nonAsciiTokensPerChar: config.nonAsciiTokensPerChar ?? 1.5,
    observeOnly: config.observeOnly ?? false,
    warnLimit: config.warnLimit ?? 5,
  }
}

/**
 * Validate a mount row.
 *
 * A hand-written Standard Schema value rather than a schema library: the shipped
 * entry then has no runtime dependency at all. An unknown key or a wrong type
 * is a load-time failure with the offending key named, never a silent default.
 */
function validate(value: unknown): { value: ResolvedConfig } | { issues: { message: string }[] } {
  if (value === undefined || value === null) return { value: resolveConfig() }
  if (typeof value !== 'object' || Array.isArray(value)) {
    return { issues: [{ message: 'side-request-budget config must be an object' }] }
  }
  const row = value as Record<string, unknown>
  const known = new Set([
    'purposes',
    'onOverBudget',
    'maxInputTokens',
    'safetyTokens',
    'minOutputTokens',
    'safetyRatio',
    'charsPerToken',
    'nonAsciiTokensPerChar',
    'observeOnly',
    'warnLimit',
  ])
  const issues: { message: string }[] = []
  for (const key of Object.keys(row)) {
    if (!known.has(key)) issues.push({ message: `side-request-budget: unknown config key "${key}"` })
  }
  const purposes = row['purposes']
  if (purposes !== undefined) {
    const valid = Array.isArray(purposes)
      && purposes.length > 0
      && purposes.every(item => typeof item === 'string' && item.length > 0)
    if (!valid) issues.push({ message: 'side-request-budget: "purposes" must be a non-empty array of non-empty strings' })
  }
  const onOverBudget = row['onOverBudget']
  if (onOverBudget !== undefined && onOverBudget !== 'trim' && onOverBudget !== 'reject') {
    issues.push({ message: 'side-request-budget: "onOverBudget" must be "trim" or "reject"' })
  }
  const observeOnly = row['observeOnly']
  if (observeOnly !== undefined && typeof observeOnly !== 'boolean') {
    issues.push({ message: 'side-request-budget: "observeOnly" must be a boolean' })
  }
  const integerKeys = ['maxInputTokens', 'safetyTokens', 'minOutputTokens', 'warnLimit'] as const
  for (const key of integerKeys) {
    const setting = row[key]
    if (setting !== undefined && (typeof setting !== 'number' || !Number.isInteger(setting) || setting < 0)) {
      issues.push({ message: `side-request-budget: "${key}" must be a non-negative integer` })
    }
  }
  const safetyRatio = row['safetyRatio']
  if (safetyRatio !== undefined && (typeof safetyRatio !== 'number' || !Number.isFinite(safetyRatio) || safetyRatio < 0 || safetyRatio >= 1)) {
    issues.push({ message: 'side-request-budget: "safetyRatio" must be a number in [0, 1)' })
  }
  const positiveKeys = ['charsPerToken', 'nonAsciiTokensPerChar'] as const
  for (const key of positiveKeys) {
    const setting = row[key]
    if (setting !== undefined && (typeof setting !== 'number' || !Number.isFinite(setting) || setting <= 0)) {
      issues.push({ message: `side-request-budget: "${key}" must be a positive number` })
    }
  }
  if (issues.length > 0) return { issues }
  return { value: resolveConfig(row as Config) }
}

/** Plugin settings, validated by the loader through `Config['~standard']`. */
export const Config = {
  '~standard': {
    version: 1 as const,
    vendor: 'dsh-side-request-budget',
    validate,
  },
}

const DEFAULT_ESTIMATE: EstimateOptions = { charsPerToken: 4, nonAsciiTokensPerChar: 1.5 }
const MESSAGE_OVERHEAD_TOKENS = 4

/**
 * Estimate the tokens one text string occupies.
 *
 * ASCII text is divided by `charsPerToken`; every non-ASCII code point is
 * charged `nonAsciiTokensPerChar` tokens, so CJK text is not underestimated
 * by an English-shaped characters-per-token rule.
 */
export function estimateTextTokens(text: string, options: EstimateOptions = DEFAULT_ESTIMATE): number {
  let ascii = 0
  let nonAscii = 0
  for (const char of text) {
    if ((char.codePointAt(0) ?? 0) < 128) ascii += 1
    else nonAscii += 1
  }
  return Math.ceil(ascii / options.charsPerToken) + Math.ceil(nonAscii * options.nonAsciiTokensPerChar)
}

function measureValue(value: unknown, options: EstimateOptions, depth: number): number {
  if (typeof value === 'string') return estimateTextTokens(value, options)
  if (typeof value === 'number' || typeof value === 'boolean') return 1
  if (value === null || value === undefined) return 0
  if (depth > 16) return 16
  if (Array.isArray(value)) {
    let total = 0
    for (const item of value) total += measureValue(item, options, depth + 1)
    return total
  }
  if (typeof value === 'object') {
    let total = 0
    for (const item of Object.values(value as Record<string, unknown>)) {
      total += measureValue(item, options, depth + 1)
    }
    return total
  }
  return 0
}

/** Estimate tokens for one value, string, message list, or whole request envelope. */
export function estimateTokens(value: unknown, options: EstimateOptions = DEFAULT_ESTIMATE): number {
  return measureValue(value, options, 0)
}

/** Estimate a request's input tokens: optional `system` text plus every message. */
export function estimateRequestTokens(
  input: { readonly messages: readonly unknown[]; readonly system?: unknown },
  options: EstimateOptions = DEFAULT_ESTIMATE,
): number {
  let total = 0
  if (typeof input.system === 'string') total += estimateTextTokens(input.system, options)
  for (const message of input.messages) total += MESSAGE_OVERHEAD_TOKENS + measureValue(message, options, 0)
  return total
}

/**
 * Compute the input-token budget for one request.
 *
 * @param input - the resolved model context window and the request's output
 *   reservation (`maxTokens`), when either is known.
 * @param config - reserve and absolute-cap settings.
 * @returns the input budget, or `undefined` when neither the window nor an
 *   absolute cap is known — the caller then leaves the request untouched.
 */
export function resolveBudget(
  input: { readonly contextWindow?: number; readonly maxTokens?: number },
  config: Pick<ResolvedConfig, 'safetyTokens' | 'maxInputTokens' | 'minOutputTokens' | 'safetyRatio'>,
): number | undefined {
  let budget: number | undefined
  if (input.contextWindow !== undefined && Number.isFinite(input.contextWindow) && input.contextWindow > 0) {
    const window = Math.floor(input.contextWindow)
    const requested = input.maxTokens !== undefined && Number.isFinite(input.maxTokens) && input.maxTokens > 0
      ? Math.ceil(input.maxTokens)
      : 0
    const output = Math.max(requested, config.minOutputTokens)
    const reserve = Math.ceil(window * config.safetyRatio) + config.safetyTokens
    budget = Math.max(0, window - output - reserve)
  }
  if (config.maxInputTokens > 0) {
    budget = budget === undefined ? config.maxInputTokens : Math.min(budget, config.maxInputTokens)
  }
  return budget
}

function roleOf(message: BudgetMessage | undefined): string | undefined {
  return message !== undefined && typeof message.role === 'string' ? message.role : undefined
}

function blockTypes(message: BudgetMessage): string[] {
  const content = message.content
  if (!Array.isArray(content)) return []
  const types: string[] = []
  for (const block of content) {
    if (block !== null && typeof block === 'object') {
      const type = (block as { type?: unknown }).type
      if (typeof type === 'string') types.push(type)
    }
  }
  return types
}

function hasToolCall(message: BudgetMessage): boolean {
  return roleOf(message) === 'assistant' && blockTypes(message).includes('tool-call')
}

function isToolResult(message: BudgetMessage): boolean {
  if (roleOf(message) === 'tool') return true
  if (blockTypes(message).includes('tool-result')) return true
  const source = message.source
  return source !== null && typeof source === 'object'
    && (source as { kind?: unknown }).kind === 'tool'
}

/**
 * Split non-system messages into atomic groups: an assistant tool-call message
 * together with the tool-result messages that answer it is one group, every
 * other message is its own group.
 */
export function groupMessages(messages: readonly BudgetMessage[]): BudgetMessage[][] {
  const groups: BudgetMessage[][] = []
  let index = 0
  while (index < messages.length) {
    const message = messages[index] as BudgetMessage
    if (hasToolCall(message)) {
      const group: BudgetMessage[] = [message]
      let next = index + 1
      while (next < messages.length && isToolResult(messages[next] as BudgetMessage)) {
        group.push(messages[next] as BudgetMessage)
        next += 1
      }
      groups.push(group)
      index = next
      continue
    }
    groups.push([message])
    index += 1
  }
  return groups
}

/**
 * Plan what to do with one matching request against a computed input budget.
 *
 * Leading `system` messages are kept; the remaining messages are grouped and
 * the newest complete groups are kept while they fit. When something is
 * dropped the kept suffix starts at a user message if one exists among the
 * kept groups. A request that fits returns `unchanged`; one that cannot be
 * made to fit returns `untrimmable` with a human-readable reason.
 */
export function planBudget(
  input: { readonly messages: readonly BudgetMessage[]; readonly system?: string },
  budget: number,
  config: Pick<ResolvedConfig, 'onOverBudget' | 'charsPerToken' | 'nonAsciiTokensPerChar'>,
): BudgetPlan {
  const estimateOptions: EstimateOptions = {
    charsPerToken: config.charsPerToken,
    nonAsciiTokensPerChar: config.nonAsciiTokensPerChar,
  }
  const before = estimateRequestTokens(input, estimateOptions)
  if (budget >= before) return { kind: 'unchanged', estimated: before, budget }
  if (config.onOverBudget === 'reject') {
    return {
      kind: 'untrimmable',
      message: `side request budget: request is estimated at ~${before} tokens and exceeds the ${budget}-token input budget; rejected locally before dispatch`,
      estimated: before,
      budget,
      before,
    }
  }
  if (budget <= 0) {
    return {
      kind: 'untrimmable',
      message: `side request budget: the input budget (${budget} tokens) leaves no room after the output reservation and safety reserve; rejected locally before dispatch`,
      estimated: before,
      budget,
      before,
    }
  }
  let leadingCount = 0
  while (leadingCount < input.messages.length && roleOf(input.messages[leadingCount]) === 'system') leadingCount += 1
  const leading = input.messages.slice(0, leadingCount)
  const groups = groupMessages(input.messages.slice(leadingCount))
  const leadingTokens = estimateRequestTokens(
    { messages: leading, ...(input.system === undefined ? {} : { system: input.system }) },
    estimateOptions,
  )
  if (leadingTokens > budget) {
    return {
      kind: 'untrimmable',
      message: `side request budget: the system prompt alone is estimated at ~${leadingTokens} tokens and exceeds the ${budget}-token input budget; rejected locally before dispatch`,
      estimated: before,
      budget,
      before,
    }
  }
  const kept: BudgetMessage[][] = []
  let used = leadingTokens
  for (let index = groups.length - 1; index >= 0; index -= 1) {
    const group = groups[index] as BudgetMessage[]
    const tokens = estimateRequestTokens({ messages: group }, estimateOptions)
    if (used + tokens > budget) break
    kept.unshift(group)
    used += tokens
  }
  if (kept.length === 0) {
    const last = groups.at(-1) ?? []
    const lastTokens = estimateRequestTokens({ messages: last }, estimateOptions)
    return {
      kind: 'untrimmable',
      message: `side request budget: even the newest message is estimated at ~${lastTokens} tokens and exceeds the remaining ${Math.max(0, budget - leadingTokens)}-token input budget; rejected locally before dispatch`,
      estimated: before,
      budget,
      before,
    }
  }
  const firstUser = kept.findIndex(group => roleOf(group[0]) === 'user')
  if (firstUser > 0) {
    const droppedGroups = kept.splice(0, firstUser)
    for (const group of droppedGroups) {
      used -= estimateRequestTokens({ messages: group }, estimateOptions)
    }
  }
  if (kept.length === groups.length) return { kind: 'unchanged', estimated: before, budget }
  const messages = [...leading, ...kept.flat()]
  const droppedMessages = input.messages.length - messages.length
  return {
    kind: 'trim',
    messages,
    estimated: used,
    budget,
    before,
    keptGroups: kept.length,
    droppedGroups: groups.length - kept.length,
    droppedMessages,
  }
}

/** Render one non-pass plan as a single bounded line. */
export function describePlan(plan: Exclude<BudgetPlan, { kind: 'unchanged' }>): string {
  if (plan.kind === 'untrimmable') return plan.message
  const groupNoun = plan.droppedGroups === 1 ? 'group' : 'groups'
  const messageNoun = plan.droppedMessages === 1 ? 'message' : 'messages'
  return `trimmed ${plan.droppedMessages} older ${messageNoun} (${plan.droppedGroups} ${groupNoun}) to ~${plan.estimated} of ${plan.budget} input tokens (was ~${plan.before})`
}

function localRejection(message: string): StreamChunk {
  return {
    type: 'finish',
    reason: {
      kind: 'error',
      failure: {
        code: 'CONTEXT_WINDOW_EXCEEDED',
        message,
      },
    },
  }
}

/**
 * Register the budget guard on the `llm/stream` waterfall.
 *
 * @param ctx - Cordis context carrying the `llm` service.
 * @param config - mount configuration.
 */
export function apply(ctx: Context, config: Config = {}): void {
  const resolved = resolveConfig(config)
  // Requests this plugin dispatched itself. Membership stops the listener from
  // re-entering on its own re-dispatch: the trimmed request is registered
  // before it is sent, so the listener recognises it on the way back.
  const dispatched = new WeakSet<object>()
  let warned = 0

  const report = (line: string): void => {
    if (resolved.warnLimit <= 0 || warned >= resolved.warnLimit) return
    warned += 1
    ctx.logger.warn(`side-request-budget: ${line}`)
  }

  const intercept = async function* (
    options: GenerateOptions,
    next: () => AsyncIterable<StreamChunk>,
  ): AsyncIterable<StreamChunk> {
    if (dispatched.has(options)) {
      yield* next()
      return
    }
    const purpose = (options as { purpose?: unknown }).purpose
    if (typeof purpose !== 'string' || !resolved.purposes.includes(purpose)) {
      yield* next()
      return
    }
    let contextWindow: number | undefined
    try {
      const info = await ctx.llm.resolveModelInfo(options.provider, options.model, options.signal)
      contextWindow = info.context?.contextWindow
    } catch {
      contextWindow = undefined
    }
    if (options.signal?.aborted) {
      yield* next()
      return
    }
    const requested = options.maxTokens
    const raised = typeof requested === 'number' && Number.isFinite(requested)
      && requested < resolved.minOutputTokens
    const budget = resolveBudget(
      {
        ...(contextWindow === undefined ? {} : { contextWindow }),
        ...(options.maxTokens === undefined ? {} : { maxTokens: options.maxTokens }),
      },
      resolved,
    )
    if (budget === undefined) {
      yield* next()
      return
    }
    const plan = planBudget(
      {
        messages: options.messages as unknown as readonly BudgetMessage[],
        ...(options.system === undefined ? {} : { system: options.system }),
      },
      budget,
      resolved,
    )
    if (plan.kind === 'unchanged') {
      yield* next()
      return
    }
    if (plan.kind === 'untrimmable') {
      if (resolved.observeOnly) {
        report(`${plan.message} — observeOnly, request left unchanged`)
        yield* next()
        return
      }
      report(plan.message)
      yield localRejection(plan.message)
      return
    }
    if (resolved.observeOnly) {
      report(`${describePlan(plan)} — observeOnly, request left unchanged`)
      yield* next()
      return
    }
    report(describePlan(plan))
    if (raised) report(`output reservation ${requested} is below the ${resolved.minOutputTokens}-token floor; raised to ${resolved.minOutputTokens}`)
    const replacement: GenerateOptions = {
      ...options,
      messages: plan.messages as unknown as GenerateOptions['messages'],
      ...(raised ? { maxTokens: resolved.minOutputTokens } : {}),
    }
    dispatched.add(replacement)
    yield* ctx.llm.stream(replacement)
  }

  ctx.on('llm/stream', (options: GenerateOptions, next: () => AsyncIterable<StreamChunk>) => intercept(options, next), {
    prepend: true,
  })
}
