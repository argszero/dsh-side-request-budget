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
import type { Context } from '@deepseek-ai/cordis';
/** Plugin settings supplied by the mount row. */
export interface Config {
    /** Declared request purposes this plugin budgets. Default `['timeline-report']`. */
    purposes?: string[];
    /** What to do when a matching request exceeds its input budget. Default `'trim'`. */
    onOverBudget?: 'trim' | 'reject';
    /** Absolute input-token cap; `0` uses the resolved model context window only. Default `0`. */
    maxInputTokens?: number;
    /** Tokens kept free below the window in addition to the request's maxTokens. Default `512`. */
    safetyTokens?: number;
    /** Minimum output reservation counted against the window; a trimmed request asking for less has its `maxTokens` raised to it. Default `1024`. */
    minOutputTokens?: number;
    /** Fraction of the context window kept free for provider token-counting drift. Default `0.15`. */
    safetyRatio?: number;
    /** ASCII characters per token in the estimator. Default `4`. */
    charsPerToken?: number;
    /** Estimated tokens per non-ASCII character. Default `1.5`. */
    nonAsciiTokensPerChar?: number;
    /** Report what would happen and send the request unchanged. Default `false`. */
    observeOnly?: boolean;
    /** Upper bound on emitted diagnostics over the plugin's lifetime; `0` silences them. Default `5`. */
    warnLimit?: number;
}
/** Settings after defaults are filled. */
export interface ResolvedConfig {
    readonly purposes: readonly string[];
    readonly onOverBudget: 'trim' | 'reject';
    readonly maxInputTokens: number;
    readonly safetyTokens: number;
    readonly minOutputTokens: number;
    readonly safetyRatio: number;
    readonly charsPerToken: number;
    readonly nonAsciiTokensPerChar: number;
    readonly observeOnly: boolean;
    readonly warnLimit: number;
}
/** The estimate knobs the pure budget planner reads. */
export interface EstimateOptions {
    readonly charsPerToken: number;
    readonly nonAsciiTokensPerChar: number;
}
/** The minimal message shape the planner reads. */
export interface BudgetMessage {
    readonly role?: unknown;
    readonly content?: unknown;
    readonly source?: unknown;
}
/** Outcome of planning one matching request against its input budget. */
export type BudgetPlan = {
    readonly kind: 'unchanged';
    readonly estimated: number;
    readonly budget: number;
} | {
    readonly kind: 'trim';
    readonly messages: BudgetMessage[];
    readonly estimated: number;
    readonly budget: number;
    readonly before: number;
    readonly keptGroups: number;
    readonly droppedGroups: number;
    readonly droppedMessages: number;
} | {
    readonly kind: 'untrimmable';
    readonly message: string;
    readonly estimated: number;
    readonly budget: number;
    readonly before: number;
};
/** The plugin name used by the mount patch. */
export declare const name = "side-request-budget";
/** This plugin resolves model metadata and re-dispatches through the `llm` service. */
export declare const inject: string[];
/** Fill every default so the planner can be driven without Cordis. */
export declare function resolveConfig(config?: Config): ResolvedConfig;
/**
 * Validate a mount row.
 *
 * A hand-written Standard Schema value rather than a schema library: the shipped
 * entry then has no runtime dependency at all. An unknown key or a wrong type
 * is a load-time failure with the offending key named, never a silent default.
 */
declare function validate(value: unknown): {
    value: ResolvedConfig;
} | {
    issues: {
        message: string;
    }[];
};
/** Plugin settings, validated by the loader through `Config['~standard']`. */
export declare const Config: {
    '~standard': {
        version: 1;
        vendor: string;
        validate: typeof validate;
    };
};
/**
 * Estimate the tokens one text string occupies.
 *
 * ASCII text is divided by `charsPerToken`; every non-ASCII code point is
 * charged `nonAsciiTokensPerChar` tokens, so CJK text is not underestimated
 * by an English-shaped characters-per-token rule.
 */
export declare function estimateTextTokens(text: string, options?: EstimateOptions): number;
/** Estimate tokens for one value, string, message list, or whole request envelope. */
export declare function estimateTokens(value: unknown, options?: EstimateOptions): number;
/** Estimate a request's input tokens: optional `system` text plus every message. */
export declare function estimateRequestTokens(input: {
    readonly messages: readonly unknown[];
    readonly system?: unknown;
}, options?: EstimateOptions): number;
/**
 * Compute the input-token budget for one request.
 *
 * @param input - the resolved model context window and the request's output
 *   reservation (`maxTokens`), when either is known.
 * @param config - reserve and absolute-cap settings.
 * @returns the input budget, or `undefined` when neither the window nor an
 *   absolute cap is known — the caller then leaves the request untouched.
 */
export declare function resolveBudget(input: {
    readonly contextWindow?: number;
    readonly maxTokens?: number;
}, config: Pick<ResolvedConfig, 'safetyTokens' | 'maxInputTokens' | 'minOutputTokens' | 'safetyRatio'>): number | undefined;
/**
 * Split non-system messages into atomic groups: an assistant tool-call message
 * together with the tool-result messages that answer it is one group, every
 * other message is its own group.
 */
export declare function groupMessages(messages: readonly BudgetMessage[]): BudgetMessage[][];
/**
 * Plan what to do with one matching request against a computed input budget.
 *
 * Leading `system` messages are kept; the remaining messages are grouped and
 * the newest complete groups are kept while they fit. When something is
 * dropped the kept suffix starts at a user message if one exists among the
 * kept groups. A request that fits returns `unchanged`; one that cannot be
 * made to fit returns `untrimmable` with a human-readable reason.
 */
export declare function planBudget(input: {
    readonly messages: readonly BudgetMessage[];
    readonly system?: string;
}, budget: number, config: Pick<ResolvedConfig, 'onOverBudget' | 'charsPerToken' | 'nonAsciiTokensPerChar'>): BudgetPlan;
/** Render one non-pass plan as a single bounded line. */
export declare function describePlan(plan: Exclude<BudgetPlan, {
    kind: 'unchanged';
}>): string;
/**
 * Register the budget guard on the `llm/stream` waterfall.
 *
 * @param ctx - Cordis context carrying the `llm` service.
 * @param config - mount configuration.
 */
export declare function apply(ctx: Context, config?: Config): void;
export {};
