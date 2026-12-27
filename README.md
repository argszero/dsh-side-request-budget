# @argszero/dsh-side-request-budget

Keep over-window side requests — `dsh-timeline` reports in particular — inside
the model context window, instead of re-sending the same oversized snapshot
every minute until someone turns reports off.

Answers [discussion #15703](https://github.com/deepseek-ai/deepseek-harness/discussions/15703),
[discussion #15651](https://github.com/deepseek-ai/deepseek-harness/discussions/15651)
and the request-size half of
[discussion #16054](https://github.com/deepseek-ai/deepseek-harness/discussions/16054).

## The problem this removes

`dsh-timeline` builds a base report by re-sending the main request's model and
full message list, then appending a report instruction
(`packages/experimental/timeline/src/summary.ts`). Side requests bypass context
compaction by design. On a long session the payload exceeds the effective
context window, the provider (or a local gate) rejects it, and because a failed
report does not advance Timeline's covered-tool-call watermark, the same frozen
snapshot becomes due again one minute later
(`packages/experimental/timeline/src/reports.ts`, `retryAt`).

In #15703 that produced **368 failed base-report requests in 7 h 08 min** while
the main task waited on `ask_user_question`; every one reached the model stream
and booked usage, none saved a report. #15651 reports the same payload from the
other side, a local `INVALID_REQUEST` before forwarding.

## What the plugin does

It hangs on the public `llm/stream` waterfall, between the producer that
assembled the request and the adapter that serializes it, and acts only on
requests whose declared `purpose` is in `purposes` (default
`['timeline-report']`). Main conversation requests (`purpose` absent) and
compaction requests are never touched.

For a matching request it:

1. resolves the exact model metadata with `ctx.llm.resolveModelInfo()` and reads
   `context.contextWindow`;
2. computes the input budget as
   `contextWindow − max(maxTokens, minOutputTokens) − (ceil(contextWindow × safetyRatio) + safetyTokens)`
   (optionally clamped by `maxInputTokens`), floored at 0;
3. estimates the request's input tokens: ASCII text at `charsPerToken`
   characters per token, non-ASCII text at `nonAsciiTokensPerChar` tokens per
   character — conservative for CJK instead of an English-shaped rule.

Then:

- **It fits** — the identical request object goes to `next()`, no copy, no
  re-dispatch, no diagnostic.
- **Over budget, `onOverBudget: 'trim'` (default)** — the oldest complete
  message groups are dropped until the rest fits. Leading system messages stay;
  an assistant tool-call message and the tool results answering it stay or go
  as one group; when a trimmed suffix can start at a user message, it does; the
  newest messages, including Timeline's trailing report instruction, are kept.
  When the request asks for less than `minOutputTokens`, the dispatched copy
  raises `maxTokens` to that floor — a provider that clamps the output to one
  token once the input fills the window turns the report into a deterministic
  `max-tokens` failure. The trimmed request is re-dispatched through
  `ctx.llm.stream()` under a `WeakSet` guard so the listener terminates and
  other listeners see exactly one dispatch.
- **Still over budget** (or `onOverBudget: 'reject'`) — the plugin yields a
  terminal `finish` chunk with code `CONTEXT_WINDOW_EXCEEDED` and a message
  saying the request was rejected locally before dispatch. No adapter runs, no
  provider call is made, no usage is booked. Timeline still logs a failure and
  retries a minute later, but each retry is answered locally at zero cost.

## What it does not do

- It does not modify the session log or Timeline's stored request; the durable
  record keeps the full snapshot Timeline wrote.
- It does not pause Timeline's scheduler while a question is pending, and it
  does not delete the one-minute retry loop. A trimmed request succeeds so
  coverage advances; an untrimmable one costs nothing to retry.
- It does not replace a tokenizer: counts are estimates, and the estimator
  leans high so trimming errs toward a smaller request.

## Install

```sh
dsh plugin --profile <profile> add github:argszero/dsh-side-request-budget#v0.3.0
```

No configuration is required. To tune it, add a profile layer:

```yaml
- set:
    - id: side-request-budget
      config:
        purposes: ['timeline-report']   # aux purposes to budget
        onOverBudget: trim              # trim | reject (local error, no provider call)
        maxInputTokens: 0               # 0 = use the model context window only
        safetyTokens: 512               # fixed reserve kept free below the window
        minOutputTokens: 1024           # output floor: lower maxTokens is raised to it
        safetyRatio: 0.15               # share of the window kept free for tokenizer drift
        charsPerToken: 4
        nonAsciiTokensPerChar: 1.5
        observeOnly: false              # true = report, send unchanged
        warnLimit: 5                    # bounded diagnostics; 0 silences them
```

`warnLimit` bounds the warnings over the life of the mount, so a session whose
side requests keep being trimmed reports it a bounded number of times.

## How it is built

- Entry: `lib/index.js`, built by `tsc` from `src/index.ts`; named exports only
  (`name`, `inject`, `Config`, `apply`, `resolveConfig`, `estimateTextTokens`,
  `estimateTokens`, `estimateRequestTokens`, `resolveBudget`, `groupMessages`,
  `planBudget`, `describePlan`).
- No runtime dependencies: both imports are type-only and erased by `tsc`.
- Trimmed requests are re-dispatched through `ctx.llm.stream()` under a
  `WeakSet` guard, because `llm/stream`'s `next()` takes no arguments and a
  loop-built request is deep-frozen. The listener registers with `prepend: true`
  so other listeners see exactly one dispatch per request.
- `engines.dsh` covers the reported lines: `0.2.2-rc.x`, `0.2.3-alpha.x`,
  `0.3.0-rc.x` and `0.4.0-alpha.x`/`0.4.0-rc.x`.

## Tests

```sh
npm test
```

Runs unit tests for estimation, grouping and planning; mount tests against a
real Cordis context, a real `llm/stream` waterfall and a real `dsh-llm` runtime
with a stub adapter (including the prepared-call path Timeline actually uses and
a deep-frozen request); and packaging receipts for the published artifact.
