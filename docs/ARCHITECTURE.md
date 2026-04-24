# Architecture

This document explains the full bug chain this bridge addresses, why each layer of the fix is necessary, and the design decisions behind the implementation. Readers who just want to use the bridge should read [README.md](../README.md) first.

## The bug chain

The failure mode `stopReason=toolUse payloads=0` in OpenClaw logs is the visible symptom of a multi-layer interaction between the client framework, the OpenAI-compatible HTTP transport, and the local model server. Three distinct issues stack together:

### Issue 1 — OpenClaw hardcodes `stream: true`

Root cause location:

```
@mariozechner/pi-ai → providers/openai-completions.js → buildParams()
```

`buildParams()` unconditionally writes `stream: true` into the HTTP request body. The `streaming` field exists in the config schema (`agents.defaults.models[key].streaming` and `params.streaming`), but neither is consumed at runtime:

- `resolveExtraParams()` surfaces `params.streaming` in the extra params bag.
- `createStreamFnWithExtraParams()` only forwards `temperature`, `maxTokens`, `cacheRetention`, and `providerRouting` — it ignores `streaming`.
- `buildParams()` overwrites anything the caller might pass.

The result: every request the `openai-completions` provider issues has `stream: true` in the body, full stop. Config changes that *look* like they should disable streaming have no effect.

This is documented in:
- [openclaw/openclaw#24815](https://github.com/openclaw/openclaw/issues/24815) (Feb 2026, closed as stale)
- [openclaw/openclaw#12218](https://github.com/openclaw/openclaw/issues/12218) (earlier, also closed as stale)

Both issues include the same analysis and the same workaround: intercept `globalThis.fetch`, rewrite the request, wrap the response. This bridge is the standalone, language-agnostic version of that workaround.

### Issue 2 — Local model servers drop `tool_calls` in streaming deltas

When `stream: true` is sent to an OpenAI-compatible server, the server is supposed to emit a sequence of `chat.completion.chunk` objects — each carrying a partial `delta` — that together reconstitute the full message. The streaming spec supports `tool_calls` in deltas: each tool call has an `index` and arrives incrementally.

In practice, several local model servers get this wrong:

- `mlx_lm.server` (Apple MLX project) — emits role chunk, content chunk, and a final chunk with `finish_reason: "tool_calls"` but an empty `delta: {}`. Tool calls never appear in any chunk.
- Some `llama.cpp` builds — similar pattern.
- Older `vLLM` versions — inconsistent.

These servers all return correct `tool_calls` arrays when called with `stream: false`. The bug is specifically in their streaming serialization.

Verifying this for MLX is one-liner testable:

```bash
# Non-streaming: tool_calls present
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"'"$MODEL"'","messages":[...],"tools":[...],"stream":false}' \
  | jq '.choices[0].message.tool_calls'

# Streaming: tool_calls missing from all deltas
curl -sN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"'"$MODEL"'","messages":[...],"tools":[...],"stream":true}'
# Look for `delta` objects — none will contain tool_calls
```

Combined with Issue 1, this is a dead end: OpenClaw forces streaming, streaming drops tool_calls, OpenClaw sees `finish_reason: tool_calls` with nothing to dispatch, and logs `stopReason=toolUse payloads=0`.

### Issue 3 — Non-standard `reasoning` field routing

Some models (Nemotron, DeepSeek R1, QwQ) emit a `reasoning` field in the response message that sits alongside `content` and `tool_calls`. OpenClaw's reasoning parser, enabled when `reasoning: true` is set in the model config, routes these responses through a separate code path. That path was designed for inline `<think>` blocks, not for the Nemotron/DeepSeek shape where `reasoning_content` and `tool_calls` are separate message fields.

The reasoning parser can silently drop `tool_calls` while processing the reasoning content. Even when Issue 1 and Issue 2 are fixed, `reasoning: true` can trigger this separate failure.

Related issues:
- [openclaw/openclaw#66833](https://github.com/openclaw/openclaw/issues/66833) — Qwen3 on OpenRouter emits `reasoning_details` (unhandled by OpenClaw's parser)
- [openclaw/openclaw#67425](https://github.com/openclaw/openclaw/issues/67425) — Nemotron Super 120B documented broken on reasoning path

The bridge addresses this by stripping `reasoning`, `reasoning_content`, and `reasoning_details` from the response before rewrapping as SSE. The client sees a clean OpenAI-shape response and never invokes its reasoning parser.

## The fix

Each layer of the bug chain is addressed independently:

| Bug layer | Bridge response |
|---|---|
| OpenClaw forces `stream: true` | Bridge accepts `stream: true`, overrides to `stream: false` before forwarding upstream |
| Local servers drop `tool_calls` in streaming mode | Bridge goes non-streaming upstream, where tool_calls are always correct |
| OpenClaw mishandles `reasoning` field | Bridge strips `reasoning*` fields from the response |
| Client expects SSE frames on the wire | Bridge reconstitutes the non-streaming JSON as a sequence of SSE chunks |

The core translation primitive is `wrap_as_sse_chunks(resp_json) -> list[str]` in [`bridge.py`](../bridge.py). It takes a complete OpenAI chat completion response and emits:

1. `data: {role: assistant}` — signals turn start
2. `data: {content: "..."}` — if content is non-empty
3. `data: {tool_calls: [...]}` — if tool_calls are present, indexed
4. `data: {finish_reason: "..."} + usage` — final chunk
5. `data: [DONE]` — terminator

The shape matches what an SDK parsing a `stream: true` response expects byte-for-byte. No SDK changes needed. No fork of pi-ai. No patch to OpenClaw.

## Design decisions

### Why aiohttp, not FastAPI or starlette

aiohttp is the lightest-weight framework that gives us async HTTP client + server in the same process with full streaming support. FastAPI adds Pydantic validation we don't need; starlette's ASGI model adds complexity for no benefit. aiohttp reads tool-friendly — the whole bridge fits in one obvious file.

### Why strip `reasoning` unconditionally

An earlier version of the bridge preserved `reasoning` when the client requested it. This caused more bugs than it solved. The reasoning text doesn't change the tool-call outcome, and the client config already decides whether the reasoning parser runs. If you need reasoning rendering, either:

1. Set `reasoning: false` in your OpenClaw model config (most reliable)
2. Run the model without the thinking-template flag (e.g., `--chat-template-args '{"enable_thinking":false}'` for Nemotron)

Both are one-line config changes. The bridge takes the simpler path.

### Why we don't pass through streaming when upstream supports it

A tempting optimization: if the client requests `stream: true` AND the upstream server actually streams tool_calls correctly, just pass the stream through. We considered this. It's not worth the complexity:

- Detecting whether an upstream gets streaming tool_calls right is itself a test matrix per server/version combination.
- The bridge is called because upstream *doesn't* get it right. If it did, you wouldn't need the bridge.
- The latency cost of buffering the full response is negligible for agentic workflows (tool calls are bounded; most responses are <10KB).

First-token latency does increase by ~100ms because we wait for the full upstream response before emitting any SSE. For agentic tool-calling workflows, where the model's output is `{role, tool_calls, finish}` and gets consumed programmatically, this is imperceptible. For chat UIs where users read token-by-token output, it's noticeable — use this bridge on tool-calling paths, not on chat UX paths.

### Why only strip `reasoning` (not `reasoning_content`, `reasoning_details`)

We strip all three. The module's `strip_reasoning_field()` removes `reasoning`, `reasoning_content`, and `reasoning_details` to cover the three observed variants across Nemotron, DeepSeek R1, and Qwen3-via-OpenRouter.

### Why the SSE chunks include an explicit `index` on tool_calls

OpenAI's streaming spec allows tool_call deltas to arrive across multiple chunks — each delta can be a partial `arguments` string, and the `index` tells the SDK which tool call to append to. Real OpenAI responses do this with actual token streaming.

Our bridge emits all tool_calls in a single delta chunk with sequential indices. This is legal per spec (SDKs handle any number of chunks per tool_call) and simpler. If a future bridge feature needs true tool-call streaming, the indices are already correct.

### Why we keep the bridge stateless

The bridge has no persistence, no cache, no session state. Each request is independent. This means:

- Horizontal scaling is trivial (stateless process).
- Restarts are free (no warm-up cost beyond the Python interpreter).
- Debugging is local to one request.

A cached version (LRU of recent responses, useful for deterministic replay) is intentionally deferred. Caching tool-call responses creates correctness hazards if the model's tool use is non-deterministic.

## Performance characteristics

On an AMD Ryzen 7 / 32 GB box, with the bridge in the hot path:

- **First-byte latency overhead:** +100-200ms vs direct streaming (waiting for full upstream response)
- **Per-request memory overhead:** ~1MB (one request/response body buffered)
- **Throughput:** limited by upstream, not the bridge (bridge handles 1000+ rps on modest hardware; upstream model inference is the bottleneck)
- **CPU usage:** negligible (<1% core during sustained load; the bridge does JSON parse + re-encode and nothing else)

The bridge is not on the critical perf path of an agentic system. Model inference dominates wall-clock time by 3-4 orders of magnitude.

## Testing

Unit tests for `wrap_as_sse_chunks` should cover:

- Content-only response (no tool_calls)
- Tool-calls-only response (empty content)
- Both content and tool_calls
- Response with `reasoning` field (should be stripped)
- Multiple tool_calls (correct indexing)
- Edge cases: empty choices, missing finish_reason, missing usage

These are straightforward to write with a fixed JSON input and string assertions on the output. A mock-upstream integration test using `aiohttp.test_utils` verifies end-to-end behavior.

A pytest suite is not included in v0.1 — deferred to v0.2.

## Future work

- `COMPATIBILITY.md` — a living table of upstream servers × versions × whether they need the bridge
- Optional upstream discovery — probe `/v1/models` on boot and log warnings if the upstream doesn't advertise tool-capable models
- Metrics export (Prometheus `/metrics` endpoint for request counts, latency histograms, error rates)
- A `verify` subcommand — runs a canonical tool-call test against the configured upstream and reports whether the bridge is necessary
- Optional caching for deterministic-tool-use scenarios (strict replay mode for testing)

## History

- **April 2026** — Bug originally diagnosed by Sytari engineering during deployment of our autonomous agent platform. First production-validated fix against Nemotron Super 120B on MLX.
- **April 23 2026** — Published as standalone repo.
