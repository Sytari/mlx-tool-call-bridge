# mlx-tool-call-bridge

> **A thin proxy that makes tool calling actually work for OpenAI-compatible model servers behind OpenClaw.**

If you've seen this in your OpenClaw logs:

```
stopReason=toolUse payloads=0 — surfacing error to user
```

— and your model is running behind `mlx_lm.server`, `llama.cpp`, `vLLM`, or any other OpenAI-compatible local server, this repo is the fix.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Related issue: OpenClaw #24815](https://img.shields.io/badge/OpenClaw-%2324815-red)](https://github.com/openclaw/openclaw/issues/24815)

---

## The problem, in one paragraph

OpenClaw's `openai-completions` provider hardcodes `stream: true` in every HTTP request (documented in openclaw/openclaw#24815 and #12218, both closed as stale). Most local model servers that implement the OpenAI chat completions API emit streaming responses correctly for plain text, but **do not include `tool_calls` in the streaming delta chunks** — the final chunk arrives with `finish_reason: "tool_calls"` and an empty `delta`. OpenClaw sees a finish signal with no tool-call payload, logs `stopReason=toolUse payloads=0`, and aborts the turn. The agent appears to hang or reply with hallucinated tool output.

This bridge fixes it without patching OpenClaw, your model server, or your model.

## How it works

```
┌──────────────┐    stream=true    ┌────────────────────┐    stream=false    ┌─────────────┐
│  OpenClaw    │ ─────────────────▶│  mlx-tool-call-    │ ─────────────────▶ │  Upstream   │
│  (any        │                   │  bridge (this)     │                    │  server     │
│  client)     │ ◀─────────────────│                    │ ◀───────────────── │  (MLX/etc)  │
└──────────────┘   SSE w/          │  reconstitutes     │   full JSON with   └─────────────┘
                   tool_calls      │  response as SSE   │   tool_calls
                                   └────────────────────┘
```

1. Client sends a chat completion with `stream: true`.
2. Bridge rewrites to `stream: false` and forwards upstream.
3. Upstream returns the complete JSON response — `tool_calls` present, content present, finish reason correct.
4. Bridge strips the non-standard `reasoning` field if present (some models emit one that trips reasoning-parser routing).
5. Bridge splits the JSON into the exact sequence of `data: {...}\n\n` frames a streaming client expects: role → content → tool_calls → finish → `[DONE]`.
6. Client receives what looks exactly like a streaming response, except the tool_calls are actually there.

That's the entire trick. ~300 lines of code. No dependencies on OpenClaw. No dependencies on a specific model server. No modification to the model.

## Who this is for

**You need this bridge if:**
- You're running OpenClaw
- Your model provider is `openai-completions` type
- Your model is served by something that isn't OpenAI itself (MLX, llama.cpp, vLLM, Ollama, LM Studio, LiteLLM with certain backends)
- Tool calling fails silently or you see `stopReason=toolUse payloads=0` in logs

**You don't need this bridge if:**
- You're using OpenAI's API directly
- Your model provider is `anthropic`, `google`, or a native-typed provider
- You have a model server whose streaming tool_calls implementation is already spec-compliant (some modern vLLM builds, for example)

## Quick start

### From source (simplest)

```bash
git clone https://github.com/Sytari/mlx-tool-call-bridge.git
cd mlx-tool-call-bridge
pip install -r requirements.txt
python server.py --listen 0.0.0.0:8082 --upstream http://localhost:8080
```

Then point OpenClaw at `http://localhost:8082/v1` instead of your model server directly:

```json
{
  "models": {
    "providers": {
      "my-local-model": {
        "baseUrl": "http://localhost:8082/v1",
        "apiKey": "not-needed",
        "api": "openai-completions",
        "models": [{ "id": "your-model-id-here" }]
      }
    }
  }
}
```

### Verify it's working

```bash
curl -s http://localhost:8082/health
# {"ok": true, "upstream": "http://localhost:8080"}
```

Then send a tool-call request through the bridge and watch the logs:

```bash
curl -sN -X POST http://localhost:8082/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "your-model-id",
    "messages": [{"role":"user","content":"Run: echo hello"}],
    "tools": [{"type":"function","function":{"name":"exec","parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}}],
    "stream": true
  }'
```

You should see a proper SSE stream that includes a `tool_calls` delta — with your model's actual tool call inside. The bridge log will confirm:

```
[INFO] upstream ok finish=tool_calls content_len=2 tool_calls=1
```

## Production deployment (systemd)

A production-ready systemd unit is provided in [`systemd/mlx-tool-call-bridge.service`](systemd/mlx-tool-call-bridge.service).

```bash
sudo git clone https://github.com/Sytari/mlx-tool-call-bridge.git /opt/mlx-tool-call-bridge
sudo pip3 install -r /opt/mlx-tool-call-bridge/requirements.txt
sudo cp /opt/mlx-tool-call-bridge/systemd/mlx-tool-call-bridge.service /etc/systemd/system/
sudo vim /etc/systemd/system/mlx-tool-call-bridge.service   # edit User/Group/Environment
sudo systemctl daemon-reload
sudo systemctl enable --now mlx-tool-call-bridge
sudo systemctl status mlx-tool-call-bridge --no-pager
```

The service uses hardened defaults (`NoNewPrivileges`, `PrivateTmp`, `ProtectSystem=strict`, etc.) — the bridge does nothing but HTTP I/O, so aggressive sandboxing is safe and recommended.

## Configuration

All flags can be set via CLI or environment:

| CLI | Environment | Default | Description |
|---|---|---|---|
| `--listen HOST:PORT` | `BRIDGE_LISTEN` (or `BRIDGE_HOST` + `BRIDGE_PORT`) | `0.0.0.0:8082` | Where the bridge listens |
| `--upstream URL` | `BRIDGE_UPSTREAM` | `http://127.0.0.1:8080` | Base URL of the real model server |
| `--timeout-s N` | `BRIDGE_TIMEOUT_S` | `300` | Upstream request timeout |
| `--log-level LEVEL` | `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

## Troubleshooting

**`502 upstream error`**
Upstream server isn't reachable. Check `curl $BRIDGE_UPSTREAM/v1/models` from the host running the bridge.

**`504 upstream timeout`**
Your model is slower than `--timeout-s`. Increase it. 120B models on single-GPU setups frequently need 5+ minutes for long contexts.

**`upstream ok finish=tool_calls content_len=0 tool_calls=0`**
This is the underlying bug reproducing at the upstream level. The model server is not returning tool_calls even non-streaming. Check that your model actually supports tool calling and that you passed a `tools` array in the request.

**Still getting `stopReason=toolUse payloads=0` from OpenClaw**
Double-check that OpenClaw's `baseUrl` actually points at the bridge (port 8082) and not the raw model server (port 8080). A `tcpdump` or `ss -tnp` on the bridge's listen port confirms traffic is arriving.

**`reasoning` field related errors**
If your model emits a `reasoning` field, make sure `reasoning: false` is set in your OpenClaw model config. The bridge strips `reasoning` from the response, but OpenClaw's routing decision (reasoning vs non-reasoning parser) happens based on config, not the response shape.

## What this bridge does NOT fix

- **KV cache optimization** — if you need prefix caching or aggressive prompt caching for MLX, see [mikolodz/openclaw-claude-code-mlx-server](https://github.com/mikolodz/openclaw-claude-code-mlx-server) which is a heavier replacement of `mlx_lm.server` with dual-pipeline caching.
- **The `stream_options.include_usage` issue** — OpenClaw shipped `always send stream_options.include_usage` fixes for Ollama and openai-completions in 2026.4.14 and 2026.4.19-beta.2 respectively. If you're on a current version, usage reporting should work.
- **Native model reasoning UIs** — if your client expects native `<think>` block rendering, this bridge doesn't add it. Strip the reasoning field and display plain content.

## Why this exists

Sytari runs an autonomous agent platform. We hit this bug in production. We needed tool calling to work reliably so our agents could execute memory operations, fact approvals, and data-ops workflows. The issue had been open for months in OpenClaw (closed-as-stale twice: #12218 and #24815) with no upstream fix in sight. Rather than wait, we wrote the bridge, verified it end-to-end against Nemotron Super 120B on MLX and shipped it.

We're publishing it because the same bug blocks anyone running OpenClaw + a local model server with tool calling, and the workaround is generic — it works for any openai-completions-style upstream that behaves this way, not just our specific stack.

## Contributing

PRs welcome. Especially:

- Additional upstream model servers verified to work with the bridge (add them to a `COMPATIBILITY.md` table).
- A pytest suite with mock upstreams.
- A Dockerfile + docker-compose example.
- A `COMPATIBILITY.md` tracking which `mlx_lm` / `llama.cpp` / `vLLM` versions still need this bridge vs have the bug fixed natively.

Please keep the bridge minimal — a single-purpose proxy. Feature creep defeats the point.

## Related issues & references

- [openclaw/openclaw#24815](https://github.com/openclaw/openclaw/issues/24815) — primary issue this addresses (closed as stale, fix unplanned upstream)
- [openclaw/openclaw#12218](https://github.com/openclaw/openclaw/issues/12218) — earlier filing of the same issue (also closed as stale)
- [openclaw/openclaw#66833](https://github.com/openclaw/openclaw/issues/66833) — related reasoning-parser issue with Qwen3 on OpenRouter
- [openclaw/openclaw#67425](https://github.com/openclaw/openclaw/issues/67425) — Nemotron 3 Super 120B documented broken on reasoning path
- Root cause: `@mariozechner/pi-ai` → `providers/openai-completions.js` → `buildParams()` hardcodes `stream: true` with no config override.

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

Built and published by [Sytari](https://sytari.com) — federated intelligence infrastructure for regulated industries.

Diagnostic work behind this fix (reasoning-parser interactions, NVIDIA NIM + Nemotron interaction patterns) was documented in open GitHub issues by the OpenClaw community. Cross-referenced during our own reproduction and debugging.
