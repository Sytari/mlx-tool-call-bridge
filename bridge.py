"""
mlx_tool_call_bridge.bridge — SSE translation primitives.

The hard problem: OpenClaw's openai-completions provider hardcodes
``stream: true`` in the HTTP request body (see upstream issue
openclaw/openclaw#24815 and the root cause in
``@mariozechner/pi-ai`` ``providers/openai-completions.js``
``buildParams()``).

The MLX problem: ``mlx_lm.server`` returns correct ``tool_calls`` in
non-streaming responses, but drops them from streaming delta chunks. The
final delta arrives with ``finish_reason: "tool_calls"`` and an empty
``delta: {}`` — OpenClaw sees the intent to call a tool but no payload
to dispatch, logs ``stopReason=toolUse payloads=0 — surfacing error to
user``, and aborts the turn. Documented in multiple issues including
#24815, #66833, #67425.

This module forces non-streaming upstream and reconstitutes the result
as a sequence of SSE chunks that match OpenAI's
``chat.completion.chunk`` wire format.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Iterable


__all__ = ["wrap_as_sse_chunks", "strip_reasoning_field"]


def strip_reasoning_field(resp_json: dict) -> dict:
    """
    Remove the non-standard ``message.reasoning`` field some models emit
    (Nemotron, DeepSeek R1, QwQ).

    OpenClaw's reasoning parser (when ``reasoning: true`` is set on the
    model config) routes responses through a path that can swallow
    ``tool_calls`` when ``reasoning`` and ``content`` are both present.
    Removing ``reasoning`` avoids that code path.

    This does not alter the model's actual thinking — it only strips the
    response field before handing back to the client. The thinking has
    already happened server-side.
    """
    out = dict(resp_json)
    choices = list(out.get("choices") or [])
    for i, c in enumerate(choices):
        msg = dict(c.get("message") or {})
        msg.pop("reasoning", None)
        msg.pop("reasoning_content", None)
        msg.pop("reasoning_details", None)
        new_choice = dict(c)
        new_choice["message"] = msg
        choices[i] = new_choice
    out["choices"] = choices
    return out


def wrap_as_sse_chunks(resp_json: dict) -> list[str]:
    """
    Convert a non-streaming OpenAI chat completion response into the
    sequence of ``data: {...}\\n\\n`` frames that match a streamed
    response, terminated by ``data: [DONE]\\n\\n``.

    The emitted sequence is:

      1. role delta
      2. content delta (if content is non-empty)
      3. tool_calls delta (if tool_calls are present, indexed per OpenAI
         spec: each call gets an ``index``, ``id``, ``type``, and
         ``function.{name, arguments}``)
      4. final delta with ``finish_reason`` and ``usage``
      5. ``[DONE]``

    This matches what SDKs expect when ``stream=true`` — the consumer
    sees identical byte-wise frames to a true streaming response, even
    though upstream was non-streaming.
    """
    resp = strip_reasoning_field(resp_json)

    cid = resp.get("id") or f"chatcmpl-{uuid.uuid4()}"
    created = resp.get("created", 0)
    model = resp.get("model", "unknown")
    sysfp = resp.get("system_fingerprint")
    usage = resp.get("usage")

    choice = (resp.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    finish = choice.get("finish_reason", "stop")

    content = message.get("content")
    tool_calls = message.get("tool_calls")

    base: dict[str, Any] = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
    }
    if sysfp:
        base["system_fingerprint"] = sysfp

    chunks: list[dict] = []

    # 1. Role delta — signals the start of the assistant turn.
    chunks.append({
        **base,
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant"},
            "finish_reason": None,
        }],
    })

    # 2. Content delta — only emit if non-empty. Some models send
    # ``content: ""`` alongside tool_calls; skip that to stay tight.
    if content:
        chunks.append({
            **base,
            "choices": [{
                "index": 0,
                "delta": {"content": content},
                "finish_reason": None,
            }],
        })

    # 3. Tool calls delta — OpenAI's streaming format requires each
    # tool_call entry to carry an explicit ``index`` field (since the
    # whole array arrives incrementally in real streaming). We emit the
    # full array in a single delta with sequential indices.
    if tool_calls:
        indexed: list[dict] = []
        for i, tc in enumerate(tool_calls):
            func = tc.get("function") or {}
            indexed.append({
                "index": i,
                "id": tc.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                "type": tc.get("type", "function"),
                "function": {
                    "name": func.get("name"),
                    "arguments": func.get("arguments", ""),
                },
            })
        chunks.append({
            **base,
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": indexed},
                "finish_reason": None,
            }],
        })

    # 4. Final delta — empty content, real finish_reason, optional usage.
    final: dict[str, Any] = {
        **base,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": finish,
        }],
    }
    if usage:
        final["usage"] = usage
    chunks.append(final)

    return [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]


def iter_sse_frames(resp_json: dict) -> Iterable[bytes]:
    """
    Convenience generator — yields UTF-8-encoded bytes ready to write to
    an aiohttp StreamResponse.
    """
    for frame in wrap_as_sse_chunks(resp_json):
        yield frame.encode("utf-8")
