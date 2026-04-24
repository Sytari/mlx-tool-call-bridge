#!/usr/bin/env python3
"""
selftest.py — verify the bridge's translation logic in isolation.

Doesn't require a running upstream. Runs a set of known-input,
known-output transformations through ``wrap_as_sse_chunks`` and asserts
the SSE frames match what a correctly-configured client expects.

Run:

    python selftest.py

Exits 0 on success, non-zero on failure.
"""

from __future__ import annotations

import json
import sys

from bridge import strip_reasoning_field, wrap_as_sse_chunks


def _parse_frames(frames: list[str]) -> list[dict]:
    """Parse SSE ``data:`` frames into JSON objects. Skip [DONE]."""
    out = []
    for f in frames:
        line = f.strip()
        if not line.startswith("data: "):
            continue
        payload = line[len("data: "):]
        if payload == "[DONE]":
            continue
        out.append(json.loads(payload))
    return out


def _delta(obj: dict) -> dict:
    return obj["choices"][0]["delta"]


def _finish(obj: dict):
    return obj["choices"][0].get("finish_reason")


def test_content_only():
    """A plain text response — no tool_calls."""
    resp = {
        "id": "chatcmpl-1",
        "created": 1,
        "model": "test",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Hello, world."},
        }],
    }
    frames = wrap_as_sse_chunks(resp)
    parsed = _parse_frames(frames)

    assert len(parsed) == 3, f"expected 3 chunks, got {len(parsed)}"
    assert _delta(parsed[0]) == {"role": "assistant"}
    assert _delta(parsed[1]) == {"content": "Hello, world."}
    assert _finish(parsed[2]) == "stop"
    assert frames[-1] == "data: [DONE]\n\n"
    print("PASS test_content_only")


def test_tool_calls_only():
    """A tool-call response — empty content, finish_reason=tool_calls."""
    resp = {
        "id": "chatcmpl-2",
        "created": 2,
        "model": "test",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "exec",
                        "arguments": '{"cmd": "echo hi"}',
                    },
                }],
            },
        }],
    }
    frames = wrap_as_sse_chunks(resp)
    parsed = _parse_frames(frames)

    # Expect: role, tool_calls, finish (no content chunk since content is empty)
    assert len(parsed) == 3, f"expected 3 chunks, got {len(parsed)}"
    assert _delta(parsed[0]) == {"role": "assistant"}

    tc = _delta(parsed[1]).get("tool_calls")
    assert tc and len(tc) == 1, "missing tool_calls delta"
    assert tc[0]["index"] == 0
    assert tc[0]["id"] == "call_abc"
    assert tc[0]["type"] == "function"
    assert tc[0]["function"]["name"] == "exec"
    assert tc[0]["function"]["arguments"] == '{"cmd": "echo hi"}'

    assert _finish(parsed[2]) == "tool_calls"
    print("PASS test_tool_calls_only")


def test_content_and_tool_calls():
    """Both content and tool_calls present."""
    resp = {
        "id": "chatcmpl-3",
        "created": 3,
        "model": "test",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "I'll run that.",
                "tool_calls": [{
                    "id": "call_xyz",
                    "type": "function",
                    "function": {"name": "exec", "arguments": "{}"},
                }],
            },
        }],
    }
    frames = wrap_as_sse_chunks(resp)
    parsed = _parse_frames(frames)

    assert len(parsed) == 4  # role, content, tool_calls, finish
    assert _delta(parsed[1]) == {"content": "I'll run that."}
    assert _delta(parsed[2])["tool_calls"][0]["function"]["name"] == "exec"
    assert _finish(parsed[3]) == "tool_calls"
    print("PASS test_content_and_tool_calls")


def test_reasoning_stripped():
    """Non-standard `reasoning` field must be removed before wrapping."""
    resp = {
        "id": "chatcmpl-4",
        "created": 4,
        "model": "test",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "\n",
                "reasoning": "I need to call a tool to proceed...",
                "reasoning_content": "same thing duplicated",
                "tool_calls": [{
                    "id": "call_r",
                    "type": "function",
                    "function": {"name": "search", "arguments": '{"q":"a"}'},
                }],
            },
        }],
    }

    stripped = strip_reasoning_field(resp)
    msg = stripped["choices"][0]["message"]
    assert "reasoning" not in msg
    assert "reasoning_content" not in msg
    assert "tool_calls" in msg  # tool_calls survive

    # And verify the full wrap also produces clean SSE
    frames = wrap_as_sse_chunks(resp)
    for f in frames:
        assert "reasoning" not in f, f"reasoning leaked into frame: {f!r}"
    print("PASS test_reasoning_stripped")


def test_multiple_tool_calls_indexed():
    """Multiple tool_calls should get sequential indices."""
    resp = {
        "id": "chatcmpl-5",
        "created": 5,
        "model": "test",
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "f1", "arguments": "{}"}},
                    {"id": "b", "type": "function", "function": {"name": "f2", "arguments": "{}"}},
                    {"id": "c", "type": "function", "function": {"name": "f3", "arguments": "{}"}},
                ],
            },
        }],
    }
    frames = wrap_as_sse_chunks(resp)
    parsed = _parse_frames(frames)

    tcs = None
    for p in parsed:
        d = _delta(p)
        if "tool_calls" in d:
            tcs = d["tool_calls"]
            break
    assert tcs is not None, "no tool_calls delta found"
    assert [tc["index"] for tc in tcs] == [0, 1, 2]
    assert [tc["function"]["name"] for tc in tcs] == ["f1", "f2", "f3"]
    print("PASS test_multiple_tool_calls_indexed")


def test_missing_id_generates_one():
    """If upstream omits a tool_call id, we generate one."""
    resp = {
        "choices": [{
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {"type": "function", "function": {"name": "f", "arguments": "{}"}},
                ],
            },
        }],
    }
    frames = wrap_as_sse_chunks(resp)
    parsed = _parse_frames(frames)
    tcs = None
    for p in parsed:
        d = _delta(p)
        if "tool_calls" in d:
            tcs = d["tool_calls"]
            break
    assert tcs is not None
    assert tcs[0]["id"], "missing generated id"
    assert tcs[0]["id"].startswith("call_")
    print("PASS test_missing_id_generates_one")


def test_preserves_usage():
    """If upstream includes usage, final chunk carries it."""
    resp = {
        "model": "test",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok"},
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }
    frames = wrap_as_sse_chunks(resp)
    parsed = _parse_frames(frames)
    assert parsed[-1].get("usage", {}).get("total_tokens") == 12
    print("PASS test_preserves_usage")


def main() -> int:
    tests = [
        test_content_only,
        test_tool_calls_only,
        test_content_and_tool_calls,
        test_reasoning_stripped,
        test_multiple_tool_calls_indexed,
        test_missing_id_generates_one,
        test_preserves_usage,
    ]
    failures = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failures += 1
            print(f"FAIL {t.__name__}: {e}")
        except Exception as e:
            failures += 1
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")

    print()
    print(f"{len(tests) - failures}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
