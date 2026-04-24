#!/usr/bin/env python3
"""
mlx-tool-call-bridge — aiohttp proxy that forces non-streaming upstream
and re-emits as SSE.

Usage:

    python -m mlx_tool_call_bridge --listen 0.0.0.0:8082 --upstream http://10.0.0.10:8080

Or as a single-file script:

    python server.py --listen 0.0.0.0:8082 --upstream http://10.0.0.10:8080

Environment variables override flags:

    BRIDGE_HOST, BRIDGE_PORT, BRIDGE_UPSTREAM, BRIDGE_TIMEOUT_S, LOG_LEVEL
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from typing import Optional

from aiohttp import ClientSession, ClientTimeout, web

from bridge import iter_sse_frames

# ── Defaults (can be overridden by env or CLI) ──────────────────────────
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8082
DEFAULT_UPSTREAM = "http://127.0.0.1:8080"
DEFAULT_TIMEOUT_S = 300

log = logging.getLogger("bridge")


# ── HTTP handlers ───────────────────────────────────────────────────────
async def handle_chat_completions(request: web.Request) -> web.StreamResponse:
    """
    Receive a chat completion request from the client (e.g., OpenClaw).
    Forward it to the upstream model server with ``stream: false``, read
    the full JSON response, and re-emit as SSE if the client asked for
    streaming — otherwise pass the JSON straight through.
    """
    try:
        body = await request.json()
    except Exception as e:
        log.error("bad request body: %s", e)
        return web.json_response({"error": f"invalid JSON: {e}"}, status=400)

    stream_requested = bool(body.get("stream", False))
    upstream_body = {**body, "stream": False}

    fwd_headers = {"Content-Type": "application/json"}
    if "authorization" in request.headers:
        fwd_headers["Authorization"] = request.headers["authorization"]

    upstream = request.app["upstream"]
    timeout_s = request.app["timeout_s"]
    model = body.get("model", "?")
    has_tools = bool(body.get("tools"))

    log.info(
        "chat/completions model=%s tools=%s stream_requested=%s",
        model, has_tools, stream_requested,
    )

    try:
        timeout = ClientTimeout(total=timeout_s)
        async with ClientSession(timeout=timeout) as sess:
            async with sess.post(
                f"{upstream}/v1/chat/completions",
                json=upstream_body,
                headers=fwd_headers,
            ) as upstream_resp:
                if upstream_resp.status != 200:
                    err = await upstream_resp.text()
                    log.error("upstream %d: %s", upstream_resp.status, err[:500])
                    return web.Response(
                        body=err,
                        status=upstream_resp.status,
                        headers={
                            "Content-Type": upstream_resp.headers.get(
                                "Content-Type", "text/plain",
                            ),
                        },
                    )
                resp_json = await upstream_resp.json()
    except asyncio.TimeoutError:
        log.error("upstream timeout after %ds", timeout_s)
        return web.json_response({"error": "upstream timeout"}, status=504)
    except Exception as e:
        log.exception("upstream request failed")
        return web.json_response({"error": f"upstream error: {e}"}, status=502)

    # Log what came back for observability — count tool_calls to make
    # the streaming-vs-non-streaming difference visible in the log.
    choice = (resp_json.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    log.info(
        "upstream ok finish=%s content_len=%d tool_calls=%d",
        choice.get("finish_reason"),
        len(msg.get("content") or ""),
        len(msg.get("tool_calls") or []),
    )

    # If the client didn't ask for streaming, pass the JSON through
    # unchanged (minus the ``reasoning`` field, handled by strip in bridge).
    if not stream_requested:
        return web.json_response(resp_json)

    # Stream requested — wrap as SSE.
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    await response.prepare(request)
    for frame_bytes in iter_sse_frames(resp_json):
        await response.write(frame_bytes)
    await response.write_eof()
    return response


async def handle_models(request: web.Request) -> web.Response:
    """Simple pass-through for /v1/models so clients can discover models."""
    upstream = request.app["upstream"]
    try:
        async with ClientSession(timeout=ClientTimeout(total=15)) as sess:
            async with sess.get(f"{upstream}/v1/models") as r:
                text = await r.text()
                return web.Response(
                    body=text,
                    status=r.status,
                    headers={
                        "Content-Type": r.headers.get(
                            "Content-Type", "application/json",
                        ),
                    },
                )
    except Exception as e:
        return web.json_response({"error": str(e)}, status=502)


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({
        "ok": True,
        "upstream": request.app["upstream"],
    })


# ── App factory ─────────────────────────────────────────────────────────
def make_app(*, upstream: str, timeout_s: int) -> web.Application:
    app = web.Application()
    app["upstream"] = upstream.rstrip("/")
    app["timeout_s"] = timeout_s
    app.router.add_post("/v1/chat/completions", handle_chat_completions)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/health", handle_health)
    return app


# ── CLI ─────────────────────────────────────────────────────────────────
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="mlx-tool-call-bridge",
        description=(
            "Proxy that forces non-streaming upstream and re-emits as SSE. "
            "Fixes the OpenClaw openai-completions + MLX tool_calls bug "
            "(see openclaw/openclaw#24815)."
        ),
    )
    p.add_argument(
        "--listen",
        default=os.environ.get(
            "BRIDGE_LISTEN",
            f"{os.environ.get('BRIDGE_HOST', DEFAULT_HOST)}:"
            f"{os.environ.get('BRIDGE_PORT', DEFAULT_PORT)}",
        ),
        help="host:port to listen on (default 0.0.0.0:8082)",
    )
    p.add_argument(
        "--upstream",
        default=os.environ.get("BRIDGE_UPSTREAM", DEFAULT_UPSTREAM),
        help="upstream base URL (default http://127.0.0.1:8080)",
    )
    p.add_argument(
        "--timeout-s",
        type=int,
        default=int(os.environ.get("BRIDGE_TIMEOUT_S", DEFAULT_TIMEOUT_S)),
        help="upstream request timeout in seconds (default 300)",
    )
    p.add_argument(
        "--log-level",
        default=os.environ.get("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=args.log_level.upper(),
    )

    host, sep, port_s = args.listen.rpartition(":")
    if not sep:
        host = DEFAULT_HOST
        port = int(args.listen)
    else:
        port = int(port_s)
        if not host:
            host = DEFAULT_HOST

    log.info("starting bridge on %s:%d → %s", host, port, args.upstream)
    app = make_app(upstream=args.upstream, timeout_s=args.timeout_s)
    web.run_app(app, host=host, port=port, access_log=None)


if __name__ == "__main__":
    main()
