"""Minimal MCP server with SSE transport and one deliberately slow tool.

The server intentionally exposes a ``slow_echo`` tool that sleeps for a
caller-controlled number of seconds before returning the input message,
which earlier steps in the tutorial use to reproduce the SSE read-timeout
hang. Step 4 adds a second tool, ``slow_echo_with_heartbeat``, that
wraps the same sleep with two cooperating controls: periodic SSE
progress notifications keep the transport's idle clock from firing,
and a hard ``asyncio.wait_for`` budget cancels a runaway tool instead
of letting it hang forever.
"""

from __future__ import annotations

import argparse
import asyncio
import os

from mcp.server.fastmcp import Context, FastMCP

from mcp_slow_server.heartbeat import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    HeartbeatEmitter,
    make_noop_emitter,
    run_with_heartbeat,
)

DEFAULT_DELAY_SECONDS = 5.0
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

SLOW_ECHO_HEARTBEAT_TOOL_NAME = "slow_echo_with_heartbeat"


async def slow_echo(
    message: str,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
) -> str:
    """Return ``message`` after sleeping for ``delay_seconds``."""
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative")
    await asyncio.sleep(delay_seconds)
    return message


def _progress_emitter_for(
    ctx: Context | None,
    total: float | None,
) -> HeartbeatEmitter:
    """Build an emitter that pushes ``report_progress`` notifications.

    When ``ctx`` is ``None`` (e.g. the function is being unit-tested
    outside FastMCP), a no-op emitter is returned so the same code
    path works without a wire peer.
    """
    if ctx is None:
        return make_noop_emitter()

    async def _emit(count: int) -> None:
        await ctx.report_progress(progress=float(count), total=total)

    return _emit


async def slow_echo_with_heartbeat(
    message: str,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
    heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    tool_timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
    ctx: Context | None = None,
) -> str:
    """``slow_echo`` with server-side heartbeats and a hard tool timeout.

    The work itself is unchanged: sleep ``delay_seconds`` then return
    ``message``. While that sleep runs, a background heartbeat task
    fires ``ctx.report_progress`` every ``heartbeat_interval`` seconds
    so the SSE stream sees traffic. If the work exceeds ``tool_timeout``,
    it is cancelled and ``ToolTimeoutError`` is raised, which the MCP
    layer surfaces as a structured tool error rather than letting the
    request hang.
    """
    emit = _progress_emitter_for(ctx, total=delay_seconds)
    work = slow_echo(message, delay_seconds=delay_seconds)
    return await run_with_heartbeat(
        work,
        emit=emit,
        heartbeat_interval=heartbeat_interval,
        tool_timeout=tool_timeout,
        tool_name=SLOW_ECHO_HEARTBEAT_TOOL_NAME,
    )


def build_server(name: str = "slow-server") -> FastMCP:
    """Construct a ``FastMCP`` server with both slow tools registered."""
    server = FastMCP(name)
    server.add_tool(
        slow_echo,
        name="slow_echo",
        description="Echo the given message after sleeping delay_seconds.",
    )
    server.add_tool(
        slow_echo_with_heartbeat,
        name=SLOW_ECHO_HEARTBEAT_TOOL_NAME,
        description=(
            "Echo the given message after sleeping delay_seconds, while "
            "emitting heartbeat progress notifications every "
            "heartbeat_interval seconds and cancelling the work if it "
            "exceeds tool_timeout seconds."
        ),
    )
    return server


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host",
        default=os.environ.get("MCP_HOST", DEFAULT_HOST),
        help="Bind address for the SSE transport (default: %(default)s).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MCP_PORT", str(DEFAULT_PORT))),
        help="Bind port for the SSE transport (default: %(default)s).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    server = build_server()
    server.settings.host = args.host
    server.settings.port = args.port
    server.run(transport="sse")


if __name__ == "__main__":
    main()
