"""Minimal MCP SSE client used to reproduce the read-timeout hang.

The helpers in this module wrap ``mcp.client.sse.sse_client`` plus
``mcp.ClientSession`` into a single coroutine that connects to a running
FastMCP server, calls the ``slow_echo`` tool, and returns the text payload.

The whole point of this step is to exercise the SSE transport with a
caller-supplied ``sse_read_timeout``. When the tool's delay exceeds that
budget, httpx tears the SSE stream down on its read side. Depending on
the moment the tear-down lands, the client either raises an exception or
appears to hang indefinitely on ``call_tool`` — both shapes are what we
want to observe before applying the fix in later steps.
"""

from __future__ import annotations

from dataclasses import dataclass

from mcp import ClientSession
from mcp.client.sse import sse_client

DEFAULT_CONNECT_TIMEOUT = 5.0
DEFAULT_SSE_READ_TIMEOUT = 5.0


@dataclass(frozen=True)
class SlowEchoResult:
    """Outcome of a single ``slow_echo`` round-trip over SSE."""

    text: str
    is_error: bool


def _extract_text(content_items: list) -> str:
    pieces = [getattr(item, "text", "") for item in content_items]
    return "".join(pieces)


async def call_slow_echo(
    sse_url: str,
    message: str,
    delay_seconds: float,
    *,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    sse_read_timeout: float = DEFAULT_SSE_READ_TIMEOUT,
) -> SlowEchoResult:
    """Connect to ``sse_url`` and call ``slow_echo`` with the given args.

    ``connect_timeout`` controls the HTTP connect / write budget and
    ``sse_read_timeout`` controls how long httpx will wait for a new
    SSE event before tearing the stream down. Setting the read timeout
    lower than ``delay_seconds`` is what reproduces the hang.
    """
    async with sse_client(
        sse_url,
        timeout=connect_timeout,
        sse_read_timeout=sse_read_timeout,
    ) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            call_result = await session.call_tool(
                "slow_echo",
                {"message": message, "delay_seconds": delay_seconds},
            )
            return SlowEchoResult(
                text=_extract_text(call_result.content),
                is_error=bool(call_result.isError),
            )


async def list_remote_tools(
    sse_url: str,
    *,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    sse_read_timeout: float = DEFAULT_SSE_READ_TIMEOUT,
) -> list[str]:
    """Return the tool names advertised by the remote SSE server."""
    async with sse_client(
        sse_url,
        timeout=connect_timeout,
        sse_read_timeout=sse_read_timeout,
    ) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            listing = await session.list_tools()
            return [tool.name for tool in listing.tools]
