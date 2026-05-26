"""Minimal MCP server with SSE transport and one deliberately slow tool.

The server intentionally exposes a single ``slow_echo`` tool that sleeps for a
caller-controlled number of seconds before returning the input message. Later
steps in the tutorial use this tool to reproduce the SSE read-timeout hang
that occurs when a client waits longer than its socket read budget allows.
"""

from __future__ import annotations

import argparse
import asyncio
import os

from mcp.server.fastmcp import FastMCP

DEFAULT_DELAY_SECONDS = 5.0
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


async def slow_echo(
    message: str,
    delay_seconds: float = DEFAULT_DELAY_SECONDS,
) -> str:
    """Return ``message`` after sleeping for ``delay_seconds``."""
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative")
    await asyncio.sleep(delay_seconds)
    return message


def build_server(name: str = "slow-server") -> FastMCP:
    """Construct a ``FastMCP`` server with the ``slow_echo`` tool registered."""
    server = FastMCP(name)
    server.add_tool(
        slow_echo,
        name="slow_echo",
        description="Echo the given message after sleeping delay_seconds.",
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
