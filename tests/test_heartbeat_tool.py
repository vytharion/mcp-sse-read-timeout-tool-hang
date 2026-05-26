"""Tests for the heartbeat-aware MCP tool registered in step 4."""

from __future__ import annotations

import asyncio
import time

import pytest

from mcp_slow_server.client import call_slow_echo, list_remote_tools
from mcp_slow_server.heartbeat import ToolTimeoutError
from mcp_slow_server.server import (
    SLOW_ECHO_HEARTBEAT_TOOL_NAME,
    build_server,
    slow_echo_with_heartbeat,
)

HANG_OBSERVATION_BUDGET_SECONDS = 8.0


async def test_slow_echo_with_heartbeat_returns_message_fast_path() -> None:
    """Direct (non-wire) invocation with no Context should still succeed."""
    result = await slow_echo_with_heartbeat(
        "hello",
        delay_seconds=0.0,
        heartbeat_interval=0.1,
        tool_timeout=2.0,
    )
    assert result == "hello"


async def test_slow_echo_with_heartbeat_respects_delay() -> None:
    start = time.perf_counter()
    result = await slow_echo_with_heartbeat(
        "wait",
        delay_seconds=0.2,
        heartbeat_interval=0.05,
        tool_timeout=2.0,
    )
    elapsed = time.perf_counter() - start

    assert result == "wait"
    assert elapsed >= 0.18


async def test_slow_echo_with_heartbeat_raises_when_tool_timeout_exceeded() -> None:
    with pytest.raises(ToolTimeoutError) as exc_info:
        await slow_echo_with_heartbeat(
            "too-slow",
            delay_seconds=2.0,
            heartbeat_interval=0.05,
            tool_timeout=0.2,
        )

    assert exc_info.value.tool_name == SLOW_ECHO_HEARTBEAT_TOOL_NAME
    assert exc_info.value.timeout_seconds == 0.2


async def test_build_server_registers_heartbeat_tool() -> None:
    server = build_server()
    tools = await server.list_tools()
    names = {tool.name for tool in tools}

    assert "slow_echo" in names
    assert SLOW_ECHO_HEARTBEAT_TOOL_NAME in names


async def test_build_server_heartbeat_tool_schema_hides_context() -> None:
    """FastMCP should auto-inject ctx; it must not appear on the wire schema."""
    server = build_server()
    tools = await server.list_tools()
    by_name = {tool.name: tool for tool in tools}

    schema = by_name[SLOW_ECHO_HEARTBEAT_TOOL_NAME].inputSchema
    properties = schema.get("properties", {})

    assert "message" in properties
    assert "delay_seconds" in properties
    assert "heartbeat_interval" in properties
    assert "tool_timeout" in properties
    assert "ctx" not in properties


async def test_build_server_call_heartbeat_tool_via_mcp_api() -> None:
    server = build_server()
    result = await server.call_tool(
        SLOW_ECHO_HEARTBEAT_TOOL_NAME,
        {
            "message": "ping",
            "delay_seconds": 0.0,
            "heartbeat_interval": 0.05,
            "tool_timeout": 1.0,
        },
    )

    content_items = result[0] if isinstance(result, tuple) else result
    text_pieces = [getattr(item, "text", "") for item in content_items]
    assert any("ping" in piece for piece in text_pieces)


async def test_heartbeat_tool_listed_on_wire(sse_server_url: str) -> None:
    names = await asyncio.wait_for(
        list_remote_tools(sse_server_url),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    assert SLOW_ECHO_HEARTBEAT_TOOL_NAME in names


async def test_heartbeat_tool_keeps_sse_alive_past_short_read_budget(
    sse_server_url: str,
) -> None:
    """Heartbeats should keep httpx from declaring the SSE stream dead.

    A delay of 1.2s with a 5s read budget but heartbeats every 0.2s
    must complete. The same call hitting plain ``slow_echo`` would
    succeed too at this read budget — what we are pinning here is that
    the heartbeat-aware tool also works end-to-end and does not break
    the happy path when the budget is generous.
    """
    result = await asyncio.wait_for(
        _call_heartbeat_tool(
            sse_server_url,
            message="alive",
            delay_seconds=1.2,
            heartbeat_interval=0.2,
            tool_timeout=5.0,
            sse_read_timeout=5.0,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )

    assert result.is_error is False
    assert "alive" in result.text


async def test_heartbeat_tool_on_wire_returns_tool_error_when_timeout_fires(
    sse_server_url: str,
) -> None:
    """If the tool blows its own timeout, the SSE stream must stay healthy.

    Crucially the *next* call on a fresh session should still succeed,
    proving the timeout cancelled the work cleanly instead of wedging
    the server.
    """
    doomed = await asyncio.wait_for(
        _call_heartbeat_tool(
            sse_server_url,
            message="blown",
            delay_seconds=2.0,
            heartbeat_interval=0.1,
            tool_timeout=0.3,
            sse_read_timeout=5.0,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    assert doomed.is_error is True

    healthy = await asyncio.wait_for(
        call_slow_echo(
            sse_server_url,
            message="recovered",
            delay_seconds=0.1,
            sse_read_timeout=5.0,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    assert healthy.is_error is False
    assert "recovered" in healthy.text


async def _call_heartbeat_tool(
    sse_url: str,
    *,
    message: str,
    delay_seconds: float,
    heartbeat_interval: float,
    tool_timeout: float,
    sse_read_timeout: float,
):
    """Thin SSE round-trip helper that calls the heartbeat tool by name.

    Lives in the test module rather than ``client.py`` because the
    heartbeat tool is internal to step 4's wire-level coverage; the
    public client surface still targets ``slow_echo``.
    """
    from mcp import ClientSession
    from mcp.client.sse import sse_client

    from mcp_slow_server.client import SlowEchoResult, _extract_text

    async with sse_client(
        sse_url,
        timeout=5.0,
        sse_read_timeout=sse_read_timeout,
    ) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            call_result = await session.call_tool(
                SLOW_ECHO_HEARTBEAT_TOOL_NAME,
                {
                    "message": message,
                    "delay_seconds": delay_seconds,
                    "heartbeat_interval": heartbeat_interval,
                    "tool_timeout": tool_timeout,
                },
            )
            return SlowEchoResult(
                text=_extract_text(call_result.content),
                is_error=bool(call_result.isError),
            )
