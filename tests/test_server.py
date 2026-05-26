"""Tests for the minimal MCP slow server scaffold."""

from __future__ import annotations

import time

import pytest

from mcp_slow_server.server import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    build_server,
    slow_echo,
)


async def test_slow_echo_returns_message_with_zero_delay() -> None:
    result = await slow_echo("hello", delay_seconds=0.0)
    assert result == "hello"


async def test_slow_echo_sleeps_for_requested_duration() -> None:
    start = time.perf_counter()
    result = await slow_echo("hi", delay_seconds=0.2)
    elapsed = time.perf_counter() - start

    assert result == "hi"
    assert elapsed >= 0.18


async def test_slow_echo_rejects_negative_delay() -> None:
    with pytest.raises(ValueError):
        await slow_echo("bad", delay_seconds=-1.0)


async def test_build_server_registers_slow_echo_tool() -> None:
    server = build_server()
    tools = await server.list_tools()
    names = {tool.name for tool in tools}

    assert "slow_echo" in names


async def test_build_server_call_slow_echo_via_mcp_api() -> None:
    server = build_server()
    result = await server.call_tool(
        "slow_echo",
        {"message": "ping", "delay_seconds": 0.0},
    )

    content_items = result[0] if isinstance(result, tuple) else result
    text_pieces = [getattr(item, "text", "") for item in content_items]
    assert any("ping" in piece for piece in text_pieces)


def test_build_server_uses_given_name() -> None:
    server = build_server(name="my-test-server")
    assert server.name == "my-test-server"


def test_default_host_and_port_constants() -> None:
    assert DEFAULT_HOST == "127.0.0.1"
    assert isinstance(DEFAULT_PORT, int)
    assert 1 <= DEFAULT_PORT <= 65535


def test_server_exposes_sse_app() -> None:
    server = build_server()
    app = server.sse_app()
    assert app is not None
    assert callable(app)
