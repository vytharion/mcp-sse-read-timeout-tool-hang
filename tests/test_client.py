"""Tests for the MCP SSE client and the read-timeout reproduction."""

from __future__ import annotations

import asyncio
import time

import pytest

from mcp_slow_server.client import call_slow_echo, list_remote_tools

# Cap on how long any single test is allowed to wait on the hang. Tests
# wrap the client coroutine in ``asyncio.wait_for`` with this budget so
# the suite never wedges if the bug we are demonstrating turns from a
# clean timeout into an indefinite block.
HANG_OBSERVATION_BUDGET_SECONDS = 8.0


async def test_list_remote_tools_returns_slow_echo(sse_server_url: str) -> None:
    names = await asyncio.wait_for(
        list_remote_tools(sse_server_url),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    assert "slow_echo" in names


async def test_call_slow_echo_returns_message_when_within_budget(
    sse_server_url: str,
) -> None:
    result = await asyncio.wait_for(
        call_slow_echo(
            sse_server_url,
            message="hello",
            delay_seconds=0.1,
            sse_read_timeout=5.0,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )

    assert result.is_error is False
    assert "hello" in result.text


async def test_call_slow_echo_round_trip_observes_tool_delay(
    sse_server_url: str,
) -> None:
    start = time.perf_counter()
    result = await asyncio.wait_for(
        call_slow_echo(
            sse_server_url,
            message="latency",
            delay_seconds=0.3,
            sse_read_timeout=5.0,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    elapsed = time.perf_counter() - start

    assert "latency" in result.text
    assert elapsed >= 0.25


async def test_short_sse_read_timeout_kills_a_slow_call(
    sse_server_url: str,
) -> None:
    """Reproduce the bug: tool runs longer than the SSE read budget.

    With ``sse_read_timeout=0.4`` and ``delay_seconds=3.0``, the httpx
    client tears down the SSE stream before the tool response arrives.
    The MCP client surface manifests this as either a raised exception
    (httpx ReadTimeout, anyio EndOfStream, ClosedResourceError, etc.) or
    as an indefinite hang on ``call_tool``. We accept either shape — the
    point of this test is to *pin the failure*, not to dictate exactly
    which exception class wins the race.
    """
    tool_delay = 3.0
    short_read_budget = 0.4
    observation_budget = short_read_budget + 2.5

    start = time.perf_counter()
    with pytest.raises(BaseException) as exc_info:
        await asyncio.wait_for(
            call_slow_echo(
                sse_server_url,
                message="will-not-arrive",
                delay_seconds=tool_delay,
                sse_read_timeout=short_read_budget,
            ),
            timeout=observation_budget,
        )
    elapsed = time.perf_counter() - start

    assert elapsed < tool_delay + 1.0, (
        f"Expected the client to fail before the tool finished, "
        f"but it took {elapsed:.2f}s (tool delay was {tool_delay}s)."
    )
    # Any of: asyncio.TimeoutError (hang), httpx.ReadTimeout, or one of
    # anyio's stream-closure exceptions. The shared trait is that they
    # all subclass BaseException — what we care about is that *something*
    # propagates out, rather than the call silently returning the wrong
    # value.
    assert exc_info.value is not None


async def test_short_sse_read_timeout_does_not_corrupt_subsequent_call(
    sse_server_url: str,
) -> None:
    """A fresh client after a timed-out call should still work.

    This guards against the variant of the bug where a stuck SSE stream
    on one connection somehow wedges the whole server. The fixture gives
    us a single server; we open two independent ``sse_client`` sessions.
    The first one is doomed by the short read timeout. The second one,
    with a generous timeout and a small delay, must succeed.
    """
    tool_delay = 2.0
    short_read_budget = 0.4
    observation_budget = short_read_budget + 2.5

    with pytest.raises(BaseException):
        await asyncio.wait_for(
            call_slow_echo(
                sse_server_url,
                message="doomed",
                delay_seconds=tool_delay,
                sse_read_timeout=short_read_budget,
            ),
            timeout=observation_budget,
        )

    healthy = await asyncio.wait_for(
        call_slow_echo(
            sse_server_url,
            message="ok",
            delay_seconds=0.1,
            sse_read_timeout=5.0,
        ),
        timeout=8.0,
    )
    assert "ok" in healthy.text
