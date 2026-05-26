"""End-to-end regression tests that pin the SSE timeout contract.

Earlier steps fixed the read-timeout hang from two sides:

* Step 4 introduced server-side heartbeats plus a per-tool wall-clock
  budget. A legitimately slow tool keeps the SSE stream alive with
  periodic ``ctx.report_progress`` notifications, and a runaway tool is
  cancelled with :class:`ToolTimeoutError` so the wire stays clean.
* Step 5 introduced the client-side resilient wrapper. The
  ``call_tool`` await is bounded by an explicit deadline, the SSE
  teardown happens promptly through the context-manager exit path, and
  the third-party transport-exception zoo collapses into one named
  :class:`ClientReadTimeoutError`.

Step 6 wires both sides through the real uvicorn fixture and asserts
the *observable* contract end-to-end. The goal is not to add new
behaviour — it is to lock the existing behaviour in so a future refactor
that drops a heartbeat, widens a deadline, or swallows the named
timeout cannot silently reintroduce the original hang. Every assertion
here is a bound on wall-clock time, a structured error shape, or a
post-failure liveness check on the same server process.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from mcp import ClientSession
from mcp.client.sse import sse_client

from mcp_slow_server.client import (
    SlowEchoResult,
    _extract_text,
    call_slow_echo,
)
from mcp_slow_server.resilient_client import (
    ClientReadTimeoutError,
    RetryPolicy,
    call_slow_echo_resilient,
)
from mcp_slow_server.server import SLOW_ECHO_HEARTBEAT_TOOL_NAME

# Outer wall-clock cap on every test. If anything in the stack regresses
# to an unbounded wait, ``asyncio.wait_for`` fires this budget instead of
# letting the suite wedge a CI runner.
END_TO_END_OBSERVATION_BUDGET_SECONDS = 12.0


async def _call_heartbeat_tool(
    sse_url: str,
    *,
    message: str,
    delay_seconds: float,
    heartbeat_interval: float,
    tool_timeout: float,
    sse_read_timeout: float,
    progress_sink: list[tuple[float, float | None]] | None = None,
) -> SlowEchoResult:
    """Open one SSE session and call ``slow_echo_with_heartbeat`` once.

    A non-``None`` ``progress_sink`` doubles as the opt-in signal to
    register a progress callback. MCP servers only fire progress
    notifications when the request carries a ``_meta.progressToken``,
    which the client SDK only injects when a ``progress_callback`` is
    supplied — so requesting heartbeats to actually cross the wire
    requires a callback even if the test doesn't care about its
    arguments.
    """

    async def _record_progress(
        progress: float,
        total: float | None,
        _message: str | None = None,
    ) -> None:
        if progress_sink is not None:
            progress_sink.append((progress, total))

    progress_callback = _record_progress if progress_sink is not None else None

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
                progress_callback=progress_callback,
            )
            return SlowEchoResult(
                text=_extract_text(call_result.content),
                is_error=bool(call_result.isError),
            )


async def test_heartbeats_keep_sse_alive_when_delay_exceeds_read_budget(
    sse_server_url: str,
) -> None:
    """Server-side fix, end-to-end: heartbeats survive a tight read budget.

    The read budget (0.6s) is *shorter* than the tool delay (1.5s). The
    plain ``slow_echo`` would tear the stream down at the 0.6s mark; the
    heartbeat-aware tool emits a progress event every 0.15s, which is
    well inside the read budget and so resets httpx's idle clock each
    tick. The call must therefore complete successfully, the wall-clock
    time must clear the natural tool delay, and the progress sink must
    record multiple notifications — proving heartbeats actually crossed
    the wire and the response was not cut short.
    """
    tool_delay = 1.5
    sse_read_budget = 0.6
    heartbeat_interval = 0.15
    progress_events: list[tuple[float, float | None]] = []

    start = time.perf_counter()
    result = await asyncio.wait_for(
        _call_heartbeat_tool(
            sse_server_url,
            message="kept-alive",
            delay_seconds=tool_delay,
            heartbeat_interval=heartbeat_interval,
            tool_timeout=5.0,
            sse_read_timeout=sse_read_budget,
            progress_sink=progress_events,
        ),
        timeout=END_TO_END_OBSERVATION_BUDGET_SECONDS,
    )
    elapsed = time.perf_counter() - start

    assert result.is_error is False
    assert "kept-alive" in result.text
    assert elapsed >= tool_delay - 0.1, (
        f"call returned before the tool finished — heartbeats may have "
        f"masked an early teardown; elapsed={elapsed:.2f}s"
    )
    assert len(progress_events) >= 2, (
        f"expected heartbeats on the wire; got {progress_events!r}"
    )
    progress_values = [progress for progress, _ in progress_events]
    assert progress_values == sorted(progress_values)


async def test_server_side_tool_timeout_bounds_wall_clock_not_natural_delay(
    sse_server_url: str,
) -> None:
    """Server-side fix: a runaway tool is cancelled within its budget."""
    natural_delay = 4.0
    tool_timeout = 0.4
    response_budget = tool_timeout * 2.0 + 1.0

    start = time.perf_counter()
    result = await asyncio.wait_for(
        _call_heartbeat_tool(
            sse_server_url,
            message="runaway",
            delay_seconds=natural_delay,
            heartbeat_interval=0.1,
            tool_timeout=tool_timeout,
            sse_read_timeout=5.0,
        ),
        timeout=END_TO_END_OBSERVATION_BUDGET_SECONDS,
    )
    elapsed = time.perf_counter() - start

    assert result.is_error is True, (
        "runaway tool must surface as a structured tool error, not a value"
    )
    assert elapsed <= response_budget, (
        f"server-side tool_timeout should fire near {tool_timeout}s, "
        f"not after the natural delay; elapsed={elapsed:.2f}s"
    )
    assert elapsed < natural_delay


async def test_client_side_resilient_abort_bounds_total_wall_clock(
    sse_server_url: str,
) -> None:
    """Client-side fix: the resilient wrapper fails fast, not slowly."""
    natural_delay = 3.0
    client_budget = 0.3
    max_attempts = 2
    per_attempt_overhead = 1.0
    overall_budget = max_attempts * (client_budget + per_attempt_overhead)
    policy = RetryPolicy(
        max_attempts=max_attempts,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
    )

    start = time.perf_counter()
    with pytest.raises(ClientReadTimeoutError) as exc_info:
        await asyncio.wait_for(
            call_slow_echo_resilient(
                sse_server_url,
                message="give-up-fast",
                delay_seconds=natural_delay,
                sse_read_timeout=client_budget,
                client_call_timeout=client_budget,
                retry_policy=policy,
            ),
            timeout=END_TO_END_OBSERVATION_BUDGET_SECONDS,
        )
    elapsed = time.perf_counter() - start

    assert exc_info.value.attempt == max_attempts
    assert exc_info.value.timeout_seconds == client_budget
    assert exc_info.value.tool_name == "slow_echo"
    assert elapsed <= overall_budget, (
        f"resilient wrapper exceeded its bounded retry budget; "
        f"elapsed={elapsed:.2f}s, allowed={overall_budget:.2f}s"
    )
    assert elapsed < natural_delay


async def test_server_stays_healthy_across_every_failure_mode(
    sse_server_url: str,
) -> None:
    """Composite recovery: each failure shape leaves the server clean."""
    server_failure = await asyncio.wait_for(
        _call_heartbeat_tool(
            sse_server_url,
            message="server-overrun",
            delay_seconds=3.0,
            heartbeat_interval=0.1,
            tool_timeout=0.3,
            sse_read_timeout=5.0,
        ),
        timeout=END_TO_END_OBSERVATION_BUDGET_SECONDS,
    )
    assert server_failure.is_error is True

    abort_policy = RetryPolicy(
        max_attempts=2,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
    )
    with pytest.raises(ClientReadTimeoutError):
        await asyncio.wait_for(
            call_slow_echo_resilient(
                sse_server_url,
                message="client-abort",
                delay_seconds=2.5,
                sse_read_timeout=0.3,
                client_call_timeout=0.3,
                retry_policy=abort_policy,
            ),
            timeout=END_TO_END_OBSERVATION_BUDGET_SECONDS,
        )

    healthy = await asyncio.wait_for(
        call_slow_echo(
            sse_server_url,
            message="back-online",
            delay_seconds=0.1,
            sse_read_timeout=5.0,
        ),
        timeout=END_TO_END_OBSERVATION_BUDGET_SECONDS,
    )
    assert healthy.is_error is False
    assert "back-online" in healthy.text


async def test_resilient_wrapper_succeeds_on_first_attempt_against_cooperative_tool(
    sse_server_url: str,
) -> None:
    """Composite happy path: retries do not fire when the contract holds."""
    delay = 0.2
    bounded_overhead = delay * 3.0 + 2.0

    start = time.perf_counter()
    result = await asyncio.wait_for(
        call_slow_echo_resilient(
            sse_server_url,
            message="single-shot",
            delay_seconds=delay,
            sse_read_timeout=5.0,
            client_call_timeout=5.0,
            retry_policy=RetryPolicy(
                max_attempts=3,
                initial_backoff_seconds=0.5,
                backoff_multiplier=2.0,
            ),
        ),
        timeout=END_TO_END_OBSERVATION_BUDGET_SECONDS,
    )
    elapsed = time.perf_counter() - start

    assert result.is_error is False
    assert "single-shot" in result.text
    assert elapsed <= bounded_overhead, (
        f"resilient wrapper silently retried on a cooperative call; "
        f"elapsed={elapsed:.2f}s, bound={bounded_overhead:.2f}s"
    )
