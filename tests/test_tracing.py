"""Tests for the SSE call tracing helper from step 3."""

from __future__ import annotations

import asyncio

import pytest

from mcp_slow_server.tracing import (
    STAGE_CONNECT_CLOSE,
    STAGE_CONNECT_OPEN,
    STAGE_INITIALIZE_DONE,
    STAGE_INITIALIZE_START,
    STAGE_SESSION_CLOSE,
    STAGE_SESSION_OPEN,
    STAGE_TOOL_CALL_DONE,
    STAGE_TOOL_CALL_START,
    STAGE_TRANSPORT_READY,
    SseTrace,
    TraceEvent,
    traced_call_slow_echo,
)

HANG_OBSERVATION_BUDGET_SECONDS = 8.0

EXPECTED_HAPPY_PATH_STAGES = [
    STAGE_CONNECT_OPEN,
    STAGE_TRANSPORT_READY,
    STAGE_SESSION_OPEN,
    STAGE_INITIALIZE_START,
    STAGE_INITIALIZE_DONE,
    STAGE_TOOL_CALL_START,
    STAGE_TOOL_CALL_DONE,
    STAGE_SESSION_CLOSE,
    STAGE_CONNECT_CLOSE,
]


def test_empty_trace_has_no_last_stage() -> None:
    trace = SseTrace()
    assert trace.last_stage is None
    assert trace.stages == []
    assert list(trace) == []


def test_trace_record_appends_in_order() -> None:
    trace = SseTrace()
    trace.record("a")
    trace.record("b", "detail-b")
    trace.record("c")

    assert trace.stages == ["a", "b", "c"]
    assert trace.last_stage == "c"
    assert trace.events[1].detail == "detail-b"
    assert all(isinstance(event, TraceEvent) for event in trace)


def test_trace_gap_after_handles_missing_and_final_stages() -> None:
    trace = SseTrace()
    trace.record("a")
    trace.record("b")
    trace.record("c")

    assert trace.gap_after("a") is not None
    assert trace.gap_after("c") is None
    assert trace.gap_after("never-recorded") is None


def test_trace_event_elapsed_is_monotonic_non_decreasing() -> None:
    trace = SseTrace()
    for stage in ("a", "b", "c", "d"):
        trace.record(stage)

    elapsed = [event.elapsed_seconds for event in trace.events]
    assert elapsed == sorted(elapsed)
    assert elapsed[0] >= 0.0


async def test_traced_call_records_full_timeline_on_happy_path(
    sse_server_url: str,
) -> None:
    trace = SseTrace()
    result = await asyncio.wait_for(
        traced_call_slow_echo(
            sse_server_url,
            message="hello",
            delay_seconds=0.1,
            sse_read_timeout=5.0,
            trace=trace,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )

    assert "hello" in result.text
    assert result.is_error is False
    assert trace.stages == EXPECTED_HAPPY_PATH_STAGES


async def test_traced_call_observed_tool_call_gap_matches_delay(
    sse_server_url: str,
) -> None:
    """The gap between tool_call_start and tool_call_done bounds the tool's
    wall-clock time, which is what the instrumentation is *supposed* to
    surface so future steps can compare against a heartbeat budget.
    """
    trace = SseTrace()
    requested_delay = 0.3
    await asyncio.wait_for(
        traced_call_slow_echo(
            sse_server_url,
            message="m",
            delay_seconds=requested_delay,
            sse_read_timeout=5.0,
            trace=trace,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )

    tool_gap = trace.gap_after(STAGE_TOOL_CALL_START)
    assert tool_gap is not None
    assert tool_gap >= requested_delay - 0.05


async def test_trace_localizes_stall_to_tool_call_when_read_budget_too_short(
    sse_server_url: str,
) -> None:
    """The point of step 3: prove the stall lives on the tool call await.

    With a 0.4s read budget and a 3.0s tool delay, the SSE transport
    tears down before the response comes back. The trace must reach
    ``tool_call_start`` (so we know the dispatch happened) but never
    reach ``tool_call_done`` (so we know the response never landed).
    The initialize handshake completing first proves the transport
    itself was healthy until we asked it to wait through the long tool.
    """
    trace = SseTrace()
    tool_delay = 3.0
    short_read_budget = 0.4
    observation_budget = short_read_budget + 2.5

    with pytest.raises(BaseException):
        await asyncio.wait_for(
            traced_call_slow_echo(
                sse_server_url,
                message="never-arrives",
                delay_seconds=tool_delay,
                sse_read_timeout=short_read_budget,
                trace=trace,
            ),
            timeout=observation_budget,
        )

    assert STAGE_INITIALIZE_DONE in trace.stages
    assert STAGE_TOOL_CALL_START in trace.stages
    assert STAGE_TOOL_CALL_DONE not in trace.stages
    assert STAGE_SESSION_CLOSE not in trace.stages


async def test_trace_last_stage_is_tool_call_start_on_doomed_call(
    sse_server_url: str,
) -> None:
    trace = SseTrace()
    tool_delay = 3.0
    short_read_budget = 0.4
    observation_budget = short_read_budget + 2.5

    with pytest.raises(BaseException):
        await asyncio.wait_for(
            traced_call_slow_echo(
                sse_server_url,
                message="doomed",
                delay_seconds=tool_delay,
                sse_read_timeout=short_read_budget,
                trace=trace,
            ),
            timeout=observation_budget,
        )

    assert trace.last_stage == STAGE_TOOL_CALL_START
