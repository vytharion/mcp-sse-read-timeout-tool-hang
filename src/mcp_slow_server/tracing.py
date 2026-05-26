"""Instrumentation helpers for observing where an SSE round-trip stalls.

``call_slow_echo`` in :mod:`mcp_slow_server.client` runs four logical
phases over the wire: opening the SSE transport, opening a
``ClientSession``, the JSON-RPC ``initialize`` handshake, and finally
the tool call. The read-timeout hang from step 2 happens during
exactly one of them, but the bare client surface doesn't say which.
``traced_call_slow_echo`` is the same coroutine, instrumented to drop
a monotonic timestamp before and after each phase into a caller-owned
:class:`SseTrace`. The trace survives even when the call raises, so
inspecting ``trace.last_stage`` after a doomed call tells you the
exact await that never completed.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from mcp import ClientSession
from mcp.client.sse import sse_client

from mcp_slow_server.client import (
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_SSE_READ_TIMEOUT,
    SlowEchoResult,
    _extract_text,
)

STAGE_CONNECT_OPEN = "connect_open"
STAGE_TRANSPORT_READY = "transport_ready"
STAGE_SESSION_OPEN = "session_open"
STAGE_INITIALIZE_START = "initialize_start"
STAGE_INITIALIZE_DONE = "initialize_done"
STAGE_TOOL_CALL_START = "tool_call_start"
STAGE_TOOL_CALL_DONE = "tool_call_done"
STAGE_SESSION_CLOSE = "session_close"
STAGE_CONNECT_CLOSE = "connect_close"


@dataclass(frozen=True)
class TraceEvent:
    """One observed checkpoint along an SSE round-trip."""

    elapsed_seconds: float
    stage: str
    detail: str = ""


@dataclass
class SseTrace:
    """Ordered, monotonic-clock timeline of stages observed during one call.

    Instantiate the trace *before* the call so its zero point is the
    caller's vantage, not the moment we open the transport. Stage
    constants live at module level (``STAGE_*``) so callers can match
    against names instead of magic strings.
    """

    events: list[TraceEvent] = field(default_factory=list)
    _started_at: float = field(default_factory=time.monotonic)

    def record(self, stage: str, detail: str = "") -> None:
        elapsed = time.monotonic() - self._started_at
        self.events.append(
            TraceEvent(elapsed_seconds=elapsed, stage=stage, detail=detail),
        )

    @property
    def stages(self) -> list[str]:
        return [event.stage for event in self.events]

    @property
    def last_stage(self) -> str | None:
        if not self.events:
            return None
        return self.events[-1].stage

    def gap_after(self, stage: str) -> float | None:
        """Seconds between ``stage`` and whatever event followed it.

        Returns ``None`` if ``stage`` was never recorded or if it was
        the final event. The bug shape we want to make assertable is
        "long gap after tool_call_start, then exception" — this helper
        is what lets a test say "the stall sat on the tool call await
        for ~N seconds before the read timeout tore the stream down".
        """
        for index, event in enumerate(self.events):
            if event.stage != stage:
                continue
            if index + 1 >= len(self.events):
                return None
            return self.events[index + 1].elapsed_seconds - event.elapsed_seconds
        return None

    def __iter__(self) -> Iterator[TraceEvent]:
        return iter(self.events)


async def traced_call_slow_echo(
    sse_url: str,
    message: str,
    delay_seconds: float,
    *,
    trace: SseTrace,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    sse_read_timeout: float = DEFAULT_SSE_READ_TIMEOUT,
) -> SlowEchoResult:
    """``call_slow_echo`` with checkpoint events appended into ``trace``.

    The caller owns ``trace`` so it can be inspected after the call
    raises — that's the whole point of using this variant rather than
    :func:`mcp_slow_server.client.call_slow_echo`. After a failure the
    last recorded stage tells you which await never completed.
    """
    trace.record(STAGE_CONNECT_OPEN, f"read_timeout={sse_read_timeout}")
    async with sse_client(
        sse_url,
        timeout=connect_timeout,
        sse_read_timeout=sse_read_timeout,
    ) as (read_stream, write_stream):
        trace.record(STAGE_TRANSPORT_READY)
        async with ClientSession(read_stream, write_stream) as session:
            trace.record(STAGE_SESSION_OPEN)
            trace.record(STAGE_INITIALIZE_START)
            await session.initialize()
            trace.record(STAGE_INITIALIZE_DONE)
            trace.record(
                STAGE_TOOL_CALL_START,
                f"tool=slow_echo delay={delay_seconds}",
            )
            call_result = await session.call_tool(
                "slow_echo",
                {"message": message, "delay_seconds": delay_seconds},
            )
            trace.record(
                STAGE_TOOL_CALL_DONE,
                f"is_error={call_result.isError}",
            )
        trace.record(STAGE_SESSION_CLOSE)
    trace.record(STAGE_CONNECT_CLOSE)
    return SlowEchoResult(
        text=_extract_text(call_result.content),
        is_error=bool(call_result.isError),
    )
