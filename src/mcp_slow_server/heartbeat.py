"""Server-side heartbeats plus per-tool timeout cancellation.

The read-timeout hang from earlier steps fires because nothing flows
back on the SSE stream while a slow tool is still running, so httpx
treats the silence as a dead connection and tears the stream down.
Two cooperating controls keep the stream alive *and* bound the cost of
a misbehaving tool:

* **Heartbeats**: a background task fires an ``emit`` callback on a
  fixed cadence. When ``emit`` writes onto the SSE stream (for example,
  by calling :meth:`mcp.server.fastmcp.Context.report_progress`), it
  resets the client's idle read clock, so a long-but-healthy tool no
  longer looks like a stuck connection.
* **Per-tool timeout**: the work itself is wrapped in
  :func:`asyncio.wait_for` so a runaway tool is cancelled instead of
  hanging forever. The cancellation surfaces as
  :class:`ToolTimeoutError`, which the MCP layer turns into a clean
  tool-error response rather than an uncaught exception on the server.

The two controls are deliberately decoupled. Heartbeats keep the
*transport* honest. The timeout keeps the *tool* honest. They are
configured separately so a 30-second tool can run on a 1-second
heartbeat without anyone needing to set them in lockstep.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 1.0
DEFAULT_TOOL_TIMEOUT_SECONDS = 30.0

T = TypeVar("T")

HeartbeatEmitter = Callable[[int], Awaitable[None]]


class ToolTimeoutError(Exception):
    """Raised when a tool exceeds its configured per-tool timeout.

    The original :class:`asyncio.TimeoutError` is chained on as
    ``__cause__`` so callers that need the underlying signal can still
    reach for it, but the named subclass is what the server-side tool
    surface advertises so the failure mode is greppable in logs.
    """

    def __init__(self, tool_name: str, timeout_seconds: float) -> None:
        super().__init__(
            f"Tool {tool_name!r} exceeded timeout of {timeout_seconds:.3f}s",
        )
        self.tool_name = tool_name
        self.timeout_seconds = timeout_seconds


async def _heartbeat_loop(
    emit: HeartbeatEmitter,
    interval_seconds: float,
    stop_event: asyncio.Event,
) -> int:
    """Fire ``emit`` every ``interval_seconds`` until ``stop_event`` is set.

    Returns the number of heartbeats emitted. The function is its own
    task; cancelling that task is a safe way to stop the loop early.
    """
    count = 0
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=interval_seconds,
            )
            return count
        except asyncio.TimeoutError:
            count += 1
            await emit(count)
    return count


async def _drain_task(task: asyncio.Task) -> None:
    """Await ``task`` and swallow any exception it raised.

    Used to ensure the heartbeat task is fully reaped before
    :func:`run_with_heartbeat` returns. A failure inside ``emit`` is
    intentionally not propagated to the caller — it would mask the
    real outcome of the tool work.
    """
    if task.done():
        task.exception()
        return
    try:
        await task
    except BaseException:
        return


def _validate_intervals(
    heartbeat_interval: float,
    tool_timeout: float,
) -> None:
    if heartbeat_interval <= 0:
        raise ValueError("heartbeat_interval must be positive")
    if tool_timeout <= 0:
        raise ValueError("tool_timeout must be positive")


async def run_with_heartbeat(
    work: Awaitable[T],
    *,
    emit: HeartbeatEmitter,
    heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    tool_timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
    tool_name: str = "tool",
) -> T:
    """Run ``work`` to completion while emitting heartbeats on a cadence.

    Raises :class:`ToolTimeoutError` if ``work`` does not complete within
    ``tool_timeout``. Any other exception from ``work`` propagates
    unchanged. Heartbeats are always stopped and the heartbeat task is
    always awaited before returning, even on the exception path, so the
    caller never leaks background tasks.
    """
    _validate_intervals(heartbeat_interval, tool_timeout)

    stop_event = asyncio.Event()
    heartbeat_task = asyncio.create_task(
        _heartbeat_loop(emit, heartbeat_interval, stop_event),
    )
    try:
        return await asyncio.wait_for(work, timeout=tool_timeout)
    except asyncio.TimeoutError as exc:
        raise ToolTimeoutError(tool_name, tool_timeout) from exc
    finally:
        stop_event.set()
        await _drain_task(heartbeat_task)


def make_noop_emitter() -> HeartbeatEmitter:
    """Emitter that does nothing — used when there is no SSE peer."""

    async def _noop(_count: int) -> None:
        return

    return _noop
