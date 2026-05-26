"""Client-side read-timeout handling with graceful retry and tool-call abort.

Earlier steps fixed the read-timeout hang on the *server* side: heartbeats
keep the SSE stream alive and a per-tool timeout caps runaway work. This
module adds the complementary controls on the *client* side.

Three responsibilities live here:

* **Detect** when the SSE read budget elapses during a tool call,
  regardless of which third-party class wins the teardown race
  (``httpx.ReadTimeout``, ``anyio`` stream closures, or a raw
  :class:`asyncio.TimeoutError` from the client's own ``wait_for``).
  All of those collapse into one named :class:`ClientReadTimeoutError`
  so the caller never has to import third-party exception classes to
  pattern-match on the failure.
* **Abort** the in-flight tool on the server. We don't do anything
  exotic for this — letting the ``async with sse_client(...)`` block
  exit on error closes the SSE stream, which the server observes as a
  client disconnect and uses to cancel the underlying tool task. The
  point of this module is to make that close happen *promptly* (via a
  client-side ``asyncio.wait_for`` deadline) instead of letting httpx's
  idle read timer dictate when the abort lands.
* **Retry** transient read-timeouts under a bounded exponential
  backoff schedule. Every retry opens a fresh ``sse_client`` session,
  so a doomed attempt never carries state into the next one.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from mcp import ClientSession
from mcp.client.sse import sse_client

from mcp_slow_server.client import (
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_SSE_READ_TIMEOUT,
    SlowEchoResult,
    _extract_text,
)
from mcp_slow_server.heartbeat import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
)
from mcp_slow_server.server import SLOW_ECHO_HEARTBEAT_TOOL_NAME

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_INITIAL_BACKOFF_SECONDS = 0.2
DEFAULT_BACKOFF_MULTIPLIER = 2.0

ProgressCallback = Callable[[float, float | None, str | None], Awaitable[None]]


async def _noop_progress(
    _progress: float,
    _total: float | None,
    _message: str | None,
) -> None:
    return

T = TypeVar("T")

_READ_TIMEOUT_EXCEPTION_NAMES = frozenset(
    {
        "ReadTimeout",
        "ReadError",
        "EndOfStream",
        "ClosedResourceError",
        "BrokenResourceError",
    },
)


class ClientReadTimeoutError(Exception):
    """Raised when the client's SSE read budget elapses during a tool call.

    The original transport exception is chained on as ``__cause__`` so
    callers that need to inspect it can still reach for it, but the
    named subclass advertises a single, greppable failure mode the
    retry loop can dispatch on without knowing about httpx or anyio.
    """

    def __init__(
        self,
        tool_name: str,
        sse_url: str,
        attempt: int,
        timeout_seconds: float,
    ) -> None:
        super().__init__(
            f"Client read-timeout on tool {tool_name!r} after "
            f"{timeout_seconds:.3f}s (attempt {attempt}, url={sse_url})",
        )
        self.tool_name = tool_name
        self.sse_url = sse_url
        self.attempt = attempt
        self.timeout_seconds = timeout_seconds


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential-backoff schedule for client read-timeout retries.

    The defaults err on the side of *failing fast*: three attempts, a
    0.2-second initial wait, doubling between attempts. That's roughly
    0.2s + 0.4s = 0.6s of total backoff on top of three full call
    budgets, which is short enough to surface a persistent failure
    quickly while still absorbing a single hiccup.
    """

    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    initial_backoff_seconds: float = DEFAULT_INITIAL_BACKOFF_SECONDS
    backoff_multiplier: float = DEFAULT_BACKOFF_MULTIPLIER

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.initial_backoff_seconds < 0:
            raise ValueError("initial_backoff_seconds must be non-negative")
        if self.backoff_multiplier < 1.0:
            raise ValueError("backoff_multiplier must be >= 1.0")

    def backoff_for(self, attempt: int) -> float:
        """Seconds to sleep *after* ``attempt`` before the next attempt."""
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        return self.initial_backoff_seconds * (
            self.backoff_multiplier ** (attempt - 1)
        )


def _matches_read_timeout(exc: BaseException) -> bool:
    if isinstance(exc, asyncio.TimeoutError):
        return True
    return type(exc).__name__ in _READ_TIMEOUT_EXCEPTION_NAMES


def _is_read_timeout(exc: BaseException) -> bool:
    """Classify ``exc`` (and any wrapped sub-exceptions) as a read-timeout.

    anyio's task groups wrap stream-closure exceptions inside an
    :class:`ExceptionGroup`, so a single ``except`` clause can't rely
    on ``isinstance`` against the leaf class. We walk the ``exceptions``
    attribute recursively to handle arbitrary group nesting.
    """
    if _matches_read_timeout(exc):
        return True
    sub_exceptions = getattr(exc, "exceptions", None)
    if sub_exceptions is None:
        return False
    return any(_is_read_timeout(sub) for sub in sub_exceptions)


async def _open_session_and_call(
    sse_url: str,
    tool_name: str,
    arguments: dict,
    *,
    connect_timeout: float,
    sse_read_timeout: float,
    deadline: float,
    progress_callback: ProgressCallback | None,
) -> SlowEchoResult:
    """Open a fresh SSE session, call ``tool_name``, return the result.

    The ``call_tool`` await is wrapped in :func:`asyncio.wait_for` with
    ``deadline`` as a hard upper bound. When that fires, the surrounding
    ``async with`` blocks tear down on the exception path so the SSE
    stream closes and the server cancels the underlying tool.

    Passing a ``progress_callback`` is the wire-level requirement that
    makes the server-side ``ctx.report_progress`` heartbeat actually
    fire. Without it the MCP layer silently drops progress notifications,
    so the heartbeat fix would not actually refresh the SSE read clock.
    """
    async with sse_client(
        sse_url,
        timeout=connect_timeout,
        sse_read_timeout=sse_read_timeout,
    ) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            call_result = await asyncio.wait_for(
                session.call_tool(
                    tool_name,
                    arguments,
                    progress_callback=progress_callback,
                ),
                timeout=deadline,
            )
            return SlowEchoResult(
                text=_extract_text(call_result.content),
                is_error=bool(call_result.isError),
            )


async def _call_tool_with_abort(
    sse_url: str,
    tool_name: str,
    arguments: dict,
    *,
    attempt: int,
    connect_timeout: float,
    sse_read_timeout: float,
    client_call_timeout: float | None,
    progress_callback: ProgressCallback | None = None,
) -> SlowEchoResult:
    """SSE round-trip wrapped in the named-timeout abort contract.

    Any classified read-timeout — direct, transport-layer, or wrapped
    inside an ``ExceptionGroup`` — collapses into a single
    :class:`ClientReadTimeoutError` carrying the per-attempt deadline
    so the retry layer above can pattern-match without knowing about
    httpx or anyio.
    """
    deadline = (
        client_call_timeout
        if client_call_timeout is not None
        else sse_read_timeout
    )
    try:
        return await _open_session_and_call(
            sse_url,
            tool_name,
            arguments,
            connect_timeout=connect_timeout,
            sse_read_timeout=sse_read_timeout,
            deadline=deadline,
            progress_callback=progress_callback,
        )
    except BaseException as exc:
        if _is_read_timeout(exc):
            raise ClientReadTimeoutError(
                tool_name=tool_name,
                sse_url=sse_url,
                attempt=attempt,
                timeout_seconds=deadline,
            ) from exc
        raise


async def call_slow_echo_once(
    sse_url: str,
    message: str,
    delay_seconds: float,
    *,
    attempt: int = 1,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    sse_read_timeout: float = DEFAULT_SSE_READ_TIMEOUT,
    client_call_timeout: float | None = None,
) -> SlowEchoResult:
    """One attempt to call ``slow_echo`` with prompt abort-on-timeout."""
    return await _call_tool_with_abort(
        sse_url,
        "slow_echo",
        {"message": message, "delay_seconds": delay_seconds},
        attempt=attempt,
        connect_timeout=connect_timeout,
        sse_read_timeout=sse_read_timeout,
        client_call_timeout=client_call_timeout,
    )


async def call_heartbeat_tool_once(
    sse_url: str,
    message: str,
    delay_seconds: float,
    *,
    attempt: int = 1,
    heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    tool_timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    sse_read_timeout: float = DEFAULT_SSE_READ_TIMEOUT,
    client_call_timeout: float | None = None,
) -> SlowEchoResult:
    """One attempt to call the heartbeat-aware tool with the same abort contract.

    Pairs the client-side abort/retry deadline from step 5 with the
    server-side heartbeat + per-tool timeout from step 4. The
    ``progress_callback`` opt-in is what wires the server's
    ``ctx.report_progress`` notifications onto the wire so the SSE
    read clock actually gets refreshed.
    """
    return await _call_tool_with_abort(
        sse_url,
        SLOW_ECHO_HEARTBEAT_TOOL_NAME,
        {
            "message": message,
            "delay_seconds": delay_seconds,
            "heartbeat_interval": heartbeat_interval,
            "tool_timeout": tool_timeout,
        },
        attempt=attempt,
        connect_timeout=connect_timeout,
        sse_read_timeout=sse_read_timeout,
        client_call_timeout=client_call_timeout,
        progress_callback=_noop_progress,
    )


async def retry_on_read_timeout(
    work: Callable[[int], Awaitable[T]],
    *,
    retry_policy: RetryPolicy | None = None,
) -> T:
    """Invoke ``work(attempt)`` repeatedly until it succeeds or budget is gone.

    Only :class:`ClientReadTimeoutError` triggers a retry — every other
    exception propagates immediately. Between attempts we sleep for
    ``retry_policy.backoff_for(attempt)`` seconds, which is the
    backoff *after* the just-failed attempt (so attempt 1 sleeps
    ``backoff_for(1)`` before attempt 2 starts).
    """
    policy = retry_policy if retry_policy is not None else RetryPolicy()
    last_error: ClientReadTimeoutError | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await work(attempt)
        except ClientReadTimeoutError as exc:
            last_error = exc
            if attempt >= policy.max_attempts:
                break
            await asyncio.sleep(policy.backoff_for(attempt))
    assert last_error is not None
    raise last_error


async def call_slow_echo_resilient(
    sse_url: str,
    message: str,
    delay_seconds: float,
    *,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    sse_read_timeout: float = DEFAULT_SSE_READ_TIMEOUT,
    client_call_timeout: float | None = None,
    retry_policy: RetryPolicy | None = None,
) -> SlowEchoResult:
    """``call_slow_echo`` with bounded retry on client read-timeout.

    Each attempt opens its own SSE session and aborts the previous one
    on timeout, so a doomed attempt never leaves a half-open transport
    around for the next one. If every attempt times out, the final
    :class:`ClientReadTimeoutError` (carrying the attempt number that
    finally exhausted the budget) is re-raised.
    """

    async def _attempt(attempt: int) -> SlowEchoResult:
        return await call_slow_echo_once(
            sse_url,
            message,
            delay_seconds,
            attempt=attempt,
            connect_timeout=connect_timeout,
            sse_read_timeout=sse_read_timeout,
            client_call_timeout=client_call_timeout,
        )

    return await retry_on_read_timeout(_attempt, retry_policy=retry_policy)


async def call_heartbeat_tool_resilient(
    sse_url: str,
    message: str,
    delay_seconds: float,
    *,
    heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    tool_timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    sse_read_timeout: float = DEFAULT_SSE_READ_TIMEOUT,
    client_call_timeout: float | None = None,
    retry_policy: RetryPolicy | None = None,
) -> SlowEchoResult:
    """End-to-end entry point: server heartbeat + client retry/abort.

    This is the user-facing function the step-6 regression suite drives.
    A successful call proves the whole pipeline holds together: the
    heartbeat keeps the SSE stream alive while the tool sleeps, the
    server-side per-tool timeout still fires on genuinely-runaway work,
    and the client-side abort/retry still bounds the wait when the
    wire-level read budget elapses.
    """

    async def _attempt(attempt: int) -> SlowEchoResult:
        return await call_heartbeat_tool_once(
            sse_url,
            message,
            delay_seconds,
            attempt=attempt,
            heartbeat_interval=heartbeat_interval,
            tool_timeout=tool_timeout,
            connect_timeout=connect_timeout,
            sse_read_timeout=sse_read_timeout,
            client_call_timeout=client_call_timeout,
        )

    return await retry_on_read_timeout(_attempt, retry_policy=retry_policy)
