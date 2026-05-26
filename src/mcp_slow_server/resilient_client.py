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

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_INITIAL_BACKOFF_SECONDS = 0.2
DEFAULT_BACKOFF_MULTIPLIER = 2.0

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
    """One attempt to call ``slow_echo`` with prompt abort-on-timeout.

    The ``call_tool`` await is wrapped in :func:`asyncio.wait_for` with
    ``client_call_timeout`` (defaults to ``sse_read_timeout``) as a hard
    upper bound. When that fires, the wrapping ``sse_client`` and
    ``ClientSession`` context managers tear down on the exception path,
    closing the SSE stream — that close is what the server observes as
    a client disconnect, which in turn cancels the underlying tool.
    """
    deadline = (
        client_call_timeout
        if client_call_timeout is not None
        else sse_read_timeout
    )
    try:
        async with sse_client(
            sse_url,
            timeout=connect_timeout,
            sse_read_timeout=sse_read_timeout,
        ) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                call_result = await asyncio.wait_for(
                    session.call_tool(
                        "slow_echo",
                        {"message": message, "delay_seconds": delay_seconds},
                    ),
                    timeout=deadline,
                )
                return SlowEchoResult(
                    text=_extract_text(call_result.content),
                    is_error=bool(call_result.isError),
                )
    except BaseException as exc:
        if _is_read_timeout(exc):
            raise ClientReadTimeoutError(
                tool_name="slow_echo",
                sse_url=sse_url,
                attempt=attempt,
                timeout_seconds=deadline,
            ) from exc
        raise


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
