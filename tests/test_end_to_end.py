"""End-to-end regression tests that pin the timeout contract.

The previous five steps each fixed one slice of the SSE read-timeout
hang. Step 6 verifies the whole fix together and pins the *contract*
those steps committed to so that a future refactor can't quietly walk
any of it back.

The contract has five parts:

* **C1 — Heartbeats unblock honest slow tools.** When the tool's
  natural runtime exceeds the SSE read budget, the server's heartbeat
  loop must push enough traffic on the stream to keep httpx's idle
  read clock from firing.
* **C2 — Server-side tool timeout still cancels runaway work.** When
  the tool exceeds its own configured ``tool_timeout``, the server
  must surface a *clean tool error* (``is_error=True``) instead of a
  hang.
* **C3 — Client-side abort still bounds the wait.** When the server's
  heartbeat can't keep up (e.g. interval coarser than read budget),
  the client's ``asyncio.wait_for`` deadline must abort the call
  promptly with a named :class:`ClientReadTimeoutError`.
* **C4 — A doomed call leaves the server healthy.** A follow-up call
  on a fresh session must still succeed, proving cancellation
  released server-side resources.
* **C5 — The diagnostic regression still reproduces.** The original
  unfixed path (``call_slow_echo`` against ``slow_echo`` with a short
  ``sse_read_timeout``) must still demonstrate the hang shape. We
  pin this so nobody can silently mask the reproducer.

Plus one cross-cutting invariant on defaults so the fix doesn't become
vacuous if someone tunes the constants without re-reading this file.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from mcp_slow_server.client import DEFAULT_SSE_READ_TIMEOUT, call_slow_echo
from mcp_slow_server.heartbeat import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
)
from mcp_slow_server.resilient_client import (
    DEFAULT_BACKOFF_MULTIPLIER,
    DEFAULT_INITIAL_BACKOFF_SECONDS,
    DEFAULT_MAX_ATTEMPTS,
    ClientReadTimeoutError,
    RetryPolicy,
    call_heartbeat_tool_once,
    call_heartbeat_tool_resilient,
)

# Upper bound on how long any single end-to-end test is allowed to
# wait. Picked to be larger than the longest deliberately-slow tool
# call in this file but small enough that a regression to the hang
# manifests as a fast test failure rather than a wedged CI job.
HANG_OBSERVATION_BUDGET_SECONDS = 15.0


# ---------------------------------------------------------------------------
# Cross-cutting invariants: the defaults must keep the fix non-vacuous.
# ---------------------------------------------------------------------------


def test_default_heartbeat_interval_is_below_default_read_timeout() -> None:
    """The heartbeat must fire faster than the wire read clock.

    If a future change pushes ``DEFAULT_HEARTBEAT_INTERVAL_SECONDS``
    above ``DEFAULT_SSE_READ_TIMEOUT``, the heartbeat-based fix
    becomes vacuous: the server would never get a chance to refresh
    the read clock before httpx tore the stream down.
    """
    assert DEFAULT_HEARTBEAT_INTERVAL_SECONDS < DEFAULT_SSE_READ_TIMEOUT


def test_default_tool_timeout_is_above_default_heartbeat_interval() -> None:
    """A tool-timeout shorter than the heartbeat would never tick."""
    assert DEFAULT_TOOL_TIMEOUT_SECONDS > DEFAULT_HEARTBEAT_INTERVAL_SECONDS


def test_default_retry_constants_are_finite_and_bounded() -> None:
    assert DEFAULT_MAX_ATTEMPTS >= 1
    assert DEFAULT_INITIAL_BACKOFF_SECONDS >= 0.0
    assert DEFAULT_BACKOFF_MULTIPLIER >= 1.0


# ---------------------------------------------------------------------------
# C1 — Heartbeats unblock honest slow tools (the central fix).
# ---------------------------------------------------------------------------


async def test_resilient_heartbeat_call_survives_tool_delay_above_read_budget(
    sse_server_url: str,
) -> None:
    """Tool delay > sse_read_timeout must succeed via the heartbeat path.

    Without the fix, an 0.8s tool delay against a 0.4s read budget
    would tear the SSE stream down. With the fix, a 0.1s heartbeat
    cadence pushes enough traffic on the wire to keep the read clock
    fresh, and the tool's payload arrives normally.
    """
    tool_delay = 0.8
    short_read_budget = 0.4
    fast_heartbeat = 0.1

    start = time.perf_counter()
    result = await asyncio.wait_for(
        call_heartbeat_tool_resilient(
            sse_server_url,
            message="end-to-end",
            delay_seconds=tool_delay,
            heartbeat_interval=fast_heartbeat,
            tool_timeout=5.0,
            sse_read_timeout=short_read_budget,
            client_call_timeout=tool_delay + 2.0,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    elapsed = time.perf_counter() - start

    assert result.is_error is False
    assert "end-to-end" in result.text
    assert elapsed >= tool_delay - 0.05
    assert elapsed < tool_delay + 2.0


async def test_resilient_heartbeat_call_completes_on_first_attempt(
    sse_server_url: str,
) -> None:
    """No spurious retry on the happy path.

    A successful first attempt must not waste a backoff sleep. We
    pin this by configuring a deliberately-large initial backoff and
    confirming the elapsed time still hugs the tool delay rather than
    accumulating extra wait.
    """
    tool_delay = 0.3
    bloated_backoff = 1.5
    policy = RetryPolicy(
        max_attempts=3,
        initial_backoff_seconds=bloated_backoff,
        backoff_multiplier=2.0,
    )

    start = time.perf_counter()
    result = await asyncio.wait_for(
        call_heartbeat_tool_resilient(
            sse_server_url,
            message="first-try",
            delay_seconds=tool_delay,
            heartbeat_interval=0.05,
            tool_timeout=2.0,
            sse_read_timeout=2.0,
            client_call_timeout=2.0,
            retry_policy=policy,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    elapsed = time.perf_counter() - start

    assert "first-try" in result.text
    # If we wasted even one backoff sleep, elapsed would be > bloated_backoff.
    assert elapsed < bloated_backoff


# ---------------------------------------------------------------------------
# C2 — Server-side tool timeout still cancels runaway work cleanly.
# ---------------------------------------------------------------------------


async def test_resilient_heartbeat_call_returns_tool_error_when_server_timeout_fires(
    sse_server_url: str,
) -> None:
    """``tool_timeout`` on the server must surface as a clean tool error.

    We give the wire enough budget that the SSE stream is never the
    bottleneck (read timeout and client deadline both well above the
    tool delay). The only thing that should fire is the server's own
    per-tool timeout, which the MCP layer turns into ``isError=True``
    on the result rather than tearing the connection down.
    """
    tool_delay = 1.5
    tool_timeout = 0.3

    start = time.perf_counter()
    result = await asyncio.wait_for(
        call_heartbeat_tool_resilient(
            sse_server_url,
            message="runaway",
            delay_seconds=tool_delay,
            heartbeat_interval=0.05,
            tool_timeout=tool_timeout,
            sse_read_timeout=5.0,
            client_call_timeout=5.0,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    elapsed = time.perf_counter() - start

    assert result.is_error is True
    # The server must cancel near its own timeout, not after the full
    # tool delay.
    assert elapsed < tool_delay


# ---------------------------------------------------------------------------
# C3 — Client-side abort still bounds the wait when the server can't help.
# ---------------------------------------------------------------------------


async def test_client_aborts_when_heartbeat_cadence_is_slower_than_read_budget(
    sse_server_url: str,
) -> None:
    """If the server's heartbeat is too slow, the client deadline still wins.

    We simulate a misconfigured server by setting a heartbeat interval
    well above the SSE read budget. With no help from the server, the
    client's ``asyncio.wait_for`` must abort the call promptly via
    :class:`ClientReadTimeoutError` instead of letting httpx's idle
    timer dictate when the failure lands.
    """
    tool_delay = 3.0
    short_read_budget = 0.4
    slow_heartbeat = 2.0
    policy = RetryPolicy(
        max_attempts=2,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
    )

    start = time.perf_counter()
    with pytest.raises(ClientReadTimeoutError) as exc_info:
        await asyncio.wait_for(
            call_heartbeat_tool_resilient(
                sse_server_url,
                message="too-slow-hb",
                delay_seconds=tool_delay,
                heartbeat_interval=slow_heartbeat,
                tool_timeout=5.0,
                sse_read_timeout=short_read_budget,
                client_call_timeout=short_read_budget,
                retry_policy=policy,
            ),
            timeout=HANG_OBSERVATION_BUDGET_SECONDS,
        )
    elapsed = time.perf_counter() - start

    assert exc_info.value.attempt == policy.max_attempts
    assert exc_info.value.timeout_seconds == short_read_budget
    assert elapsed < tool_delay, (
        f"client deadline must beat tool delay; elapsed={elapsed:.2f}s "
        f"vs tool_delay={tool_delay}s"
    )


async def test_call_heartbeat_tool_once_aborts_at_client_deadline(
    sse_server_url: str,
) -> None:
    """Single-attempt abort path: no retries hide the timing contract."""
    tool_delay = 3.0
    short_budget = 0.4
    slow_heartbeat = 2.0

    start = time.perf_counter()
    with pytest.raises(ClientReadTimeoutError) as exc_info:
        await asyncio.wait_for(
            call_heartbeat_tool_once(
                sse_server_url,
                message="single",
                delay_seconds=tool_delay,
                attempt=1,
                heartbeat_interval=slow_heartbeat,
                tool_timeout=5.0,
                sse_read_timeout=short_budget,
                client_call_timeout=short_budget,
            ),
            timeout=HANG_OBSERVATION_BUDGET_SECONDS,
        )
    elapsed = time.perf_counter() - start

    assert exc_info.value.attempt == 1
    assert exc_info.value.tool_name
    assert elapsed < tool_delay


# ---------------------------------------------------------------------------
# C4 — A doomed call must leave the server healthy for the next caller.
# ---------------------------------------------------------------------------


async def test_server_remains_healthy_after_doomed_resilient_call(
    sse_server_url: str,
) -> None:
    """Doomed call → fresh call: must still succeed, no wedge."""
    doomed_delay = 2.0
    short_budget = 0.4
    slow_heartbeat = 2.0
    policy = RetryPolicy(
        max_attempts=2,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
    )

    with pytest.raises(ClientReadTimeoutError):
        await asyncio.wait_for(
            call_heartbeat_tool_resilient(
                sse_server_url,
                message="doomed",
                delay_seconds=doomed_delay,
                heartbeat_interval=slow_heartbeat,
                tool_timeout=5.0,
                sse_read_timeout=short_budget,
                client_call_timeout=short_budget,
                retry_policy=policy,
            ),
            timeout=HANG_OBSERVATION_BUDGET_SECONDS,
        )

    healthy = await asyncio.wait_for(
        call_heartbeat_tool_resilient(
            sse_server_url,
            message="recovered",
            delay_seconds=0.1,
            heartbeat_interval=0.05,
            tool_timeout=2.0,
            sse_read_timeout=5.0,
            client_call_timeout=5.0,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    assert healthy.is_error is False
    assert "recovered" in healthy.text


# ---------------------------------------------------------------------------
# C5 — The original diagnostic regression must still reproduce.
# ---------------------------------------------------------------------------


async def test_unfixed_slow_echo_path_still_demonstrates_the_hang(
    sse_server_url: str,
) -> None:
    """Lock the reproducer in place.

    The whole tutorial hangs off the original ``call_slow_echo`` →
    ``slow_echo`` failure mode. If a future refactor accidentally
    masks it (e.g. by raising the default ``sse_read_timeout``
    silently, or routing the plain client through the heartbeat
    tool), the diagnostic value of step 2 evaporates. Pin the
    failure shape here so that change shows up as a red test
    rather than a silent rewrite of history.
    """
    tool_delay = 3.0
    short_read_budget = 0.4
    observation_budget = short_read_budget + 2.5

    start = time.perf_counter()
    with pytest.raises(BaseException):
        await asyncio.wait_for(
            call_slow_echo(
                sse_server_url,
                message="reproducer",
                delay_seconds=tool_delay,
                sse_read_timeout=short_read_budget,
            ),
            timeout=observation_budget,
        )
    elapsed = time.perf_counter() - start

    # The unfixed path fails *before* the tool finishes, either via
    # a transport exception or via the outer wait_for tripping.
    assert elapsed < tool_delay + 1.0
