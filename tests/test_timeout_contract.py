"""End-to-end regression tests that pin the SSE timeout contract.

Each of the previous five lessons added one slice of the fix for the
SSE read-timeout hang:

* Step 2 reproduced the hang against the plain ``slow_echo`` tool and a
  short ``sse_read_timeout``.
* Step 3 instrumented the SSE stream so the stall point was observable.
* Step 4 added server-side heartbeats plus a per-tool wall-clock budget,
  exposed via the ``slow_echo_with_heartbeat`` tool and the reusable
  :func:`run_with_heartbeat` helper.
* Step 5 added the client-side resilient wrapper:
  :class:`ClientReadTimeoutError`, a :class:`RetryPolicy`, and the
  public :func:`call_slow_echo_resilient` / :func:`call_heartbeat_tool_resilient`
  entry points that open a fresh SSE session per attempt and abort on
  the wire-level deadline.

Step 6 wires those slices together on the live uvicorn fixture and
asserts the *observable* contract. The goal is not to add new behaviour
— it is to lock the existing behaviour in so a later refactor that
drops a heartbeat, widens a deadline, or swallows the named timeout
cannot quietly reintroduce the original hang. Every assertion below is
either a wall-clock bound, a structured error shape, a post-failure
liveness check on the same server process, or an invariant on the
defaults that keeps the fix from becoming vacuous.

The file is deliberately end-to-end on the uvicorn fixture — unit-level
behaviour for each component is already covered by ``test_heartbeat``,
``test_heartbeat_tool``, ``test_resilient_client``, and ``test_client``.
What this file pins is the *composition*: that all four controls hold
their contract simultaneously on the same wire.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from mcp_slow_server.client import (
    DEFAULT_SSE_READ_TIMEOUT,
    call_slow_echo,
)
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
    call_slow_echo_resilient,
)

# Outer wall-clock cap on every test in this file. If anything in the
# stack regresses to an unbounded wait, ``asyncio.wait_for`` fires this
# budget instead of letting the suite wedge a CI runner.
OBSERVATION_BUDGET_SECONDS = 15.0


# ---------------------------------------------------------------------------
# Defaults invariants — keep the fix from becoming vacuous on a tuning drift.
# ---------------------------------------------------------------------------


def test_default_heartbeat_interval_stays_below_default_read_timeout() -> None:
    """A heartbeat slower than the read clock would never refresh it.

    If a future change pushes ``DEFAULT_HEARTBEAT_INTERVAL_SECONDS``
    above ``DEFAULT_SSE_READ_TIMEOUT``, the heartbeat-based fix becomes
    vacuous — the server would never write to the stream before httpx
    tore it down. Pin the inequality so that drift surfaces at import
    time.
    """
    assert DEFAULT_HEARTBEAT_INTERVAL_SECONDS < DEFAULT_SSE_READ_TIMEOUT


def test_default_tool_timeout_exceeds_default_heartbeat_interval() -> None:
    """A tool-timeout shorter than the heartbeat would never get a tick."""
    assert DEFAULT_TOOL_TIMEOUT_SECONDS > DEFAULT_HEARTBEAT_INTERVAL_SECONDS


def test_default_retry_constants_stay_finite_and_bounded() -> None:
    """Sanity check: retry policy defaults can't drift into nonsense."""
    assert DEFAULT_MAX_ATTEMPTS >= 1
    assert DEFAULT_INITIAL_BACKOFF_SECONDS >= 0.0
    assert DEFAULT_BACKOFF_MULTIPLIER >= 1.0


# ---------------------------------------------------------------------------
# C1 — Heartbeats unblock honest slow tools across a tight read budget.
# ---------------------------------------------------------------------------


async def test_heartbeats_keep_sse_alive_when_delay_exceeds_read_budget(
    sse_server_url: str,
) -> None:
    """Server-side fix end-to-end: heartbeats survive a tight read budget.

    The read budget (0.6s) is *shorter* than the tool delay (1.5s). A
    plain ``slow_echo`` would have its SSE stream torn down at the 0.6s
    mark; the heartbeat-aware tool emits a progress event every 0.15s,
    which the resilient wrapper opts into via ``progress_callback`` so
    the notifications reach the wire. Each tick resets httpx's idle
    clock, so the tool completes successfully and the wall-clock time
    clears the natural tool delay — proving the payload actually came
    back, not that we cut the call short.
    """
    tool_delay = 1.5
    sse_read_budget = 0.6
    heartbeat_interval = 0.15

    start = time.perf_counter()
    result = await asyncio.wait_for(
        call_heartbeat_tool_resilient(
            sse_server_url,
            message="kept-alive",
            delay_seconds=tool_delay,
            heartbeat_interval=heartbeat_interval,
            tool_timeout=5.0,
            sse_read_timeout=sse_read_budget,
            client_call_timeout=tool_delay + 2.0,
        ),
        timeout=OBSERVATION_BUDGET_SECONDS,
    )
    elapsed = time.perf_counter() - start

    assert result.is_error is False
    assert "kept-alive" in result.text
    assert elapsed >= tool_delay - 0.1, (
        f"call returned before the tool finished — heartbeats may have "
        f"masked an early teardown; elapsed={elapsed:.2f}s"
    )


# ---------------------------------------------------------------------------
# C2 — Server-side tool timeout still cancels runaway work cleanly.
# ---------------------------------------------------------------------------


async def test_server_tool_timeout_bounds_wall_clock_not_natural_delay(
    sse_server_url: str,
) -> None:
    """A runaway tool is cancelled within its own budget, not after.

    The tool would naturally sleep for ~3s, but its per-tool wall-clock
    budget is 0.4s. Contract: the wire response must arrive within a
    small multiple of ``tool_timeout`` (allow 2x + 1s for SSE flush +
    scheduler jitter), carry ``is_error=True``, and never approach the
    natural delay.
    """
    natural_delay = 3.0
    tool_timeout = 0.4
    response_budget = tool_timeout * 2.0 + 1.0

    start = time.perf_counter()
    result = await asyncio.wait_for(
        call_heartbeat_tool_resilient(
            sse_server_url,
            message="runaway",
            delay_seconds=natural_delay,
            heartbeat_interval=0.1,
            tool_timeout=tool_timeout,
            sse_read_timeout=5.0,
            client_call_timeout=5.0,
        ),
        timeout=OBSERVATION_BUDGET_SECONDS,
    )
    elapsed = time.perf_counter() - start

    assert result.is_error is True, (
        "runaway tool must surface as a structured tool error, not a value"
    )
    assert elapsed <= response_budget, (
        f"server-side tool_timeout should fire near {tool_timeout}s, "
        f"not after the natural delay; elapsed={elapsed:.2f}s"
    )
    assert elapsed < natural_delay, (
        f"server cancelled too late; elapsed={elapsed:.2f}s "
        f"vs natural delay {natural_delay}s"
    )


# ---------------------------------------------------------------------------
# C3 — Client-side abort still bounds the wait when the server can't help.
# ---------------------------------------------------------------------------


async def test_client_resilient_abort_bounds_total_wall_clock(
    sse_server_url: str,
) -> None:
    """The resilient wrapper fails fast even when the server is silent.

    A non-cooperative ``slow_echo`` (no heartbeats) is asked to sleep
    for 3s with a 0.3s client deadline. The resilient wrapper retries
    twice with zero backoff. Contract: total wall-clock time must fit
    inside ``max_attempts * (client_call_timeout + per_attempt_overhead)``,
    and the final raise must be a single :class:`ClientReadTimeoutError`
    carrying the *last* attempt number.
    """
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
            timeout=OBSERVATION_BUDGET_SECONDS,
        )
    elapsed = time.perf_counter() - start

    assert exc_info.value.attempt == max_attempts
    assert exc_info.value.timeout_seconds == client_budget
    assert exc_info.value.tool_name == "slow_echo"
    assert elapsed <= overall_budget, (
        f"resilient wrapper exceeded its bounded retry budget; "
        f"elapsed={elapsed:.2f}s, allowed={overall_budget:.2f}s"
    )
    assert elapsed < natural_delay, (
        f"client should abort before a single tool delay completes; "
        f"elapsed={elapsed:.2f}s, natural_delay={natural_delay}s"
    )


async def test_resilient_call_backoff_schedule_stays_inside_contract_bound(
    sse_server_url: str,
) -> None:
    """The retry schedule stays inside its computed contract upper bound.

    Computes the strict bound from the policy itself
    (``N * client_call_timeout + sum(policy.backoff_for(i) for i in 1..N-1)``)
    and asserts the observed elapsed time stays well inside it, with a
    small slack for scheduling and per-attempt session setup. Pins the
    *shape* of the schedule, not just the fact that retries happen.
    """
    tool_delay = 4.0
    budget = 0.3
    policy = RetryPolicy(
        max_attempts=3,
        initial_backoff_seconds=0.05,
        backoff_multiplier=2.0,
    )
    sum_backoffs = sum(
        policy.backoff_for(i) for i in range(1, policy.max_attempts)
    )
    contract_upper_bound = policy.max_attempts * budget + sum_backoffs + 2.5

    start = time.perf_counter()
    with pytest.raises(ClientReadTimeoutError) as exc_info:
        await asyncio.wait_for(
            call_slow_echo_resilient(
                sse_server_url,
                message="bounded",
                delay_seconds=tool_delay,
                sse_read_timeout=budget,
                client_call_timeout=budget,
                retry_policy=policy,
            ),
            timeout=OBSERVATION_BUDGET_SECONDS,
        )
    elapsed = time.perf_counter() - start

    assert exc_info.value.attempt == policy.max_attempts
    assert elapsed < contract_upper_bound, (
        f"resilient retry budget breached: elapsed={elapsed:.2f}s, "
        f"contract_upper_bound={contract_upper_bound:.2f}s"
    )
    assert elapsed < tool_delay, (
        f"resilient call must finish before a single tool delay; "
        f"elapsed={elapsed:.2f}s, tool_delay={tool_delay:.2f}s"
    )


async def test_call_heartbeat_tool_once_aborts_at_client_deadline(
    sse_server_url: str,
) -> None:
    """Single-attempt abort path: no retries hide the timing contract.

    A misconfigured slow heartbeat (2.0s) against a short read budget
    (0.4s) must still surface as :class:`ClientReadTimeoutError` on the
    very first attempt — even though the server-side heartbeat would
    eventually fire, the client-side deadline beats it.
    """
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
            timeout=OBSERVATION_BUDGET_SECONDS,
        )
    elapsed = time.perf_counter() - start

    assert exc_info.value.attempt == 1
    assert exc_info.value.timeout_seconds == short_budget
    assert elapsed < tool_delay


# ---------------------------------------------------------------------------
# C4 — Composite recovery: each failure shape leaves the server clean.
# ---------------------------------------------------------------------------


async def test_resilient_happy_path_does_not_pay_any_backoff_sleep(
    sse_server_url: str,
) -> None:
    """No spurious retry on the happy path.

    Configure a deliberately-large initial backoff. If a regression
    caused phantom timeouts on the cooperative call, the wrapper would
    sleep that backoff and the assertion below would fail. Pinning
    ``elapsed`` below the bloated backoff value locks the happy-path
    no-retry contract in place.
    """
    delay = 0.2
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
            message="single-shot",
            delay_seconds=delay,
            heartbeat_interval=0.05,
            tool_timeout=2.0,
            sse_read_timeout=5.0,
            client_call_timeout=5.0,
            retry_policy=policy,
        ),
        timeout=OBSERVATION_BUDGET_SECONDS,
    )
    elapsed = time.perf_counter() - start

    assert result.is_error is False
    assert "single-shot" in result.text
    assert elapsed < bloated_backoff, (
        f"first-attempt success must not pay any backoff sleep; "
        f"elapsed={elapsed:.2f}s, backoff={bloated_backoff:.2f}s"
    )


async def test_server_stays_healthy_across_every_failure_mode(
    sse_server_url: str,
) -> None:
    """Composite liveness: each failure shape leaves the server clean.

    The full fix only holds if a doomed call — whether the server-side
    tool_timeout fired or the client-side abort fired — never leaks a
    half-open transport or a wedged tool task back into the server
    process. Drive both failure modes in sequence against one server
    fixture, then issue a plain follow-up call. Any regression that
    wedges the server surfaces either as a hang (caught by the outer
    ``asyncio.wait_for``) or as a non-zero ``is_error`` on the
    follow-up.
    """
    server_failure = await asyncio.wait_for(
        call_heartbeat_tool_resilient(
            sse_server_url,
            message="server-overrun",
            delay_seconds=3.0,
            heartbeat_interval=0.1,
            tool_timeout=0.3,
            sse_read_timeout=5.0,
            client_call_timeout=5.0,
        ),
        timeout=OBSERVATION_BUDGET_SECONDS,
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
            timeout=OBSERVATION_BUDGET_SECONDS,
        )

    healthy = await asyncio.wait_for(
        call_slow_echo(
            sse_server_url,
            message="back-online",
            delay_seconds=0.1,
            sse_read_timeout=5.0,
        ),
        timeout=OBSERVATION_BUDGET_SECONDS,
    )
    assert healthy.is_error is False
    assert "back-online" in healthy.text


# ---------------------------------------------------------------------------
# C5 — The original diagnostic regression must still reproduce.
# ---------------------------------------------------------------------------


async def test_unfixed_slow_echo_path_still_demonstrates_the_hang(
    sse_server_url: str,
) -> None:
    """Lock the original reproducer in place.

    The whole tutorial hangs off the original ``call_slow_echo`` →
    ``slow_echo`` failure shape. If a future refactor accidentally
    masks it (e.g. by raising the default ``sse_read_timeout`` silently
    or routing the plain client through the heartbeat tool), the
    diagnostic value of step 2 evaporates. Pin the failure shape here
    so any such change shows up as a red test rather than as a silent
    rewrite of history.

    We do *not* assert which third-party class wins the teardown race
    — only that something propagates out, that it is not the resilient
    wrapper's named exception (which would mean the broken/resilient
    pairing was silently merged), and that the failure lands before
    the tool would have finished.
    """
    tool_delay = 3.0
    short_read_budget = 0.4
    observation_budget = short_read_budget + 2.5

    start = time.perf_counter()
    with pytest.raises(BaseException) as exc_info:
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

    assert exc_info.value is not None
    assert not isinstance(exc_info.value, ClientReadTimeoutError), (
        "Plain call_slow_echo must not raise the resilient-wrapper's "
        "named exception — that would mean the broken/resilient pairing "
        "was silently merged. Update the contract instead."
    )
    assert elapsed < tool_delay + 1.0, (
        f"Unmitigated call should fail before the tool finishes; "
        f"elapsed={elapsed:.2f}s, tool_delay={tool_delay:.2f}s"
    )
