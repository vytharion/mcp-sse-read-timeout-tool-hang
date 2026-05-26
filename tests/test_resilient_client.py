"""Tests for the resilient client wrapper added in step 5."""

from __future__ import annotations

import asyncio
import time

import pytest

from mcp_slow_server.client import call_slow_echo
from mcp_slow_server.resilient_client import (
    DEFAULT_BACKOFF_MULTIPLIER,
    DEFAULT_INITIAL_BACKOFF_SECONDS,
    DEFAULT_MAX_ATTEMPTS,
    ClientReadTimeoutError,
    RetryPolicy,
    _is_read_timeout,
    call_slow_echo_once,
    call_slow_echo_resilient,
    retry_on_read_timeout,
)

HANG_OBSERVATION_BUDGET_SECONDS = 12.0


def test_default_constants_are_sane() -> None:
    assert DEFAULT_MAX_ATTEMPTS >= 1
    assert DEFAULT_INITIAL_BACKOFF_SECONDS >= 0
    assert DEFAULT_BACKOFF_MULTIPLIER >= 1.0


def test_client_read_timeout_error_carries_metadata() -> None:
    err = ClientReadTimeoutError(
        tool_name="slow_echo",
        sse_url="http://example/sse",
        attempt=2,
        timeout_seconds=0.5,
    )
    assert err.tool_name == "slow_echo"
    assert err.sse_url == "http://example/sse"
    assert err.attempt == 2
    assert err.timeout_seconds == 0.5
    assert "slow_echo" in str(err)
    assert "0.500" in str(err)
    assert "attempt 2" in str(err)


def test_retry_policy_defaults_are_within_bounds() -> None:
    policy = RetryPolicy()
    assert policy.max_attempts == DEFAULT_MAX_ATTEMPTS
    assert policy.initial_backoff_seconds == DEFAULT_INITIAL_BACKOFF_SECONDS
    assert policy.backoff_multiplier == DEFAULT_BACKOFF_MULTIPLIER


def test_retry_policy_rejects_zero_attempts() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)


def test_retry_policy_rejects_negative_initial_backoff() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(initial_backoff_seconds=-0.1)


def test_retry_policy_rejects_shrinking_backoff() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(backoff_multiplier=0.5)


def test_retry_policy_backoff_for_doubles_each_attempt() -> None:
    policy = RetryPolicy(
        max_attempts=4,
        initial_backoff_seconds=0.1,
        backoff_multiplier=2.0,
    )
    assert policy.backoff_for(1) == pytest.approx(0.1)
    assert policy.backoff_for(2) == pytest.approx(0.2)
    assert policy.backoff_for(3) == pytest.approx(0.4)


def test_retry_policy_backoff_for_rejects_zero_attempt() -> None:
    with pytest.raises(ValueError):
        RetryPolicy().backoff_for(0)


def test_is_read_timeout_recognises_asyncio_timeout() -> None:
    assert _is_read_timeout(asyncio.TimeoutError()) is True


def test_is_read_timeout_recognises_named_transport_exceptions() -> None:
    class ReadTimeout(Exception):
        pass

    class EndOfStream(Exception):
        pass

    class ClosedResourceError(Exception):
        pass

    assert _is_read_timeout(ReadTimeout("idle")) is True
    assert _is_read_timeout(EndOfStream()) is True
    assert _is_read_timeout(ClosedResourceError()) is True


def test_is_read_timeout_rejects_unrelated_exceptions() -> None:
    assert _is_read_timeout(ValueError("nope")) is False
    assert _is_read_timeout(RuntimeError("nope")) is False


def test_is_read_timeout_unwraps_exception_group() -> None:
    inner = asyncio.TimeoutError()
    group = ExceptionGroup("transport teardown", [inner])
    assert _is_read_timeout(group) is True


def test_is_read_timeout_unwraps_nested_exception_groups() -> None:
    inner = asyncio.TimeoutError()
    deep = ExceptionGroup(
        "outer",
        [ExceptionGroup("middle", [ExceptionGroup("inner", [inner])])],
    )
    assert _is_read_timeout(deep) is True


def test_is_read_timeout_rejects_exception_group_of_unrelated() -> None:
    group = ExceptionGroup("noise", [ValueError("a"), RuntimeError("b")])
    assert _is_read_timeout(group) is False


async def test_retry_on_read_timeout_returns_first_success() -> None:
    calls: list[int] = []

    async def _work(attempt: int) -> str:
        calls.append(attempt)
        return f"ok-{attempt}"

    result = await retry_on_read_timeout(_work, retry_policy=RetryPolicy())
    assert result == "ok-1"
    assert calls == [1]


async def test_retry_on_read_timeout_does_not_retry_other_exceptions() -> None:
    calls: list[int] = []

    async def _work(attempt: int) -> str:
        calls.append(attempt)
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        await retry_on_read_timeout(_work, retry_policy=RetryPolicy())
    assert calls == [1]


async def test_retry_on_read_timeout_retries_until_success() -> None:
    attempts: list[int] = []

    async def _work(attempt: int) -> str:
        attempts.append(attempt)
        if attempt < 3:
            raise ClientReadTimeoutError(
                tool_name="slow_echo",
                sse_url="http://stub/sse",
                attempt=attempt,
                timeout_seconds=0.05,
            )
        return "finally"

    policy = RetryPolicy(
        max_attempts=5,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
    )
    result = await retry_on_read_timeout(_work, retry_policy=policy)
    assert result == "finally"
    assert attempts == [1, 2, 3]


async def test_retry_on_read_timeout_raises_after_exhausting_attempts() -> None:
    attempts: list[int] = []

    async def _work(attempt: int) -> str:
        attempts.append(attempt)
        raise ClientReadTimeoutError(
            tool_name="slow_echo",
            sse_url="http://stub/sse",
            attempt=attempt,
            timeout_seconds=0.05,
        )

    policy = RetryPolicy(
        max_attempts=3,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
    )
    with pytest.raises(ClientReadTimeoutError) as exc_info:
        await retry_on_read_timeout(_work, retry_policy=policy)

    assert attempts == [1, 2, 3]
    assert exc_info.value.attempt == 3


async def test_retry_on_read_timeout_sleeps_between_attempts() -> None:
    attempts: list[int] = []

    async def _work(attempt: int) -> str:
        attempts.append(attempt)
        raise ClientReadTimeoutError(
            tool_name="slow_echo",
            sse_url="http://stub/sse",
            attempt=attempt,
            timeout_seconds=0.0,
        )

    policy = RetryPolicy(
        max_attempts=3,
        initial_backoff_seconds=0.05,
        backoff_multiplier=2.0,
    )
    start = time.perf_counter()
    with pytest.raises(ClientReadTimeoutError):
        await retry_on_read_timeout(_work, retry_policy=policy)
    elapsed = time.perf_counter() - start

    assert elapsed >= 0.05 + 0.1 - 0.02
    assert elapsed < 1.0


async def test_call_slow_echo_resilient_returns_result_on_happy_path(
    sse_server_url: str,
) -> None:
    result = await asyncio.wait_for(
        call_slow_echo_resilient(
            sse_server_url,
            message="resilient-hi",
            delay_seconds=0.1,
            sse_read_timeout=5.0,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    assert result.is_error is False
    assert "resilient-hi" in result.text


async def test_call_slow_echo_once_raises_named_timeout_when_budget_blown(
    sse_server_url: str,
) -> None:
    tool_delay = 3.0
    short_budget = 0.4

    start = time.perf_counter()
    with pytest.raises(ClientReadTimeoutError) as exc_info:
        await asyncio.wait_for(
            call_slow_echo_once(
                sse_server_url,
                message="aborted",
                delay_seconds=tool_delay,
                attempt=1,
                sse_read_timeout=short_budget,
                client_call_timeout=short_budget,
            ),
            timeout=HANG_OBSERVATION_BUDGET_SECONDS,
        )
    elapsed = time.perf_counter() - start

    assert exc_info.value.tool_name == "slow_echo"
    assert exc_info.value.sse_url == sse_server_url
    assert exc_info.value.attempt == 1
    assert exc_info.value.timeout_seconds == short_budget
    assert elapsed < tool_delay, (
        f"client should abort before tool finishes; elapsed={elapsed:.2f}s"
    )


async def test_call_slow_echo_resilient_exhausts_retries_on_persistent_timeout(
    sse_server_url: str,
) -> None:
    tool_delay = 3.0
    short_budget = 0.4
    policy = RetryPolicy(
        max_attempts=2,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
    )

    start = time.perf_counter()
    with pytest.raises(ClientReadTimeoutError) as exc_info:
        await asyncio.wait_for(
            call_slow_echo_resilient(
                sse_server_url,
                message="doomed",
                delay_seconds=tool_delay,
                sse_read_timeout=short_budget,
                client_call_timeout=short_budget,
                retry_policy=policy,
            ),
            timeout=HANG_OBSERVATION_BUDGET_SECONDS,
        )
    elapsed = time.perf_counter() - start

    assert exc_info.value.attempt == 2
    assert elapsed < tool_delay * 1.5, (
        f"all retries should abort fast; elapsed={elapsed:.2f}s"
    )


async def test_call_slow_echo_resilient_aborted_call_leaves_server_healthy(
    sse_server_url: str,
) -> None:
    """A doomed resilient call must not wedge the server for follow-ups."""
    tool_delay = 2.0
    short_budget = 0.4
    policy = RetryPolicy(
        max_attempts=2,
        initial_backoff_seconds=0.0,
        backoff_multiplier=1.0,
    )

    with pytest.raises(ClientReadTimeoutError):
        await asyncio.wait_for(
            call_slow_echo_resilient(
                sse_server_url,
                message="aborted",
                delay_seconds=tool_delay,
                sse_read_timeout=short_budget,
                client_call_timeout=short_budget,
                retry_policy=policy,
            ),
            timeout=HANG_OBSERVATION_BUDGET_SECONDS,
        )

    healthy = await asyncio.wait_for(
        call_slow_echo(
            sse_server_url,
            message="follow-up",
            delay_seconds=0.1,
            sse_read_timeout=5.0,
        ),
        timeout=HANG_OBSERVATION_BUDGET_SECONDS,
    )
    assert healthy.is_error is False
    assert "follow-up" in healthy.text
