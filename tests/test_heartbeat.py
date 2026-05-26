"""Tests for the heartbeat + per-tool timeout helper from step 4."""

from __future__ import annotations

import asyncio
import time

import pytest

from mcp_slow_server.heartbeat import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_TOOL_TIMEOUT_SECONDS,
    ToolTimeoutError,
    make_noop_emitter,
    run_with_heartbeat,
)
from mcp_slow_server.server import (
    SLOW_ECHO_HEARTBEAT_TOOL_NAME,
    slow_echo_with_heartbeat,
)


class _RecordingEmitter:
    """Async-callable that records every heartbeat call it receives."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    async def __call__(self, count: int) -> None:
        self.calls.append(count)


def test_tool_timeout_error_carries_metadata() -> None:
    err = ToolTimeoutError("my_tool", 1.5)
    assert err.tool_name == "my_tool"
    assert err.timeout_seconds == 1.5
    assert "my_tool" in str(err)
    assert "1.500" in str(err)


def test_default_constants_are_sane() -> None:
    assert DEFAULT_HEARTBEAT_INTERVAL_SECONDS > 0
    assert DEFAULT_TOOL_TIMEOUT_SECONDS > 0
    assert DEFAULT_HEARTBEAT_INTERVAL_SECONDS < DEFAULT_TOOL_TIMEOUT_SECONDS


async def test_run_with_heartbeat_returns_result_for_fast_work() -> None:
    emitter = _RecordingEmitter()

    async def _work() -> str:
        return "done"

    result = await run_with_heartbeat(
        _work(),
        emit=emitter,
        heartbeat_interval=0.5,
        tool_timeout=2.0,
        tool_name="fast",
    )

    assert result == "done"
    # Fast work should finish before the first heartbeat tick fires.
    assert emitter.calls == []


async def test_run_with_heartbeat_emits_on_a_cadence_during_long_work() -> None:
    emitter = _RecordingEmitter()
    interval = 0.1
    work_duration = 0.45

    async def _work() -> str:
        await asyncio.sleep(work_duration)
        return "slow-done"

    result = await run_with_heartbeat(
        _work(),
        emit=emitter,
        heartbeat_interval=interval,
        tool_timeout=2.0,
        tool_name="slow",
    )

    assert result == "slow-done"
    # ~4 ticks expected in 0.45s with a 0.1s cadence. Allow for scheduler
    # jitter on both sides — what we care about is that *several*
    # heartbeats fired and that the counter monotonically increased.
    assert len(emitter.calls) >= 3
    assert len(emitter.calls) <= 6
    assert emitter.calls == sorted(emitter.calls)
    assert emitter.calls[0] == 1


async def test_run_with_heartbeat_raises_tool_timeout_when_work_overruns() -> None:
    emitter = _RecordingEmitter()
    tool_timeout = 0.2

    async def _work() -> str:
        await asyncio.sleep(5.0)
        return "should-never-arrive"

    start = time.perf_counter()
    with pytest.raises(ToolTimeoutError) as exc_info:
        await run_with_heartbeat(
            _work(),
            emit=emitter,
            heartbeat_interval=0.05,
            tool_timeout=tool_timeout,
            tool_name="overrun",
        )
    elapsed = time.perf_counter() - start

    assert exc_info.value.tool_name == "overrun"
    assert exc_info.value.timeout_seconds == tool_timeout
    # The cancellation should land near the timeout budget, not after
    # the full 5-second sleep.
    assert elapsed < 1.5
    # Heartbeats should still have fired while the work was alive.
    assert len(emitter.calls) >= 1


async def test_run_with_heartbeat_cancels_inner_work_on_timeout() -> None:
    """The inner coroutine must observe a CancelledError on timeout."""
    cancel_observed = asyncio.Event()
    emitter = _RecordingEmitter()

    async def _work() -> str:
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cancel_observed.set()
            raise
        return "never"

    with pytest.raises(ToolTimeoutError):
        await run_with_heartbeat(
            _work(),
            emit=emitter,
            heartbeat_interval=0.05,
            tool_timeout=0.15,
            tool_name="cancel-me",
        )

    assert cancel_observed.is_set()


async def test_run_with_heartbeat_propagates_non_timeout_exception() -> None:
    emitter = _RecordingEmitter()

    class _Boom(RuntimeError):
        pass

    async def _work() -> str:
        raise _Boom("kaboom")

    with pytest.raises(_Boom):
        await run_with_heartbeat(
            _work(),
            emit=emitter,
            heartbeat_interval=0.5,
            tool_timeout=2.0,
            tool_name="explodes",
        )


async def test_run_with_heartbeat_stops_emitting_after_work_returns() -> None:
    """Once work completes, the heartbeat task must not keep emitting."""
    emitter = _RecordingEmitter()

    async def _work() -> str:
        await asyncio.sleep(0.15)
        return "ok"

    result = await run_with_heartbeat(
        _work(),
        emit=emitter,
        heartbeat_interval=0.05,
        tool_timeout=2.0,
        tool_name="stop-cleanly",
    )

    assert result == "ok"
    settled_count = len(emitter.calls)
    # Give the event loop a chance to leak heartbeats if cleanup is buggy.
    await asyncio.sleep(0.2)
    assert len(emitter.calls) == settled_count


async def test_run_with_heartbeat_rejects_non_positive_interval() -> None:
    emitter = _RecordingEmitter()

    async def _work() -> str:
        return "x"

    coro = _work()
    try:
        with pytest.raises(ValueError):
            await run_with_heartbeat(
                coro,
                emit=emitter,
                heartbeat_interval=0.0,
                tool_timeout=1.0,
            )
    finally:
        coro.close()


async def test_run_with_heartbeat_rejects_non_positive_timeout() -> None:
    emitter = _RecordingEmitter()

    async def _work() -> str:
        return "x"

    coro = _work()
    try:
        with pytest.raises(ValueError):
            await run_with_heartbeat(
                coro,
                emit=emitter,
                heartbeat_interval=0.1,
                tool_timeout=-1.0,
            )
    finally:
        coro.close()


async def test_run_with_heartbeat_survives_failing_emit() -> None:
    """An exception inside ``emit`` must not mask the work result."""

    async def _bad_emit(count: int) -> None:
        raise RuntimeError(f"emit-{count}-broke")

    async def _work() -> str:
        await asyncio.sleep(0.2)
        return "still-works"

    result = await run_with_heartbeat(
        _work(),
        emit=_bad_emit,
        heartbeat_interval=0.05,
        tool_timeout=2.0,
        tool_name="emit-failure",
    )

    assert result == "still-works"


async def test_make_noop_emitter_is_callable_and_returns_none() -> None:
    emit = make_noop_emitter()
    # Should accept positional ints without error and return None.
    assert await emit(1) is None
    assert await emit(42) is None


async def test_slow_echo_with_heartbeat_runs_without_ctx() -> None:
    """``ctx=None`` must fall back to the no-op emitter, not crash."""
    result = await slow_echo_with_heartbeat(
        "no-ctx",
        delay_seconds=0.05,
        heartbeat_interval=0.5,
        tool_timeout=1.0,
        ctx=None,
    )
    assert result == "no-ctx"


async def test_slow_echo_with_heartbeat_pushes_progress_when_ctx_provided() -> None:
    """A duck-typed ``Context`` surrogate must receive ``report_progress`` calls."""

    calls: list[tuple[float, float | None]] = []

    class _RecordingCtx:
        async def report_progress(
            self,
            progress: float,
            total: float | None = None,
        ) -> None:
            calls.append((progress, total))

    result = await slow_echo_with_heartbeat(
        "wired",
        delay_seconds=0.2,
        heartbeat_interval=0.05,
        tool_timeout=2.0,
        ctx=_RecordingCtx(),  # type: ignore[arg-type]
    )
    assert result == "wired"
    # 0.2s of work at a 0.05s cadence → ~3-4 ticks. Lower bound 2 keeps
    # the test resilient to scheduler jitter without being toothless.
    assert len(calls) >= 2
    progress_sequence = [int(progress) for progress, _ in calls]
    totals = {total for _, total in calls}
    assert progress_sequence == list(range(1, len(progress_sequence) + 1))
    assert totals == {0.2}
