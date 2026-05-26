"""Shared pytest fixtures for the MCP slow-server test suite.

Tests in :mod:`tests.test_client` need a real HTTP server because the
read-timeout hang lives in the SSE transport layer — exercising the tool
in-process via ``server.call_tool`` would skip the very code path we
want to study. We therefore boot the FastMCP SSE app inside a uvicorn
``Server`` running on a background thread, with its own event loop, and
expose the resulting ``http://127.0.0.1:<port>/sse`` URL to tests.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator

import pytest
import uvicorn

from mcp_slow_server.server import build_server

_STARTUP_POLL_INTERVAL = 0.05
_STARTUP_TIMEOUT_SECONDS = 5.0
_SHUTDOWN_TIMEOUT_SECONDS = 5.0


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _ThreadedUvicorn:
    """Run a uvicorn ``Server`` on a daemon thread with its own loop."""

    def __init__(self, app, host: str, port: int) -> None:
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level="error",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        self._wait_until_started()

    def _wait_until_started(self) -> None:
        deadline = time.monotonic() + _STARTUP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if self._server.started:
                return
            time.sleep(_STARTUP_POLL_INTERVAL)
        raise RuntimeError("uvicorn server failed to start in time")

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)


@pytest.fixture
def sse_server_url() -> Iterator[str]:
    """Yield the SSE endpoint URL for a freshly-booted slow MCP server."""
    host = "127.0.0.1"
    port = _pick_free_port()
    server = build_server()
    server.settings.host = host
    server.settings.port = port

    runner = _ThreadedUvicorn(server.sse_app(), host, port)
    runner.start()
    try:
        yield f"http://{host}:{port}/sse"
    finally:
        runner.stop()
