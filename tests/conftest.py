"""Shared pytest fixtures: a REAL mock backend server on 127.0.0.1.

WHY A REAL SERVER (instead of FastAPI's in-process TestClient)?
---------------------------------------------------------------
The Phase 1 client must behave correctly against actual HTTP: chunked
transfer encoding, SSE flushing per event, connection reuse, status-code
handling before the body arrives, and per-read timeouts. An in-process
TestClient bypasses exactly those paths (it calls the ASGI app directly),
so the client integration tests in tests/test_client.py spin up a real
uvicorn server in a background thread and talk to it over TCP.

HOW IT WORKS
------------
- uvicorn.Config(port=0) asks the OS for a free ephemeral port, so parallel
  test runs can never collide on a fixed port.
- uvicorn.Server.run() creates its own asyncio event loop, which is why the
  server lives in a dedicated thread (the test process may already have one).
- `server.servers[0].sockets[0].getsockname()[1]` reads back the port the OS
  actually assigned, so tests can point the client at the right URL.
- Shutdown is cooperative: `server.should_exit = True` lets uvicorn finish
  in-flight work and exit cleanly; join(timeout=5) guards against hangs.
"""

from __future__ import annotations

import threading
import time

import pytest
import uvicorn

from backend.mock_backend.app import create_app


class MockServer:
    """Runs one mock backend instance in a background thread."""

    def __init__(self, **app_kwargs) -> None:
        # Each server gets its own app instance, so MOCK_* knobs passed here
        # (error rates, fail-first-N, ...) cannot leak between tests.
        self.app = create_app(**app_kwargs)
        config = uvicorn.Config(self.app, host="127.0.0.1", port=0, log_level="error")
        self.server = uvicorn.Server(config)
        # daemon=True: if a test crashes hard, pytest can still exit without
        # waiting on this thread.
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.base_url: str | None = None

    def start(self) -> str:
        self.thread.start()
        # Poll until uvicorn finished binding; bound the wait so a broken
        # environment fails fast with a clear message instead of hanging.
        deadline = time.monotonic() + 10
        while not self.server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        if not self.server.started:
            raise RuntimeError("mock backend did not start within 10s")
        # Read the ephemeral port the OS chose (we asked for host 127.0.0.1,
        # port 0 = "pick a free one").
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        return self.base_url

    def stop(self) -> None:
        # Cooperative shutdown: uvicorn stops accepting and drains, then the
        # thread exits. join(timeout=5) so a wedged server cannot hang tests.
        self.server.should_exit = True
        self.thread.join(timeout=5)


@pytest.fixture
def spin_mock():
    """Factory fixture: spin_mock(**app_kwargs) -> base_url.

    A factory (rather than one fixed server) because many tests need a
    server with SPECIFIC failure injection (fail_first_n=1, error rates
    of 1.0, ...), and each configuration needs its own isolated app
    instance. Every server started through one test's factory is stopped
    in the teardown after the yield.
    """
    servers: list[MockServer] = []

    def spin(**app_kwargs) -> str:
        server = MockServer(**app_kwargs)
        base_url = server.start()
        servers.append(server)
        return base_url

    yield spin
    for server in servers:
        server.stop()
