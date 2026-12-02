"""Shared pytest fixtures: a real mock backend server on 127.0.0.1 (random port).

The Phase 1 client tests talk to this server over real sockets so timeouts,
streaming and error injection behave as they would against vLLM.
"""

from __future__ import annotations

import threading
import time

import pytest
import uvicorn

from backend.mock_backend.app import create_app


class MockServer:
    """Runs the mock backend in a background thread on an ephemeral port."""

    def __init__(self, **app_kwargs) -> None:
        self.app = create_app(**app_kwargs)
        config = uvicorn.Config(self.app, host="127.0.0.1", port=0, log_level="error")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.base_url: str | None = None

    def start(self) -> str:
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        if not self.server.started:
            raise RuntimeError("mock backend did not start within 10s")
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        return self.base_url

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


@pytest.fixture
def spin_mock():
    """Factory fixture: spin_mock(**app_kwargs) -> base_url ('http://127.0.0.1:<port>/v1')."""
    servers: list[MockServer] = []

    def spin(**app_kwargs) -> str:
        server = MockServer(**app_kwargs)
        base_url = server.start()
        servers.append(server)
        return base_url

    yield spin
    for server in servers:
        server.stop()
