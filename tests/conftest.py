"""All ordinary tests run without network access."""

from contextvars import ContextVar
import socket

import pytest


@pytest.fixture(autouse=True)
def no_network(request, monkeypatch):
    if request.node.get_closest_marker("live") is not None:
        yield
        return

    creating_loop_socketpair = ContextVar("creating_loop_socketpair", default=False)
    socketpair = socket.socketpair
    attempts = []

    def local_socketpair(*args, **kwargs):
        # Windows asyncio may emulate a socketpair over a loopback connection.
        token = creating_loop_socketpair.set(True)
        try:
            return socketpair(*args, **kwargs)
        finally:
            creating_loop_socketpair.reset(token)

    def guarded(original):
        def call(*args, **kwargs):
            if creating_loop_socketpair.get():
                return original(*args, **kwargs)
            attempts.append(original.__name__)
            raise AssertionError("network access is disabled in offline tests")
        return call

    monkeypatch.setattr(socket, "socketpair", local_socketpair)
    for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "create_connection"):
        monkeypatch.setattr(socket, name, guarded(getattr(socket, name)))
    for name in ("connect", "connect_ex", "bind", "listen", "sendto"):
        monkeypatch.setattr(socket.socket, name, guarded(getattr(socket.socket, name)))
    yield
    assert not attempts, f"offline test attempted network operations: {attempts}"
