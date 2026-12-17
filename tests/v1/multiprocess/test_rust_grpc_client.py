# SPDX-License-Identifier: Apache-2.0
"""Exercise the factory with native unary RPCs and its grpcio fallback."""

# Standard
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from types import ModuleType
from typing import cast
import socket
import sys
import tempfile
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.custom_types import KVEventBatch
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_module import EngineModule
from lmcache.v1.multiprocess.request_handler import (
    HandlerType,
    request_handler,
)
from lmcache.v1.multiprocess.transport.grpc_impl.server import (
    GrpcMultiprocessServer,
)
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.transport.errors import MPRequestError, MPServerUnavailableError
from lmcache.v1.transport.futures import MessagingStream
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2,
)

_NATIVE_MODULE = "lmcache_request_client_native"


class _Health:
    @request_handler()
    def ping(self, instance_id: int | None) -> bool:
        return instance_id is None


@pytest.fixture
def server(tmp_path: Path) -> Iterator[tuple[str, threading.Event, threading.Event]]:
    """Serve a gated unary RPC and an event stream with real authentication."""
    entered = threading.Event()
    release = threading.Event()

    class Module:
        @request_handler(HandlerType.BLOCKING)
        def noop(self) -> str:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test did not release noop handler")
            return "ready"

        @request_handler()
        def subscribe_kv_events(
            self, instance_id: int, model_name: str, cursor: int, max_events: int
        ) -> MessagingStream[KVEventBatch]:
            batches = iter([KVEventBatch(True, 1, cursor + 1, False, [])])
            return MessagingStream(lambda _: next(batches), lambda: None)

    key_file = tmp_path / "request-key"
    key_file.write_text("test-key\n")
    config = MPServerConfig(
        transport="grpc",
        grpc_server_mode="sync",
        host="127.0.0.1",
        port=0,
        api_key_files=[str(key_file)],
    )
    with closing(
        build_grpc_request_server([cast(EngineModule, Module())], config)
    ) as rpc_server:
        rpc_server.start()
        try:
            yield f"grpc://127.0.0.1:{rpc_server.bound_port}", entered, release
        finally:
            release.set()


@pytest.mark.parametrize("native", [False, True], ids=["fallback", "rust"])
def test_factory_future_and_grpcio_stream(
    monkeypatch: pytest.MonkeyPatch,
    server: tuple[str, threading.Event, threading.Event],
    native: bool,
) -> None:
    """Preserve nonblocking futures, caller timeouts, auth and stream reads."""
    if native:
        pytest.importorskip(_NATIVE_MODULE)
    else:
        monkeypatch.setitem(sys.modules, _NATIVE_MODULE, None)
    url, entered, release = server
    with closing(RequestClientFactory.create(url, api_key="test-key")) as client:
        future = client.noop()
        assert entered.wait(3)
        assert not future.query()
        assert not future.wait(timeout=0)
        with pytest.raises(LMCacheTimeoutError):
            future.result(timeout=0)

        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        release.set()
        assert future.result(timeout=3) == "ready"
        assert done.wait(3)

        with closing(client.subscribe_kv_events(1, "model", 10, 1)) as stream:
            assert isinstance(stream, MessagingStream)
            assert next(stream) == KVEventBatch(True, 1, 11, False, [])

    with closing(RequestClientFactory.create(url, api_key="bad-key")) as client:
        with pytest.raises(MPRequestError) as error:
            client.noop().result(timeout=3)
        assert error.value.code == "UNAUTHENTICATED"


def test_factory_dispatches_unary_to_native_extension(
    monkeypatch: pytest.MonkeyPatch,
    server: tuple[str, threading.Event, threading.Event],
) -> None:
    """Bridge serialized bytes and a native completion through the public API."""
    calls: list[tuple[str, bytes]] = []

    class UnaryClient:
        def __init__(self, *args: object) -> None:
            pass

        def submit(
            self, path: str, payload: bytes, complete: Callable[[int, str, bytes], None]
        ) -> None:
            calls.append((path, payload))
            complete(
                0,
                "",
                management_service_pb2.NoopResponse(
                    message="from Rust"
                ).SerializeToString(),
            )

        def close(self) -> None:
            pass

    binding = ModuleType(_NATIVE_MODULE)
    binding.__dict__["UnaryClient"] = UnaryClient
    monkeypatch.setitem(sys.modules, _NATIVE_MODULE, binding)
    url, entered, release = server
    release.set()
    with closing(RequestClientFactory.create(url, api_key="test-key")) as client:
        assert client.noop().result(timeout=3) == "from Rust"
    assert calls == [("/lmcache.mp.ManagementService/Noop", b"")]
    assert not entered.is_set()


def test_native_close_resolves_pending_call(
    server: tuple[str, threading.Event, threading.Event],
) -> None:
    """A client close wakes callers waiting on a still-running native request."""
    pytest.importorskip(_NATIVE_MODULE)
    url, entered, _ = server
    with closing(RequestClientFactory.create(url, api_key="test-key")) as client:
        future = client.noop()
        assert entered.wait(3)
        client.close()
        with pytest.raises(MPServerUnavailableError) as error:
            future.result(timeout=3)
        assert error.value.code == "CANCELLED"


def test_native_unary_waits_for_server_start() -> None:
    """A submitted native RPC can finish after the server starts listening."""
    pytest.importorskip(_NATIVE_MODULE)
    with closing(socket.socket()) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
        url = f"grpc://127.0.0.1:{port}"
        with closing(RequestClientFactory.create(url)) as client:
            pending = client.ping(None)
            assert not pending.wait(timeout=0.15)
            reservation.close()
            config = MPServerConfig(
                transport="grpc", grpc_server_mode="sync", host="127.0.0.1", port=port
            )
            with closing(
                build_grpc_request_server([cast(EngineModule, _Health())], config)
            ) as rpc_server:
                rpc_server.start()
                assert pending.result(timeout=3) is True


def test_unix_socket_keeps_grpcio(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unix socket requests work even when the native extension is present."""
    monkeypatch.setitem(sys.modules, _NATIVE_MODULE, ModuleType(_NATIVE_MODULE))
    # pytest's tmp_path can exceed the 104-byte AF_UNIX path limit on macOS.
    with tempfile.TemporaryDirectory(prefix="lmc", dir="/tmp") as tmp_dir:
        url = f"grpc+unix://{Path(tmp_dir) / 'request.sock'}"
        server = GrpcMultiprocessServer(
            url, max_cpu_workers=1, max_gpu_workers=1, grpc_server_workers=1
        )
        with closing(server):
            server.add_modules([cast(EngineModule, _Health())])
            server.start()
            with closing(RequestClientFactory.create(url)) as client:
                assert client.ping(None).result(timeout=3) is True
