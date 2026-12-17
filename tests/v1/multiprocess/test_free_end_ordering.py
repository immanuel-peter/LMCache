# SPDX-License-Identifier: Apache-2.0
"""Regression tests for FREE_LOOKUP_LOCKS / END_SESSION ordering (REPORT.md 6.4).

When LMCacheMPSchedulerAdapter sends FREE_LOOKUP_LOCKS and END_SESSION back to
back, END_SESSION must not overtake FREE_LOOKUP_LOCKS on the server; otherwise
END_SESSION removes the session before FREE_LOOKUP_LOCKS runs, causing
FREE_LOOKUP_LOCKS to skip lock release and leak L1 read locks until TTL expiry.
"""

# Standard
from contextlib import closing
from functools import wraps
from types import SimpleNamespace
from typing import Any, cast
import sys
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.vllm_multi_process_adapter import (
    LMCacheMPSchedulerAdapter,
    ParallelStrategy,
)
from lmcache.v1.common.attn_window import DEFAULT_ATTN_WINDOW_DESC
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.engine_module import EngineModule
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.request_handler import request_handler
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.transport.errors import MPRequestError
from lmcache.v1.transport.futures import MessagingFuture
from tests.v1.mp_scheduler_adapter_test_utils import (
    make_request_client,
    make_scheduler_adapter,
)

_NATIVE_MODULE = "lmcache_request_client_native"
_CHUNK_SIZE = 256
_MODEL_NAME = "test-model"


class _MinimalManagementModule:
    """Expose get_chunk_size and ping for LMCacheMPSchedulerAdapter."""

    @request_handler()
    def get_chunk_size(self) -> int:
        return _CHUNK_SIZE

    @request_handler()
    def ping(self, instance_id: int | None) -> bool:
        del instance_id
        return True


def _make_cpu_context(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MPCacheServerContext, BaseL1Manager]:
    """Create a real CPU-backed MPCacheServerContext with a small BaseL1Manager."""
    monkeypatch.setattr(
        "lmcache.v1.memory_management._allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(
        "lmcache.v1.memory_management._free_cpu_memory",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "lmcache.v1.server_common.memory.allocators.mixed_memory_allocator.torch_dev",
        SimpleNamespace(is_available=lambda: False),
    )
    l1_cfg = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=64 * 1024,
            use_lazy=False,
            align_bytes=64,
            shm_name="",
        )
    )
    ctx = MPCacheServerContext(
        storage_manager_config=StorageManagerConfig(
            l1_manager_config=l1_cfg,
            eviction_config=EvictionConfig(eviction_policy="noop"),
            l2_adapter_config=L2AdaptersConfig(adapters=[]),
        ),
        chunk_size=_CHUNK_SIZE,
    )
    l1_manager = cast(BaseL1Manager, ctx.storage_manager.l1_managers()[0])
    return ctx, l1_manager


def _seed_chunks(
    storage: StorageManager,
    hasher: TokenHasher,
    tokens: list[int],
    layout: MemoryLayoutDesc,
) -> None:
    """Populate L1 with resident full chunks for ``tokens``."""
    hashes = hasher.compute_chunk_hashes(tokens)
    obj_keys = [
        ObjectKey(
            chunk_hash=TokenHasher.hash_to_bytes(h),
            model_name=_MODEL_NAME,
            kv_rank=ObjectKey.ComputeKVRank(1, 0, 1, 0),
            object_group_id=0,
        )
        for h in hashes
    ]
    reserved = storage.reserve_write(obj_keys, layout)
    assert len(reserved) == len(obj_keys)
    storage.finish_write(obj_keys, l1_owners_of(reserved))


def test_end_session_waits_for_inflight_free_lookup_locks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """end_session must wait for pending free_lookup_locks of the same request."""
    client = make_request_client(chunk_size=_CHUNK_SIZE)
    free_future: MessagingFuture[None] = MessagingFuture()
    end_sent = threading.Event()
    order: list[str] = []

    def fake_free(*_args: Any, **_kwargs: Any) -> MessagingFuture[None]:
        order.append("free_sent")
        return free_future

    def fake_end(request_id: str) -> MessagingFuture[None]:
        assert request_id == "req-1"
        order.append("end_sent")
        end_sent.set()
        fut: MessagingFuture[None] = MessagingFuture()
        fut.set_result(None)
        return fut

    client.free_lookup_locks.side_effect = fake_free
    client.end_session.side_effect = fake_end
    adapter = make_scheduler_adapter(monkeypatch, {"tcp://test:0": client}, 16)

    # free_lookup_locks stays non-blocking on the hot scheduler path.
    adapter.free_lookup_locks(
        packed_token_ids=pack_token_ids(range(512)),
        start=0,
        end=512,
        request_id="req-1",
    )
    assert order == ["free_sent"]

    end_returned = threading.Event()

    def call_end() -> None:
        adapter.end_session("req-1")
        end_returned.set()

    thread = threading.Thread(target=call_end, daemon=True)
    thread.start()

    # END_SESSION must not be sent while FREE_LOOKUP_LOCKS is still in flight.
    assert not end_sent.wait(timeout=0.05)
    assert not end_returned.is_set()

    order.append("free_done")
    free_future.set_result(None)

    assert end_sent.wait(timeout=2.0)
    assert end_returned.wait(timeout=2.0)
    assert order == ["free_sent", "free_done", "end_sent"]


def test_inflight_free_lookup_locks_is_request_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An in-flight free_lookup_locks for req-a must not block end_session(req-b)."""
    client = make_request_client(chunk_size=_CHUNK_SIZE)
    pending_a: MessagingFuture[None] = MessagingFuture()
    client.free_lookup_locks.return_value = pending_a
    adapter = make_scheduler_adapter(monkeypatch, {"tcp://test:0": client}, 16)

    adapter.free_lookup_locks(
        packed_token_ids=pack_token_ids(range(512)),
        start=0,
        end=512,
        request_id="req-a",
    )

    adapter.end_session("req-b")
    client.end_session.assert_called_once_with("req-b")
    pending_a.set_result(None)


def test_end_session_handles_free_lookup_locks_timeout_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out free marks the server unhealthy; an RPC error does not crash."""
    # First Party
    from lmcache.integration.vllm import vllm_multi_process_adapter as adapter_mod

    # Case 1: timeout marks server unhealthy and skips sending END_SESSION.
    client_timeout = make_request_client(chunk_size=_CHUNK_SIZE)
    never_finishes: MessagingFuture[None] = MessagingFuture()
    client_timeout.free_lookup_locks.return_value = never_finishes
    monkeypatch.setattr(
        adapter_mod.RequestClientFactory,
        "create",
        lambda _url, **_: client_timeout,
    )
    adapter_timeout = LMCacheMPSchedulerAdapter(
        server_urls=["tcp://test:0"],
        context=None,
        model_name=_MODEL_NAME,
        vllm_block_size=16,
        parallel_strategy=ParallelStrategy(
            vllm_world_size=1,
            vllm_worker_id=0,
            tp_size=1,
            pp_size=1,
            n_servers=1,
        ),
        mq_timeout=0.05,
    )
    try:
        adapter_timeout.free_lookup_locks(
            packed_token_ids=pack_token_ids(range(512)),
            start=0,
            end=512,
            request_id="req-timeout",
        )
        adapter_timeout.end_session("req-timeout")
        assert not adapter_timeout.is_healthy
        client_timeout.end_session.assert_not_called()
    finally:
        adapter_timeout.shutdown()

    # Case 2: RPC failure on free_lookup_locks still lets end_session proceed.
    client_err = make_request_client(chunk_size=_CHUNK_SIZE)
    failed: MessagingFuture[None] = MessagingFuture()
    failed.set_exception(MPRequestError("INTERNAL", "boom"))
    client_err.free_lookup_locks.return_value = failed
    adapter_err = make_scheduler_adapter(monkeypatch, {"tcp://test:0": client_err}, 16)
    adapter_err.free_lookup_locks(
        packed_token_ids=pack_token_ids(range(512)),
        start=0,
        end=512,
        request_id="req-err",
    )
    adapter_err.end_session("req-err")
    client_err.end_session.assert_called_once_with("req-err")


@pytest.mark.parametrize("native", [False, True], ids=["fallback", "rust"])
def test_e2e_free_then_end_leaks_no_read_locks_or_sessions(
    monkeypatch: pytest.MonkeyPatch,
    native: bool,
) -> None:
    """Real gRPC server + LookupModule + StorageManager: FREE then END leaks 0."""
    if native:
        pytest.importorskip(_NATIVE_MODULE)
    else:
        monkeypatch.setitem(sys.modules, _NATIVE_MODULE, None)

    ctx, l1_manager = _make_cpu_context(monkeypatch)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.uint8])
    ctx.layout_desc_registry.register(
        model_name=_MODEL_NAME,
        world_size=1,
        layout_desc=layout,
        chunk_size=_CHUNK_SIZE,
        hash_algorithm="blake3",
        attn_desc=DEFAULT_ATTN_WINDOW_DESC,
        group_layout_descs={0: layout},
    )
    tokens = list(range(512))
    _seed_chunks(ctx.storage_manager, ctx.default_token_hasher, tokens, layout)

    lookup_module = LookupModule(ctx)
    # Slow down free_lookup_locks on the server so an unordered END_SESSION
    # sent immediately after FREE_LOOKUP_LOCKS deterministically overtakes it.
    original_free = lookup_module.free_lookup_locks

    @wraps(original_free)
    def delayed_free(*args: Any, **kwargs: Any) -> None:
        time.sleep(0.03)
        return original_free(*args, **kwargs)

    lookup_module.free_lookup_locks = delayed_free  # type: ignore[method-assign]

    config = MPServerConfig(
        transport="grpc",
        grpc_server_mode="sync",
        host="127.0.0.1",
        port=0,
        max_workers=4,
        max_cpu_workers=4,
    )
    server = build_grpc_request_server(
        [
            cast(EngineModule, lookup_module),
            cast(EngineModule, _MinimalManagementModule()),
        ],
        config,
    )
    try:
        with closing(server):
            server.start()
            url = f"grpc://127.0.0.1:{server.bound_port}"
            adapter = LMCacheMPSchedulerAdapter(
                server_urls=[url],
                context=None,
                model_name=_MODEL_NAME,
                vllm_block_size=16,
                parallel_strategy=ParallelStrategy(
                    vllm_world_size=1,
                    vllm_worker_id=0,
                    tp_size=1,
                    pp_size=1,
                    n_servers=1,
                ),
                mq_timeout=5.0,
            )
            try:
                packed = pack_token_ids(tokens)
                for idx in range(5):
                    rid = f"req-{idx}"
                    assert adapter.maybe_submit_lookup_request(rid, packed)
                    deadline = time.monotonic() + 5.0
                    hit = None
                    while hit is None and time.monotonic() < deadline:
                        hit = adapter.check_lookup_result(rid)
                        if hit is None:
                            time.sleep(0.002)
                    assert hit == 512
                    adapter.cleanup_lookup_result(rid)
                    adapter.free_lookup_locks(packed, 0, hit, rid)
                    adapter.end_session(rid)

                # Wait for the final end_session RPC to finish on the server.
                deadline = time.monotonic() + 5.0
                while (
                    ctx.session_manager.active_count() > 0
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)

                assert ctx.session_manager.active_count() == 0
                assert l1_manager.report_status()["read_locked_count"] == 0
            finally:
                adapter.shutdown()
    finally:
        lookup_module.close()
        ctx.close()
