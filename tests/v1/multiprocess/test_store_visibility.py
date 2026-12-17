# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for store acknowledgement vs lookup visibility (REPORT.md 6.5).

Covers:
1. Immediate lookup visibility after LMCacheDrivenTransferModule.store() returns,
   without waiting for DeviceHostFuncDispatcher's periodic polling interval.
2. Concurrent drain serialization when wake() races an in-progress periodic drain.
3. No-op wake() when the dispatcher is not running.
"""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.attn_window import DEFAULT_ATTN_WINDOW_DESC
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.common.periodic_thread import PeriodicThreadRegistry
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.native_completion import (
    DeviceHostFuncDispatcher,
    submit_callback_to_stream,
)

_CHUNK_SIZE = 256
_MODEL_NAME = "vis-model"


def _make_cpu_context(
    monkeypatch: pytest.MonkeyPatch, size_in_bytes: int = 64 * 1024
) -> MPCacheServerContext:
    """Create a real CPU-backed MPCacheServerContext."""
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
            size_in_bytes=size_in_bytes,
            use_lazy=False,
            align_bytes=64,
            shm_name="",
        )
    )
    return MPCacheServerContext(
        storage_manager_config=StorageManagerConfig(
            l1_manager_config=l1_cfg,
            eviction_config=EvictionConfig(eviction_policy="noop"),
            l2_adapter_config=L2AdaptersConfig(adapters=[]),
        ),
        chunk_size=_CHUNK_SIZE,
    )


def _setup_store_harness(
    monkeypatch: pytest.MonkeyPatch,
    ctx: MPCacheServerContext,
    layout: MemoryLayoutDesc,
    drain_interval_seconds: float,
) -> transfer.LMCacheDrivenTransferModule:
    """Construct an LMCacheDrivenTransferModule with a real running dispatcher."""
    monkeypatch.setattr(transfer, "torch_dev", MagicMock())
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda cc, ids: ids)
    monkeypatch.setattr(transfer, "get_layout_desc", lambda *args, **kwargs: layout)
    monkeypatch.setattr(
        transfer,
        "DeviceHostFuncDispatcher",
        lambda: DeviceHostFuncDispatcher(drain_interval_seconds=drain_interval_seconds),
    )
    module = transfer.LMCacheDrivenTransferModule(ctx)
    backend = MagicMock()
    backend.export_event.return_value = b"done-ev"
    cache_context = MagicMock()
    cache_context.device = torch.device("cpu")
    cache_context.cupy_stream.ptr = 0
    cache_context.calculate_num_blocks.return_value = 1
    cache_context.hold_imported_event.return_value = 1
    cache_context.kv_layer_groups_manager = SimpleNamespace(
        num_object_groups=1,
        num_kernel_groups=1,
        object_groups=[ObjectGroupInfo(kernel_group_indices=[0])],
    )
    entry = transfer.ContextEntry(
        cache_context=cache_context,
        model_name=_MODEL_NAME,
        world_size=1,
        token_hasher=ctx.default_token_hasher,
        event_backend=backend,
    )
    monkeypatch.setattr(module, "get_and_touch_context_entry", lambda _: entry)
    return module


def test_lookup_sees_acknowledged_store_immediately_without_polling_delay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lookup immediately after store() must hit L1 without waiting for
    DeviceHostFuncDispatcher's periodic drain interval."""
    ctx = _make_cpu_context(monkeypatch)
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
    # Long periodic interval ensures the test fails deterministically unless
    # lookup drains already-recorded completions before probing L1.
    transfer_module = _setup_store_harness(
        monkeypatch, ctx, layout, drain_interval_seconds=0.5
    )
    lookup_module = LookupModule(ctx)
    try:
        # Let the periodic thread finish its first immediate tick and enter sleep.
        time.sleep(0.02)

        tokens = list(range(512))
        packed = pack_token_ids(tokens)
        store_key = IPCCacheServerKey(
            model_name=_MODEL_NAME,
            world_size=1,
            worker_id=0,
            token_bytes=packed,
            start=0,
            end=512,
            request_id="store-req",
        )
        _handle, ok = transfer_module.store(store_key, 1, [[1, 2]], b"prod-ev")
        assert ok is True

        # Immediately look up the same tokens (0 ms delay).
        lookup_key = store_key.no_worker_id_version()
        lookup_key = IPCCacheServerKey(
            model_name=lookup_key.model_name,
            world_size=lookup_key.world_size,
            worker_id=None,
            token_bytes=lookup_key.token_bytes,
            start=0,
            end=512,
            request_id="lookup-req",
        )
        lookup_module.lookup(lookup_key, tp_size=1)
        hit = lookup_module.wait_prefetch_status("lookup-req", timeout=1.0)
        assert hit == 512

        lookup_module.free_lookup_locks(lookup_key, tp_size=1)
        lookup_module.end_session("lookup-req")
        lookup_module.end_session("store-req")
    finally:
        lookup_module.close()
        transfer_module.close()
        ctx.close()


def test_dispatcher_wake_serializes_with_in_progress_periodic_drain() -> None:
    """wake() must not return while the background drain is still running a handler."""
    dispatcher = DeviceHostFuncDispatcher(drain_interval_seconds=0.01)
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_handler(value: int) -> None:
        assert value == 42
        entered.set()
        assert release.wait(timeout=3.0)
        finished.set()

    dispatcher.register("slow_finish", slow_handler, payload_type=int)
    dispatcher.start()
    try:
        submit_callback_to_stream(SimpleNamespace(ptr=0), "slow_finish", 42)
        assert entered.wait(timeout=2.0)

        wake_returned = threading.Event()

        def call_wake() -> None:
            dispatcher.wake()
            wake_returned.set()

        caller = threading.Thread(target=call_wake, daemon=True)
        caller.start()

        # wake() must wait until the in-progress slow_handler finishes.
        assert not wake_returned.wait(timeout=0.05)
        assert not finished.is_set()

        release.set()
        assert wake_returned.wait(timeout=2.0)
        assert finished.is_set()
    finally:
        release.set()
        dispatcher.stop()


def test_dispatcher_wake_is_noop_when_not_running() -> None:
    """wake() preserves PeriodicThread's contract: no-op when not running."""
    dispatcher = DeviceHostFuncDispatcher(drain_interval_seconds=0.5)
    handled: list[int] = []
    dispatcher.register("noop_check", handled.append, payload_type=int)
    try:
        submit_callback_to_stream(SimpleNamespace(ptr=0), "noop_check", 7)
        dispatcher.wake()
        assert handled == []
    finally:
        # stop() drains any remaining completions and unregisters the thread.
        dispatcher.stop()
        assert handled == [7]
        assert PeriodicThreadRegistry.get_instance().get(dispatcher.name) is None


def test_store_oom_all_or_nothing_contract_reports_empty_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Documented contract (REPORT.md 6.5): when L1 cannot allocate all chunks,
    store_with_chunk_mask returns ok=True with all-False chunk mask."""
    # Budget fits 2 x 1024 B chunks, not 4 x 1024 B chunks.
    ctx = _make_cpu_context(monkeypatch, size_in_bytes=2048)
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
    transfer_module = _setup_store_harness(
        monkeypatch, ctx, layout, drain_interval_seconds=0.5
    )
    try:
        tokens = list(range(4 * _CHUNK_SIZE))
        store_key = IPCCacheServerKey(
            model_name=_MODEL_NAME,
            world_size=1,
            worker_id=0,
            token_bytes=pack_token_ids(tokens),
            start=0,
            end=len(tokens),
            request_id="oom-req",
        )
        _handle, ok, mask = transfer_module.store_with_chunk_mask(
            store_key, 1, [[1, 2, 3, 4]], b"prod-ev"
        )
        assert ok is True
        assert mask == [False, False, False, False]
    finally:
        transfer_module.close()
        ctx.close()
