# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for sliding-window mid-request block reuse during STORE.

Reproduces the gemma-4 sliding-window KV corruption (REPORT.md 6.8):
vLLM frees out-of-window sliding blocks mid-request without preemption or
request_finished and reallocates them while an earlier LMCache-driven STORE
is still reading them on the server. Without ordering the next forward after
those in-flight stores, the forward pass overwrites the blocks before the
delayed store copies them, storing corrupt KV under the original chunk key.
"""

# Standard
from collections.abc import Iterator
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock
import enum
import importlib
import sys
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.platform.base.event_ipc import EventIPCBackend
from lmcache.v1.transport.errors import MPServerUnavailableError
from lmcache.v1.transport.futures import DeviceMessagingFuture, MessagingFuture


def _install_vllm_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install minimal vLLM stubs only when vLLM is absent (macOS/CPU)."""
    if "vllm" in sys.modules:
        return
    try:
        importlib.import_module("vllm")
        return
    except ModuleNotFoundError:
        pass

    class KVConnectorRole(enum.Enum):
        SCHEDULER = "scheduler"
        WORKER = "worker"

    class KVConnectorMetadata:
        pass

    class KVConnectorWorkerMetadata:
        pass

    class KVConnectorBase_V1:
        def __init__(self, vllm_config: Any, role: Any, kv_cache_config: Any = None):
            self._vllm_config = vllm_config
            self._role = role
            self._connector_metadata: Any = None

        @property
        def role(self) -> Any:
            return self._role

        def bind_connector_metadata(self, connector_metadata: Any) -> None:
            self._connector_metadata = connector_metadata

        def clear_connector_metadata(self) -> None:
            self._connector_metadata = None

    class SupportsHMA:
        pass

    class RequestStatus(enum.Enum):
        RUNNING = "running"
        PREEMPTED = "preempted"
        FINISHED_STOPPED = "finished_stopped"
        FINISHED_ABORTED = "finished_aborted"

    class KVCacheSpecKind(enum.Enum):
        FULL_ATTENTION = "full_attention"
        SLIDING_WINDOW = "sliding_window"
        CHUNKED_LOCAL_ATTENTION = "chunked_local_attention"
        SINK_FULL_ATTENTION = "sink_full_attention"

    modules: dict[str, dict[str, Any]] = {
        "vllm": {},
        "vllm.config": {"VllmConfig": object},
        "vllm.config.kv_transfer": {"KVCacheAccess": object},
        "vllm.distributed": {},
        "vllm.distributed.kv_events": {
            "BlockRemoved": object,
            "BlockStored": object,
            "KVCacheEvent": object,
        },
        "vllm.distributed.kv_transfer": {},
        "vllm.distributed.kv_transfer.kv_connector": {},
        "vllm.distributed.kv_transfer.kv_connector.v1": {},
        "vllm.distributed.kv_transfer.kv_connector.v1.base": {
            "KVConnectorBase_V1": KVConnectorBase_V1,
            "KVConnectorMetadata": KVConnectorMetadata,
            "KVConnectorWorkerMetadata": KVConnectorWorkerMetadata,
            "KVConnectorRole": KVConnectorRole,
            "SupportsHMA": SupportsHMA,
        },
        "vllm.distributed.kv_transfer.kv_connector.v1.metrics": {
            "KVConnectorPromMetrics": object,
            "KVConnectorStats": object,
            "PromMetric": object,
            "PromMetricT": object,
        },
        "vllm.v1": {},
        "vllm.v1.attention": {},
        "vllm.v1.attention.backend": {"AttentionMetadata": object},
        "vllm.v1.core": {},
        "vllm.v1.core.kv_cache_utils": {
            "BlockHash": bytes,
            "maybe_convert_block_hash": lambda h: h,
        },
        "vllm.v1.core.sched": {},
        "vllm.v1.core.sched.output": {"SchedulerOutput": object},
        "vllm.v1.kv_cache_interface": {
            "KVCacheConfig": object,
            "KVCacheSpec": object,
            "KVCacheSpecKind": KVCacheSpecKind,
            "get_kv_cache_spec_kind": lambda spec: None,
        },
        "vllm.v1.outputs": {"KVConnectorOutput": object},
        "vllm.v1.request": {"RequestStatus": RequestStatus},
        "vllm.v1.utils": {"ConstantList": list},
        "vllm.utils": {},
        "vllm.utils.torch_utils": {"token_ids_to_tensor": None},
    }
    created: dict[str, ModuleType] = {}
    for name, attrs in modules.items():
        mod = ModuleType(name)
        mod.__path__ = []  # mark as package so submodule imports resolve
        for attr, value in attrs.items():
            setattr(mod, attr, value)
        created[name] = mod
        monkeypatch.setitem(sys.modules, name, mod)
    for name, mod in created.items():
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            if parent_name in created:
                setattr(created[parent_name], child_name, mod)


@dataclass
class _FakeNewReq:
    req_id: str
    block_ids: list[list[int]]
    prompt_token_ids: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0


@dataclass
class _FakeCachedReqs:
    req_ids: list[str] = field(default_factory=list)
    new_block_ids: list[list[list[int]] | None] = field(default_factory=list)
    resumed_req_ids: set[str] = field(default_factory=set)
    resumed_from_preemption: list[bool] = field(default_factory=list)
    new_token_ids: list[list[int]] = field(default_factory=list)


@dataclass
class _FakeSchedulerOutput:
    scheduled_new_reqs: list[_FakeNewReq] = field(default_factory=list)
    scheduled_cached_reqs: _FakeCachedReqs = field(default_factory=_FakeCachedReqs)
    num_scheduled_tokens: dict[str, int] = field(default_factory=dict)
    finished_req_ids: set[str] = field(default_factory=set)
    preempted_req_ids: set[str] = field(default_factory=set)


class _CPUEventBackend(EventIPCBackend):
    """CPU EventIPCBackend stub that models delayed server copy completion."""

    device_type = "cpu"

    def __init__(self) -> None:
        self._events: dict[bytes, threading.Event] = {}
        self._lock = threading.Lock()
        self.wait_calls: list[tuple[object, object]] = []
        self._counter = 0

    def register_copy_event(self, done_event: threading.Event) -> bytes:
        with self._lock:
            self._counter += 1
            handle = f"ev-{self._counter}".encode()
            self._events[handle] = done_event
            return handle

    def check_event_support(self, device: object) -> None:
        return None

    def create_event(self, device: object) -> object:
        return self.register_copy_event(threading.Event())

    def record_event(self, event: object, stream: object) -> None:
        return None

    def export_event(self, event: object, device: object) -> bytes:
        assert isinstance(event, bytes)
        return event

    def import_event(self, handle: bytes, device: object) -> object:
        return handle

    def query_event(self, event: object) -> bool:
        assert isinstance(event, bytes)
        return self._events[event].is_set()

    def synchronize_event(self, event: object, device: object = None) -> None:
        del device
        assert isinstance(event, bytes)
        self._events[event].wait(timeout=5.0)

    def wait_event(self, event: object, stream: object) -> None:
        assert isinstance(event, bytes)
        self.wait_calls.append((event, stream))
        # On CPU, waiting on stream blocks the simulated forward until the
        # background D2H copy finishes reading the reused KV blocks.
        assert self._events[event].wait(timeout=5.0), "delayed copy never finished"


@pytest.fixture
def connector_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Any, Any, Any]]:
    """Load real LMCacheMPConnector + metadata modules cleanly per test."""
    _install_vllm_stubs(monkeypatch)
    # Remove any cached stub-bound modules after the test so real-vLLM tests
    # are never affected.
    prior_connector = sys.modules.get("lmcache.integration.vllm.lmcache_mp_connector")
    prior_metadata = sys.modules.get("lmcache.integration.vllm.lmcache_mp_metadata")
    metadata_mod = importlib.import_module(
        "lmcache.integration.vllm.lmcache_mp_metadata"
    )
    connector_mod = importlib.import_module(
        "lmcache.integration.vllm.lmcache_mp_connector"
    )
    adapter_mod = importlib.import_module(
        "lmcache.integration.vllm.vllm_multi_process_adapter"
    )
    try:
        yield connector_mod, metadata_mod, adapter_mod
    finally:
        if prior_connector is None:
            sys.modules.pop("lmcache.integration.vllm.lmcache_mp_connector", None)
        if prior_metadata is None:
            sys.modules.pop("lmcache.integration.vllm.lmcache_mp_metadata", None)


def _make_scheduler_connector(connector_mod: Any) -> Any:
    """Build a minimal scheduler-role LMCacheMPConnector exercising real meta."""
    conn = object.__new__(connector_mod.LMCacheMPConnector)
    conn._role = connector_mod.KVConnectorRole.SCHEDULER
    conn.lazy_offload = False
    conn._delay_free_req_ids = set()
    conn._request_snapshot_enabled = False
    conn.request_trackers = {}
    conn._store_source_block_ids = set()
    conn._process_retrieve_requests = MagicMock()
    conn._process_new_requests = MagicMock()
    conn._process_cached_requests = MagicMock()
    conn._report_block_allocation_deltas = MagicMock()
    return conn


def _make_worker_connector(
    connector_mod: Any,
    store_handler: Any,
    mq_timeout: float = 5.0,
) -> Any:
    """Build a minimal worker-role LMCacheMPConnector with real save/preemption."""
    conn = object.__new__(connector_mod.LMCacheMPConnector)
    conn._role = connector_mod.KVConnectorRole.WORKER
    conn.dispatcher = None
    conn._connector_metadata = None
    conn._inflight_store_blocks = []
    conn._inflight_store_lock = threading.Lock()
    conn._mq_timeout = mq_timeout

    worker_adapter = MagicMock()
    worker_adapter.is_healthy = True
    worker_adapter.store_futures = {}
    worker_adapter.create_recorded_event.return_value = MagicMock()

    def batched_submit(
        request_ids: list[str],
        ops: list[Any],
        event: Any,
        cache_salts: list[str] | None = None,
        request_configs_list: list[dict[str, Any] | None] | None = None,
    ) -> None:
        for req_id, op in zip(request_ids, ops, strict=True):
            future = store_handler(req_id, op)
            if future is not None:
                worker_adapter.store_futures[req_id] = future

    worker_adapter.batched_submit_store_requests.side_effect = batched_submit
    conn.worker_adapter = worker_adapter
    return conn


def test_delayed_store_block_reuse_does_not_corrupt_kv(
    connector_modules: tuple[Any, Any, Any],
) -> None:
    """Reusing a sliding-window block mid-request waits for the delayed STORE.

    Simulates a delayed server D2H copy on CPU:
    1. Step 1 submits a STORE reading blocks [28, 29] (original value 42.0).
    2. The server stalls (GC pause) before reading kv_pool[28:30].
    3. Step 2 reallocates blocks [28, 29] mid-request (no preemption, no
       request_finished) and runs handle_preemptions() before overwriting
       kv_pool[28:30] with new forward KV (999.0).
    4. The server must observe 42.0, never 999.0.
    """
    connector_mod, metadata_mod, adapter_mod = connector_modules
    scheduler = _make_scheduler_connector(connector_mod)
    event_backend = _CPUEventBackend()

    # Simulated paged KV cache: 64 blocks of 4 floats each.
    kv_pool = torch.zeros((64, 4), dtype=torch.float32)
    kv_pool[28] = 42.0
    kv_pool[29] = 43.0

    copied_values: dict[int, torch.Tensor] = {}
    copy_thread: list[threading.Thread] = []

    def submit_delayed_store(req_id: str, op: Any) -> DeviceMessagingFuture[bool]:
        raw: MessagingFuture[tuple[bytes, bool]] = MessagingFuture()
        copy_done = threading.Event()
        handle = event_backend.register_copy_event(copy_done)

        def delayed_server_copy() -> None:
            # Simulate server GC pause delaying STORE arrival & D2H copy.
            time.sleep(0.08)
            raw.set_result((handle, True))
            time.sleep(0.05)
            for block_id in op.flat_block_ids:
                copied_values[block_id] = kv_pool[block_id].clone()
            copy_done.set()

        t = threading.Thread(target=delayed_server_copy, daemon=True)
        copy_thread.append(t)
        t.start()
        return raw.to_device_future(
            device=torch.device("cpu"), event_backend=event_backend
        )

    worker = _make_worker_connector(connector_mod, submit_delayed_store)

    # Step 1: scheduler schedules STORE for req-1 reading sliding blocks [28, 29].
    store_op = adapter_mod.LoadStoreOp(
        token_bytes=pack_token_ids(range(256)),
        block_ids=[[28, 29], [5, 6]],
        start=0,
        end=256,
    )
    step1_req = metadata_mod.LMCacheMPRequestMetadata(
        request_id="req-1",
        direction="STORE",
        op=store_op,
    )
    scheduler._process_new_requests.side_effect = lambda _out, meta: (
        meta.add_request_metadata(step1_req)
    )
    step1_out = _FakeSchedulerOutput(
        scheduled_new_reqs=[_FakeNewReq("req-1", [[28, 29], [5, 6]])],
    )
    meta1 = scheduler.build_connector_meta(step1_out)

    # Worker executes step 1 forward and submits the async STORE.
    worker.handle_preemptions(meta1)
    worker.bind_connector_metadata(meta1)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Step 2: sliding window frees blocks [28, 29] mid-request and reallocates
    # them to req-1's next chunk (no preemption, no request_finished).
    scheduler._process_new_requests.side_effect = None
    step2_out = _FakeSchedulerOutput(
        scheduled_cached_reqs=_FakeCachedReqs(
            req_ids=["req-1"],
            new_block_ids=[[[28, 29], [7, 8]]],
        ),
    )
    meta2 = scheduler.build_connector_meta(step2_out)
    assert meta2.need_flush_before_forward is False

    # Worker prepares for step 2 forward, then overwrites reused blocks [28, 29].
    worker.handle_preemptions(meta2)
    kv_pool[28] = 999.0
    kv_pool[29] = 999.0

    copy_thread[0].join(timeout=5.0)
    assert torch.equal(copied_values[28], torch.full((4,), 42.0))
    assert torch.equal(copied_values[29], torch.full((4,), 43.0))
    assert len(event_backend.wait_calls) == 1


def test_disjoint_and_null_block_allocations_do_not_wait(
    connector_modules: tuple[Any, Any, Any],
) -> None:
    """Allocating unrelated blocks or null block 0 must not wait on in-flight stores."""
    connector_mod, metadata_mod, adapter_mod = connector_modules
    scheduler = _make_scheduler_connector(connector_mod)
    event_backend = _CPUEventBackend()

    raw: MessagingFuture[tuple[bytes, bool]] = MessagingFuture()
    copy_done = threading.Event()
    handle = event_backend.register_copy_event(copy_done)

    def submit_pending(_req_id: str, _op: Any) -> DeviceMessagingFuture[bool]:
        return raw.to_device_future(
            device=torch.device("cpu"), event_backend=event_backend
        )

    worker = _make_worker_connector(connector_mod, submit_pending, mq_timeout=0.1)

    store_op = adapter_mod.LoadStoreOp(
        token_bytes=pack_token_ids(range(256)),
        block_ids=[[0, 28, 29]],
        start=0,
        end=256,
    )
    step1_req = metadata_mod.LMCacheMPRequestMetadata(
        request_id="req-1", direction="STORE", op=store_op
    )
    scheduler._process_new_requests.side_effect = lambda _out, meta: (
        meta.add_request_metadata(step1_req)
    )
    meta1 = scheduler.build_connector_meta(
        _FakeSchedulerOutput(scheduled_new_reqs=[_FakeNewReq("req-1", [[0, 28, 29]])])
    )
    worker.bind_connector_metadata(meta1)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Step 2 allocates null block 0 and disjoint blocks [40, 41]: must return
    # immediately even though the store future is unresolved.
    scheduler._process_new_requests.side_effect = None
    meta2 = scheduler.build_connector_meta(
        _FakeSchedulerOutput(
            scheduled_new_reqs=[_FakeNewReq("req-2", [[0, 40, 41]])],
        )
    )
    worker.handle_preemptions(meta2)
    assert event_backend.wait_calls == []

    # Clean up pending future.
    raw.set_result((handle, True))
    copy_done.set()


def test_earlier_store_for_same_request_remains_tracked(
    connector_modules: tuple[Any, Any, Any],
) -> None:
    """Multiple sequential STOREs for the same request_id are all guarded."""
    connector_mod, metadata_mod, adapter_mod = connector_modules
    scheduler = _make_scheduler_connector(connector_mod)
    event_backend = _CPUEventBackend()

    raws: list[MessagingFuture[tuple[bytes, bool]]] = []
    done_events: list[threading.Event] = []
    handles: list[bytes] = []

    def submit_store(_req_id: str, _op: Any) -> DeviceMessagingFuture[bool]:
        raw: MessagingFuture[tuple[bytes, bool]] = MessagingFuture()
        done = threading.Event()
        handle = event_backend.register_copy_event(done)
        raws.append(raw)
        done_events.append(done)
        handles.append(handle)
        return raw.to_device_future(
            device=torch.device("cpu"), event_backend=event_backend
        )

    worker = _make_worker_connector(connector_mod, submit_store)

    # Step 1: req-1 stores blocks [10, 11].
    req1_store1 = metadata_mod.LMCacheMPRequestMetadata(
        request_id="req-1",
        direction="STORE",
        op=adapter_mod.LoadStoreOp(
            token_bytes=pack_token_ids(range(256)),
            block_ids=[[10, 11]],
            start=0,
            end=256,
        ),
    )
    scheduler._process_new_requests.side_effect = lambda _out, meta: (
        meta.add_request_metadata(req1_store1)
    )
    meta1 = scheduler.build_connector_meta(
        _FakeSchedulerOutput(scheduled_new_reqs=[_FakeNewReq("req-1", [[10, 11]])])
    )
    worker.bind_connector_metadata(meta1)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Step 2: req-1 stores blocks [12, 13] (overwriting store_futures["req-1"]).
    req1_store2 = metadata_mod.LMCacheMPRequestMetadata(
        request_id="req-1",
        direction="STORE",
        op=adapter_mod.LoadStoreOp(
            token_bytes=pack_token_ids(range(512)),
            block_ids=[[12, 13]],
            start=256,
            end=512,
        ),
    )
    scheduler._process_new_requests.side_effect = None
    scheduler._process_cached_requests.side_effect = lambda _out, meta: (
        meta.add_request_metadata(req1_store2)
    )
    meta2 = scheduler.build_connector_meta(
        _FakeSchedulerOutput(
            scheduled_cached_reqs=_FakeCachedReqs(
                req_ids=["req-1"], new_block_ids=[[[12, 13]]]
            )
        )
    )
    worker.bind_connector_metadata(meta2)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Step 3: new request req-2 reuses block 10 from req-1's FIRST store.
    # Leave store #2 unresolved to verify only store #1 is waited on.
    raws[0].set_result((handles[0], True))
    done_events[0].set()
    scheduler._process_cached_requests.side_effect = None
    meta3 = scheduler.build_connector_meta(
        _FakeSchedulerOutput(scheduled_new_reqs=[_FakeNewReq("req-2", [[10, 99]])])
    )
    # Mark store #1 still unsettled until wait_event by using a fresh unresolved event.
    done_events[0].clear()

    def release_first() -> None:
        time.sleep(0.03)
        done_events[0].set()

    t = threading.Thread(target=release_first, daemon=True)
    t.start()
    worker.handle_preemptions(meta3)
    t.join(timeout=5.0)

    # Only store #1's handle was waited on; store #2 (unresolved) was skipped.
    assert [h for h, _ in event_backend.wait_calls] == [handles[0]]


def test_settled_or_failed_store_does_not_block_or_crash(
    connector_modules: tuple[Any, Any, Any],
) -> None:
    """Failed or timed-out in-flight stores degrade safely instead of crashing."""
    connector_mod, metadata_mod, adapter_mod = connector_modules
    scheduler = _make_scheduler_connector(connector_mod)

    futures: list[MessagingFuture[bool]] = []

    def submit_store(_req_id: str, _op: Any) -> MessagingFuture[bool]:
        fut: MessagingFuture[bool] = MessagingFuture()
        futures.append(fut)
        return fut

    worker = _make_worker_connector(connector_mod, submit_store, mq_timeout=0.05)

    # Submit two stores: one fails with an RPC error, one times out.
    store_fail = metadata_mod.LMCacheMPRequestMetadata(
        request_id="req-fail",
        direction="STORE",
        op=adapter_mod.LoadStoreOp(
            token_bytes=pack_token_ids(range(256)), block_ids=[[20]], start=0, end=256
        ),
    )
    store_timeout = metadata_mod.LMCacheMPRequestMetadata(
        request_id="req-timeout",
        direction="STORE",
        op=adapter_mod.LoadStoreOp(
            token_bytes=pack_token_ids(range(256)), block_ids=[[21]], start=0, end=256
        ),
    )
    scheduler._process_new_requests.side_effect = lambda _out, meta: (
        meta.add_request_metadata(store_fail),
        meta.add_request_metadata(store_timeout),
    )
    meta1 = scheduler.build_connector_meta(
        _FakeSchedulerOutput(
            scheduled_new_reqs=[
                _FakeNewReq("req-fail", [[20]]),
                _FakeNewReq("req-timeout", [[21]]),
            ]
        )
    )
    worker.bind_connector_metadata(meta1)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    futures[0].set_exception(MPServerUnavailableError("UNAVAILABLE", "down"))

    scheduler._process_new_requests.side_effect = None
    meta2 = scheduler.build_connector_meta(
        _FakeSchedulerOutput(scheduled_new_reqs=[_FakeNewReq("req-reuse", [[20, 21]])])
    )

    # Must not raise MPServerUnavailableError or LMCacheTimeoutError.
    worker.handle_preemptions(meta2)
    assert isinstance(LMCacheTimeoutError("t"), TimeoutError)
