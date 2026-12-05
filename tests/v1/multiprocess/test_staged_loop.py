# SPDX-License-Identifier: Apache-2.0
"""The per-batch staged loop: which chunks it stages, which block ids each
kernel launch gets, and the order of staging and kernels. The engine and
the kernel are faked, so these run without CUDA."""

# Standard
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer import (
    staged_copy,
    transfer_kv_per_object_group,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    run_step,
)
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import NvmeDmaEngine
from lmcache.v1.multiprocess.object_group_transfer.planning import (
    is_whole_chunk_pass,
    resolve_chunk_range,
    resolve_layer_range,
)
from tests.v1.multiprocess.dma_test_utils import attach_dma_contexts
import lmcache.lmcache_native as lmcache_native

CHUNK = 16
BLOCK = 4
BLOCKS_PER_CHUNK = CHUNK // BLOCK
SLOTS = 2
H2D = lmcache_native.TransferDirection.H2D
D2H = lmcache_native.TransferDirection.D2H


@pytest.fixture
def harness(monkeypatch):
    """A cache context with ``SLOTS`` staging slots and one kernel group,
    plus a log of ``("stage", chunk names, slots)`` and
    ``("kernel", block ids, blocks to skip)`` entries."""
    log: list[tuple] = []
    cc = MagicMock()
    cc.lmcache_tokens_per_chunk = CHUNK
    cc.kv_layer_groups_manager = SimpleNamespace(
        object_groups=[SimpleNamespace(kernel_group_indices=[0])],
        get_attn_desc=lambda: SimpleNamespace(is_full_attention=lambda og: True),
        get_subchunk_sw_size_tokens=lambda kg: CHUNK,
    )
    cc.calculate_num_blocks.side_effect = lambda tokens, kg: tokens // BLOCK
    cc.get_temp_object_group_buffer.side_effect = lambda slot, og: slot

    def fake_stage(engine, memory_objs, buffers, direction):
        log.append(("stage", [obj.name for obj in memory_objs], list(buffers)))

    def fake_kernel(pointers, buffers, block_ids, device, direction, *rest):
        log.append(("kernel", block_ids.tolist(), rest[-1]))

    ops = MagicMock()
    ops.multi_layer_block_kv_transfer.side_effect = fake_kernel
    monkeypatch.setattr(staged_copy, "device_ops", ops)
    # A step is staged by its engine, through the engine's context.
    monkeypatch.setattr(
        NvmeDmaEngine,
        "stage",
        lambda self, *args: fake_stage(TransferEngine.NVME_DMA, *args),
    )
    attach_dma_contexts(cc)
    return cc, log


def _objects(count: int) -> list[MemoryObj | None]:
    objs: list[MemoryObj | None] = []
    for index in range(count):
        obj = MagicMock(spec=MemoryObj)
        obj.name = f"c{index}"
        objs.append(obj)
    return objs


def _run(cc, objs, direction, skip_first_n_tokens=0, chunk_range=None) -> None:
    staged_copy.run_staged_loop(
        cc,
        [torch.arange(len(objs) * BLOCKS_PER_CHUNK)],
        objs,
        0,
        SLOTS,
        skip_first_n_tokens,
        direction,
        run_step=partial(run_step, TransferEngine.NVME_DMA, cc),
        chunk_range=chunk_range,
    )


def test_retrieve_stages_each_batch_before_its_kernel(harness):
    cc, log = harness
    _run(cc, _objects(3), H2D)
    assert log == [
        ("stage", ["c0", "c1"], [0, 1]),
        ("kernel", list(range(0, 8)), 0),
        ("stage", ["c2"], [0]),
        ("kernel", list(range(8, 12)), 0),
    ]


def test_store_stages_each_batch_after_its_kernel(harness):
    cc, log = harness
    _run(cc, _objects(2), D2H)
    assert log == [
        ("kernel", list(range(0, 8)), 0),
        ("stage", ["c0", "c1"], [0, 1]),
    ]


def test_chunk_range_limits_the_chunks_and_their_block_ids(harness):
    cc, log = harness
    _run(cc, _objects(6), H2D, chunk_range=(3, 5))
    assert log == [
        ("stage", ["c3", "c4"], [0, 1]),
        ("kernel", list(range(12, 20)), 0),
    ]


def test_retrieve_does_not_stage_chunks_the_token_skip_covers(harness):
    """The skip covers chunk 0 and one block of chunk 1: chunk 0 is not
    staged, chunk 1 keeps its slot, and the kernel skips five blocks."""
    cc, log = harness
    _run(cc, _objects(4), H2D, skip_first_n_tokens=CHUNK + BLOCK)
    assert log == [
        ("stage", ["c1"], [1]),
        ("kernel", list(range(0, 8)), BLOCKS_PER_CHUNK + 1),
        ("stage", ["c2", "c3"], [0, 1]),
        ("kernel", list(range(8, 16)), 0),
    ]


def test_batch_entirely_before_the_token_skip_is_not_transferred(harness):
    cc, log = harness
    _run(cc, _objects(4), H2D, skip_first_n_tokens=2 * CHUNK)
    assert log == [
        ("stage", ["c2", "c3"], [0, 1]),
        ("kernel", list(range(8, 16)), 0),
    ]


def test_missing_object_raises_on_retrieve_and_skips_its_batch_on_store(harness):
    cc, log = harness
    objs = _objects(4)
    objs[1] = None
    with pytest.raises(ValueError):
        _run(cc, objs, H2D)
    assert log == []
    _run(cc, objs, D2H)
    assert log == [
        ("kernel", list(range(8, 16)), 0),
        ("stage", ["c2", "c3"], [0, 1]),
    ]


@pytest.mark.parametrize(
    "chunk_range, window_skip, expected",
    [
        (None, 0, (0, 8)),
        (None, 3, (3, 8)),
        ((2, 6), 0, (2, 6)),
        ((2, 6), 4, (4, 6)),
        ((5, 8), 2, (5, 8)),
    ],
)
def test_resolve_chunk_range_combines_the_range_with_the_window_skip(
    chunk_range, window_skip, expected
):
    assert resolve_chunk_range(8, chunk_range, window_skip) == expected


@pytest.mark.parametrize(
    "num_layers, layer_range, expected",
    [
        (4, None, (0, 4)),
        (4, (0, 4), (0, 4)),
        (4, (1, 2), (1, 1)),
        # A group with fewer layers than the range reaches.
        (4, (2, 9), (2, 2)),
    ],
)
def test_resolve_layer_range_clamps_the_range_to_the_groups_layers(
    num_layers, layer_range, expected
):
    assert resolve_layer_range(num_layers, layer_range) == expected


@pytest.mark.parametrize("layer_range", [(4, 5), (6, 9)])
def test_a_range_past_the_groups_last_layer_holds_none_of_them(layer_range):
    _begin, count = resolve_layer_range(4, layer_range)
    assert count == 0


@pytest.mark.parametrize(
    "layer_range, expected",
    [(None, True), ((0, 1), True), ((0, 4), True), ((1, 2), False), ((3, 4), False)],
)
def test_whole_chunks_move_with_the_range_that_starts_at_layer_0(layer_range, expected):
    assert is_whole_chunk_pass(layer_range) is expected


def test_a_staged_run_moves_whole_with_layer_0_and_not_again(harness):
    """Storage-backed chunks cannot be sliced by layer: the first range
    stages and launches them as a whole transfer does, the later ones find
    nothing left."""
    cc, log = harness
    attach_dma_contexts(
        cc, lambda l1: MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)
    )
    objs = _objects(3)

    def transfer(layer_range: tuple[int, int]) -> None:
        transfer_kv_per_object_group(
            cc,
            [torch.arange(len(objs) * BLOCKS_PER_CHUNK)],
            objs,
            0,
            SLOTS,
            0,
            H2D,
            transfer_key="test",
            layer_range=layer_range,
        )

    transfer((0, 1))
    whole = [
        ("stage", ["c0", "c1"], [0, 1]),
        ("kernel", list(range(0, 8)), 0),
        ("stage", ["c2"], [0]),
        ("kernel", list(range(8, 12)), 0),
    ]
    assert log == whole
    transfer((1, 2))
    transfer((2, 3))
    assert log == whole


LAYERS = 4
LAYER_BYTES = CHUNK * (2 * 2) * 2  # tokens x (nh * hs) x element_size


@pytest.fixture
def plan(harness, monkeypatch):
    """The harness as the native plan sees it: two kernel groups (K and V
    planes with ``LAYERS`` layers, then one plane with two layers) laid out
    one after the other in a chunk, and a log of the native call's
    ``("copy", dest, src, nbytes, host_offset)`` and ``("launch", group)``
    entries followed by its layer arguments."""
    cc, _log = harness
    shapes = [
        SimpleNamespace(kv_size=2, nl=LAYERS, nh=2, hs=2, element_size=2),
        SimpleNamespace(kv_size=1, nl=2, nh=2, hs=2, element_size=2),
    ]
    group_offsets = [0, 2 * LAYERS * LAYER_BYTES]
    object_bytes = group_offsets[1] + 2 * LAYER_BYTES
    cc.kv_layer_groups_manager.object_groups = [
        SimpleNamespace(kernel_group_indices=[0, 1])
    ]
    cc.max_batch_size = SLOTS
    cc.get_shape_desc.side_effect = lambda kg: shapes[kg]
    cc.get_slots_per_chunk_in_sw.side_effect = lambda kg: CHUNK
    cc.get_kernel_group_offset_in_object.side_effect = lambda og, kg: group_offsets[kg]
    cc.get_temp_object_group_buffer.side_effect = lambda slot, og: SimpleNamespace(
        data_ptr=lambda: 1_000_000 * (slot + 1), nbytes=object_bytes
    )
    calls: list[tuple] = []
    ops = staged_copy.device_ops
    ops.StagingCopy.side_effect = lambda *args: ("copy", *args)
    ops.LaunchVar.side_effect = lambda spec, *rest: ("launch", spec)
    ops.BatchStep.side_effect = lambda staging, launches: [*staging, *launches]

    def execute(direction, device, alignment, specs, steps, **kwargs):
        calls.extend(entry for step in steps for entry in step)
        calls.append((kwargs.get("layer_begin"), kwargs.get("layer_count")))

    ops.execute_object_group_transfer.side_effect = execute
    # A whole transfer stages through the device's own descriptors.
    monkeypatch.setattr(staged_copy, "build_staging_copies", lambda *args: [])

    def run(layer_range: tuple[int, int] | None, num_chunks: int = 1) -> list[tuple]:
        calls.clear()
        objs: list[MemoryObj | None] = [
            MagicMock(
                spec=MemoryObj,
                data_ptr=10_000_000 * (index + 1),
                meta=SimpleNamespace(address=4096 * (index + 1)),
                **{"get_size.return_value": object_bytes},
            )
            for index in range(num_chunks)
        ]
        staged_copy.run_object_group_transfer_plan(
            cc,
            [torch.arange(num_chunks * BLOCKS_PER_CHUNK)] * 2,
            objs,
            0,
            SLOTS,
            0,
            H2D,
            transfer_key="test",
            layer_range=layer_range,
        )
        return list(calls)

    return run


def test_plan_of_a_layer_range_stages_only_that_layers_regions(plan):
    """Layer 1 of a chunk: its K region and its V region of the first kernel
    group and its region of the second, each read from the object at the
    offset it has there, then one launch per kernel group over that layer."""
    k = LAYER_BYTES
    v = (LAYERS + 1) * LAYER_BYTES
    second = 2 * LAYERS * LAYER_BYTES + LAYER_BYTES
    assert plan((1, 2)) == [
        ("copy", 1_000_000 + k, 10_000_000 + k, LAYER_BYTES, 4096 + k),
        ("copy", 1_000_000 + v, 10_000_000 + v, LAYER_BYTES, 4096 + v),
        ("copy", 1_000_000 + second, 10_000_000 + second, LAYER_BYTES, 4096 + second),
        ("launch", 0),
        ("launch", 1),
        (1, 1),
    ]


def test_plan_of_a_layer_range_leaves_out_a_group_without_those_layers(plan):
    """The second kernel group has two layers: layer 2 moves the first
    group only, and a range past every group issues no native call."""
    k = 2 * LAYER_BYTES
    v = (LAYERS + 2) * LAYER_BYTES
    assert plan((2, 3)) == [
        ("copy", 1_000_000 + k, 10_000_000 + k, LAYER_BYTES, 4096 + k),
        ("copy", 1_000_000 + v, 10_000_000 + v, LAYER_BYTES, 4096 + v),
        ("launch", 0),
        (2, 1),
    ]
    assert plan((LAYERS, LAYERS + 1)) == []


def test_plan_of_a_layer_range_stages_each_chunk_in_its_own_slot(plan):
    calls = plan((0, 1), num_chunks=3)
    copies = [(entry[1], entry[2]) for entry in calls if entry[0] == "copy"]
    # Three regions per chunk; chunks 0 and 1 share a batch, chunk 2 reuses slot 0.
    assert [dest // 1_000_000 for dest, _src in copies] == [1] * 3 + [2] * 3 + [1] * 3
    assert [src // 10_000_000 for _dest, src in copies] == [1] * 3 + [2] * 3 + [3] * 3


def test_plan_without_a_layer_range_passes_no_layer_arguments(plan):
    """A whole transfer calls the extension as before, so one built before
    layer ranges keeps working."""
    assert plan(None)[-1] == (None, None)
