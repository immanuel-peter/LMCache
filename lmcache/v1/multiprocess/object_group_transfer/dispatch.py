# SPDX-License-Identifier: Apache-2.0
"""Transfer one object group's full chunks: split them by transfer engine
and give each run to its engine's context."""

# Standard
from functools import partial
from typing import Sequence

# Third Party
import torch

# First Party
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import BulkyTransfer
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    maybe_execute_bulky_transfer,
    run_step,
    split_into_runs,
)
from lmcache.v1.multiprocess.object_group_transfer.staged_copy import run_staged_loop
from lmcache.v1.platform.base.cache_context import BaseCacheContext
import lmcache.lmcache_native as lmcache_native


def transfer_kv_per_object_group(
    cache_context: BaseCacheContext,
    block_ids_gpu: list[torch.Tensor],
    memory_objs: Sequence[MemoryObj | None],
    object_group_id: int,
    batch_size: int,
    skip_first_n_tokens: int,
    direction: "lmcache_native.TransferDirection",
    *,
    transfer_key: str,
    block_ids_host: Sequence[Sequence[int]] = (),
    layer_index: int | None = None,
) -> None:
    """Transfer one object group's chunks, each by the engine its L1 object
    selects. Runs are issued in chunk order on the context's stream.

    An engine's context may move a run by a path of its own; otherwise the
    run is staged one batch at a time.

    When retrieving a single layer, paths without layer support copy the
    whole run at layer 0. Later layers skip those runs.

    Args:
        cache_context: Cache context of the KV cache.
        block_ids_gpu: Block IDs on the GPU, per kernel group. The caller
            stages them with :func:`downsample_and_stage_block_ids`; for each
            kernel group ``i``, ``len(block_ids_gpu[i])`` is
            ``len(memory_objs)`` times the blocks kept per chunk in that group.
        memory_objs: One object per chunk; a None entry raises on retrieve and
            skips its batch on store.
        object_group_id: Object group index.
        batch_size: Chunks per batch.
        skip_first_n_tokens: Leading tokens not written, to leave shared blocks
            alone.
        direction: H2D (retrieve) or D2H (store).
        transfer_key: Operation id for phase timing.
        block_ids_host: Block IDs as host lists; empty forces the kernel path.
        layer_index: Zero-based layer to retrieve per kernel group, or None for all.

    Raises:
        ValueError: For a missing object on retrieve or an invalid layer selection.
        NotImplementedError: If an object is owned by a peer.
    """
    if layer_index is not None and (
        layer_index < 0 or direction != lmcache_native.TransferDirection.H2D
    ):
        raise ValueError(
            "layer_index requires a retrieve and a nonnegative layer index"
        )
    for engine, start, end in split_into_runs(cache_context, memory_objs):
        transfer = BulkyTransfer(
            memory_objs,
            object_group_id,
            (start, end),
            skip_first_n_tokens,
            direction,
            batch_size,
            transfer_key,
            block_ids_gpu,
            block_ids_host,
            layer_index,
        )
        if maybe_execute_bulky_transfer(engine, cache_context, transfer):
            continue
        if layer_index not in (None, 0):
            continue
        run_staged_loop(
            cache_context,
            block_ids_gpu,
            memory_objs,
            object_group_id,
            batch_size,
            skip_first_n_tokens,
            direction,
            run_step=partial(run_step, engine, cache_context),
            chunk_range=(start, end),
        )
