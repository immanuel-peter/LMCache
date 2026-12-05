# SPDX-License-Identifier: Apache-2.0

# Standard
import random

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type

pytest.importorskip(
    "lmcache.cuda_ops",
    reason="Requires CUDA extension lmcache.cuda_ops",
)

# First Party
import lmcache.cuda_ops as cuda_ops
import lmcache.lmcache_native as lmcache_native

# Skip all tests if cuda is unavailable
pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not (torch_dev.is_available() and torch_device_type == "cuda"),
        reason="Requires CUDA backend",
    ),
]
# ---------------------------------------------------------------------------
# Tensor factories (ported from kernel harness)
# ---------------------------------------------------------------------------


def _create_random_tensor(
    shape: list, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if dtype == torch.float8_e4m3fn:
        return torch.rand(shape, dtype=torch.bfloat16, device=device).to(dtype)
    return torch.rand(shape, dtype=dtype, device=device)


def _create_zero_tensor(
    shape: list, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if dtype == torch.float8_e4m3fn:
        return torch.zeros(shape, dtype=torch.bfloat16, device=device).to(dtype)
    return torch.zeros(shape, dtype=dtype, device=device)


# Format enum values used by the DeviceOps compatibility shim
FMT_NORMAL = lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS
FMT_CROSS_LAYER = lmcache_native.EngineKVFormat.NB_NL_TWO_BS_NH_HS
FMT_FLASH_INFER = lmcache_native.EngineKVFormat.NL_X_NB_TWO_BS_NH_HS
FMT_MLA = lmcache_native.EngineKVFormat.NL_X_NB_BS_HS
FMT_NORMAL_HND = lmcache_native.EngineKVFormat.NL_X_TWO_NB_NH_BS_HS
FMT_FLASH_INFER_HND = lmcache_native.EngineKVFormat.NL_X_NB_TWO_NH_BS_HS
FMT_VLLM_FUSED_HND = lmcache_native.EngineKVFormat.NL_X_NB_NH_BS_TWO_HS
FMT_VLLM_FUSED_NHD = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_TWO_HS
FMT_VLLM_CS_HND = lmcache_native.EngineKVFormat.NL_X_NB_NH_BS_CS
FMT_VLLM_CS_NHD = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS
FMT_SGLANG_COMPONENT = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_HS

# Format parameters: (engine_kv_format, num_layers, num_heads, head_size, is_mla)
# The is_mla column really means "kv_size == 1": the fused-K/V and content-size
# formats are not MLA but transfer with kv_size == 1 and hs already doubled
# (kv-packed D).
# Use small layer counts to keep GPU memory usage low in CI
FORMAT_PARAMS = [
    (FMT_NORMAL, 4, 8, 128, False),
    (FMT_CROSS_LAYER, 4, 8, 128, False),
    (FMT_FLASH_INFER, 4, 8, 128, False),
    (FMT_MLA, 4, 1, 576, True),
    (FMT_NORMAL_HND, 4, 8, 128, False),
    (FMT_FLASH_INFER_HND, 4, 8, 128, False),
    (FMT_VLLM_FUSED_HND, 4, 8, 256, True),
    (FMT_VLLM_FUSED_NHD, 4, 8, 256, True),
    (FMT_VLLM_CS_HND, 4, 8, 256, True),
    (FMT_VLLM_CS_NHD, 4, 8, 256, True),
    (FMT_SGLANG_COMPONENT, 8, 8, 128, True),
]


def create_vllm_tensors(
    engine_kv_format,
    nl: int,
    nb: int,
    bs: int,
    nh: int,
    hs: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[torch.Tensor]:
    if engine_kv_format == FMT_NORMAL:
        shape = [2, nb, bs, nh, hs]
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_NORMAL_HND:
        shape = [2, nb, nh, bs, hs]
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_CROSS_LAYER:
        shape = [nb, nl, 2, bs, nh, hs]
        return [_create_random_tensor(shape, dtype, device)]
    elif engine_kv_format == FMT_FLASH_INFER:
        shape = [nb, 2, bs, nh, hs]
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_FLASH_INFER_HND:
        shape = [nb, 2, nh, bs, hs]
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format in (FMT_VLLM_FUSED_HND, FMT_VLLM_CS_HND):
        shape = [nb, nh, bs, hs]  # hs is the fused 2 * head_size
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format in (
        FMT_VLLM_FUSED_NHD,
        FMT_VLLM_CS_NHD,
        FMT_SGLANG_COMPONENT,
    ):
        shape = [nb, bs, nh, hs]  # hs is the fused 2 * head_size
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_MLA:
        shape = [nb, bs, hs]
        return [_create_random_tensor(shape, dtype, device) for _ in range(nl)]
    raise ValueError(f"Unknown format: {engine_kv_format}")


def create_zero_vllm_tensors(
    engine_kv_format,
    nl: int,
    nb: int,
    bs: int,
    nh: int,
    hs: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[torch.Tensor]:
    if engine_kv_format == FMT_NORMAL:
        shape = [2, nb, bs, nh, hs]
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_NORMAL_HND:
        shape = [2, nb, nh, bs, hs]
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_CROSS_LAYER:
        shape = [nb, nl, 2, bs, nh, hs]
        return [_create_zero_tensor(shape, dtype, device)]
    elif engine_kv_format == FMT_FLASH_INFER:
        shape = [nb, 2, bs, nh, hs]
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_FLASH_INFER_HND:
        shape = [nb, 2, nh, bs, hs]
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format in (FMT_VLLM_FUSED_HND, FMT_VLLM_CS_HND):
        shape = [nb, nh, bs, hs]  # hs is the fused 2 * head_size
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format in (
        FMT_VLLM_FUSED_NHD,
        FMT_VLLM_CS_NHD,
        FMT_SGLANG_COMPONENT,
    ):
        shape = [nb, bs, nh, hs]  # hs is the fused 2 * head_size
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    elif engine_kv_format == FMT_MLA:
        shape = [nb, bs, hs]
        return [_create_zero_tensor(shape, dtype, device) for _ in range(nl)]
    raise ValueError(f"Unknown format: {engine_kv_format}")


def create_memory_objects(
    kv_dim: int,
    nl: int,
    tokens_per_object: int,
    hidden_dim: int,
    num_objects: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[torch.Tensor]:
    shape = [kv_dim, nl, tokens_per_object, hidden_dim]
    objects = []
    for _ in range(num_objects):
        if dtype == torch.float8_e4m3fn:
            t = torch.zeros(shape, dtype=torch.bfloat16, device=device)
            t = t.to(dtype)
        else:
            t = torch.zeros(shape, dtype=dtype, device=device)
        if device.type == "cpu":
            t = t.pin_memory()
        objects.append(t)
    return objects


def get_block_data(
    vllm_tensors: list[torch.Tensor],
    engine_kv_format,
    nl: int,
    bs: int,
    nh: int,
    block_idx: int,
) -> list[torch.Tensor]:
    """Extract all layer data for a given block."""
    results = []
    for layer_idx in range(nl):
        if engine_kv_format == FMT_NORMAL:
            results.append(vllm_tensors[layer_idx][:, block_idx, :, :, :].clone())
        elif engine_kv_format == FMT_NORMAL_HND:
            results.append(vllm_tensors[layer_idx][:, block_idx, :, :, :].clone())
        elif engine_kv_format == FMT_CROSS_LAYER:
            results.append(vllm_tensors[0][block_idx, layer_idx, :, :, :, :].clone())
        elif engine_kv_format == FMT_FLASH_INFER:
            results.append(vllm_tensors[layer_idx][block_idx, :, :, :, :].clone())
        elif engine_kv_format == FMT_FLASH_INFER_HND:
            results.append(vllm_tensors[layer_idx][block_idx, :, :, :, :].clone())
        elif engine_kv_format in (FMT_VLLM_FUSED_HND, FMT_VLLM_CS_HND):
            results.append(vllm_tensors[layer_idx][block_idx, :, :, :].clone())
        elif engine_kv_format in (
            FMT_VLLM_FUSED_NHD,
            FMT_VLLM_CS_NHD,
            FMT_SGLANG_COMPONENT,
        ):
            results.append(vllm_tensors[layer_idx][block_idx, :, :, :].clone())
        elif engine_kv_format == FMT_MLA:
            results.append(vllm_tensors[layer_idx][block_idx, :, :].clone())
    return results


# ---------------------------------------------------------------------------
# Kernel call helper
# ---------------------------------------------------------------------------


def call_block_kernel(
    vllm_tensors: list[torch.Tensor],
    mem_objects: list[torch.Tensor],
    block_ids: list[int],
    engine_kv_format,
    direction,
    nl: int,
    nb: int,
    bs: int,
    nh: int,
    hs: int,
    is_mla: bool,
    tokens_per_object: int,
    skip_prefix_n_blocks: int = 0,
) -> None:
    device = vllm_tensors[0].device

    shape_desc = lmcache_native.PageBufferShapeDesc()
    shape_desc.kv_size = 1 if is_mla else 2
    shape_desc.nl = nl
    shape_desc.nb = nb
    shape_desc.bs = bs
    shape_desc.nh = nh
    shape_desc.hs = hs
    shape_desc.element_size = vllm_tensors[0].element_size()

    ptrs = [t.data_ptr() for t in vllm_tensors]
    paged_buffer_ptrs_tensor = torch.tensor(ptrs, dtype=torch.int64, device=device)
    lmcache_objects_ptrs = [m.data_ptr() for m in mem_objects]

    block_ids_gpu = torch.tensor(block_ids, dtype=torch.int64, device=device)
    cuda_ops.multi_layer_block_kv_transfer(
        paged_buffer_ptrs_tensor,
        lmcache_objects_ptrs,
        block_ids_gpu,
        device,
        direction,
        shape_desc,
        tokens_per_object,
        engine_kv_format,
        skip_prefix_n_blocks,
    )


def call_plan_executor(
    vllm_tensors: list[torch.Tensor],
    mem_objects: list[torch.Tensor],
    block_ids: list[int],
    engine_kv_format,
    direction,
    nl: int,
    nb: int,
    bs: int,
    nh: int,
    hs: int,
    is_mla: bool,
    tokens_per_object: int,
    layer_range: tuple[int, int] | None = None,
) -> None:
    """Launch the block kernel through the native plan executor.

    One batch, no staging copies: the device ``mem_objects`` stand in for the
    staging buffers. ``layer_range`` is (first layer, layer count); None moves
    every layer.
    """
    device = vllm_tensors[0].device

    shape_desc = lmcache_native.PageBufferShapeDesc()
    shape_desc.kv_size = 1 if is_mla else 2
    shape_desc.nl = nl
    shape_desc.nb = nb
    shape_desc.bs = bs
    shape_desc.nh = nh
    shape_desc.hs = hs
    shape_desc.element_size = vllm_tensors[0].element_size()

    paged_ptrs = torch.tensor(
        [t.data_ptr() for t in vllm_tensors], dtype=torch.int64, device=device
    )
    block_ids_gpu = torch.tensor(block_ids, dtype=torch.int64, device=device)
    spec = lmcache_native.KernelGroupSpec(
        paged_ptrs.data_ptr(),
        [m.data_ptr() for m in mem_objects],
        shape_desc,
        tokens_per_object,
        engine_kv_format,
        block_ids_gpu.data_ptr(),
        block_ids_gpu.numel(),
    )
    launch = cuda_ops.LaunchVar(0, 0, len(block_ids), len(mem_objects), 0)
    layer_kwargs = (
        {}
        if layer_range is None
        else {"layer_begin": layer_range[0], "layer_count": layer_range[1]}
    )
    cuda_ops.execute_object_group_transfer(
        direction,
        device,
        1 << 30,
        [spec],
        [cuda_ops.BatchStep([], [launch])],
        **layer_kwargs,
    )
    # The executor only enqueues; the pointer tensors must outlive the kernel.
    torch_dev.synchronize()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

NB = 1000
BS = 16
NUM_MEMORY_OBJECTS = 4
TOKENS_PER_OBJECT = 256
BLOCKS_PER_OBJECT = TOKENS_PER_OBJECT // BS  # 16
TOTAL_BLOCKS = NUM_MEMORY_OBJECTS * BLOCKS_PER_OBJECT  # 64


@pytest.mark.parametrize(
    "engine_kv_format,nl,nh,hs,is_mla",
    FORMAT_PARAMS,
    ids=[
        "normal",
        "cross_layer",
        "flash_infer",
        "mla",
        "normal_hnd",
        "flash_infer_hnd",
        "vllm_fused_hnd",
        "vllm_fused_nhd",
        "vllm_cs_hnd",
        "vllm_cs_nhd",
        "sglang_component",
    ],
)
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize(
    "mem_device", [torch_device_type, "cpu"], ids=["mem_gpu", "mem_cpu"]
)
def test_block_transfer_roundtrip(
    engine_kv_format, nl, nh, hs, is_mla, dtype, mem_device
):
    """
    D2H -> H2D roundtrip with different block IDs proves data flows through
    memory objects.
    """
    device = torch.device(torch_device_type)
    mem_dev = torch.device(mem_device)
    kv_dim = 1 if is_mla else 2
    hidden_dim = nh * hs

    # Create tensors
    source_vllm = create_vllm_tensors(
        engine_kv_format, nl, NB, BS, nh, hs, dtype, device
    )
    target_vllm = create_zero_vllm_tensors(
        engine_kv_format, nl, NB, BS, nh, hs, dtype, device
    )
    mem_objects = create_memory_objects(
        kv_dim,
        nl,
        TOKENS_PER_OBJECT,
        hidden_dim,
        NUM_MEMORY_OBJECTS,
        dtype,
        mem_dev,
    )

    # Disjoint block IDs for D2H and H2D
    rng_d2h = random.Random(42)
    block_ids_d2h = rng_d2h.sample(range(NB), TOTAL_BLOCKS)
    excluded = set(block_ids_d2h)
    available = [i for i in range(NB) if i not in excluded]
    rng_h2d = random.Random(123)
    block_ids_h2d = rng_h2d.sample(available, TOTAL_BLOCKS)

    # D2H: source -> mem_objects
    call_block_kernel(
        source_vllm,
        mem_objects,
        block_ids_d2h,
        engine_kv_format,
        lmcache_native.TransferDirection.D2H,
        nl,
        NB,
        BS,
        nh,
        hs,
        is_mla,
        TOKENS_PER_OBJECT,
    )
    torch_dev.synchronize()

    # H2D: mem_objects -> target
    call_block_kernel(
        target_vllm,
        mem_objects,
        block_ids_h2d,
        engine_kv_format,
        lmcache_native.TransferDirection.H2D,
        nl,
        NB,
        BS,
        nh,
        hs,
        is_mla,
        TOKENS_PER_OBJECT,
    )
    torch_dev.synchronize()

    # Verify: target[h2d_block] == source[d2h_block]
    for i in range(TOTAL_BLOCKS):
        src_data = get_block_data(
            source_vllm, engine_kv_format, nl, BS, nh, block_ids_d2h[i]
        )
        tgt_data = get_block_data(
            target_vllm, engine_kv_format, nl, BS, nh, block_ids_h2d[i]
        )
        for layer_idx in range(nl):
            assert torch.equal(src_data[layer_idx], tgt_data[layer_idx]), (
                f"Mismatch at block index {i}, layer {layer_idx}"
            )


@pytest.mark.parametrize("engine_kv_format,nl,nh,hs,is_mla", FORMAT_PARAMS)
@pytest.mark.parametrize("layers_per_launch", [1, 3])
def test_block_transfer_layer_ranges_match_whole_transfer(
    engine_kv_format, nl, nh, hs, is_mla, layers_per_launch
):
    """Launches restricted to consecutive layer ranges move, between them,
    exactly the bytes one whole launch moves, and each moves only its layers.
    """
    device = torch.device(torch_device_type)
    dtype = torch.bfloat16
    kv_dim = 1 if is_mla else 2
    block_ids = random.Random(7).sample(range(NB), TOTAL_BLOCKS)
    ranges = [
        (begin, min(layers_per_launch, nl - begin))
        for begin in range(0, nl, layers_per_launch)
    ]

    def transfer(vllm_tensors, mem_objects, direction, layer_range=None) -> None:
        call_plan_executor(
            vllm_tensors,
            mem_objects,
            block_ids,
            engine_kv_format,
            direction,
            nl,
            NB,
            BS,
            nh,
            hs,
            is_mla,
            TOKENS_PER_OBJECT,
            layer_range=layer_range,
        )

    def new_objects() -> list[torch.Tensor]:
        return create_memory_objects(
            kv_dim, nl, TOKENS_PER_OBJECT, nh * hs, NUM_MEMORY_OBJECTS, dtype, device
        )

    source = create_vllm_tensors(engine_kv_format, nl, NB, BS, nh, hs, dtype, device)

    whole_objects = new_objects()
    transfer(source, whole_objects, lmcache_native.TransferDirection.D2H)
    ranged_objects = new_objects()
    for begin, count in ranges:
        transfer(
            source, ranged_objects, lmcache_native.TransferDirection.D2H, (begin, count)
        )
        for obj in ranged_objects:
            # Objects are [kv, layer, token, hidden]: later layers not yet moved.
            assert not obj[:, begin + count :].any()
    for whole, ranged in zip(whole_objects, ranged_objects, strict=True):
        assert torch.equal(whole, ranged)

    whole_target = create_zero_vllm_tensors(
        engine_kv_format, nl, NB, BS, nh, hs, dtype, device
    )
    transfer(whole_target, whole_objects, lmcache_native.TransferDirection.H2D)
    ranged_target = create_zero_vllm_tensors(
        engine_kv_format, nl, NB, BS, nh, hs, dtype, device
    )
    for begin, count in ranges:
        transfer(
            ranged_target,
            whole_objects,
            lmcache_native.TransferDirection.H2D,
            (begin, count),
        )
        for block_id in block_ids[:4]:
            layers = get_block_data(
                ranged_target, engine_kv_format, nl, BS, nh, block_id
            )
            assert not any(layer.any() for layer in layers[begin + count :])
    for whole, ranged in zip(whole_target, ranged_target, strict=True):
        assert torch.equal(whole, ranged)


def test_plan_executor_clamps_layer_range_to_group():
    """A range that overhangs the group's last layer moves the layers it has,
    and one that starts past it moves nothing; neither is an error, because
    kernel groups of one transfer can differ in layer count."""
    device = torch.device(torch_device_type)
    nl, nh, hs = 4, 8, 128
    dtype = torch.bfloat16
    block_ids = list(range(TOTAL_BLOCKS))
    source = create_vllm_tensors(FMT_NORMAL, nl, NB, BS, nh, hs, dtype, device)
    mem_objects = create_memory_objects(
        2, nl, TOKENS_PER_OBJECT, nh * hs, NUM_MEMORY_OBJECTS, dtype, device
    )
    for layer_range in [(nl, 1), (3, 5)]:
        call_plan_executor(
            source,
            mem_objects,
            block_ids,
            FMT_NORMAL,
            lmcache_native.TransferDirection.D2H,
            nl,
            NB,
            BS,
            nh,
            hs,
            False,
            TOKENS_PER_OBJECT,
            layer_range=layer_range,
        )
        for obj in mem_objects:
            assert not obj[:, :3].any()
            assert obj[:, 3].any() == (layer_range == (3, 5))


@pytest.mark.parametrize(
    "engine_kv_format,nl,nh,hs,is_mla",
    FORMAT_PARAMS,
    ids=[
        "normal",
        "cross_layer",
        "flash_infer",
        "mla",
        "normal_hnd",
        "flash_infer_hnd",
        "vllm_fused_hnd",
        "vllm_fused_nhd",
        "vllm_cs_hnd",
        "vllm_cs_nhd",
        "sglang_component",
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=["bf16"])
def test_block_transfer_skip_prefix(engine_kv_format, nl, nh, hs, is_mla, dtype):
    """Verify skip_prefix_n_blocks=4 skips the first 4 blocks globally."""
    device = torch.device(torch_device_type)
    kv_dim = 1 if is_mla else 2
    hidden_dim = nh * hs
    skip = 4

    source_vllm = create_vllm_tensors(
        engine_kv_format, nl, NB, BS, nh, hs, dtype, device
    )
    target_vllm = create_zero_vllm_tensors(
        engine_kv_format, nl, NB, BS, nh, hs, dtype, device
    )
    mem_objects = create_memory_objects(
        kv_dim,
        nl,
        TOKENS_PER_OBJECT,
        hidden_dim,
        NUM_MEMORY_OBJECTS,
        dtype,
        device,
    )

    rng_d2h = random.Random(42)
    block_ids_d2h = rng_d2h.sample(range(NB), TOTAL_BLOCKS)
    excluded = set(block_ids_d2h)
    available = [i for i in range(NB) if i not in excluded]
    rng_h2d = random.Random(123)
    block_ids_h2d = rng_h2d.sample(available, TOTAL_BLOCKS)

    # D2H with skip
    call_block_kernel(
        source_vllm,
        mem_objects,
        block_ids_d2h,
        engine_kv_format,
        lmcache_native.TransferDirection.D2H,
        nl,
        NB,
        BS,
        nh,
        hs,
        is_mla,
        TOKENS_PER_OBJECT,
        skip_prefix_n_blocks=skip,
    )
    torch_dev.synchronize()

    # H2D with skip
    call_block_kernel(
        target_vllm,
        mem_objects,
        block_ids_h2d,
        engine_kv_format,
        lmcache_native.TransferDirection.H2D,
        nl,
        NB,
        BS,
        nh,
        hs,
        is_mla,
        TOKENS_PER_OBJECT,
        skip_prefix_n_blocks=skip,
    )
    torch_dev.synchronize()

    # Non-skipped blocks should match
    for i in range(skip, TOTAL_BLOCKS):
        src_data = get_block_data(
            source_vllm, engine_kv_format, nl, BS, nh, block_ids_d2h[i]
        )
        tgt_data = get_block_data(
            target_vllm, engine_kv_format, nl, BS, nh, block_ids_h2d[i]
        )
        for layer_idx in range(nl):
            assert torch.equal(src_data[layer_idx], tgt_data[layer_idx]), (
                f"Mismatch at block index {i}, layer {layer_idx}"
            )

    # Skipped blocks in target should remain zero
    for i in range(skip):
        tgt_data = get_block_data(
            target_vllm, engine_kv_format, nl, BS, nh, block_ids_h2d[i]
        )
        for layer_idx in range(nl):
            block = tgt_data[layer_idx]
            if block.dtype == torch.float8_e4m3fn:
                block = block.to(torch.float32)
            assert block.abs().sum().item() == 0, (
                f"Skipped block {i}, layer {layer_idx} is not zero"
            )


# ---------------------------------------------------------------------------
# Large-block content-size case (e.g., DeepSeek indexer k-cache): NH == 1 and
# BS much larger than one thread block can cover with a single token slice,
# exercising the blockDim.z token partitioning in the transfer kernel. This
# geometry cannot reuse FORMAT_PARAMS because the tests above hard-code
# BS = 16 and TOKENS_PER_OBJECT = 256, while the kernel requires
# blocks_per_object * bs == lmcache_chunk_size (so here one engine block
# fills a whole memory object).
# ---------------------------------------------------------------------------

LARGE_BLOCK_NL = 20
LARGE_BLOCK_NH = 1
LARGE_BLOCK_BS = 1536
LARGE_BLOCK_CS = 576
# Keep NB small: each layer tensor is [NB, 1, 1536, 576] and there are
# source + target copies of LARGE_BLOCK_NL layers on the GPU.
LARGE_BLOCK_NB = 8
LARGE_BLOCK_TOKENS_PER_OBJECT = LARGE_BLOCK_BS  # one engine block per object
LARGE_BLOCK_TOTAL_BLOCKS = NUM_MEMORY_OBJECTS


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize(
    "mem_device", [torch_device_type, "cpu"], ids=["mem_gpu", "mem_cpu"]
)
def test_block_transfer_roundtrip_large_block(dtype, mem_device):
    """
    D2H -> H2D roundtrip for the content-size HND format (NL_X_NB_NH_BS_CS)
    with a single head and a large block size (NH=1, BS=1536, CS=576).

    Unlike the BS=16 cases above, this launches the kernel with multiple
    z-slices per thread block, so it verifies the strided token loop copies
    every token exactly once.
    """
    device = torch.device(torch_device_type)
    mem_dev = torch.device(mem_device)
    kv_dim = 1  # content-size formats transfer with kv_size == 1
    hidden_dim = LARGE_BLOCK_NH * LARGE_BLOCK_CS

    source_vllm = create_vllm_tensors(
        FMT_VLLM_CS_HND,
        LARGE_BLOCK_NL,
        LARGE_BLOCK_NB,
        LARGE_BLOCK_BS,
        LARGE_BLOCK_NH,
        LARGE_BLOCK_CS,
        dtype,
        device,
    )
    target_vllm = create_zero_vllm_tensors(
        FMT_VLLM_CS_HND,
        LARGE_BLOCK_NL,
        LARGE_BLOCK_NB,
        LARGE_BLOCK_BS,
        LARGE_BLOCK_NH,
        LARGE_BLOCK_CS,
        dtype,
        device,
    )
    mem_objects = create_memory_objects(
        kv_dim,
        LARGE_BLOCK_NL,
        LARGE_BLOCK_TOKENS_PER_OBJECT,
        hidden_dim,
        NUM_MEMORY_OBJECTS,
        dtype,
        mem_dev,
    )

    # Disjoint block IDs for D2H and H2D
    rng_d2h = random.Random(42)
    block_ids_d2h = rng_d2h.sample(range(LARGE_BLOCK_NB), LARGE_BLOCK_TOTAL_BLOCKS)
    excluded = set(block_ids_d2h)
    available = [i for i in range(LARGE_BLOCK_NB) if i not in excluded]
    rng_h2d = random.Random(123)
    block_ids_h2d = rng_h2d.sample(available, LARGE_BLOCK_TOTAL_BLOCKS)

    # D2H: source -> mem_objects
    call_block_kernel(
        source_vllm,
        mem_objects,
        block_ids_d2h,
        FMT_VLLM_CS_HND,
        lmcache_native.TransferDirection.D2H,
        LARGE_BLOCK_NL,
        LARGE_BLOCK_NB,
        LARGE_BLOCK_BS,
        LARGE_BLOCK_NH,
        LARGE_BLOCK_CS,
        True,
        LARGE_BLOCK_TOKENS_PER_OBJECT,
    )
    torch_dev.synchronize()

    # H2D: mem_objects -> target
    call_block_kernel(
        target_vllm,
        mem_objects,
        block_ids_h2d,
        FMT_VLLM_CS_HND,
        lmcache_native.TransferDirection.H2D,
        LARGE_BLOCK_NL,
        LARGE_BLOCK_NB,
        LARGE_BLOCK_BS,
        LARGE_BLOCK_NH,
        LARGE_BLOCK_CS,
        True,
        LARGE_BLOCK_TOKENS_PER_OBJECT,
    )
    torch_dev.synchronize()

    # Verify: target[h2d_block] == source[d2h_block]
    for i in range(LARGE_BLOCK_TOTAL_BLOCKS):
        src_data = get_block_data(
            source_vllm,
            FMT_VLLM_CS_HND,
            LARGE_BLOCK_NL,
            LARGE_BLOCK_BS,
            LARGE_BLOCK_NH,
            block_ids_d2h[i],
        )
        tgt_data = get_block_data(
            target_vllm,
            FMT_VLLM_CS_HND,
            LARGE_BLOCK_NL,
            LARGE_BLOCK_BS,
            LARGE_BLOCK_NH,
            block_ids_h2d[i],
        )
        for layer_idx in range(LARGE_BLOCK_NL):
            assert torch.equal(src_data[layer_idx], tgt_data[layer_idx]), (
                f"Mismatch at block index {i}, layer {layer_idx}"
            )
