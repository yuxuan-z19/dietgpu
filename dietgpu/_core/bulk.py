# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Batch ANS tensor API: full buffer control, size bounds, block-size tuning,
and the host-side bytes containers.

This is the tensor-level data path (``compress_data`` / ``decompress_data``
families) plus the ``compress_to_bytes`` / ``decompress_from_bytes``
convenience that frames archives into self-describing DGPC containers. The
container layout itself lives in dietgpu._core.container; the automatic one-call
policy lives in dietgpu._api.strategies; composable chains live in
dietgpu._api.pipeline.
Everything here is re-exported at the package top level.
"""

import torch
from torch import Tensor

from dietgpu._core import container as _fmt

__all__ = [
    "compress_data",
    "compress_data_simple",
    "compress_data_split_size",
    "compress_to_bytes",
    "decompress_data",
    "decompress_data_simple",
    "decompress_data_split_size",
    "decompress_from_bytes",
    "max_any_compressed_output_size",
    "max_any_compressed_size",
    "max_float_compressed_output_size",
    "max_float_compressed_size",
    "max_uncompressed_size",
    "measure_block_size",
    "register_v3_decoder",
]

# ---------------------------------------------------------------------------
# v3 (Pipeline) container decoding hook.
#
# decompress_from_bytes must dispatch DGPC v3 containers to the Pipeline
# runtime, which lives in dietgpu._api.pipeline -- a higher layer. To keep
# _core free of any upward dependency on _api (and thus free of the
# bulk <-> pipeline import cycle), the decoder is injected here instead of
# imported: _api.pipeline registers it at import time via register_v3_decoder.
# The package facade imports _api.pipeline, so the hook is always set before
# any public decompress_from_bytes call.
# ---------------------------------------------------------------------------
_v3_decoder = None


def register_v3_decoder(fn) -> None:
    """Register the DGPC v3 container decoder (called by _api.pipeline).

    ``fn`` has the same signature as :func:`decompress_from_bytes` and returns
    the restored tensors. This is the single downward-injection point that
    lets the core container reader dispatch v3 without importing _api.
    """
    global _v3_decoder
    _v3_decoder = fn


# ============================================================================
# Size bounds
# ============================================================================


def max_float_compressed_output_size(ts: list[Tensor]) -> tuple[int, int]:
    """
    Calculate the maximum compressed output size for float tensors.

    Args:
        ts: List of input tensors (must all have the same dtype)

    Returns:
        Tuple of (batch_size, max_compressed_size)
    """
    return torch.ops.dietgpu.max_float_compressed_output_size(ts)


def max_float_compressed_size(dtype: Tensor, size: int) -> int:
    """
    Calculate the maximum compressed size for a float tensor.

    Args:
        dtype: A tensor representing the dtype
        size: Number of elements

    Returns:
        Maximum compressed size in bytes
    """
    return torch.ops.dietgpu.max_float_compressed_size(dtype, size)


def max_any_compressed_output_size(
    ts: list[Tensor], block_size: int = 4096
) -> tuple[int, int]:
    """
    Calculate the maximum compressed output size for any tensor type.

    Args:
        ts: List of input tensors
        block_size: Bytes per block (4096, 8192 or 32768); must match the
            block_size passed to compress_data. A larger block lowers the bound.

    Returns:
        Tuple of (batch_size, max_compressed_size)
    """
    return torch.ops.dietgpu.max_any_compressed_output_size(ts, block_size)


def max_any_compressed_size(bytes: int, block_size: int = 4096) -> int:
    """
    Calculate the maximum compressed size for given bytes.

    Args:
        bytes: Number of bytes
        block_size: Bytes per block (4096, 8192 or 32768); must match the
            block_size passed to compress_data. A larger block lowers the bound.

    Returns:
        Maximum compressed size in bytes
    """
    return torch.ops.dietgpu.max_any_compressed_size(bytes, block_size)


def max_uncompressed_size(block_size: int = 4096) -> int:
    """
    Largest byte count a single batch member may have.

    The archive's size fields are int32, so above this compression raises. Split
    larger inputs into several members and pass them as a list to
    :func:`compress_data`; each member gets its own ANS table, so sharding costs
    nothing in ratio. For the float path the limit is in *words* and is tighter,
    since raw mantissa bytes are stored on top of the ANS portion.

    Args:
        block_size: Bytes per block (4096, 8192 or 32768). A larger block raises
            the per-member cap (fewer blocks, less per-block overhead against the
            int32 ceiling). Must match the block_size used for compression.

    Returns:
        Maximum uncompressed bytes per batch member
    """
    return torch.ops.dietgpu.max_uncompressed_size(block_size)


# ============================================================================
# Compression
# ============================================================================


def compress_data(
    compress_as_float: bool,
    ts_in: list[Tensor],
    checksum: bool = False,
    temp_mem: Tensor | None = None,
    out_compressed: Tensor | None = None,
    out_compressed_bytes: Tensor | None = None,
    single_kernel: bool = False,
    block_size: int = 4096,
    histogram: Tensor | None = None,
) -> tuple[Tensor, Tensor, int]:
    """
    Compress a batch of tensors.

    Args:
        compress_as_float: If True, compress as float data (requires float16, bfloat16, or float32)
        ts_in: List of input tensors to compress
        checksum: Whether to include checksum in compressed data
        temp_mem: Optional temporary memory buffer (uint8 tensor on CUDA)
        out_compressed: Optional pre-allocated output buffer for compressed data
        out_compressed_bytes: Optional pre-allocated output buffer for compressed sizes
        single_kernel: Compress in one cooperative kernel launch instead of the
            default three (byte path) or four (float path). Faster for batch
            members up to ~16 MiB, slower above that, and it holds the whole
            device while running. Falls back with a one-time warning where a
            cooperative launch is not possible. See "Usage notes" in README.md
            for the trade-off. Only applies at the default block_size.
        block_size: Bytes per compression block on the byte path
            (compress_as_float=False); one of 4096, 8192, 32768. Defaults to
            4096. A larger block amortizes the per-block header and improves the
            ratio most on sparse data, at the cost of decode latency (and, on
            small inputs, decode parallelism). Use measure_block_size() to pick
            one for representative data. The float path requires the default
            4096. The size is recorded in the archive, so decompression needs no
            block_size argument.
        histogram: Optional pre-calculated symbol counts, byte path only
            (compress_as_float=False): an int32 CUDA tensor of shape
            [len(ts_in), 256] whose row i is the exact byte histogram of
            ts_in[i] (e.g. torch.bincount(t.view(torch.uint8).reshape(-1),
            minlength=256).to(torch.int32)). Skips the encoder's histogram
            kernel, which pays
            off when the counts are already available or reused across calls.
            The counts must match the data exactly: a symbol present in the
            data but absent from the histogram gets probability zero and
            corrupts the archive. Supplying a histogram also disables
            single_kernel (the cooperative kernel computes its own statistics).

    Returns:
        Tuple of:
            - compressed_data: 2D uint8 tensor of shape [batch_size, max_compressed_size]
            - compressed_sizes: 1D int32 tensor of shape [batch_size] with actual compressed sizes
            - temp_mem_usage: Amount of temporary memory used in bytes

    Example:
        >>> import torch
        >>> import dietgpu
        >>> dev = torch.device("cuda:0")
        >>> tensors = [torch.randn(1000, dtype=torch.float16, device=dev) for _ in range(3)]
        >>> comp, sizes, mem_usage = dietgpu.compress_data(True, tensors, checksum=True)
    """
    return torch.ops.dietgpu.compress_data(
        compress_as_float,
        ts_in,
        checksum,
        temp_mem,
        out_compressed,
        out_compressed_bytes,
        single_kernel,
        block_size,
        histogram,
    )


def compress_data_split_size(
    compress_as_float: bool,
    t_in: Tensor,
    t_in_split_sizes: Tensor,
    checksum: bool = False,
    temp_mem: Tensor | None = None,
    out_compressed: Tensor | None = None,
    out_compressed_bytes: Tensor | None = None,
    single_kernel: bool = False,
    block_size: int = 4096,
) -> tuple[list[Tensor], Tensor, int]:
    """
    Compress a single tensor by splitting it into multiple parts.

    Args:
        compress_as_float: If True, compress as float data
        t_in: Input tensor to compress
        t_in_split_sizes: 1D int32 tensor on CPU with sizes for each split
        checksum: Whether to include checksum in compressed data
        temp_mem: Optional temporary memory buffer (uint8 tensor on CUDA)
        out_compressed: Optional pre-allocated output buffer for compressed data
        out_compressed_bytes: Optional pre-allocated output buffer for compressed sizes
        single_kernel: Single cooperative launch instead of the default several;
            see :func:`compress_data` for when that helps and when it does not

    Returns:
        Tuple of:
            - compressed_data_list: List of 1D uint8 tensors, one per split
            - compressed_sizes: 1D int32 tensor with actual compressed sizes
            - temp_mem_usage: Amount of temporary memory used in bytes

    Example:
        >>> import torch
        >>> import dietgpu
        >>> dev = torch.device("cuda:0")
        >>> t = torch.randn(10000, dtype=torch.float16, device=dev)
        >>> splits = torch.tensor([3000, 4000, 3000], dtype=torch.int32)
        >>> comp_list, sizes, mem = dietgpu.compress_data_split_size(True, t, splits)
    """
    return torch.ops.dietgpu.compress_data_split_size(
        compress_as_float,
        t_in,
        t_in_split_sizes,
        checksum,
        temp_mem,
        out_compressed,
        out_compressed_bytes,
        single_kernel,
        block_size,
    )


def compress_data_simple(
    compress_as_float: bool,
    ts_in: list[Tensor],
    checksum: bool = False,
    temp_mem: int = _fmt.DEFAULT_TEMP_MEM,
    single_kernel: bool = False,
    block_size: int = 4096,
) -> list[Tensor]:
    """
    Simple compression API that returns individual compressed tensors.

    Args:
        compress_as_float: If True, compress as float data
        ts_in: List of input tensors to compress
        checksum: Whether to include checksum in compressed data
        temp_mem: Optional temporary memory size in bytes (default: 64MB)
        single_kernel: Single cooperative launch instead of the default several;
            see :func:`compress_data` for when that helps and when it does not
        block_size: Bytes per block on the byte path (4096, 8192 or 32768);
            see :func:`compress_data`. The float path requires the default 4096.

    Returns:
        List of 1D uint8 tensors, one per input tensor

    Example:
        >>> import torch
        >>> import dietgpu
        >>> dev = torch.device("cuda:0")
        >>> tensors = [torch.randn(1000, dtype=torch.bfloat16, device=dev)]
        >>> compressed = dietgpu.compress_data_simple(True, tensors)
    """
    return torch.ops.dietgpu.compress_data_simple(
        compress_as_float, ts_in, checksum, temp_mem, single_kernel, block_size
    )


# ============================================================================
# Decompression
# ============================================================================


def decompress_data(
    compress_as_float: bool,
    ts_in: list[Tensor],
    ts_out: list[Tensor],
    checksum: bool = False,
    temp_mem: Tensor | None = None,
    out_status: Tensor | None = None,
    out_decompressed_words: Tensor | None = None,
) -> int:
    """
    Decompress a batch of compressed tensors.

    Args:
        compress_as_float: If True, decompress as float data
        ts_in: List of compressed uint8 tensors
        ts_out: List of output tensors (pre-allocated with correct dtype and size)
        checksum: Whether to verify checksum
        temp_mem: Optional temporary memory buffer (uint8 tensor on CUDA)
        out_status: Optional 1D uint8 tensor to store decompression status (1 byte per tensor)
        out_decompressed_words: Optional 1D int32 tensor to store decompressed sizes

    Returns:
        Amount of temporary memory used in bytes

    Example:
        >>> import torch
        >>> import dietgpu
        >>> dev = torch.device("cuda:0")
        >>> # Assuming comp is compressed data from compress_data
        >>> out_tensors = [torch.empty(1000, dtype=torch.float16, device=dev)]
        >>> mem_usage = dietgpu.decompress_data(True, comp, out_tensors, checksum=True)
    """
    return torch.ops.dietgpu.decompress_data(
        compress_as_float,
        ts_in,
        ts_out,
        checksum,
        temp_mem,
        out_status,
        out_decompressed_words,
    )


def decompress_data_split_size(
    compress_as_float: bool,
    ts_in: list[Tensor],
    t_out: Tensor,
    t_out_split_sizes: Tensor,
    checksum: bool = False,
    temp_mem: Tensor | None = None,
    out_status: Tensor | None = None,
    out_decompressed_words: Tensor | None = None,
) -> int:
    """
    Decompress multiple compressed tensors into a single output tensor.

    Args:
        compress_as_float: If True, decompress as float data
        ts_in: List of compressed uint8 tensors
        t_out: Output tensor (pre-allocated with correct dtype and total size)
        t_out_split_sizes: 1D int32 tensor on CPU with original split sizes
        checksum: Whether to verify checksum
        temp_mem: Optional temporary memory buffer (uint8 tensor on CUDA)
        out_status: Optional 1D uint8 tensor to store decompression status
        out_decompressed_words: Optional 1D int32 tensor to store decompressed sizes

    Returns:
        Amount of temporary memory used in bytes

    Example:
        >>> import torch
        >>> import dietgpu
        >>> dev = torch.device("cuda:0")
        >>> # Assuming comp_list is from compress_data_split_size
        >>> out = torch.empty(10000, dtype=torch.float16, device=dev)
        >>> splits = torch.tensor([3000, 4000, 3000], dtype=torch.int32)
        >>> mem = dietgpu.decompress_data_split_size(True, comp_list, out, splits)
    """
    return torch.ops.dietgpu.decompress_data_split_size(
        compress_as_float,
        ts_in,
        t_out,
        t_out_split_sizes,
        checksum,
        temp_mem,
        out_status,
        out_decompressed_words,
    )


def decompress_data_simple(
    compress_as_float: bool,
    ts_in: list[Tensor],
    checksum: bool = False,
    temp_mem: int = _fmt.DEFAULT_TEMP_MEM,
) -> list[Tensor]:
    """
    Simple decompression API that automatically allocates output tensors.

    Args:
        compress_as_float: If True, decompress as float data
        ts_in: List of compressed uint8 tensors
        checksum: Whether to verify checksum
        temp_mem: Optional temporary memory size in bytes (default: 64MB)

    Returns:
        List of decompressed tensors with appropriate dtypes and sizes

    Example:
        >>> import torch
        >>> import dietgpu
        >>> # Assuming comp is compressed data
        >>> decompressed = dietgpu.decompress_data_simple(True, comp)
    """
    return torch.ops.dietgpu.decompress_data_simple(
        compress_as_float, ts_in, checksum, temp_mem
    )


# ============================================================================
# Block-size tuning
# ============================================================================


def measure_block_size(
    ts_in: list[Tensor],
    checksum: bool = False,
    temp_mem: Tensor | None = None,
    iters: int = 10,
    block_sizes: tuple[int, ...] = (4096, 8192, 32768),
    max_decode_slowdown: float = 1.25,
) -> dict:
    """Measure compression ratio and encode/decode latency per block size.

    A tuning aid for the opt-in ``block_size`` argument of :func:`compress_data`
    (byte path only). Runs a real compress + decompress round trip at each
    candidate block size on the given representative tensors and reports the
    archive ratio and median wall-clock latency, so you can pick a size and pass
    it yourself. Nothing changes by default: if you never call this, compression
    keeps using 4096.

    The recommendation is the smallest-archive block size whose decode latency
    stays within ``max_decode_slowdown`` x the 4096 decode latency. Lower
    ``max_decode_slowdown`` (e.g. 1.0) for latency-bound callers; raise it for
    bandwidth-bound callers shipping large sparse tensors over a slow link.
    Small inputs usually keep 4096: a large block starves the decode grid of
    warps there even when the data is sparse.

    Args:
        ts_in: Representative non-empty CUDA tensors (byte path; any dtype,
            consumed as raw bytes). Use the shapes/distributions you will
            compress in production.
        checksum: Include checksum in the measured round trips.
        temp_mem: Optional scratch buffer (uint8 CUDA). Allocated automatically
            if None.
        iters: Timed iterations per block size (median reported).
        block_sizes: Candidate block sizes to measure (each must be supported).
        max_decode_slowdown: Decode-latency tolerance vs 4096 for the
            recommendation.

    Returns:
        dict with:
          - "measurements": {block_size: {"ratio", "compress_us",
            "decompress_us", "compressed_bytes", "uncompressed_bytes"}}
          - "recommended": the recommended block_size (int)
          - "baseline_block_size": 4096
    """
    import statistics
    import time

    if not ts_in:
        raise ValueError("measure_block_size needs at least one tensor")
    dev = ts_in[0].device
    for t in ts_in:
        if t.device.type != "cuda" or t.device != dev or not t.is_contiguous():
            raise ValueError("all tensors must be contiguous CUDA on one device")

    total_bytes = sum(t.numel() * t.element_size() for t in ts_in)
    if temp_mem is None:
        temp_mem = torch.empty(
            int(total_bytes * 1.3) + (1 << 20), dtype=torch.uint8, device=dev
        )

    outs = [
        torch.empty(t.numel() * t.element_size(), dtype=torch.uint8, device=dev)
        for t in ts_in
    ]
    refs = [t.reshape(-1).view(torch.uint8) for t in ts_in]

    def _median(fn):
        torch.cuda.synchronize()
        samples = []
        for _ in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e6)
        return statistics.median(samples)

    measurements = {}
    for bs in block_sizes:
        comp, sizes, _ = compress_data(False, ts_in, checksum, temp_mem, block_size=bs)
        sizes_cpu = sizes.cpu()
        archives = [
            comp[i].narrow(0, 0, int(sizes_cpu[i])).clone() for i in range(len(ts_in))
        ]
        compressed_bytes = int(sizes_cpu.sum().item())

        # warmup + correctness check at this block size
        decompress_data(False, archives, outs, checksum, temp_mem)
        torch.cuda.synchronize()
        for out, ref in zip(outs, refs):
            if not torch.equal(out, ref):
                raise RuntimeError(f"round-trip mismatch at block_size={bs}")

        comp_us = _median(
            lambda bs=bs: compress_data(False, ts_in, checksum, temp_mem, block_size=bs)
        )
        dec_us = _median(
            lambda archives=archives: decompress_data(
                False, archives, outs, checksum, temp_mem
            )
        )
        measurements[bs] = {
            "ratio": compressed_bytes / total_bytes,
            "compress_us": comp_us,
            "decompress_us": dec_us,
            "compressed_bytes": compressed_bytes,
            "uncompressed_bytes": total_bytes,
        }

    baseline = 4096 if 4096 in measurements else min(measurements)
    base_dec = measurements[baseline]["decompress_us"]
    eligible = [
        bs
        for bs, m in measurements.items()
        if m["decompress_us"] <= max_decode_slowdown * base_dec
    ]
    recommended = min(eligible, key=lambda bs: measurements[bs]["ratio"])

    return {
        "measurements": measurements,
        "recommended": recommended,
        "baseline_block_size": baseline,
    }


# ============================================================================
# Byte-string serialization (host-side containers)
# ============================================================================

# compress_data* returns archives as CUDA tensors; persisting them (checkpoint
# files, object stores, anything that speaks Python bytes) means trimming each
# row to its reported size, copying to host, and remembering the dtype/shape the
# byte path does not record. These two helpers do all of that: compress_to_bytes
# wraps the archives in a small self-describing container, and
# decompress_from_bytes restores the original tensors -- dtype and shape
# included -- on any device. The container layout itself (DGPC v1/v2/v3) lives
# in dietgpu._core.container, the single source of truth shared with the Pipeline.


def _trim_archives(comp: Tensor, sizes: Tensor) -> list[Tensor]:
    """Trim each row of a compressed matrix to its reported size (a copy)."""
    sc = sizes.cpu()
    return [comp[i].narrow(0, 0, int(sc[i])).clone() for i in range(comp.shape[0])]


def compress_to_bytes(
    compress_as_float: bool,
    ts_in: list[Tensor],
    checksum: bool = False,
    temp_mem: int = _fmt.DEFAULT_TEMP_MEM,
) -> bytes:
    """Compress a batch of tensors into a single self-describing ``bytes`` object.

    A host-side convenience over :func:`compress_data_simple`: the archives are
    trimmed to their reported sizes, copied to host, and packed behind a small
    header recording each member's dtype and shape, so
    :func:`decompress_from_bytes` restores the original tensors exactly. Useful
    for checkpoints and any storage that speaks Python bytes rather than CUDA
    tensors.

    Args:
        compress_as_float: If True, use the float codec (float16 / bfloat16 /
            float32, all one dtype); if False, the byte codec (any dtype).
        ts_in: Non-empty list of CUDA tensors on one device. Non-contiguous
            inputs are copied to contiguous form first. Empty tensors are
            allowed and round-trip as metadata-only members.
        checksum: Include checksums in the underlying ANS archives.
        temp_mem: Scratch size in bytes, as in :func:`compress_data_simple`.

    Returns:
        A ``bytes`` container for :func:`decompress_from_bytes`. The container
        adds a few dozen bytes per member on top of the archives themselves.
    """
    if not ts_in:
        raise ValueError("compress_to_bytes needs at least one tensor")
    ts_in = [t.contiguous() for t in ts_in]
    archives = compress_data_simple(compress_as_float, ts_in, checksum, temp_mem)
    return _fmt.write_v2(ts_in, archives, compress_as_float, checksum)


def decompress_from_bytes(
    data: bytes,
    checksum: bool = False,
    temp_mem: int = _fmt.DEFAULT_TEMP_MEM,
    device: torch.device | str = "cuda",
) -> list[Tensor]:
    """Decompress a container produced by :func:`compress_to_bytes`.

    Args:
        data: The container bytes.
        checksum: Verify checksums (must match the compression setting).
        temp_mem: Scratch size in bytes, as in :func:`decompress_data_simple`.
        device: Device for the restored tensors. Decompression itself always
            runs on a CUDA device; with a non-CUDA device the results are
            copied there afterwards.

    Returns:
        The original tensors, with their dtypes and shapes restored.
    """
    if len(data) < _fmt.HEADER.size:
        raise ValueError("truncated dietgpu bytes container (header)")
    magic, version, _flags, _num_members = _fmt.HEADER.unpack_from(data)
    if magic != _fmt.MAGIC:
        raise ValueError("not a dietgpu bytes container (bad magic)")
    if version == 3:
        # Pipeline containers carry transform chains. The decoder is injected
        # by _api.pipeline at import time (see register_v3_decoder above), so
        # _core never imports _api and the bulk <-> pipeline cycle is gone.
        if _v3_decoder is None:
            raise RuntimeError(
                "DGPC v3 decoder not registered; import dietgpu (the package "
                "facade loads dietgpu._api.pipeline, which registers it) "
                "before calling decompress_from_bytes on a v3 container"
            )
        return _v3_decoder(data, checksum, temp_mem, device)

    compress_as_float, archives_cpu, metas = _fmt.read_legacy(data, checksum)
    if not archives_cpu:
        return []
    dev = torch.device(device)
    cuda_dev = _fmt.cuda_device(dev)
    archives = [a.to(cuda_dev) for a in archives_cpu]
    outs = decompress_data_simple(compress_as_float, archives, checksum, temp_mem)
    restored = []
    for out, (dtype, shape, unc_bytes) in zip(outs, metas, strict=True):
        if not compress_as_float:
            # The byte path decodes to flat uint8; reinterpret, then reshape.
            out = out.view(dtype)
        if unc_bytes and out.numel() * out.element_size() != unc_bytes:
            raise ValueError("decoded size disagrees with the container metadata")
        restored.append(out.reshape(shape).to(dev))
    return restored
