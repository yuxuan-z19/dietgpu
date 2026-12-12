# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
DietGPU: GPU-accelerated compression library for PyTorch.

This module provides efficient compression/decompression operations for tensors
on CUDA devices, supporting float16, bfloat16, float32, and arbitrary byte data.
"""

import os
import struct
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _metadata_version
from pathlib import Path

import torch
from torch import Tensor

from dietgpu import learned

# Package version, read from the installed distribution metadata so that it is
# spelled out in exactly one place (pyproject.toml). A source checkout that was
# never installed has no metadata to read, which is not worth failing an import
# over.
try:
    __version__ = _metadata_version("dietgpu")
except PackageNotFoundError:
    __version__ = "unknown"


# Load the C++ library
def _load_library() -> None:
    """Load the dietgpu C++ library."""
    # Try to find the library in common locations
    search_paths = []

    # 1. Environment variable (for custom builds)
    if "DIETGPU_BUILD_PATH" in os.environ:
        build_path = Path(os.environ["DIETGPU_BUILD_PATH"])
        search_paths.append(build_path / "lib/libdietgpu.so")

    # 2. Installed package location (when installed via pip/uv)
    current_dir = Path(__file__).parent
    search_paths.extend(
        [
            current_dir / "libdietgpu.so",  # Direct install in package dir
            current_dir / "lib/libdietgpu.so",  # Installed with lib subdirectory
        ]
    )

    # 3. Development build locations
    search_paths.extend(
        [
            current_dir / "build/lib/libdietgpu.so",
            current_dir.parent / "build/lib/libdietgpu.so",
            Path("build/lib/libdietgpu.so"),
        ]
    )

    # 4. scikit-build-core build directory (build/cp*/lib/)
    project_root = current_dir.parent
    search_paths.extend(project_root.glob("build/cp*/lib/libdietgpu.so"))

    # Try to load the library
    for lib_path in search_paths:
        if lib_path.exists():
            torch.ops.load_library(str(lib_path))
            return

    # If not found, raise an error with helpful message
    raise RuntimeError(
        "Cannot find libdietgpu.so. Please either:\n"
        "1. Install the package: pip install -e . (or uv pip install -e .)\n"
        "2. Build manually: mkdir build && cd build && cmake .. && make\n"
        "3. Set DIETGPU_BUILD_PATH environment variable"
    )


# Load library on import
_load_library()


# ============================================================================
# Utility Functions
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
# Compression Functions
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
    temp_mem: int = 67108864,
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
# Decompression Functions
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
    temp_mem: int = 67108864,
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
# 2:4 structured sparsity codec
# ============================================================================

# NVIDIA Ampere+ sparse tensor cores use 2:4 sparsity: in every aligned group of
# 4 elements exactly 2 are zero. Such a tensor is fully described by a pattern
# index per group (which 2 of the 4 positions are non-zero: C(4,2)=6 patterns,
# log2(6)=2.585 bits) plus the 2 non-zero bytes per group. Encoding those two
# streams separately -- each with its own ANS table -- beats feeding the whole
# zero-laden byte stream to one table: measured ~0.515x vs ~0.584x on e4m3 2:4
# data with random patterns (~12% smaller); the gain varies with the non-zero
# byte distribution. This is a transform layer over the byte ANS codec; it does
# not change the ANS archive format.

# index (0..5) -> 4-bit mask of the non-zero positions within a group of 4
_IDX2MASK = (3, 5, 6, 9, 10, 12)  # 0011,0101,0110,1001,1010,1100
# mask (0..15) -> index, 255 for masks that are not exactly-2-of-4
_MASK2IDX = tuple(_IDX2MASK.index(m) if m in _IDX2MASK else 255 for m in range(16))
# popcount for 0..15 (rank of a set bit = number of set bits below it)
_POPCOUNT = tuple((m).bit_count() for m in range(16))

_24_MAGIC = b"24SP"
_24_VERSION = 1
_24_HEADER = struct.Struct("<4sBQII")  # magic, version, numel, meta_size, nz_size


def _pack_2to4(x: Tensor) -> tuple[Tensor, Tensor]:
    """Split a 2:4-sparse byte stream into (pattern indices, non-zero bytes)."""
    g = x.reshape(-1, 4)
    nz = g != 0
    if not bool(torch.all(nz.sum(dim=1) == 2)):
        raise ValueError(
            "input is not 2:4 sparse: every aligned group of 4 bytes must have "
            "exactly 2 non-zeros"
        )
    mask = (
        nz[:, 0].to(torch.uint8)
        | (nz[:, 1].to(torch.uint8) << 1)
        | (nz[:, 2].to(torch.uint8) << 2)
        | (nz[:, 3].to(torch.uint8) << 3)
    )
    lut = torch.tensor(_MASK2IDX, dtype=torch.uint8, device=x.device)
    meta = lut[mask.to(torch.int64)]
    nonzero = g[nz]  # row-major: group 0's two non-zeros, then group 1's, ...
    return meta.contiguous(), nonzero.contiguous()


def _unpack_2to4(meta: Tensor, nonzero: Tensor, numel: int) -> Tensor:
    """Inverse of :func:`_pack_2to4`: scatter non-zeros back to their positions."""
    dev = meta.device
    groups = numel // 4
    idx2mask = torch.tensor(_IDX2MASK, dtype=torch.uint8, device=dev)
    popcnt = torch.tensor(_POPCOUNT, dtype=torch.uint8, device=dev)
    mask = idx2mask[meta.to(torch.int64)]
    nz2 = nonzero.reshape(groups, 2)
    out = torch.zeros(groups, 4, dtype=torch.uint8, device=dev)
    for b in range(4):
        is_set = ((mask >> b) & 1).bool()
        rank = popcnt[(mask & ((1 << b) - 1)).to(torch.int64)]
        # Unset positions can rank 2 (both non-zeros lie below b); their gathered
        # value is discarded by the where below, so clamp to keep gather in range.
        rank = rank.clamp(max=1)
        vals = nz2.gather(1, rank.to(torch.int64).unsqueeze(1)).squeeze(1)
        out[:, b] = torch.where(is_set, vals, torch.zeros_like(vals))
    return out.reshape(-1)


def compress_data_sparse_2to4(
    t_in: Tensor,
    checksum: bool = False,
    temp_mem: Tensor | None = None,
    block_size: int = 4096,
) -> Tensor:
    """Compress a 2:4-sparse tensor losslessly into a single uint8 archive.

    The input is consumed as raw bytes (``numel * element_size``); every aligned
    group of 4 bytes must contain exactly 2 non-zeros, else ``ValueError``. The
    pattern-index stream and the non-zero byte stream are compressed as two ANS
    members (each with its own table) and packed behind a small self-describing
    header. Typically 10-25% smaller than the plain byte path on 2:4 data,
    depending on the non-zero byte distribution.

    Args:
        t_in: Contiguous CUDA tensor whose byte view is 2:4 sparse; byte count
            must be a positive multiple of 4.
        checksum: Include checksums in the underlying ANS archives.
        temp_mem: Optional scratch buffer (uint8 CUDA).
        block_size: Byte-path block size (4096 / 8192 / 32768).

    Returns:
        A 1D uint8 CUDA archive. Restore the original dtype/shape with ``view``
        after :func:`decompress_data_sparse_2to4`.
    """
    x = t_in.reshape(-1).view(torch.uint8)
    numel = x.numel()
    if numel == 0 or numel % 4 != 0:
        raise ValueError("2:4 compression needs a positive byte count divisible by 4")
    meta, nonzero = _pack_2to4(x)

    comp, sizes, _ = compress_data(
        False, [meta, nonzero], checksum, temp_mem, block_size=block_size
    )
    sc = sizes.cpu()
    meta_arch = comp[0].narrow(0, 0, int(sc[0])).clone()
    nz_arch = comp[1].narrow(0, 0, int(sc[1])).clone()

    header = _24_HEADER.pack(
        _24_MAGIC, _24_VERSION, numel, meta_arch.numel(), nz_arch.numel()
    )
    header_t = torch.frombuffer(bytearray(header), dtype=torch.uint8).to(x.device)
    return torch.cat([header_t, meta_arch, nz_arch])


def decompress_data_sparse_2to4(
    archive: Tensor,
    checksum: bool = False,
    temp_mem: Tensor | None = None,
) -> Tensor:
    """Decompress an archive produced by :func:`compress_data_sparse_2to4`.

    Args:
        archive: The 1D uint8 CUDA archive.
        checksum: Verify checksums (must match the compression setting).
        temp_mem: Optional scratch buffer (uint8 CUDA).

    Returns:
        A flat 1D uint8 CUDA tensor of the original bytes; restore dtype/shape
        with ``view``.
    """
    archive = archive.reshape(-1)
    hsz = _24_HEADER.size
    magic, version, numel, ms, ns = _24_HEADER.unpack(
        archive[:hsz].cpu().numpy().tobytes()
    )
    if magic != _24_MAGIC or version != _24_VERSION:
        raise ValueError("not a dietgpu 2:4 sparse archive (bad magic/version)")
    # Clone so each ANS archive starts on a fresh, aligned allocation.
    meta_arch = archive[hsz : hsz + ms].clone()
    nz_arch = archive[hsz + ms : hsz + ms + ns].clone()

    meta = torch.empty(numel // 4, dtype=torch.uint8, device=archive.device)
    nonzero = torch.empty(numel // 2, dtype=torch.uint8, device=archive.device)
    decompress_data(False, [meta_arch, nz_arch], [meta, nonzero], checksum, temp_mem)
    return _unpack_2to4(meta, nonzero, numel)


# ============================================================================
# Zero-block skipping codec (sparsity-aware block bitmap)
# ============================================================================

# For data with whole all-zero blocks -- very high sparsity (99.99%+) or
# block-structured sparsity (zero regions / padding) -- the plain byte path still
# pays a 136 B per-block header for every zero block. This transform splits the
# input into fixed-size blocks, records which blocks are all-zero in a bitmap
# (the sparsity-aware header), and compresses only the non-zero blocks' bytes.
# The bitmap and the non-zero stream are two ANS members, each with its own
# table. Measured ~66% smaller at 99.99% random zeros and ~26% on 50%
# block-structured sparsity (4096-byte blocks); neutral (~0%) on moderate random
# sparsity (90-99.9%), whose blocks contain a few non-zeros, are not all-zero, and
# still pay their header -- use block_size= for that case instead. Like the 2:4
# codec this is a transform layer over the byte ANS; the ANS archive format is
# unchanged.

_ZB_MAGIC = b"ZBLK"
_ZB_VERSION = 1
# magic, version, numel, zero_block_size, bitmap_comp, nonzero_comp, nonzero_unc
_ZB_HEADER = struct.Struct("<4sBQIIII")
_ZB_BIT_WEIGHTS = (1, 2, 4, 8, 16, 32, 64, 128)


def _pack_block_bitmap(is_zero: Tensor) -> Tensor:
    """Pack a per-block zero flag vector into uint8 bytes (LSB first)."""
    n = is_zero.numel()
    bits = is_zero.to(torch.uint8)
    pad = (-n) % 8
    if pad:
        bits = torch.cat(
            [bits, torch.zeros(pad, dtype=torch.uint8, device=bits.device)]
        )
    weights = torch.tensor(_ZB_BIT_WEIGHTS, dtype=torch.uint8, device=bits.device)
    return (bits.reshape(-1, 8) * weights).sum(dim=1).to(torch.uint8)


def _unpack_block_bitmap(bitmap: Tensor, num_blocks: int) -> Tensor:
    """Inverse of :func:`_pack_block_bitmap`: per-block zero flags (bool)."""
    shifts = torch.arange(8, device=bitmap.device)
    bits = ((bitmap.to(torch.uint8).unsqueeze(1) >> shifts) & 1).reshape(-1)
    return bits[:num_blocks].bool()


def compress_data_zeroskip(
    t_in: Tensor,
    checksum: bool = False,
    temp_mem: Tensor | None = None,
    block_size: int = 4096,
    zero_block_size: int = 4096,
) -> Tensor:
    """Compress a tensor with whole all-zero blocks using a sparsity-aware bitmap.

    Best for very high sparsity (99.99%+) or block-structured sparsity; for
    moderate random sparsity prefer the plain byte path with a larger
    ``block_size``. The input is consumed as raw bytes; it is padded to a multiple
    of ``zero_block_size`` with zeros (the padding is trimmed on decompression).

    Args:
        t_in: Contiguous CUDA tensor.
        checksum: Include checksums in the underlying ANS archives.
        temp_mem: Optional scratch buffer (uint8 CUDA).
        block_size: ANS block size for the two streams (4096 / 8192 / 32768).
        zero_block_size: Granularity (bytes) at which a block is tested for
            all-zero. Smaller values find more zero blocks in random sparse data
            but grow the bitmap; 4096 is a good default.

    Returns:
        A 1D uint8 CUDA archive for :func:`decompress_data_zeroskip`.
    """
    x = t_in.reshape(-1).view(torch.uint8)
    numel = x.numel()
    if numel == 0:
        raise ValueError("zero-block compression needs a non-empty tensor")
    if zero_block_size <= 0:
        raise ValueError("zero_block_size must be positive")

    pad = (-numel) % zero_block_size
    if pad:
        xp = torch.cat([x, torch.zeros(pad, dtype=torch.uint8, device=x.device)])
    else:
        xp = x
    num_blocks = xp.numel() // zero_block_size
    g = xp.reshape(num_blocks, zero_block_size)
    is_zero = (g == 0).all(dim=1)
    bitmap = _pack_block_bitmap(is_zero)
    nonzero = g[~is_zero].reshape(-1).contiguous()

    comp, sizes, _ = compress_data(
        False, [bitmap, nonzero], checksum, temp_mem, block_size=block_size
    )
    sc = sizes.cpu()
    bitmap_arch = comp[0].narrow(0, 0, int(sc[0])).clone()
    nonzero_arch = comp[1].narrow(0, 0, int(sc[1])).clone()

    header = _ZB_HEADER.pack(
        _ZB_MAGIC,
        _ZB_VERSION,
        numel,
        zero_block_size,
        bitmap_arch.numel(),
        nonzero_arch.numel(),
        nonzero.numel(),
    )
    header_t = torch.frombuffer(bytearray(header), dtype=torch.uint8).to(x.device)
    return torch.cat([header_t, bitmap_arch, nonzero_arch])


def decompress_data_zeroskip(
    archive: Tensor,
    checksum: bool = False,
    temp_mem: Tensor | None = None,
) -> Tensor:
    """Decompress an archive produced by :func:`compress_data_zeroskip`.

    Returns a flat 1D uint8 CUDA tensor of the original bytes (padding trimmed);
    restore dtype/shape with ``view``.
    """
    archive = archive.reshape(-1)
    hsz = _ZB_HEADER.size
    magic, version, numel, zbs, bm_c, nz_c, nz_u = _ZB_HEADER.unpack(
        archive[:hsz].cpu().numpy().tobytes()
    )
    if magic != _ZB_MAGIC or version != _ZB_VERSION:
        raise ValueError("not a dietgpu zero-block archive (bad magic/version)")
    num_blocks = (numel + zbs - 1) // zbs
    bitmap_arch = archive[hsz : hsz + bm_c].clone()
    nonzero_arch = archive[hsz + bm_c : hsz + bm_c + nz_c].clone()

    bitmap = torch.empty(
        (num_blocks + 7) // 8, dtype=torch.uint8, device=archive.device
    )
    nonzero = torch.empty(nz_u, dtype=torch.uint8, device=archive.device)
    decompress_data(
        False, [bitmap_arch, nonzero_arch], [bitmap, nonzero], checksum, temp_mem
    )

    is_zero = _unpack_block_bitmap(bitmap, num_blocks)
    out = torch.zeros(num_blocks * zbs, dtype=torch.uint8, device=archive.device)
    out.reshape(num_blocks, zbs)[~is_zero] = nonzero.reshape(-1, zbs)
    return out[:numel]


# ============================================================================
# Byte-string serialization (host-side containers)
# ============================================================================

# compress_data* returns archives as CUDA tensors; persisting them (checkpoint
# files, object stores, anything that speaks Python bytes) means trimming each
# row to its reported size, copying to host, and remembering the dtype/shape the
# byte path does not record. These two helpers do all of that: compress_to_bytes
# wraps the archives in a small self-describing container, and
# decompress_from_bytes restores the original tensors -- dtype and shape
# included -- on any device. Like the 2:4 and zero-block codecs this is a
# transform layer over the existing APIs; the ANS archive format is unchanged.

# torch dtype -> name and back, for the per-member metadata. Scanning the torch
# namespace picks up every dtype this torch knows (float8 variants included).
_DTYPE_TO_NAME = {v: k for k, v in vars(torch).items() if isinstance(v, torch.dtype)}
_NAME_TO_DTYPE = {k: v for v, k in _DTYPE_TO_NAME.items()}

_BS_MAGIC = b"DGPC"
_BS_VERSION = 1
# magic, version, flags (bit 0: compress_as_float), num_members
_BS_HEADER = struct.Struct("<4sBBI")
# dtype name length, number of shape dims, archive length in bytes
_BS_MEMBER = struct.Struct("<HIQ")


def compress_to_bytes(
    compress_as_float: bool,
    ts_in: list[Tensor],
    checksum: bool = False,
    temp_mem: int = 67108864,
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

    out = bytearray(
        _BS_HEADER.pack(_BS_MAGIC, _BS_VERSION, int(compress_as_float), len(ts_in))
    )
    for t, arch in zip(ts_in, archives, strict=True):
        name = _DTYPE_TO_NAME[t.dtype].encode("ascii")
        shape = t.shape
        arch_bytes = arch.cpu().numpy().tobytes()
        out += _BS_MEMBER.pack(len(name), len(shape), len(arch_bytes))
        out += name
        out += struct.pack(f"<{len(shape)}q", *shape)
        out += arch_bytes
    return bytes(out)


def decompress_from_bytes(
    data: bytes,
    checksum: bool = False,
    temp_mem: int = 67108864,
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
    if len(data) < _BS_HEADER.size:
        raise ValueError("truncated dietgpu bytes container (header)")
    magic, version, flags, num_members = _BS_HEADER.unpack_from(data)
    if magic != _BS_MAGIC or version != _BS_VERSION:
        raise ValueError("not a dietgpu bytes container (bad magic/version)")
    compress_as_float = bool(flags & 1)

    dev = torch.device(device)
    cuda_dev = (
        dev if dev.type == "cuda" else torch.device("cuda", torch.cuda.current_device())
    )
    # frombuffer on an immutable bytes object warns about a non-writable buffer;
    # a single bytearray copy keeps the per-member views writable and quiet.
    data = bytearray(data)
    archives = []
    metas = []
    pos = _BS_HEADER.size
    for _ in range(num_members):
        if pos + _BS_MEMBER.size > len(data):
            raise ValueError("truncated dietgpu bytes container (member header)")
        name_len, ndim, arch_len = _BS_MEMBER.unpack_from(data, pos)
        pos += _BS_MEMBER.size
        if pos + name_len + 8 * ndim + arch_len > len(data):
            raise ValueError("truncated dietgpu bytes container (member body)")
        name = data[pos : pos + name_len].decode("ascii")
        pos += name_len
        if name not in _NAME_TO_DTYPE:
            raise ValueError(f"unknown dtype in dietgpu bytes container: {name!r}")
        shape = struct.unpack_from(f"<{ndim}q", data, pos)
        pos += 8 * ndim
        # frombuffer keeps the bytes object alive; .to() makes a fresh, aligned
        # device allocation, which is what the ANS input alignment needs.
        arch_cpu = torch.frombuffer(data, dtype=torch.uint8, count=arch_len, offset=pos)
        pos += arch_len
        archives.append(arch_cpu.to(cuda_dev))
        metas.append((_NAME_TO_DTYPE[name], shape))

    if not archives:
        return []
    outs = decompress_data_simple(compress_as_float, archives, checksum, temp_mem)
    restored = []
    for out, (dtype, shape) in zip(outs, metas, strict=True):
        if not compress_as_float:
            # The byte path decodes to flat uint8; reinterpret, then reshape.
            out = out.view(dtype)
        restored.append(out.reshape(shape).to(dev))
    return restored


# ============================================================================
# Exports
# ============================================================================

__all__ = [
    # Package metadata
    "__version__",
    # Compression functions
    "compress_data",
    "compress_data_simple",
    # 2:4 structured sparsity codec
    "compress_data_sparse_2to4",
    "compress_data_split_size",
    # Zero-block skipping codec
    "compress_data_zeroskip",
    # Byte-string serialization
    "compress_to_bytes",
    # Decompression functions
    "decompress_data",
    "decompress_data_simple",
    "decompress_data_sparse_2to4",
    "decompress_data_split_size",
    "decompress_data_zeroskip",
    "decompress_from_bytes",
    # Learned / context compression mode (submodule)
    "learned",
    "max_any_compressed_output_size",
    "max_any_compressed_size",
    # Utility functions
    "max_float_compressed_output_size",
    "max_float_compressed_size",
    "max_uncompressed_size",
    # Block-size tuning
    "measure_block_size",
]
