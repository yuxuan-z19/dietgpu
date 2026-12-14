# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""High-level compression entry points and legacy sparsity presets.

Two families live side by side here:

1. **Automatic policy** -- ``dietgpu.compress(t, policy=...)`` /
   ``dietgpu.decompress(blob)``. Three conservative policies, all producing
   self-describing DGPC containers (decompress needs no policy):

   - ``fast``: the plain codec for the dtype (float ANS for fp16/bf16/fp32,
     byte ANS otherwise). No transforms, no probing.
   - ``balanced`` (default): ``fast`` plus a cheap zero-block probe;
     whole-block sparsity above 50% switches on zero-block skipping.
   - ``ratio``: compress a bounded sample (<= 1 MiB) with a handful of
     candidate pipelines (plain, per-plane shuffle, delta for integers,
     zero-block skip when sparse, LZ4) and apply the smallest to the full
     tensor.

   Design rules (measured precedents): the cooperative single-kernel path is
   never enabled implicitly (it holds the whole device and its win/loss flips
   with message size); defaults are resolved per backend, and the
   quantitative gate tests in examples/auto_test.py assert that a policy
   never silently inflates the archive on dense data.

2. **Legacy sparsity presets** -- ``compress_data_sparse_2to4`` /
   ``compress_data_zeroskip`` and their decompress counterparts. These one
   shots predate the Pipeline runtime and keep their own magic (``24SP`` /
   ``ZBLK`` legacy magics) for backward compatibility; new code can express
   the same chains with ``dietgpu.Pipeline``. The pack/unpack compute lives
   in the C++ transform kernels (dietgpu/transform); these wrappers keep the
   original validation contract.
"""

import struct

import torch
from torch import Tensor

from dietgpu._api import transform as _tr
from dietgpu._api.pipeline import Pipeline
from dietgpu._core import bulk
from dietgpu._core.container import DEFAULT_TEMP_MEM

__all__ = [
    "POLICIES",
    "compress",
    "compress_data_sparse_2to4",
    "compress_data_zeroskip",
    "decompress",
    "decompress_data_sparse_2to4",
    "decompress_data_zeroskip",
]

# ============================================================================
# Automatic policy (was dietgpu/auto.py)
# ============================================================================

POLICIES = ("fast", "balanced", "ratio")

_SAMPLE_BYTES = 1 << 20
_ZERO_BLOCK = 4096
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT_DTYPES = tuple(
    getattr(torch, name)
    for name in (
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    )
    if hasattr(torch, name)
)


def _zero_block_fraction(x: Tensor) -> float:
    """Cheap probe: fraction of all-zero 4 KiB blocks in a bounded prefix."""
    n = min(x.numel(), _SAMPLE_BYTES)
    nb = n // _ZERO_BLOCK
    if nb == 0:
        return 0.0
    blocks = x[: nb * _ZERO_BLOCK].reshape(nb, _ZERO_BLOCK)
    return float((blocks == 0).all(dim=1).float().mean().item())


def _base_pipeline(t: Tensor) -> Pipeline:
    if t.dtype in _FLOAT_DTYPES:
        return Pipeline().codec("ans_float")
    return Pipeline().codec("ans_byte")


def _candidates(t: Tensor, frac: float) -> list[Pipeline]:
    """Candidate pipelines for the ratio policy (byte-view based)."""
    cands = [Pipeline().codec("ans_byte")]
    es = t.element_size()
    raw = t.reshape(-1).view(torch.uint8)
    if es > 1 and raw.numel() % es == 0:
        cands.append(
            Pipeline()
            .transform("byte_shuffle", element_size=es, split_planes=True)
            .codec("ans_byte")
        )
    if t.dtype in _INT_DTYPES and es > 1:
        cands.append(Pipeline().transform("delta", element_size=es).codec("ans_byte"))
    if frac >= 0.25:
        cands.append(
            Pipeline()
            .transform("zero_block_skip", zero_block_size=_ZERO_BLOCK)
            .codec("ans_byte")
        )
    cands.append(Pipeline().codec("lz4"))
    return cands


def compress(
    t: Tensor,
    policy: str = "balanced",
    checksum: bool = False,
    temp_mem: int | Tensor = DEFAULT_TEMP_MEM,
) -> bytes:
    """Compress one tensor into a self-describing ``bytes`` container.

    The chosen pipeline is recorded in the container, so :func:`decompress`
    (or ``dietgpu.decompress_from_bytes``) restores it without the policy.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    t = t.contiguous()
    if t.numel() == 0:
        return _base_pipeline(t).compress([t], checksum=checksum, temp_mem=temp_mem)

    if policy == "fast":
        pipe = _base_pipeline(t)
    elif policy == "balanced":
        pipe = _base_pipeline(t)
        raw = t.reshape(-1).view(torch.uint8)
        if _zero_block_fraction(raw) >= 0.5:
            pipe = (
                Pipeline()
                .transform("zero_block_skip", zero_block_size=_ZERO_BLOCK)
                .codec("ans_byte")
            )
    else:  # ratio
        raw = t.reshape(-1).view(torch.uint8)
        frac = _zero_block_fraction(raw)
        # Sample on the byte view (element-aligned prefix).
        es = t.element_size()
        sn = min(raw.numel(), _SAMPLE_BYTES)
        sn -= sn % es
        base_pipe = _base_pipeline(t)
        base_blob = base_pipe.compress([t], checksum=checksum, temp_mem=temp_mem)
        if sn == 0:
            return base_blob
        sample = raw[:sn].view(t.dtype)
        # Pick by sample archive size; all candidates see the same sample.
        best_pipe = base_pipe
        best_sample = len(
            base_pipe.compress([sample], checksum=checksum, temp_mem=temp_mem)
        )
        for cand in _candidates(t, frac):
            try:
                blob = cand.compress([sample], checksum=checksum, temp_mem=temp_mem)
            except ValueError:
                continue
            if len(blob) < best_sample:
                best_pipe, best_sample = cand, len(blob)
        # The sample is a heuristic, not a guarantee: verify the winner on
        # the full tensor and keep the smaller of winner / base.
        win_blob = best_pipe.compress([t], checksum=checksum, temp_mem=temp_mem)
        return win_blob if len(win_blob) <= len(base_blob) else base_blob
    return pipe.compress([t], checksum=checksum, temp_mem=temp_mem)


def decompress(
    data: bytes,
    checksum: bool = False,
    temp_mem: int | Tensor = DEFAULT_TEMP_MEM,
    device: torch.device | str = "cuda",
) -> Tensor:
    """Restore a tensor compressed by :func:`compress`."""
    (out,) = bulk.decompress_from_bytes(
        data, checksum=checksum, temp_mem=temp_mem, device=device
    )
    return out


# ============================================================================
# 2:4 structured sparsity codec (was dietgpu/presets.py)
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

_24_MAGIC = b"24SP"
_24_VERSION = 1
_24_HEADER = struct.Struct("<4sBQII")  # magic, version, numel, meta_size, nz_size


def _pack_2to4(x: Tensor, temp_mem: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Split a 2:4-sparse byte stream into (pattern indices, non-zero bytes)."""
    meta, nonzero, errs = _tr.sparse_2to4_pack(x, temp_mem)
    if int(errs.item()) != 0:
        raise ValueError(
            "input is not 2:4 sparse: every aligned group of 4 bytes must have "
            "exactly 2 non-zeros"
        )
    return meta, nonzero


def _unpack_2to4(
    meta: Tensor, nonzero: Tensor, numel: int, temp_mem: Tensor | None = None
) -> Tensor:
    """Inverse of :func:`_pack_2to4`: scatter non-zeros back to their positions."""
    return _tr.sparse_2to4_unpack(meta, nonzero, numel, temp_mem)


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
    meta, nonzero = _pack_2to4(x, temp_mem)

    comp, sizes, _ = bulk.compress_data(
        False, [meta, nonzero], checksum, temp_mem, block_size=block_size
    )
    meta_arch, nz_arch = bulk._trim_archives(comp, sizes)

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
    bulk.decompress_data(
        False, [meta_arch, nz_arch], [meta, nonzero], checksum, temp_mem
    )
    return _unpack_2to4(meta, nonzero, numel, temp_mem)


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
    # Bitmap + non-zero gather run in the C++ transform kernels; the padded
    # input keeps the archive's non-zero stream a whole number of blocks.
    bitmap, nz, num_nz = _tr.zero_block_pack(xp, zero_block_size, temp_mem)
    nonzero = nz[: int(num_nz.item()) * zero_block_size].contiguous()

    comp, sizes, _ = bulk.compress_data(
        False, [bitmap, nonzero], checksum, temp_mem, block_size=block_size
    )
    bitmap_arch, nonzero_arch = bulk._trim_archives(comp, sizes)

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
    bulk.decompress_data(
        False, [bitmap_arch, nonzero_arch], [bitmap, nonzero], checksum, temp_mem
    )

    return _tr.zero_block_unpack(bitmap, nonzero, numel, zbs, temp_mem)
