# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Low-level data-transform tensor ops (``dietgpu/transform`` CUDA kernels).

Transforms are lossless rearrangements applied before (and inverted after) an
entropy codec; they expose redundancy the codec can exploit. The
:class:`dietgpu.Pipeline` runtime chains them and records the chain in the
archive; these wrappers are the direct tensor-level access.

All ops consume/produce contiguous CUDA ``uint8`` tensors (byte views) and
accept optional ``temp_mem`` scratch. Structural transforms return
worst-case-sized streams plus a device count tensor; trim with the count.
"""

import torch
from torch import Tensor

__all__ = [
    "bit_shuffle",
    "bitpack_decode",
    "bitpack_encode",
    "byte_shuffle",
    "delta",
    "rle_decode",
    "rle_encode",
    "sparse_2to4_pack",
    "sparse_2to4_unpack",
    "xor",
    "zero_block_pack",
    "zero_block_unpack",
]


def byte_shuffle(
    t: Tensor,
    element_size: int,
    inverse: bool = False,
    temp_mem: Tensor | None = None,
) -> Tensor:
    """Byte-plane shuffle: element i's byte j moves to plane j, position i.

    ``element_size`` is the dtype width (1/2/4/8). Trailing partial-element
    bytes pass through unchanged. Self-inverse with ``inverse=True``.
    """
    return torch.ops.dietgpu.transform_byte_shuffle(t, element_size, inverse, temp_mem)


def bit_shuffle(
    t: Tensor,
    element_size: int,
    block_size: int,
    inverse: bool = False,
    temp_mem: Tensor | None = None,
) -> Tensor:
    """Bit-plane shuffle within blocks of ``block_size`` bytes.

    ``block_size`` must be a multiple of ``element_size * 8``; trailing
    partial blocks pass through unchanged.
    """
    return torch.ops.dietgpu.transform_bit_shuffle(
        t, element_size, block_size, inverse, temp_mem
    )


def delta(
    t: Tensor,
    element_size: int,
    inverse: bool = False,
    temp_mem: Tensor | None = None,
) -> Tensor:
    """Element-wise forward delta (modular); inverse is a prefix sum."""
    return torch.ops.dietgpu.transform_delta(t, element_size, inverse, temp_mem)


def xor(t: Tensor, ref: Tensor, temp_mem: Tensor | None = None) -> Tensor:
    """XOR against a reference buffer (e.g. the previous checkpoint).

    Self-inverse: applying twice with the same reference restores the input.
    The decoder must supply the identical reference (side information).
    """
    return torch.ops.dietgpu.transform_xor(t, ref, temp_mem)


def rle_encode(
    t: Tensor, temp_mem: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Run-length encode a byte stream.

    Returns ``(values, runs, num_runs)``: worst-case-sized uint8 values, int32
    runs, and a device int32 count. Trim both streams to ``int(num_runs)``.
    """
    return torch.ops.dietgpu.transform_rle_encode(t, temp_mem)


def rle_decode(
    values: Tensor, runs: Tensor, n: int, temp_mem: Tensor | None = None
) -> Tensor:
    """Inverse of :func:`rle_encode`; reconstructs exactly ``n`` bytes."""
    return torch.ops.dietgpu.transform_rle_decode(values, runs, n, temp_mem)


def sparse_2to4_pack(
    t: Tensor, temp_mem: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Pack a 2:4-sparse byte stream into (pattern indices, non-zero bytes).

    Returns ``(meta, nz, errors)``; ``errors`` is a device int32 count of
    groups violating the exactly-2-nonzero constraint (caller should raise).
    Byte count must be a multiple of 4.
    """
    return torch.ops.dietgpu.transform_2to4_pack(t, temp_mem)


def sparse_2to4_unpack(
    meta: Tensor, nz: Tensor, n: int, temp_mem: Tensor | None = None
) -> Tensor:
    """Inverse of :func:`sparse_2to4_pack`."""
    return torch.ops.dietgpu.transform_2to4_unpack(meta, nz, n, temp_mem)


def zero_block_pack(
    t: Tensor, zero_block_size: int, temp_mem: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """Split into blocks; record all-zero blocks in an LSB-first bitmap.

    Returns ``(bitmap, nz, num_nz)``: bitmap (1 = zero block), worst-case
    non-zero stream, device int32 non-zero block count. Trim ``nz`` to
    ``int(num_nz) * zero_block_size`` (pad the input first for exact blocks).
    """
    return torch.ops.dietgpu.transform_zeroblock_pack(t, zero_block_size, temp_mem)


def zero_block_unpack(
    bitmap: Tensor,
    nz: Tensor,
    n: int,
    zero_block_size: int,
    temp_mem: Tensor | None = None,
) -> Tensor:
    """Inverse of :func:`zero_block_pack`; writes exactly ``n`` bytes."""
    return torch.ops.dietgpu.transform_zeroblock_unpack(
        bitmap, nz, n, zero_block_size, temp_mem
    )


def bitpack_encode(
    t: Tensor, element_size: int, temp_mem: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Pack elements into the minimum bit width above the global min.

    Returns ``(blob, blob_bytes)``: worst-case blob and a device int64 actual
    size; trim to ``int(blob_bytes)``. Blob layout: ``[min][bits u8][pad to 4]
    [packed words][trailing partial-element bytes]``.
    """
    return torch.ops.dietgpu.transform_bitpack_encode(t, element_size, temp_mem)


def bitpack_decode(
    blob: Tensor, n: int, element_size: int, temp_mem: Tensor | None = None
) -> Tensor:
    """Inverse of :func:`bitpack_encode`; reconstructs ``n`` bytes."""
    return torch.ops.dietgpu.transform_bitpack_decode(blob, n, element_size, temp_mem)
