# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""LZ4 codec: standard LZ4 blocks, chunk-parallel on the GPU.

Every chunk is an independent, spec-conformant LZ4 block, so archives
interoperate with CPU liblz4 (``lz4.block``) in both directions. The member
archive is self-describing (``dietgpu/lz4/LZ4Codec.h``):
header + per-chunk offsets + blocks.

``compress`` consumes any contiguous CUDA tensor as raw bytes and returns a
trimmed uint8 archive; ``decompress`` restores the flat byte stream (restore
dtype/shape with ``view``/``reshape``, like the bulk byte path).
"""

import struct

import torch
from torch import Tensor

__all__ = ["compress", "decompress", "decompress_with_status", "max_compressed_size"]

DEFAULT_CHUNK_SIZE = 65536


def max_compressed_size(n_bytes: int, chunk_size: int = DEFAULT_CHUNK_SIZE) -> int:
    """Worst-case archive size for ``n_bytes`` input bytes."""
    nc = (n_bytes + chunk_size - 1) // chunk_size
    header = 16 + 4 * (nc + 1)
    bound = lambda b: b + b // 255 + 16
    data = (
        (nc - 1) * bound(chunk_size) + bound(n_bytes - (nc - 1) * chunk_size)
        if nc
        else 0
    )
    return header + data


def compress(
    t: Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    temp_mem: Tensor | None = None,
) -> Tensor:
    """Compress a tensor's bytes into a trimmed uint8 LZ4 archive."""
    x = t.contiguous().reshape(-1).view(torch.uint8)
    arch, size = torch.ops.dietgpu.lz4_compress(x, chunk_size, temp_mem)
    return arch[: int(size.item())]


def decompress_with_status(
    archive: Tensor, n: int | None = None, temp_mem: Tensor | None = None
) -> tuple[Tensor, bool]:
    """Decompress; returns (bytes, success) without raising on corrupt input.

    ``n`` defaults to the uncompressed size recorded in the archive header.
    A corrupt block or insufficient capacity yields ``success=False`` (the
    output is bounded garbage, never an illegal memory access).
    """
    archive = archive.contiguous().reshape(-1)
    if n is None:
        hdr = archive[:16].cpu().numpy().tobytes()
        n = struct.unpack_from("<Q", hdr, 8)[0]
    out, success = torch.ops.dietgpu.lz4_decompress(archive, n, temp_mem)
    return out, bool(int(success.item()))


def decompress(
    archive: Tensor, n: int | None = None, temp_mem: Tensor | None = None
) -> Tensor:
    """Decompress an LZ4 archive; raises ``ValueError`` on corrupt input."""
    out, ok = decompress_with_status(archive, n, temp_mem)
    if not ok:
        raise ValueError(
            "dietgpu lz4: archive failed validation (corrupt block, bad "
            "header, or insufficient output capacity)"
        )
    return out
