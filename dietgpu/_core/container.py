# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DGPC container format: registry, serialization and shared runtime helpers.

Single source of truth for the on-disk DGPC layout:
the codec / transform id registries, dtype names, header and member structs,
and the v1/v2/v3 readers and writers. The Pipeline runtime (pipeline.py) and
the legacy one-shots (__init__.py) both serialize through here, so the format
cannot drift between the two paths.

Nothing in this module compresses data: it only frames archives produced
elsewhere (ANS, LZ4, raw) and restores the framing on read.
"""

import struct

import numpy as np
import torch
from torch import Tensor

__all__ = [
    "CODEC_ANS_BYTE",
    "CODEC_ANS_FLOAT",
    "CODEC_IDS",
    "CODEC_LZ4",
    "CODEC_NAMES",
    "CODEC_RAW",
    "DEFAULT_TEMP_MEM",
    "DTYPE_TO_NAME",
    "HEADER",
    "MAGIC",
    "MEMBER_V1",
    "MEMBER_V2",
    "MEMBER_V3",
    "NAME_TO_DTYPE",
    "SIZE_PRESERVING_IDS",
    "STRUCTURAL_IDS",
    "TRANSFORM_IDS",
    "TRANSFORM_NAMES",
    "byte_checksum",
    "cuda_device",
    "pack_v3_member",
    "parse_v3",
    "read_legacy",
    "resolve_temp",
    "write_v2",
]

# --- registry (public codec / transform ids) ---

MAGIC = b"DGPC"

# magic, version, flags (v1/v2 bit 0: compress_as_float), num_members
HEADER = struct.Struct("<4sBBI")
# v1 member: dtype name length, number of shape dims, archive length in bytes
MEMBER_V1 = struct.Struct("<HIQ")
# v2 member: v1 fields + codec id, transform chain length, uncompressed bytes,
# options (bit 0: the underlying archives carry checksums). v3 reuses this
# member header; chain entries and a per-stream length table follow it.
MEMBER_V2 = struct.Struct("<HIQBBQI")
MEMBER_V3 = MEMBER_V2

CODEC_ANS_BYTE = 0
CODEC_ANS_FLOAT = 1
CODEC_RAW = 2
CODEC_LZ4 = 3

CODEC_IDS = {"ans_byte": 0, "ans_float": 1, "raw": 2, "lz4": 3}
CODEC_NAMES = {v: k for k, v in CODEC_IDS.items()}

TRANSFORM_IDS = {
    "sparse_2to4": 1,
    "zero_block_skip": 2,
    "byte_shuffle": 3,
    "bit_shuffle": 4,
    "delta": 5,
    "xor": 6,
    "rle": 7,
    "bitpack": 8,
}
TRANSFORM_NAMES = {v: k for k, v in TRANSFORM_IDS.items()}

# Size-preserving transforms chain freely; a structural transform splits the
# stream and must be last (at most one per pipeline).
SIZE_PRESERVING_IDS = frozenset(
    TRANSFORM_IDS[n] for n in ("byte_shuffle", "bit_shuffle", "delta", "xor")
)
STRUCTURAL_IDS = frozenset(
    TRANSFORM_IDS[n] for n in ("sparse_2to4", "zero_block_skip", "rle", "bitpack")
)

# torch dtype -> name and back, for the per-member metadata. Scanning the torch
# namespace picks up every dtype this torch knows (float8 variants included).
DTYPE_TO_NAME = {v: k for k, v in vars(torch).items() if isinstance(v, torch.dtype)}
NAME_TO_DTYPE = {k: v for v, k in DTYPE_TO_NAME.items()}

# Default scratch size (bytes) shared by the tensor-level convenience APIs.
DEFAULT_TEMP_MEM = 67108864


# --- shared runtime helpers ---


def resolve_temp(temp_mem: int | Tensor | None, device) -> Tensor | None:
    """Normalize the int convenience form of ``temp_mem`` to a scratch tensor.

    One allocation per call is shared by every stage of a pipeline; a tensor
    passes through untouched and a non-positive size means "no scratch".
    """
    if isinstance(temp_mem, int):
        if temp_mem <= 0:
            return None
        return torch.empty(temp_mem, dtype=torch.uint8, device=device)
    return temp_mem


def cuda_device(device: torch.device | str) -> torch.device:
    """The CUDA device decompression runs on for a requested output device."""
    dev = torch.device(device)
    if dev.type == "cuda":
        return dev
    return torch.device("cuda", torch.cuda.current_device())


def byte_checksum(t: Tensor) -> int:
    """XOR of all bytes of ``t`` (the format's checksum primitive)."""
    arr = t.contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return int(np.bitwise_xor.reduce(arr)) if arr.size else 0


def _pack_shape(shape) -> bytes:
    return struct.pack(f"<{len(shape)}q", *shape)


def _dtype_name(dtype: torch.dtype) -> bytes:
    return DTYPE_TO_NAME[dtype].encode("ascii")


# --- v2 writer / v1+v2 reader (the compress_to_bytes family) ---


def write_v2(
    ts_in: list[Tensor],
    archives: list[Tensor],
    compress_as_float: bool,
    checksum: bool,
) -> bytes:
    """Frame trimmed archives into a DGPC v2 container."""
    out = bytearray(HEADER.pack(MAGIC, 2, int(compress_as_float), len(ts_in)))
    codec = CODEC_ANS_FLOAT if compress_as_float else CODEC_ANS_BYTE
    for t, arch in zip(ts_in, archives, strict=True):
        name = _dtype_name(t.dtype)
        arch_bytes = arch.cpu().numpy().tobytes()
        out += MEMBER_V2.pack(
            len(name),
            len(t.shape),
            len(arch_bytes),
            codec,
            0,
            t.numel() * t.element_size(),
            int(checksum),
        )
        out += name
        out += _pack_shape(t.shape)
        out += arch_bytes
    return bytes(out)


def read_legacy(data: bytes, checksum: bool):
    """Parse a DGPC v1/v2 container.

    Returns ``(compress_as_float, archives, metas)``: the codec flag, CPU
    uint8 archive tensors (views into one host buffer) and per-member
    ``(dtype, shape, unc_bytes)`` metadata. Decompression itself stays with
    the caller.
    """
    if len(data) < HEADER.size:
        raise ValueError("truncated dietgpu bytes container (header)")
    magic, version, flags, num_members = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ValueError("not a dietgpu bytes container (bad magic)")
    if version not in (1, 2):
        raise ValueError("not a dietgpu bytes container (bad version)")
    compress_as_float = bool(flags & 1)

    # frombuffer on an immutable bytes object warns about a non-writable
    # buffer; a single bytearray copy keeps the per-member views writable.
    data = bytearray(data)
    archives = []
    metas = []
    pos = HEADER.size
    for i in range(num_members):
        member_struct = MEMBER_V1 if version == 1 else MEMBER_V2
        if pos + member_struct.size > len(data):
            raise ValueError("truncated dietgpu bytes container (member header)")
        if version == 1:
            name_len, ndim, arch_len = member_struct.unpack_from(data, pos)
            codec, chain_len, unc_bytes, options = (
                CODEC_ANS_FLOAT if compress_as_float else CODEC_ANS_BYTE,
                0,
                0,
                0,
            )
        else:
            name_len, ndim, arch_len, codec, chain_len, unc_bytes, options = (
                member_struct.unpack_from(data, pos)
            )
            if codec not in (CODEC_ANS_BYTE, CODEC_ANS_FLOAT):
                raise ValueError(
                    f"unsupported codec id {codec} in dietgpu bytes container"
                )
            if chain_len != 0:
                raise ValueError(
                    "transform chains in dietgpu bytes containers are not supported yet"
                )
            if i == 0:
                # The per-member codec id is authoritative in v2.
                compress_as_float = codec == CODEC_ANS_FLOAT
            elif (codec == CODEC_ANS_FLOAT) != compress_as_float:
                raise ValueError("mixed codecs in one dietgpu bytes container")
            if checksum and not (options & 1):
                raise ValueError(
                    "container was compressed without checksums; "
                    "decompress with checksum=False"
                )
        pos += member_struct.size
        if pos + name_len + 8 * ndim + chain_len + arch_len > len(data):
            raise ValueError("truncated dietgpu bytes container (member body)")
        name = data[pos : pos + name_len].decode("ascii")
        pos += name_len
        if name not in NAME_TO_DTYPE:
            raise ValueError(f"unknown dtype in dietgpu bytes container: {name!r}")
        shape = struct.unpack_from(f"<{ndim}q", data, pos)
        pos += 8 * ndim
        pos += chain_len  # always empty in this version; kept for the layout
        # frombuffer keeps the buffer alive; the caller's .to() makes a fresh,
        # aligned device allocation, which is what the ANS input needs.
        archives.append(
            torch.frombuffer(data, dtype=torch.uint8, count=arch_len, offset=pos)
        )
        pos += arch_len
        metas.append((NAME_TO_DTYPE[name], shape, unc_bytes))
    return compress_as_float, archives, metas


# --- v3 writer / reader (the Pipeline family) ---


def pack_v3_member(
    t: Tensor,
    codec_id: int,
    chain: list[tuple[int, int, bytes]],
    arch_bytes: list[bytes],
    checksum: bool,
) -> bytes:
    """Serialize one v3 member: header, dtype/shape, chain, streams."""
    name = _dtype_name(t.dtype)
    out = bytearray(
        MEMBER_V3.pack(
            len(name),
            len(t.shape),
            sum(map(len, arch_bytes)),
            codec_id,
            len(chain),
            t.numel() * t.element_size(),
            int(checksum),
        )
    )
    out += name
    out += _pack_shape(t.shape)
    for tid, role, pb in chain:
        out += struct.pack("<BBB", tid, role, len(pb)) + pb
    out += struct.pack("<B", len(arch_bytes))
    out += struct.pack(f"<{len(arch_bytes)}I", *map(len, arch_bytes))
    for ab in arch_bytes:
        out += ab
    return bytes(out)


def parse_v3(data: bytes) -> list[dict]:
    """Parse a DGPC v3 container into per-member dicts (archives as bytes)."""
    if len(data) < HEADER.size:
        raise ValueError("truncated DGPC container (header)")
    magic, version, _flags, num_members = HEADER.unpack_from(data)
    if magic != MAGIC or version != 3:
        raise ValueError("not a DGPC v3 container (bad magic/version)")
    pos = HEADER.size
    members = []
    for _ in range(num_members):
        if pos + MEMBER_V3.size > len(data):
            raise ValueError("truncated DGPC container (member header)")
        name_len, ndim, arch_total, codec_id, chain_len, unc_bytes, options = (
            MEMBER_V3.unpack_from(data, pos)
        )
        pos += MEMBER_V3.size
        if name_len > 64 or ndim > 32 or chain_len > 32:
            raise ValueError("implausible DGPC member metadata")
        if pos + name_len + 8 * ndim > len(data):
            raise ValueError("truncated DGPC container (member metadata)")
        name = data[pos : pos + name_len].decode("ascii")
        pos += name_len
        if name not in NAME_TO_DTYPE:
            raise ValueError(f"unknown dtype in DGPC container: {name!r}")
        shape = struct.unpack_from(f"<{ndim}q", data, pos)
        pos += 8 * ndim
        chain = []
        for _ in range(chain_len):
            if pos + 3 > len(data):
                raise ValueError("truncated DGPC container (chain entry)")
            tid, role, plen = struct.unpack_from("<BBB", data, pos)
            pos += 3
            if pos + plen > len(data):
                raise ValueError("truncated DGPC container (chain params)")
            chain.append((tid, role, data[pos : pos + plen]))
            pos += plen
        if pos + 1 > len(data):
            raise ValueError("truncated DGPC container (stream count)")
        num_streams = data[pos]
        pos += 1
        if pos + 4 * num_streams > len(data):
            raise ValueError("truncated DGPC container (stream lengths)")
        lengths = struct.unpack_from(f"<{num_streams}I", data, pos)
        pos += 4 * num_streams
        if sum(lengths) != arch_total or pos + arch_total > len(data):
            raise ValueError("DGPC container archive lengths inconsistent")
        archives = []
        for ln in lengths:
            archives.append(data[pos : pos + ln])
            pos += ln
        members.append(
            {
                "dtype": NAME_TO_DTYPE[name],
                "shape": shape,
                "codec_id": codec_id,
                "chain": chain,
                "unc_bytes": unc_bytes,
                "checksum": bool(options & 1),
                "archives": archives,
            }
        )
    return members
