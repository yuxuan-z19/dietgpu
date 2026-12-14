# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pipeline runtime: transform chains + terminal codec, DGPC v3 containers.

A :class:`Pipeline` composes size-preserving transforms (byte/bit shuffle,
delta, xor) with at most one structural transform (2:4 sparsity, zero-block
skip, RLE, bitpacking) and a terminal codec (byte ANS, float ANS, LZ4, raw).
The chain and its parameters travel in the archive (DGPC container v3,
dietgpu._core.container), so decompression needs no configuration -- except the
XOR
reference, which is side information the decoder must supply (like the
learned mode's PMFs).

Container framing and the id registries live in dietgpu._core.container; this
module owns chain execution (forward / inverse transforms and the terminal
codec dispatch). The legacy one-shot functions remain as presets with their
original archive formats; the Pipeline is the general composable path.
"""

import struct

import torch
from torch import Tensor

from dietgpu._api import lz4 as dlz4
from dietgpu._api import transform as tr
from dietgpu._core import bulk
from dietgpu._core.container import (
    CODEC_IDS,
    DEFAULT_TEMP_MEM,
    HEADER,
    MAGIC,
    STRUCTURAL_IDS,
    TRANSFORM_IDS,
    TRANSFORM_NAMES,
    byte_checksum,
    cuda_device,
    pack_v3_member,
    parse_v3,
    resolve_temp,
)

__all__ = ["Pipeline"]

# Inject the v3 container decoder into the core reader. This is a downward
# dependency (_api -> _core): bulk.decompress_from_bytes dispatches DGPC v3
# containers through this hook instead of importing Pipeline, which keeps
# _core free of any upward import and removes the bulk <-> pipeline cycle.
# A fresh Pipeline per call decodes any recorded chain (stateless reader).
bulk.register_v3_decoder(
    lambda data, checksum, temp_mem, device: Pipeline().decompress(
        data, checksum, temp_mem, device
    )
)

_STRUCTURAL_NAMES = frozenset(TRANSFORM_NAMES[t] for t in STRUCTURAL_IDS)


def _is_structural(name: str, params: dict) -> bool:
    """Whether a transform splits the stream (encode-side view).

    Plane-split byte shuffle is structural too: each plane becomes its own
    ANS member (own table) -- the ratio lever, since a single table over
    shuffled bytes has the same order-0 histogram.
    """
    if name in _STRUCTURAL_NAMES:
        return True
    return name == "byte_shuffle" and bool(params.get("split_planes"))


def _is_struct_entry(tid: int, pb: bytes) -> bool:
    """Decode-side view of the same question, from a recorded chain entry."""
    if tid in STRUCTURAL_IDS:
        return True
    return tid == TRANSFORM_IDS["byte_shuffle"] and len(pb) >= 2 and bool(pb[1])


class Pipeline:
    """Chainable transform + codec pipeline.

    Example::

        pipe = (
            dietgpu.Pipeline()
            .transform("delta", element_size=4)
            .transform("zero_block_skip", zero_block_size=4096)
            .codec("ans_byte")
        )
        blob = pipe.compress([t])
        (out,) = pipe.decompress(blob)

    Rules: size-preserving transforms may chain freely; a structural
    transform must be last (it splits the stream); at most one structural
    transform per pipeline. ``xor`` references are supplied at
    compress/decompress time via ``references=`` (one per member, or a single
    tensor shared by all members).
    """

    def __init__(self) -> None:
        self._transforms: list[tuple[str, dict]] = []
        self._codec = "ans_byte"
        self._codec_params: dict = {}
        self._has_structural = False

    def transform(self, name: str, **params) -> "Pipeline":
        if name not in TRANSFORM_IDS:
            raise ValueError(f"unknown transform: {name!r}")
        if self._has_structural:
            raise ValueError(
                "a structural transform must be last in the chain "
                "(it splits the stream)"
            )
        if name in ("byte_shuffle", "bit_shuffle", "delta", "bitpack"):
            es = params.get("element_size")
            if es not in (1, 2, 4, 8):
                raise ValueError("element_size must be 1, 2, 4 or 8")
        if name == "bit_shuffle":
            bs = params.get("block_size", 4096)
            if bs <= 0 or bs % (params["element_size"] * 8) != 0:
                raise ValueError(
                    "bit_shuffle block_size must be a positive multiple of "
                    "element_size * 8"
                )
            params["block_size"] = bs
        if name == "zero_block_skip":
            zbs = params.get("zero_block_size", 4096)
            if zbs <= 0:
                raise ValueError("zero_block_size must be positive")
            params["zero_block_size"] = zbs
        if _is_structural(name, params):
            self._has_structural = True
        self._transforms.append((name, params))
        return self

    def codec(self, name: str, **params) -> "Pipeline":
        if name not in CODEC_IDS:
            raise ValueError(f"unknown codec: {name!r}")
        if name == "ans_float" and self._transforms:
            raise ValueError("ans_float does not support transform chains yet")
        if name == "lz4":
            cs = params.get("chunk_size", 65536)
            if not (32768 <= cs <= 16 * 1024 * 1024):
                raise ValueError("lz4 chunk_size must be in [32768, 16777216]")
            params["chunk_size"] = cs
        self._codec = name
        self._codec_params = params
        return self

    # ---- transform execution ----

    def _apply_sp(
        self,
        name: str,
        params: dict,
        buf: Tensor,
        inverse: bool,
        temp,
        ref: Tensor | None,
    ) -> Tensor:
        if name == "byte_shuffle":
            return tr.byte_shuffle(buf, params["element_size"], inverse, temp)
        if name == "bit_shuffle":
            return tr.bit_shuffle(
                buf, params["element_size"], params["block_size"], inverse, temp
            )
        if name == "delta":
            return tr.delta(buf, params["element_size"], inverse, temp)
        if name == "xor":
            if ref is None:
                raise ValueError("xor transform needs a reference tensor")
            return tr.xor(buf, ref.reshape(-1).view(torch.uint8), temp)
        raise ValueError(f"not size-preserving: {name}")

    def _split(
        self, name: str, params: dict, buf: Tensor, temp
    ) -> list[tuple[int, Tensor]]:
        if name == "byte_shuffle":
            es = params["element_size"]
            if buf.numel() % es != 0:
                raise ValueError(
                    "split_planes byte_shuffle needs a byte count divisible "
                    "by element_size"
                )
            shuffled = tr.byte_shuffle(buf, es, False, temp)
            n_elems = buf.numel() // es
            return [
                (j, shuffled[j * n_elems : (j + 1) * n_elems].contiguous())
                for j in range(es)
            ]
        if name == "sparse_2to4":
            meta, nz, errs = tr.sparse_2to4_pack(buf, temp)
            if int(errs.item()) != 0:
                raise ValueError(
                    "input is not 2:4 sparse: every aligned group of 4 bytes "
                    "must have exactly 2 non-zeros"
                )
            return [(0, meta), (1, nz)]
        if name == "zero_block_skip":
            zbs = params["zero_block_size"]
            pad = (-buf.numel()) % zbs
            xp = (
                torch.cat([buf, torch.zeros(pad, dtype=torch.uint8, device=buf.device)])
                if pad
                else buf
            )
            bitmap, nz, num_nz = tr.zero_block_pack(xp, zbs, temp)
            nz = nz[: int(num_nz.item()) * zbs]
            return [(0, bitmap), (1, nz.contiguous())]
        if name == "rle":
            values, runs, num_runs = tr.rle_encode(buf, temp)
            n = int(num_runs.item())
            return [
                (0, values[:n].contiguous()),
                (1, runs[:n].view(torch.uint8).contiguous()),
            ]
        if name == "bitpack":
            blob, blob_bytes = tr.bitpack_encode(buf, params["element_size"], temp)
            return [(0, blob[: int(blob_bytes.item())].contiguous())]
        raise ValueError(f"not structural: {name}")

    def _merge(
        self, name: str, params: dict, streams: dict[int, Tensor], n: int, temp
    ) -> Tensor:
        if name == "byte_shuffle":
            es = params["element_size"]
            shuffled = torch.cat([streams[j] for j in range(es)])
            return tr.byte_shuffle(shuffled, es, True, temp)
        if name == "sparse_2to4":
            return tr.sparse_2to4_unpack(streams[0], streams[1], n, temp)
        if name == "zero_block_skip":
            return tr.zero_block_unpack(
                streams[0], streams[1], n, params["zero_block_size"], temp
            )
        if name == "rle":
            return tr.rle_decode(streams[0], streams[1].view(torch.int32), n, temp)
        if name == "bitpack":
            return tr.bitpack_decode(streams[0], n, params["element_size"], temp)
        raise ValueError(f"not structural: {name}")

    # ---- chain parameter serialization (layout in _core.container) ----

    def _params_bytes(self, name: str, params: dict, ref: Tensor | None) -> bytes:
        if name == "byte_shuffle":
            return struct.pack(
                "<BB", params["element_size"], int(bool(params.get("split_planes")))
            )
        if name in ("delta", "bitpack"):
            return struct.pack("<B", params["element_size"])
        if name == "bit_shuffle":
            return struct.pack("<BI", params["element_size"], params["block_size"])
        if name == "zero_block_skip":
            return struct.pack("<I", params["zero_block_size"])
        if name == "xor":
            if ref is None:
                raise ValueError("xor transform needs a reference tensor")
            return struct.pack(
                "<QI", ref.numel() * ref.element_size(), byte_checksum(ref)
            )
        return b""

    # ---- terminal codec dispatch ----

    def _terminal_compress(
        self, streams: list[Tensor], t: Tensor, checksum: bool, temp
    ) -> list[Tensor]:
        if self._codec == "raw":
            return streams
        if self._codec == "lz4":
            cs = self._codec_params.get("chunk_size", 65536)
            return [dlz4.compress(s, cs, temp) for s in streams]
        as_float = self._codec == "ans_float"
        members = [t] if as_float else streams
        if isinstance(temp, Tensor):
            comp, sizes, _ = bulk.compress_data(as_float, members, checksum, temp)
            return bulk._trim_archives(comp, sizes)
        return bulk.compress_data_simple(as_float, members, checksum, DEFAULT_TEMP_MEM)

    def _terminal_decompress(
        self, archives: list[Tensor], codec_id: int, checksum: bool, temp
    ) -> list[Tensor]:
        if codec_id == CODEC_IDS["raw"]:
            return archives
        if codec_id == CODEC_IDS["lz4"]:
            return [dlz4.decompress(a, temp_mem=temp) for a in archives]
        temp_int = int(temp.numel()) if isinstance(temp, Tensor) else DEFAULT_TEMP_MEM
        as_float = codec_id == CODEC_IDS["ans_float"]
        return bulk.decompress_data_simple(as_float, archives, checksum, temp_int)

    # ---- public API ----

    def compress(
        self,
        ts_in: list[Tensor],
        checksum: bool = False,
        temp_mem: int | Tensor = DEFAULT_TEMP_MEM,
        references: list[Tensor] | Tensor | None = None,
    ) -> bytes:
        """Compress tensors into a DGPC v3 container (``bytes``)."""
        if not ts_in:
            raise ValueError("Pipeline.compress needs at least one tensor")
        ts_in = [t.contiguous() for t in ts_in]
        temp = resolve_temp(temp_mem, ts_in[0].device)
        out = bytearray(HEADER.pack(MAGIC, 3, 0, len(ts_in)))
        for i, t in enumerate(ts_in):
            ref = None
            if references is not None:
                ref = references if isinstance(references, Tensor) else references[i]
            chain, archives = self._compress_member(t, ref, checksum, temp)
            arch_bytes = [a.cpu().numpy().tobytes() for a in archives]
            out += pack_v3_member(
                t, CODEC_IDS[self._codec], chain, arch_bytes, checksum
            )
        return bytes(out)

    def _compress_member(
        self, t: Tensor, ref: Tensor | None, checksum: bool, temp
    ) -> tuple[list[tuple[int, int, bytes]], list[Tensor]]:
        """Run the chain on one member; return its chain entries and archives."""
        buf = t.reshape(-1).view(torch.uint8)
        streams: list[tuple[int, Tensor]] = [(0, buf)]
        chain: list[tuple[int, int, bytes]] = []
        for name, params in self._transforms:
            tid = TRANSFORM_IDS[name]
            pb = self._params_bytes(name, params, ref)
            if _is_structural(name, params):
                streams = self._split(name, params, buf, temp)
                chain.extend((tid, role, pb) for role, _s in streams)
            else:
                buf = self._apply_sp(name, params, buf, False, temp, ref)
                chain.append((tid, 0, pb))
                streams = [(0, buf)]
        archives = self._terminal_compress([s for _, s in streams], t, checksum, temp)
        return chain, archives

    def decompress(
        self,
        data: bytes,
        checksum: bool = False,
        temp_mem: int | Tensor = DEFAULT_TEMP_MEM,
        device: torch.device | str = "cuda",
        references: list[Tensor] | Tensor | None = None,
    ) -> list[Tensor]:
        """Decompress a DGPC v3 container back to exact tensors."""
        members = parse_v3(data)
        dev = torch.device(device)
        cuda_dev = cuda_device(dev)
        temp = resolve_temp(temp_mem, cuda_dev)
        restored = []
        for i, m in enumerate(members):
            ref = None
            if references is not None:
                ref = references if isinstance(references, Tensor) else references[i]
            out = self._decompress_member(m, ref, checksum, temp, cuda_dev, i)
            restored.append(out.to(dev))
        return restored

    def _decompress_member(
        self,
        m: dict,
        ref: Tensor | None,
        checksum: bool,
        temp,
        cuda_dev: torch.device,
        i: int,
    ) -> Tensor:
        archives = [
            torch.frombuffer(bytearray(ab), dtype=torch.uint8).to(cuda_dev)
            for ab in m["archives"]
        ]
        streams = self._terminal_decompress(archives, m["codec_id"], checksum, temp)
        chain = m["chain"]
        sp = [(tid, pb) for tid, _role, pb in chain if not _is_struct_entry(tid, pb)]
        structural = [
            (tid, role, pb) for tid, role, pb in chain if _is_struct_entry(tid, pb)
        ]
        n = m["unc_bytes"]
        if structural:
            tid = structural[0][0]
            name = TRANSFORM_NAMES[tid]
            params = _decode_params(name, structural[0][2])
            by_role = {role: streams[j] for j, (_t, role, _pb) in enumerate(structural)}
            buf = self._merge(name, params, by_role, n, temp)
        else:
            buf = streams[0]
        for tid, pb in reversed(sp):
            name = TRANSFORM_NAMES[tid]
            params = _decode_params(name, pb)
            if tid == TRANSFORM_IDS["xor"]:
                if ref is None:
                    raise ValueError(f"member {i}: xor chain needs a reference tensor")
                want_bytes, want_ck = struct.unpack("<QI", pb)
                if (
                    ref.numel() * ref.element_size() != want_bytes
                    or byte_checksum(ref) != want_ck
                ):
                    raise ValueError(
                        f"member {i}: xor reference does not match the "
                        "archive (size/checksum)"
                    )
            buf = self._apply_sp(name, params, buf, True, temp, ref)
        return buf.view(m["dtype"]).reshape(m["shape"])


def _decode_params(name: str, pb: bytes) -> dict:
    if name == "byte_shuffle":
        return {
            "element_size": pb[0],
            "split_planes": bool(pb[1]) if len(pb) > 1 else False,
        }
    if name in ("delta", "bitpack"):
        return {"element_size": pb[0]}
    if name == "bit_shuffle":
        es, bs = struct.unpack("<BI", pb)
        return {"element_size": es, "block_size": bs}
    if name == "zero_block_skip":
        return {"zero_block_size": struct.unpack("<I", pb)[0]}
    return {}
