# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Learned / context ANS compression mode.

A separate codec from the bulk byte/float fast path (:mod:`dietgpu`). It codes
int32 symbols against *externally supplied* distributions (a model's PMFs), one
distribution chosen per symbol by an ``indexes`` tensor. The decoder rebuilds the
same tables from the same PMFs, so the bitstream carries no table. This is the
entropy-coding layer for learned/neural compression (CompressAI / torchac /
torch_ans style), where the probability model lives outside the codec.

Three API levels:

* Low-level tensor ops -- :func:`build_tables`, :func:`encode`, :func:`decode` --
  mirror the C++ API and give full control over the bitstream buffers.
* High-level :class:`TorchANSInterface` -- a CompressAI-style coder that manages
  the PMF-to-CDF conversion, stream layout and (de)serialization for you.
* One-shot functions -- :func:`compress_data_simple` /
  :func:`decompress_data_simple` -- mirror the bulk path's simple API: no
  instance to manage, at the cost of rebuilding the tables on every call.

Bypass is *in-stream*: with ``use_bypass`` the coding alphabet reserves one
sentinel slot, an out-of-range or zero-probability symbol is coded as that
sentinel and its raw value follows as ``bypass_precision`` bits. In-range symbols
therefore cost nothing extra and there are no per-position side arrays.
"""

from __future__ import annotations

import struct

import torch
from torch import Tensor

__all__ = [
    "LearnedStream",
    "TorchANSInterface",
    "build_tables",
    "compress_data_simple",
    "decode",
    "decompress_data_simple",
    "encode",
    "tans_build_tables",
    "tans_decode",
    "tans_encode",
]

# Probability precision range supported by the rANS32_16 coder (31-bit state,
# 16-bit stream). Mirrors kLearnedMinProbBits / kLearnedMaxProbBits in C++.
MIN_PROB_BITS = 7
MAX_PROB_BITS = 15
DEFAULT_PROB_BITS = 12
DEFAULT_BYPASS_PRECISION = 32

# impl -> table-log cap. The three tANS names differ only in the cap they
# enforce: this bitstream flushes exactly table_log bits, so the state width is
# not observable and all three share one kernel.
_IMPL_RANS = "rans32_16"
_TANS_CAPS = {"tans8": 7, "tans16": MAX_PROB_BITS, "tans32": MAX_PROB_BITS}


def rans_row_stride(num_symbols: int, use_bypass: bool, bypass_precision: int) -> int:
    """Worst-case uint16 word capacity of one rANS row (mirrors C++)."""
    return num_symbols * (1 + (bypass_precision // 16 if use_bypass else 0))


def tans_row_stride_bytes(
    num_symbols: int,
    prob_bits: int,
    use_bypass: bool,
    bypass_precision: int,
    num_interleaves: int = 1,
) -> int:
    """Worst-case byte capacity of one tANS row (mirrors C++)."""
    bits = prob_bits + 1 + (bypass_precision if use_bypass else 0)
    total = num_symbols * bits + num_interleaves * prob_bits
    return (total + 7) // 8 + num_interleaves + 1


def _resolve_inverse_cdf_precision(value: int | str) -> int:
    """Accept torch_ans/CompressAI's ``"auto"`` as well as an integer table log."""
    if isinstance(value, str):
        if value != "auto":
            raise ValueError(
                f"inverse_cdf_precision must be 'auto' or an int, got {value!r}"
            )
        return -1
    return int(value)


def build_tables(
    freqs: Tensor,
    prob_bits: int = DEFAULT_PROB_BITS,
    use_bypass: bool = False,
    inverse_cdf_precision: int | str = -1,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Quantize external frequency tables (PMFs) into coding tables.

    Args:
        freqs: int32 CUDA tensor ``[num_dist, max_alphabet]`` of non-negative
            counts; row k is distribution k's probability mass (need not sum to
            any particular value -- it is normalized).
        prob_bits: probability precision in ``[7, 15]``.
        use_bypass: reserve one sentinel slot at index ``max_alphabet``; the
            user distribution is then normalized to ``2**prob_bits - 1``.
        inverse_cdf_precision: decode lookup table log q. ``-1`` / ``"auto"``
            picks q ~= log2(alphabet) for multi-distribution routing (keeps the
            row L1-resident) and grows toward prob_bits within a 16 KiB row
            budget for a single distribution; >= prob_bits forces dense; a
            smaller value forces a sparse 2^q table plus a bounded walk.

    Returns:
        ``(enc_table, cdf, dec_table, lookup_bits)``:
          - enc_table: int32 ``[num_dist, num_slots, 4]`` encode entries
            ``{pdf, cdf, div_m1, shift}``, ``num_slots = max_alphabet + use_bypass``.
          - cdf: int32 ``[num_dist, num_slots + 1]`` cumulative frequencies.
          - dec_table: int32 ``[num_dist, 2^q, 3]`` inverse-CDF decode lookup.
          - lookup_bits: the resolved q.
    """
    return torch.ops.dietgpu.learned_build_tables(
        freqs,
        prob_bits,
        use_bypass,
        _resolve_inverse_cdf_precision(inverse_cdf_precision),
    )


def encode(
    symbols: Tensor,
    indexes: Tensor,
    enc_table: Tensor,
    prob_bits: int = DEFAULT_PROB_BITS,
    use_bypass: bool = False,
    bypass_precision: int = DEFAULT_BYPASS_PRECISION,
    offsets: Tensor | None = None,
    words_out: Tensor | None = None,
    states_out: Tensor | None = None,
    num_words_out: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Encode a batch of symbol rows against per-symbol distributions.

    Args:
        symbols: int32 CUDA ``[B, N]`` symbols.
        indexes: int32 CUDA ``[B, N]`` distribution index per symbol, in
            ``[0, num_dist)``.
        enc_table: from :func:`build_tables` (built with the same ``use_bypass``).
        prob_bits: must match the value used in :func:`build_tables`.
        use_bypass: if True, symbols outside ``[0, max_alphabet)`` or with zero
            probability are coded as the sentinel with their raw value in the
            stream; otherwise every symbol must be in range with non-zero
            probability.
        bypass_precision: raw bits per bypassed symbol (16 or 32).
        offsets: optional int32 CUDA ``[num_dist]`` subtracted from each symbol
            before coding, inside the kernel. Bypassed positions store the
            original unshifted value.

    Returns:
        ``(words, states, num_words)``. ``words`` is int16 ``[B, row_stride]``
        (uint16 stream words), ``states`` int32 ``[B, 32]``, ``num_words`` int32
        ``[B]``. Only ``num_words[b]`` words of row b are valid.
    """
    return torch.ops.dietgpu.learned_encode(
        symbols,
        indexes,
        enc_table,
        prob_bits,
        use_bypass,
        bypass_precision,
        offsets,
        words_out,
        states_out,
        num_words_out,
    )


def decode(
    words: Tensor,
    states: Tensor,
    num_words: Tensor,
    indexes: Tensor,
    cdf: Tensor,
    dec_table: Tensor,
    prob_bits: int = DEFAULT_PROB_BITS,
    lookup_bits: int = DEFAULT_PROB_BITS,
    use_bypass: bool = False,
    bypass_precision: int = DEFAULT_BYPASS_PRECISION,
    offsets: Tensor | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Decode a bitstream produced by :func:`encode` back to int32 symbols.

    Args:
        words: int16 CUDA ``[B, >= row_stride]`` stream words.
        states: int32 CUDA ``[B, 32]`` final lane states.
        num_words: int32 CUDA ``[B]`` valid word count per row.
        indexes: int32 CUDA ``[B, N]`` the same distribution indexes used to
            encode.
        cdf / dec_table: from :func:`build_tables` (rebuilt from the same PMFs).
        prob_bits / lookup_bits / use_bypass / bypass_precision: must match
            encoding.
        offsets: the same per-distribution offsets used to encode.

    Returns:
        int32 CUDA ``[B, N]`` decoded symbols.
    """
    return torch.ops.dietgpu.learned_decode(
        words,
        states,
        num_words,
        indexes,
        cdf,
        dec_table,
        prob_bits,
        lookup_bits,
        use_bypass,
        bypass_precision,
        offsets,
        out,
    )


# ============================================================================
# tANS low-level ops
# ============================================================================


def tans_build_tables(
    freqs: Tensor, prob_bits: int = DEFAULT_PROB_BITS, use_bypass: bool = False
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build FSE-style tANS tables from external PMFs.

    Returns ``(state_table, symbol_tt, dtable, pdf)``. ``prob_bits`` is the table
    log (table size ``2**prob_bits``). tANS decode is a single table access per
    symbol; best for decode-heavy, small-alphabet, few-distribution workloads.
    """
    return torch.ops.dietgpu.learned_tans_build_tables(freqs, prob_bits, use_bypass)


def tans_encode(
    symbols: Tensor,
    indexes: Tensor,
    state_table: Tensor,
    symbol_tt: Tensor,
    pdf: Tensor,
    prob_bits: int = DEFAULT_PROB_BITS,
    use_bypass: bool = False,
    bypass_precision: int = DEFAULT_BYPASS_PRECISION,
    stream_bits: int = 16,
    offsets: Tensor | None = None,
    words_out: Tensor | None = None,
    num_bits_out: Tensor | None = None,
    num_interleaves: int = 1,
) -> tuple[Tensor, Tensor]:
    """Encode with tANS. Returns ``(words, num_bits)``.

    ``words`` is uint8 ``[B, row_bytes]`` (byte-granular bitstream); ``num_bits``
    int32 ``[B, num_interleaves]`` holds each lane's exact total bit count (the
    decoder reads the stream backward). ``stream_bits`` (8 or 16) is the
    decoder's reload chunk width and must match at decode time.
    ``num_interleaves`` in {1,2,4,8,32} lanes code one row; 1 is one thread per
    row and produces a byte-identical stream to the serial coder.
    """
    return torch.ops.dietgpu.learned_tans_encode(
        symbols,
        indexes,
        state_table,
        symbol_tt,
        pdf,
        prob_bits,
        use_bypass,
        bypass_precision,
        stream_bits,
        offsets,
        words_out,
        num_bits_out,
        num_interleaves,
    )


def tans_decode(
    words: Tensor,
    num_bits: Tensor,
    indexes: Tensor,
    dtable: Tensor,
    prob_bits: int,
    max_alphabet: int,
    use_bypass: bool = False,
    bypass_precision: int = DEFAULT_BYPASS_PRECISION,
    stream_bits: int = 16,
    offsets: Tensor | None = None,
    out: Tensor | None = None,
    num_interleaves: int = 1,
) -> Tensor:
    """Decode a tANS bitstream back to int32 symbols ``[B, N]``."""
    return torch.ops.dietgpu.learned_tans_decode(
        words,
        num_bits,
        indexes,
        dtable,
        prob_bits,
        max_alphabet,
        use_bypass,
        bypass_precision,
        stream_bits,
        offsets,
        out,
        num_interleaves,
    )


# ============================================================================
# Compact serialization (format v2)
# ============================================================================

_STREAM_MAGIC = b"DLN2"
_STREAM_VERSION = 2
_IMPL_FLAG_RANS = 0
_IMPL_FLAG_TANS = 1
# magic, version, impl, prob_bits, use_bypass, bypass_precision, stream_bits,
# num_interleaves, lookup_bits, max_alphabet, B, N, row_stride
_STREAM_HEADER = struct.Struct("<4sBBBBBBBBIIII")


def _gather_rows(mat: Tensor, counts: Tensor) -> Tensor:
    """Concatenate the first ``counts[r]`` elements of each row of ``mat``."""
    b, stride = mat.shape
    total = int(counts.sum())
    if total == 0:
        return mat.view(-1)[:0]
    dev = mat.device
    row_ids = torch.repeat_interleave(torch.arange(b, device=dev), counts)
    starts = torch.cumsum(counts, 0) - counts
    within = torch.arange(total, device=dev) - starts[row_ids]
    return mat.view(-1)[row_ids * stride + within]


def _scatter_rows(flat: Tensor, counts: Tensor, stride: int) -> Tensor:
    """Inverse of :func:`_gather_rows`: rebuild a ``[B, stride]`` padded matrix."""
    b = counts.numel()
    dev = flat.device
    out = torch.zeros(b * stride, dtype=flat.dtype, device=dev)
    total = int(counts.sum())
    if total:
        row_ids = torch.repeat_interleave(torch.arange(b, device=dev), counts)
        starts = torch.cumsum(counts, 0) - counts
        within = torch.arange(total, device=dev) - starts[row_ids]
        out[row_ids * stride + within] = flat
    return out.reshape(b, stride)


class LearnedStream:
    """A coded bitstream plus the metadata needed to decode it.

    Holds the device tensors produced by the coder. ``to_bytes`` / ``from_bytes``
    serialize it compactly for storage: only each row's *valid* prefix is
    written, never the worst-case padding. The probability tables are NOT
    included (the decoder rebuilds them from the same PMFs via
    :meth:`TorchANSInterface.init_params`).

    ``num_words`` is the per-row uint16 word count for rANS and the per-row exact
    total bit count for tANS.
    """

    __slots__ = (
        "bypass_precision",
        "impl",
        "lookup_bits",
        "max_alphabet",
        "num_interleaves",
        "num_symbols",
        "num_words",
        "prob_bits",
        "states",
        "stream_bits",
        "use_bypass",
        "words",
    )

    def __init__(
        self,
        impl: str,
        words: Tensor,
        num_words: Tensor,
        states: Tensor | None,
        prob_bits: int,
        use_bypass: bool,
        max_alphabet: int,
        num_symbols: int,
        bypass_precision: int = DEFAULT_BYPASS_PRECISION,
        stream_bits: int = 16,
        num_interleaves: int = 32,
        lookup_bits: int = -1,
    ) -> None:
        self.impl = impl
        self.words = words
        self.num_words = num_words
        self.states = states
        self.prob_bits = prob_bits
        self.use_bypass = use_bypass
        self.bypass_precision = bypass_precision
        self.stream_bits = stream_bits
        self.num_interleaves = num_interleaves
        self.lookup_bits = lookup_bits
        self.max_alphabet = max_alphabet
        self.num_symbols = num_symbols

    @property
    def is_tans(self) -> bool:
        return self.impl.startswith("tans")

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.words.size(0)), self.num_symbols)

    def _row_bytes(self) -> Tensor:
        """Serialized byte length of each row's compact payload (on device)."""
        b = int(self.words.size(0))
        if self.is_tans:
            # Per-lane exact bit counts; a row is the sum of ceil(bits/8).
            return ((self.num_words.to(torch.int64) + 7) // 8).reshape(b, -1).sum(1)
        # rANS row = num_words uint16 words + 32 uint32 lane states.
        return self.num_words.to(torch.int64) * 2 + 32 * 4

    def nbytes(self) -> int:
        """Exact serialized size in bytes (what :meth:`to_bytes` produces)."""
        b = int(self.words.size(0))
        # header + uint32[B] row byte lengths + payloads (+ tANS per-lane counts)
        extra = b * self.num_interleaves * 4 if self.is_tans else 0
        return _STREAM_HEADER.size + b * 4 + extra + int(self._row_bytes().sum())

    def to_bytes(self) -> bytes:
        b = int(self.words.size(0))
        row_stride = int(self.words.size(1))
        impl_flag = _IMPL_FLAG_TANS if self.is_tans else _IMPL_FLAG_RANS
        out = bytearray(
            _STREAM_HEADER.pack(
                _STREAM_MAGIC,
                _STREAM_VERSION,
                impl_flag,
                self.prob_bits,
                int(self.use_bypass),
                self.bypass_precision,
                self.stream_bits,
                self.num_interleaves,
                max(self.lookup_bits, 0),
                self.max_alphabet,
                b,
                self.num_symbols,
                row_stride,
            )
        )
        row_bytes = self._row_bytes()
        out += row_bytes.cpu().numpy().astype("<u4").tobytes()
        if self.is_tans:
            # Per-lane bit counts are not derivable from the row length alone.
            out += self.num_words.cpu().numpy().astype("<i4").tobytes()
            out += _gather_rows(self.words, row_bytes).cpu().numpy().tobytes()
            return bytes(out)

        # rANS: interleave each row's words then its 32 states. Every row length
        # is even, so the payload can be assembled through an int16 view.
        nw = self.num_words.to(torch.int64)
        offs16 = (torch.cumsum(row_bytes, 0) - row_bytes) // 2
        total16 = int(row_bytes.sum()) // 2
        buf = torch.empty(total16, dtype=torch.int16, device=self.words.device)
        totw = int(nw.sum())
        if totw:
            rid = torch.repeat_interleave(torch.arange(b, device=nw.device), nw)
            within = (
                torch.arange(totw, device=nw.device) - (torch.cumsum(nw, 0) - nw)[rid]
            )
            buf[offs16[rid] + within] = _gather_rows(self.words, nw)
        sid = torch.repeat_interleave(torch.arange(b, device=nw.device), 64)
        k = torch.arange(64, device=nw.device).repeat(b)
        buf[offs16[sid] + nw[sid] + k] = self.states.view(torch.int16).reshape(-1)
        out += buf.view(torch.uint8).cpu().numpy().tobytes()
        return bytes(out)

    @classmethod
    def from_bytes(
        cls, data: bytes, device: torch.device | str = "cuda"
    ) -> LearnedStream:
        (
            magic,
            version,
            impl_flag,
            prob_bits,
            use_bypass,
            bypass_precision,
            stream_bits,
            num_interleaves,
            lookup_bits,
            max_alphabet,
            b,
            n,
            row_stride,
        ) = _STREAM_HEADER.unpack_from(data)
        if magic != _STREAM_MAGIC:
            raise ValueError("not a dietgpu learned stream (bad magic)")
        if version != _STREAM_VERSION:
            raise ValueError(
                f"unsupported learned stream version {version}; this build "
                f"reads version {_STREAM_VERSION} (the pre-release v1 format "
                "was a half-finished layout and is not supported)"
            )
        use_bypass = bool(use_bypass)
        is_tans = impl_flag == _IMPL_FLAG_TANS
        impl = "tans32" if is_tans else _IMPL_RANS
        dev = torch.device(device)
        pos = _STREAM_HEADER.size

        def take(count: int, dtype: torch.dtype) -> Tensor:
            nonlocal pos
            nbytes = count * torch.empty(0, dtype=dtype).element_size()
            t = torch.frombuffer(bytearray(data[pos : pos + nbytes]), dtype=dtype).to(
                dev
            )
            pos += nbytes
            return t

        # uint32[B] row byte lengths, then the concatenated compact payloads.
        row_bytes = take(b, torch.int32).to(torch.int64)
        if is_tans:
            num_words = take(b * num_interleaves, torch.int32).reshape(
                b, num_interleaves
            )
            flat = take(int(row_bytes.sum()), torch.uint8)
            words = _scatter_rows(flat, row_bytes, row_stride)
            states = None
        else:
            # Each row is num_words uint16 words followed by 32 uint32 states;
            # every row length is even, so read the payload through an int16 view.
            num_words = ((row_bytes - 32 * 4) // 2).to(torch.int32)
            nw = num_words.to(torch.int64)
            payload = take(int(row_bytes.sum()) // 2, torch.int16)
            offs16 = (torch.cumsum(row_bytes, 0) - row_bytes) // 2
            dev = payload.device
            totw = int(nw.sum())
            if totw:
                rid = torch.repeat_interleave(torch.arange(b, device=dev), nw)
                within = (
                    torch.arange(totw, device=dev) - (torch.cumsum(nw, 0) - nw)[rid]
                )
                words_flat = payload[offs16[rid] + within]
            else:
                words_flat = payload[:0]
            words = _scatter_rows(words_flat, nw, row_stride)
            sid = torch.repeat_interleave(torch.arange(b, device=dev), 64)
            k = torch.arange(64, device=dev).repeat(b)
            states = payload[offs16[sid] + nw[sid] + k].view(torch.int32).reshape(b, 32)
        return cls(
            impl,
            words,
            num_words,
            states,
            prob_bits,
            use_bypass,
            max_alphabet,
            n,
            bypass_precision,
            stream_bits,
            num_interleaves,
            lookup_bits,
        )


# ============================================================================
# High-level CompressAI-style interface
# ============================================================================


class TorchANSInterface:
    """CompressAI-style entropy coder backed by the GPU learned ANS codec.

    Mirrors the ``init_params`` / ``encode_with_indexes`` / ``decode_with_indexes``
    contract of CompressAI's entropy coders (and torch_ans), so it can stand in
    for them in a learned compression pipeline. The probability model is supplied
    by the caller (typically a neural network's PMF output); the codec quantizes
    it once in :meth:`init_params` and codes symbols against it.

    Args:
        impl: ``"rans32_16"`` (default) is warp-interleaved rANS (one warp per
            row, fast for large batches). ``"tans32"`` / ``"tans16"`` /
            ``"tans8"`` are FSE-style table-driven tANS (one thread per row,
            single-access decode); they differ only in the table-log cap they
            enforce (15 / 15 / 7).
        freq_precision: probability precision in ``[7, 15]`` (table log for
            tANS), additionally capped by ``impl``.
        device: CUDA device for the tables and coding.
        use_bypass: code out-of-range / zero-probability symbols as the in-stream
            sentinel (default True, matching CompressAI's bypass coding). Costs
            nothing when every symbol is in range.
        inverse_cdf_precision: decode lookup table log, or ``"auto"`` / -1.
        num_interleaves: lane-group width. tANS accepts 1/2/4/8/32 (G lanes share
            a row's payload cursor) and defaults to 1, the smallest archive and
            byte-identical to the serial coder; 32 is ~10x faster at 2048 rows but
            ~18% larger. rANS is always 32 (one warp per row).
        bypass_precision: raw bits per bypassed symbol (16 or 32).
        stream_bits: tANS reader reload chunk width (8 or 16).
        reuse_buffers: cache and reuse the output buffers keyed by (B, N). Removes
            most of the per-call allocation cost (measured 29.3 -> 25.7 us at 8
            rows). **Contract**: a returned tensor is overwritten by the next
            call of the same shape, so consume or serialize it before coding
            again. Off by default, which hands out fresh storage every call.
    """

    def __init__(
        self,
        impl: str = _IMPL_RANS,
        freq_precision: int = DEFAULT_PROB_BITS,
        device: torch.device | str = "cuda",
        use_bypass: bool = True,
        inverse_cdf_precision: int | str = -1,
        num_interleaves: int | None = None,
        bypass_precision: int = DEFAULT_BYPASS_PRECISION,
        stream_bits: int = 16,
        reuse_buffers: bool = False,
    ) -> None:
        if impl in ("rans", _IMPL_RANS):
            impl = _IMPL_RANS
        elif impl == "tans":
            impl = "tans32"
        if impl != _IMPL_RANS and impl not in _TANS_CAPS:
            raise ValueError(
                f"unsupported impl {impl!r}; supported: {_IMPL_RANS}, "
                + ", ".join(sorted(_TANS_CAPS))
            )
        if not (MIN_PROB_BITS <= freq_precision <= MAX_PROB_BITS):
            raise ValueError(
                f"freq_precision must be in [{MIN_PROB_BITS}, {MAX_PROB_BITS}]"
            )
        if impl in _TANS_CAPS and freq_precision > _TANS_CAPS[impl]:
            raise ValueError(
                f"impl={impl!r} caps freq_precision at {_TANS_CAPS[impl]}, "
                f"got {freq_precision}"
            )
        # rANS is one warp per row (32); tANS defaults to one thread per row (1),
        # the smallest archive and byte-identical to the serial coder. Larger
        # tANS factors trade archive size for throughput and are opt-in.
        if num_interleaves is None:
            num_interleaves = 1 if impl in _TANS_CAPS else 32
        if impl in _TANS_CAPS:
            if num_interleaves not in (1, 2, 4, 8, 32):
                raise ValueError(
                    "tANS num_interleaves must be 1, 2, 4, 8 or 32, got "
                    f"{num_interleaves}"
                )
        elif num_interleaves != 32:
            raise ValueError(
                "rANS num_interleaves must be 32 (one warp per row); sub-warp "
                "lane groups are not implemented"
            )
        if bypass_precision not in (16, 32):
            raise ValueError("bypass_precision must be 16 or 32")
        if stream_bits not in (8, 16):
            raise ValueError("stream_bits must be 8 or 16")
        self.impl = impl
        self.is_tans = impl.startswith("tans")
        self.freq_precision = freq_precision
        self.device = torch.device(device)
        self.use_bypass = use_bypass
        self.inverse_cdf_precision = _resolve_inverse_cdf_precision(
            inverse_cdf_precision
        )
        self.num_interleaves = num_interleaves
        self.bypass_precision = bypass_precision
        self.stream_bits = stream_bits
        self._tables: tuple | None = None
        self._offsets: Tensor | None = None
        self._max_alphabet = 0
        self._lookup_bits = -1
        self.reuse_buffers = reuse_buffers
        self._bufs: dict = {}

    def _buf(self, key: tuple, shape: tuple, dtype: torch.dtype) -> Tensor | None:
        """Output buffer cache keyed by (role, B, N), used only when opted in.

        At small batches the three ``torch.empty`` calls dominate the op
        (measured ~11.7 us of a ~18 us encode on sm_89), so reusing them removes
        most of the fixed per-call floor. The contract is the same as torch_ans's
        preallocated stream: a returned tensor is **overwritten by the next call
        of the same shape**, so consume or serialize it before coding again.
        """
        if not self.reuse_buffers:
            return None
        t = self._bufs.get(key)
        if t is None or tuple(t.shape) != shape or t.dtype != dtype:
            t = torch.empty(shape, dtype=dtype, device=self.device)
            self._bufs[key] = t
        return t

    def init_params(
        self,
        freqs: Tensor,
        num_freqs: Tensor | None = None,
        offsets: Tensor | None = None,
    ) -> None:
        """Set the probability model.

        Args:
            freqs: ``[num_dist, max_alphabet]`` PMF counts (int) or probabilities
                (float). Float PMFs are scaled to integer counts. Each row is
                normalized to ``2**freq_precision`` (minus one slot when
                ``use_bypass`` reserves the sentinel).
            num_freqs: optional ``[num_dist]`` per-distribution alphabet sizes.
                Entries at or beyond ``num_freqs[k]`` in row k are treated as
                zero-probability, so symbols outside that distribution's own
                alphabet bypass (requires ``use_bypass``).
            offsets: optional ``[num_dist]`` int offset subtracted from symbols
                before coding and added back after decoding (CompressAI
                semantics).
        """
        if freqs.dim() != 2:
            raise ValueError("freqs must be 2-D [num_dist, max_alphabet]")
        f = freqs.to(self.device)
        if f.is_floating_point():
            counts = (f * 65536.0).round().clamp_min(0).to(torch.int32)
        else:
            counts = f.to(torch.int32)
        counts = counts.contiguous()
        if num_freqs is not None:
            nf = num_freqs.to(self.device).to(torch.int64).reshape(-1)
            if nf.numel() != counts.size(0):
                raise ValueError("num_freqs must have one entry per distribution")
            if bool(((nf < 1) | (nf > counts.size(1))).any()):
                raise ValueError("num_freqs entries must be in [1, max_alphabet]")
            # Mask each row to its own alphabet; the zeroed tail then has pdf 0
            # and routes to bypass, exactly like CompressAI's cdfs_sizes.
            col = torch.arange(counts.size(1), device=self.device).unsqueeze(0)
            counts = counts.masked_fill(col >= nf.unsqueeze(1), 0)
        if self.is_tans:
            self._tables = tans_build_tables(
                counts, self.freq_precision, self.use_bypass
            )
            self._lookup_bits = -1
        else:
            self._tables = build_tables(
                counts,
                self.freq_precision,
                self.use_bypass,
                self.inverse_cdf_precision,
            )
            self._lookup_bits = int(self._tables[3])
        self._max_alphabet = int(freqs.size(1))
        if offsets is not None:
            self._offsets = offsets.to(self.device).to(torch.int32).contiguous()
        else:
            self._offsets = torch.zeros(
                int(freqs.size(0)), dtype=torch.int32, device=self.device
            )

    def _require_params(self) -> None:
        if self._tables is None:
            raise RuntimeError("call init_params before coding")

    def encode_with_indexes(self, symbols: Tensor, indexes: Tensor) -> LearnedStream:
        """Encode ``symbols`` ``[B, N]`` with per-symbol distribution ``indexes``."""
        self._require_params()
        syms = symbols.to(self.device).to(torch.int32).contiguous()
        idx = indexes.to(self.device).to(torch.int32).contiguous()
        if syms.shape != idx.shape or syms.dim() != 2:
            raise ValueError("symbols and indexes must be 2-D with equal shape")
        # Offsets are applied inside the kernel (no extra full-tensor passes).
        b, n = int(syms.size(0)), int(syms.size(1))
        if self.is_tans:
            state_table, symbol_tt, _dtable, pdf = self._tables
            stride = tans_row_stride_bytes(
                n,
                self.freq_precision,
                self.use_bypass,
                self.bypass_precision,
                self.num_interleaves,
            )
            words, num_bits = tans_encode(
                syms,
                idx,
                state_table,
                symbol_tt,
                pdf,
                self.freq_precision,
                self.use_bypass,
                self.bypass_precision,
                self.stream_bits,
                self._offsets,
                self._buf(("words", b, n), (b, stride), torch.uint8),
                self._buf(("nw", b, n), (b, self.num_interleaves), torch.int32),
                self.num_interleaves,
            )
            states = None
        else:
            enc_table, _cdf, _dec_table, lookup_bits = self._tables
            stride = rans_row_stride(n, self.use_bypass, self.bypass_precision)
            words, states, num_bits = encode(
                syms,
                idx,
                enc_table,
                self.freq_precision,
                self.use_bypass,
                self.bypass_precision,
                self._offsets,
                self._buf(("words", b, n), (b, stride), torch.int16),
                self._buf(("states", b, n), (b, 32), torch.int32),
                self._buf(("nw", b, n), (b,), torch.int32),
            )
            self._lookup_bits = int(lookup_bits)
        return LearnedStream(
            self.impl,
            words,
            num_bits,
            states,
            self.freq_precision,
            self.use_bypass,
            self._max_alphabet,
            int(syms.size(1)),
            self.bypass_precision,
            self.stream_bits,
            self.num_interleaves,
            self._lookup_bits,
        )

    def decode_with_indexes(self, stream: LearnedStream, indexes: Tensor) -> Tensor:
        """Decode a :class:`LearnedStream` back to symbols ``[B, N]``."""
        self._require_params()
        idx = indexes.to(self.device).to(torch.int32).contiguous()
        out = self._buf(
            ("dec", int(idx.size(0)), int(idx.size(1))),
            (int(idx.size(0)), int(idx.size(1))),
            torch.int32,
        )
        if stream.is_tans:
            _, _, dtable, _ = self._tables
            return tans_decode(
                stream.words,
                stream.num_words,
                idx,
                dtable,
                stream.prob_bits,
                stream.max_alphabet,
                stream.use_bypass,
                stream.bypass_precision,
                stream.stream_bits,
                self._offsets,
                out,
                stream.num_interleaves,
            )
        _, cdf, dec_table, lookup_bits = self._tables
        return decode(
            stream.words,
            stream.states,
            stream.num_words,
            idx,
            cdf,
            dec_table,
            stream.prob_bits,
            int(lookup_bits),
            stream.use_bypass,
            stream.bypass_precision,
            self._offsets,
            out,
        )


# ============================================================================
# One-shot functional API (mirrors dietgpu.compress_data_simple)
# ============================================================================


def compress_data_simple(
    freqs: Tensor,
    symbols: Tensor,
    indexes: Tensor,
    *,
    impl: str = _IMPL_RANS,
    freq_precision: int = DEFAULT_PROB_BITS,
    use_bypass: bool = True,
    inverse_cdf_precision: int | str = -1,
    num_interleaves: int | None = None,
    bypass_precision: int = DEFAULT_BYPASS_PRECISION,
    stream_bits: int = 16,
    offsets: Tensor | None = None,
    num_freqs: Tensor | None = None,
    device: torch.device | str | None = None,
) -> LearnedStream:
    """One-shot compression against external PMFs, no instance to manage.

    The functional counterpart of :func:`dietgpu.compress_data_simple`: builds
    a throwaway :class:`TorchANSInterface`, quantizes ``freqs`` once and
    encodes. Same bitstream and archive as the class path -- a convenience
    entry point, not a second codec. Every call rebuilds the coding tables, so
    when coding repeatedly against the same model keep a
    :class:`TorchANSInterface` instance and call ``init_params`` once (the same
    trade-off as passing ``temp_mem`` on the bulk path).

    Args:
        freqs: ``[num_dist, max_alphabet]`` PMF counts (int) or probabilities
            (float), as in :meth:`TorchANSInterface.init_params`.
        symbols: int32 ``[B, N]`` symbols.
        indexes: int32 ``[B, N]`` distribution index per symbol, in
            ``[0, num_dist)``.
        impl / freq_precision / use_bypass / inverse_cdf_precision /
            num_interleaves / bypass_precision / stream_bits: as in
            :class:`TorchANSInterface`.
        offsets / num_freqs: as in :meth:`TorchANSInterface.init_params`.
        device: CUDA device for the tables and coding. Defaults to ``symbols``'
            device, or ``"cuda"`` when symbols are on the host.

    Returns:
        A :class:`LearnedStream`; serialize it with ``stream.to_bytes()``. The
        archive carries no table, so the decoder must be given the same
        ``freqs`` / ``num_freqs`` / ``offsets`` (see
        :func:`decompress_data_simple`).
    """
    if device is None:
        device = symbols.device if symbols.device.type == "cuda" else "cuda"
    coder = TorchANSInterface(
        impl=impl,
        freq_precision=freq_precision,
        device=device,
        use_bypass=use_bypass,
        inverse_cdf_precision=inverse_cdf_precision,
        num_interleaves=num_interleaves,
        bypass_precision=bypass_precision,
        stream_bits=stream_bits,
    )
    coder.init_params(freqs, num_freqs=num_freqs, offsets=offsets)
    return coder.encode_with_indexes(symbols, indexes)


def decompress_data_simple(
    stream: LearnedStream,
    freqs: Tensor,
    indexes: Tensor,
    *,
    offsets: Tensor | None = None,
    num_freqs: Tensor | None = None,
    inverse_cdf_precision: int | str | None = None,
    device: torch.device | str | None = None,
) -> Tensor:
    """One-shot decompression of a :class:`LearnedStream`, no instance to manage.

    The functional counterpart of :func:`dietgpu.decompress_data_simple`. All
    coding parameters (``impl``, ``freq_precision``, ``use_bypass``,
    ``bypass_precision``, ``stream_bits``, ``num_interleaves``) are recovered
    from the stream; only the probability model must be supplied again,
    exactly as at encode time. The archive carries no table and this path has
    no checksum: a mismatched model is undefined behaviour, not an error.

    Args:
        stream: A :class:`LearnedStream` from :func:`compress_data_simple`,
            :meth:`TorchANSInterface.encode_with_indexes` or
            :meth:`LearnedStream.from_bytes`.
        freqs: the SAME ``[num_dist, max_alphabet]`` PMFs used to encode.
        indexes: the SAME int32 ``[B, N]`` distribution indexes used to encode.
        offsets / num_freqs: the same values passed at encode time, if any.
        inverse_cdf_precision: decode lookup table log. Defaults to the value
            recorded in the stream, rebuilding the encoder's table; any valid
            value decodes the same bitstream (it only changes decode speed).
        device: CUDA device to decode on. Defaults to the stream's device.

    Returns:
        int32 CUDA ``[B, N]`` decoded symbols.
    """
    if device is None:
        device = stream.words.device
    if inverse_cdf_precision is None:
        # Feeding back the resolved q is idempotent: learnedLookupBits clamps
        # an explicit q to prob_bits, so the encoder's table is rebuilt exactly.
        inverse_cdf_precision = stream.lookup_bits
    coder = TorchANSInterface(
        impl=stream.impl,
        freq_precision=stream.prob_bits,
        device=device,
        use_bypass=stream.use_bypass,
        inverse_cdf_precision=inverse_cdf_precision,
        num_interleaves=stream.num_interleaves,
        bypass_precision=stream.bypass_precision,
        stream_bits=stream.stream_bits,
    )
    coder.init_params(freqs, num_freqs=num_freqs, offsets=offsets)
    return coder.decode_with_indexes(stream, indexes)
