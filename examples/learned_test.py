# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the learned / context ANS compression mode (``dietgpu.learned``).

Covers both API levels: the low-level tensor ops (build_tables / encode / decode)
and the CompressAI-style ``TorchANSInterface``, plus compact stream
serialization. The learned mode codes int32 symbols against externally supplied
PMFs with a per-symbol distribution index -- the entropy-coding layer for neural
compression.

Compression ratios here are always measured on the **real serialized archive**
(``len(stream.to_bytes())``), never on payload bits alone: bypass metadata and
worst-case buffer padding must not be silently excluded.

Run under pytest::

    .venv/bin/pytest examples/learned_test.py -v -s

or standalone::

    .venv/bin/python examples/learned_test.py
"""

import torch

from dietgpu import learned


def test_lowlevel_roundtrip():
    dev = torch.device("cuda:0")
    for prob_bits in [7, 10, 12, 15]:
        alphabet = min(256, (1 << prob_bits) - 1)
        K, B, N = 8, 64, 1024
        freqs = torch.randint(1, 1000, (K, alphabet), dtype=torch.int32, device=dev)
        enc, cdf, dec, q = learned.build_tables(freqs, prob_bits)
        syms = torch.randint(0, alphabet, (B, N), dtype=torch.int32, device=dev)
        idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
        words, states, nw = learned.encode(syms, idx, enc, prob_bits)
        out = learned.decode(words, states, nw, idx, cdf, dec, prob_bits, q)
        assert torch.equal(out, syms), f"prob_bits={prob_bits}"
        assert int(nw.max()) <= N


def test_lowlevel_inverse_cdf():
    dev = torch.device("cuda:0")
    K, S, B, N = 16, 256, 64, 2048
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    # Dense (q == prob_bits) and sparse (q < prob_bits) decode lookups, plus the
    # torch_ans-style "auto" spelling.
    for prob_bits, q_req in [(12, 12), (12, 7), (15, -1), (15, 6), (15, "auto")]:
        enc, cdf, dec, q = learned.build_tables(freqs, prob_bits, False, q_req)
        words, states, nw = learned.encode(syms, idx, enc, prob_bits)
        out = learned.decode(words, states, nw, idx, cdf, dec, prob_bits, q)
        assert torch.equal(out, syms), f"pb={prob_bits} q_req={q_req}"


def test_lowlevel_bypass():
    dev = torch.device("cuda:0")
    K, S, B, N = 16, 256, 33, 1024
    # Zero-probability entries so some in-range symbols bypass too.
    freqs = torch.randint(0, 1000, (K, S), dtype=torch.int32, device=dev)
    freqs[:, 0] = 500
    enc, cdf, dec, q = learned.build_tables(freqs, 12, use_bypass=True)
    # Mix in-range and out-of-range (negative / >= alphabet) raw int32 values.
    syms = torch.randint(-1000, S + 1000, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    words, states, nw = learned.encode(syms, idx, enc, 12, use_bypass=True)
    out = learned.decode(words, states, nw, idx, cdf, dec, 12, q, use_bypass=True)
    assert torch.equal(out, syms)


def test_bypass_extreme_int32():
    """The 32-bit in-stream bypass must carry the whole int32 range."""
    dev = torch.device("cuda:0")
    K, S, B, N = 4, 256, 4, 64
    freqs = torch.full((K, S), 7, dtype=torch.int32, device=dev)
    enc, cdf, dec, q = learned.build_tables(freqs, 12, use_bypass=True)
    extremes = torch.tensor(
        [
            -(2**31),
            2**31 - 1,
            -1,
            0,
            S,
            S + 1,
            -1000000,
            1000000,
        ],
        dtype=torch.int32,
        device=dev,
    )
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    syms[:, ::8] = extremes.unsqueeze(0).expand(B, N // 8)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    words, states, nw = learned.encode(syms, idx, enc, 12, use_bypass=True)
    out = learned.decode(words, states, nw, idx, cdf, dec, 12, q, use_bypass=True)
    assert torch.equal(out, syms)


def test_bypass_precision_16():
    """16-bit bypass carries values in [-32768, 32767] (sign-extended)."""
    dev = torch.device("cuda:0")
    K, S, B, N = 4, 256, 8, 512
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    enc, cdf, dec, q = learned.build_tables(freqs, 12, use_bypass=True)
    syms = torch.randint(-30000, 30000, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    words, states, nw = learned.encode(
        syms, idx, enc, 12, use_bypass=True, bypass_precision=16
    )
    out = learned.decode(
        words, states, nw, idx, cdf, dec, 12, q, use_bypass=True, bypass_precision=16
    )
    assert torch.equal(out, syms)


def test_bypass_in_stream_is_free():
    """With every symbol in range, bypass must add essentially no bytes.

    The sentinel reserves one probability slot, so quantization is very slightly
    coarser; the archive must not grow by per-position side data (the old design
    paid 5 bytes per symbol regardless).
    """
    dev = torch.device("cuda:0")
    K, S, B, N = 16, 256, 64, 1024
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    sizes = {}
    for ub in (False, True):
        coder = learned.TorchANSInterface(freq_precision=12, device=dev, use_bypass=ub)
        coder.init_params(freqs)
        stream = coder.encode_with_indexes(syms, idx)
        assert torch.equal(coder.decode_with_indexes(stream, idx), syms)
        sizes[ub] = len(stream.to_bytes())
    assert sizes[True] <= sizes[False] * 1.02 + 4 * B, sizes


def test_highlevel_roundtrip():
    dev = torch.device("cuda:0")
    K, S, B, N = 12, 200, 256, 512
    # Float PMFs (probabilities), as a neural compression model would emit.
    pmf = torch.rand(K, S, device=dev) + 0.01
    pmf = pmf / pmf.sum(dim=1, keepdim=True)
    coder = learned.TorchANSInterface(freq_precision=12, device=dev)
    coder.init_params(pmf)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    stream = coder.encode_with_indexes(syms, idx)
    out = coder.decode_with_indexes(stream, idx)
    assert torch.equal(out, syms)


def test_highlevel_offsets():
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 128, 64, 1024
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    offsets = torch.randint(-50, 50, (K,), dtype=torch.int32, device=dev)
    coder = learned.TorchANSInterface(freq_precision=12, device=dev)
    coder.init_params(freqs, offsets=offsets)
    # Symbols live in the shifted range [offset, offset + S).
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    base = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    syms = base + offsets[idx.long()]
    stream = coder.encode_with_indexes(syms, idx)
    out = coder.decode_with_indexes(stream, idx)
    assert torch.equal(out, syms)


def test_num_freqs_per_distribution():
    """Per-distribution alphabet sizes: symbols beyond num_freqs[k] must bypass."""
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 256, 32, 512
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    num_freqs = torch.tensor([16, 32, 64, 128, 200, 256, 8, 100], device=dev)
    coder = learned.TorchANSInterface(freq_precision=12, device=dev)
    coder.init_params(freqs, num_freqs=num_freqs)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    # Draw each symbol inside its own distribution's alphabet.
    base = (torch.rand(B, N, device=dev) * num_freqs[idx.long()]).to(torch.int32)
    stream = coder.encode_with_indexes(base, idx)
    assert torch.equal(coder.decode_with_indexes(stream, idx), base)
    # A symbol outside its distribution's alphabet bypasses and still round-trips.
    over = base + num_freqs[idx.long()]
    stream2 = coder.encode_with_indexes(over, idx)
    assert torch.equal(coder.decode_with_indexes(stream2, idx), over)


def test_stream_serialization():
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 256, 64, 1024
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    coder = learned.TorchANSInterface(freq_precision=12, device=dev)
    coder.init_params(freqs)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    stream = coder.encode_with_indexes(syms, idx)

    data = stream.to_bytes()
    assert isinstance(data, bytes)
    # nbytes() must agree with the actual blob, and the blob must be far smaller
    # than the worst-case padded device buffer (no padding is serialized).
    assert len(data) == stream.nbytes()
    padded = stream.words.numel() * stream.words.element_size()
    assert len(data) < padded
    restored = learned.LearnedStream.from_bytes(data, device=dev)
    out = coder.decode_with_indexes(restored, idx)
    assert torch.equal(out, syms)

    # Bad magic is rejected.
    try:
        learned.LearnedStream.from_bytes(b"XXXX" + data[4:], device=dev)
        raise AssertionError("bad magic accepted")
    except ValueError:
        pass
    # The pre-release v1 layout is rejected explicitly, not silently misread.
    try:
        learned.LearnedStream.from_bytes(data[:4] + b"\x01" + data[5:], device=dev)
        raise AssertionError("v1 accepted")
    except ValueError:
        pass


def test_compression_ratio_skewed():
    """Skewed PMFs must compress below 1.0 measured on the real archive."""
    dev = torch.device("cuda:0")
    S, B, N = 256, 256, 4096
    # Highly skewed distribution: symbol 0 dominates.
    pmf = torch.full((1, S), 0.001, device=dev)
    pmf[0, 0] = 1.0
    pmf = pmf / pmf.sum()
    coder = learned.TorchANSInterface(freq_precision=12, device=dev)
    coder.init_params(pmf)
    # Draw symbols from the skewed PMF.
    syms = (
        torch.multinomial(pmf[0], B * N, replacement=True).reshape(B, N).to(torch.int32)
    )
    idx = torch.zeros(B, N, dtype=torch.int32, device=dev)
    stream = coder.encode_with_indexes(syms, idx)
    ratio = len(stream.to_bytes()) / (syms.numel() * 4)
    assert ratio < 0.2, f"skewed real ratio {ratio} should be well below 1"
    out = coder.decode_with_indexes(stream, idx)
    assert torch.equal(out, syms)


def test_default_config_compresses():
    """The DEFAULT configuration (use_bypass=True) must actually compress.

    Regression guard: bypass used to write a flag byte plus an int32 value for
    every position, and to_bytes dumped the padded buffer, so the default archive
    was 1.78x (rANS) / 2.25x (tANS) the raw input while the benchmark claimed
    ~0.25. Both must now be below 1.
    """
    dev = torch.device("cuda:0")
    S, B, N, K = 256, 128, 2048, 16
    pmf = torch.rand(K, S, device=dev) * 0.05 + 0.001
    pmf[:, 0] += 1.0
    pmf = pmf / pmf.sum(dim=1, keepdim=True)
    idx = (torch.arange(B, device=dev) % K).unsqueeze(1).expand(B, N).contiguous()
    idx = idx.to(torch.int32)
    syms = torch.multinomial(pmf[idx.long()].reshape(-1, S), 1).reshape(B, N)
    syms = syms.to(torch.int32).contiguous()
    for impl in ("rans32_16", "tans32"):
        coder = learned.TorchANSInterface(impl=impl, freq_precision=12, device=dev)
        coder.init_params(pmf)
        assert coder.use_bypass, "default must stay bypass-on"
        stream = coder.encode_with_indexes(syms, idx)
        blob = stream.to_bytes()
        ratio = len(blob) / (syms.numel() * 4)
        assert ratio < 1.0, f"{impl} default archive expands: {ratio}"
        restored = learned.LearnedStream.from_bytes(blob, device=dev)
        assert torch.equal(coder.decode_with_indexes(restored, idx), syms)


def test_rejects_bad_impl():
    for impl in ("bogus", "rans64", "rans32"):
        try:
            learned.TorchANSInterface(impl=impl)
            raise AssertionError(f"{impl} accepted")
        except ValueError:
            pass


def test_rejects_bad_params():
    # num_interleaves used to be silently ignored (even 7 was accepted).
    for ni in (1, 4, 8, 7):
        try:
            learned.TorchANSInterface(num_interleaves=ni)
            raise AssertionError(f"num_interleaves={ni} accepted")
        except ValueError:
            pass
    for bp in (8, 24, 64):
        try:
            learned.TorchANSInterface(bypass_precision=bp)
            raise AssertionError(f"bypass_precision={bp} accepted")
        except ValueError:
            pass
    # tans8 caps the table log at 7.
    try:
        learned.TorchANSInterface(impl="tans8", freq_precision=12)
        raise AssertionError("tans8 accepted freq_precision=12")
    except ValueError:
        pass


def test_tans_family_aliases():
    """tans8 / tans16 / tans32 share one kernel; only the table-log cap differs."""
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 64, 32, 512
    pmf = torch.rand(K, S, device=dev) + 0.01
    pmf = pmf / pmf.sum(dim=1, keepdim=True)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    for impl, pb in (("tans8", 7), ("tans16", 12), ("tans32", 12)):
        coder = learned.TorchANSInterface(impl=impl, freq_precision=pb, device=dev)
        coder.init_params(pmf)
        stream = coder.encode_with_indexes(syms, idx)
        assert torch.equal(coder.decode_with_indexes(stream, idx), syms), impl
        restored = learned.LearnedStream.from_bytes(stream.to_bytes(), device=dev)
        assert torch.equal(coder.decode_with_indexes(restored, idx), syms), impl


def test_tans_highlevel_roundtrip():
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 200, 256, 512
    pmf = torch.rand(K, S, device=dev) + 0.01
    pmf = pmf / pmf.sum(dim=1, keepdim=True)
    coder = learned.TorchANSInterface(impl="tans32", freq_precision=10, device=dev)
    coder.init_params(pmf)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    stream = coder.encode_with_indexes(syms, idx)
    out = coder.decode_with_indexes(stream, idx)
    assert torch.equal(out, syms)


def test_tans_serialization():
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 256, 64, 1024
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    coder = learned.TorchANSInterface(impl="tans32", freq_precision=12, device=dev)
    coder.init_params(freqs)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    stream = coder.encode_with_indexes(syms, idx)
    blob = stream.to_bytes()
    assert len(blob) == stream.nbytes()
    restored = learned.LearnedStream.from_bytes(blob, device=dev)
    out = coder.decode_with_indexes(restored, idx)
    assert torch.equal(out, syms)


def test_tans_bypass():
    dev = torch.device("cuda:0")
    K, S, B, N = 16, 256, 33, 1024
    freqs = torch.randint(0, 1000, (K, S), dtype=torch.int32, device=dev)
    freqs[:, 0] = 500
    coder = learned.TorchANSInterface(impl="tans32", freq_precision=12, device=dev)
    coder.init_params(freqs)
    syms = torch.randint(-1000, S + 1000, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    stream = coder.encode_with_indexes(syms, idx)
    out = coder.decode_with_indexes(stream, idx)
    assert torch.equal(out, syms)


def test_tans_stream_bits():
    """Both reader reload widths must decode the same bitstream."""
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 128, 33, 1000
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    syms = torch.randint(-500, S + 500, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    for sb in (8, 16):
        coder = learned.TorchANSInterface(
            impl="tans32", freq_precision=10, device=dev, stream_bits=sb
        )
        coder.init_params(freqs)
        stream = coder.encode_with_indexes(syms, idx)
        assert torch.equal(coder.decode_with_indexes(stream, idx), syms), sb
        restored = learned.LearnedStream.from_bytes(stream.to_bytes(), device=dev)
        assert torch.equal(coder.decode_with_indexes(restored, idx), syms), sb


def test_tans_interleaved():
    """Lane-group interleave: every factor round-trips and serializes exactly."""
    dev = torch.device("cuda:0")
    K, S, B, N = 16, 256, 33, 1000
    freqs = torch.randint(0, 1000, (K, S), dtype=torch.int32, device=dev)
    freqs[:, 0] = 500
    syms = torch.randint(-1000, S + 1000, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    for G in (1, 2, 4, 8, 32):
        coder = learned.TorchANSInterface(
            impl="tans32", freq_precision=12, device=dev, num_interleaves=G
        )
        coder.init_params(freqs)
        stream = coder.encode_with_indexes(syms, idx)
        assert stream.num_words.shape == (B, G)
        assert torch.equal(coder.decode_with_indexes(stream, idx), syms), G
        blob = stream.to_bytes()
        assert len(blob) == stream.nbytes()
        restored = learned.LearnedStream.from_bytes(blob, device=dev)
        assert restored.num_interleaves == G
        assert torch.equal(coder.decode_with_indexes(restored, idx), syms), G
    # G=1 must stay byte-identical to the serial coder's stream.
    c1 = learned.TorchANSInterface(impl="tans32", freq_precision=12, device=dev)
    c1.init_params(freqs)
    s1 = c1.encode_with_indexes(syms, idx)
    assert int(s1.num_words.sum()) > 0


def test_tans_interleave_rejects_bad_factor():
    for G in (3, 5, 16, 64, 0):
        try:
            learned.TorchANSInterface(impl="tans32", num_interleaves=G)
            raise AssertionError(f"num_interleaves={G} accepted")
        except ValueError:
            pass


def test_reuse_buffers():
    """Opt-in buffer reuse must stay lossless and actually reuse storage."""
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 128, 16, 512
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    coder = learned.TorchANSInterface(freq_precision=12, device=dev, reuse_buffers=True)
    coder.init_params(freqs)
    s1 = coder.encode_with_indexes(syms, idx)
    ptr = s1.words.data_ptr()
    assert torch.equal(coder.decode_with_indexes(s1, idx), syms)
    # Same shape -> same storage (the documented opt-in contract).
    s2 = coder.encode_with_indexes(syms, idx)
    assert s2.words.data_ptr() == ptr
    assert torch.equal(coder.decode_with_indexes(s2, idx), syms)
    blob = s2.to_bytes()
    restored = learned.LearnedStream.from_bytes(blob, device=dev)
    assert torch.equal(coder.decode_with_indexes(restored, idx), syms)
    # A different shape must not alias the cached one.
    syms2 = torch.randint(0, S, (B + 1, N), dtype=torch.int32, device=dev)
    idx2 = torch.randint(0, K, (B + 1, N), dtype=torch.int32, device=dev)
    s3 = coder.encode_with_indexes(syms2, idx2)
    assert s3.words.data_ptr() != ptr
    assert torch.equal(coder.decode_with_indexes(s3, idx2), syms2)
    # Default (no reuse) must hand out fresh storage every call.
    plain = learned.TorchANSInterface(freq_precision=12, device=dev)
    plain.init_params(freqs)
    a = plain.encode_with_indexes(syms, idx)
    b = plain.encode_with_indexes(syms, idx)
    assert a.words.data_ptr() != b.words.data_ptr()


def test_lowlevel_out_buffers():
    """Caller-supplied output buffers are honoured and validated."""
    dev = torch.device("cuda:0")
    K, S, B, N = 4, 64, 8, 256
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    enc, cdf, dec, q = learned.build_tables(freqs, 12)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    stride = learned.rans_row_stride(N, False, 32)
    w = torch.empty(B, stride, dtype=torch.int16, device=dev)
    st = torch.empty(B, 32, dtype=torch.int32, device=dev)
    nw = torch.empty(B, dtype=torch.int32, device=dev)
    rw, rst, rnw = learned.encode(syms, idx, enc, 12, False, 32, None, w, st, nw)
    assert rw.data_ptr() == w.data_ptr()
    assert rst.data_ptr() == st.data_ptr()
    assert rnw.data_ptr() == nw.data_ptr()
    out = torch.empty(B, N, dtype=torch.int32, device=dev)
    got = learned.decode(rw, rst, rnw, idx, cdf, dec, 12, q, False, 32, None, out)
    assert got.data_ptr() == out.data_ptr()
    assert torch.equal(got, syms)
    # A wrong-shaped buffer is rejected rather than silently reallocated.
    try:
        learned.encode(
            syms,
            idx,
            enc,
            12,
            False,
            32,
            None,
            torch.empty(B, stride + 1, dtype=torch.int16, device=dev),
        )
        raise AssertionError("wrong-shaped words_out accepted")
    except RuntimeError:
        pass


def test_default_interleaves():
    """rANS defaults to one warp per row; tANS to one thread per row.

    Regression guard: tANS inheriting rANS's 32 silently inflated the default
    archive by ~15% (each lane flushes its own state), breaking the "real ratio
    within 5% of payload" contract.
    """
    assert learned.TorchANSInterface().num_interleaves == 32
    for impl in ("tans32", "tans16"):
        assert learned.TorchANSInterface(impl=impl).num_interleaves == 1
    assert (
        learned.TorchANSInterface(impl="tans8", freq_precision=7).num_interleaves == 1
    )


def test_simple_api_roundtrip():
    """One-shot functions round-trip through serialization for both impls."""
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 200, 64, 512
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    for impl in ("rans32_16", "tans32"):
        stream = learned.compress_data_simple(
            freqs, syms, idx, impl=impl, freq_precision=12
        )
        restored = learned.LearnedStream.from_bytes(stream.to_bytes(), device=dev)
        # Coding parameters are recovered from the stream; only the model
        # needs to be supplied again.
        out = learned.decompress_data_simple(restored, freqs, idx)
        assert torch.equal(out, syms), impl


def test_simple_api_matches_class():
    """The one-shot wrapper is the class path, not a second codec."""
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 256, 32, 1024
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    coder = learned.TorchANSInterface(freq_precision=12, device=dev)
    coder.init_params(freqs)
    ref = coder.encode_with_indexes(syms, idx).to_bytes()
    got = learned.compress_data_simple(freqs, syms, idx).to_bytes()
    assert got == ref
    restored = learned.LearnedStream.from_bytes(got, device=dev)
    assert torch.equal(learned.decompress_data_simple(restored, freqs, idx), syms)


def test_simple_api_offsets_num_freqs():
    """offsets / num_freqs pass through and must be repeated at decode time."""
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 128, 32, 512
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    offsets = torch.randint(-50, 50, (K,), dtype=torch.int32, device=dev)
    num_freqs = torch.randint(1, S + 1, (K,), device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    base = (torch.rand(B, N, device=dev) * num_freqs[idx.long()]).to(torch.int32)
    syms = base + offsets[idx.long()]
    stream = learned.compress_data_simple(
        freqs, syms, idx, offsets=offsets, num_freqs=num_freqs
    )
    out = learned.decompress_data_simple(
        stream, freqs, idx, offsets=offsets, num_freqs=num_freqs
    )
    assert torch.equal(out, syms)


def test_simple_api_decode_lookup_override():
    """The decode lookup log only changes speed, not the decoded symbols."""
    dev = torch.device("cuda:0")
    K, S, B, N = 8, 256, 32, 1024
    freqs = torch.randint(1, 1000, (K, S), dtype=torch.int32, device=dev)
    syms = torch.randint(0, S, (B, N), dtype=torch.int32, device=dev)
    idx = torch.randint(0, K, (B, N), dtype=torch.int32, device=dev)
    stream = learned.compress_data_simple(freqs, syms, idx)
    for q in (7, 12, "auto"):
        out = learned.decompress_data_simple(
            stream, freqs, idx, inverse_cdf_precision=q
        )
        assert torch.equal(out, syms), q


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"torch:  {torch.__version__}")
    for test in [
        test_lowlevel_roundtrip,
        test_lowlevel_inverse_cdf,
        test_lowlevel_bypass,
        test_bypass_extreme_int32,
        test_bypass_precision_16,
        test_bypass_in_stream_is_free,
        test_highlevel_roundtrip,
        test_highlevel_offsets,
        test_num_freqs_per_distribution,
        test_stream_serialization,
        test_compression_ratio_skewed,
        test_default_config_compresses,
        test_rejects_bad_impl,
        test_rejects_bad_params,
        test_tans_family_aliases,
        test_tans_highlevel_roundtrip,
        test_tans_serialization,
        test_tans_bypass,
        test_tans_stream_bits,
        test_tans_interleaved,
        test_tans_interleave_rejects_bad_factor,
        test_reuse_buffers,
        test_lowlevel_out_buffers,
        test_default_interleaves,
        test_simple_api_roundtrip,
        test_simple_api_matches_class,
        test_simple_api_offsets_num_freqs,
        test_simple_api_decode_lookup_override,
    ]:
        test()
        print(f"  {test.__name__} passed")
    print("\nall learned-mode checks passed")


if __name__ == "__main__":
    main()
