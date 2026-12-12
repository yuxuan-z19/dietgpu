# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Compress / decompress ``torch.uint8`` tensors with DietGPU and verify the result.

``torch.uint8`` is the natural input type for the byte-wise ANS codec, i.e. every
call below passes ``compress_as_float=False``:

* The codec consumes the tensor as a raw byte stream (``numel * element_size``
  bytes) and is lossless, so a uint8 tensor round-trips byte-exactly.
* ``decompress_data_simple`` always rebuilds a ``torch.uint8`` tensor whose
  ``numel`` equals the original number of *bytes*. uint8 is therefore the only
  dtype whose output can be compared against the input directly; float or int32
  tensors can be fed to this path too, but they come back as flat uint8 bytes that
  must be reinterpreted (``t.view(torch.uint8)``) before comparing.
* ANS is an entropy coder: the achievable ratio is set entirely by the byte
  distribution. Skewed data shrinks a lot, uniformly random data expands by ~3%
  instead of compressing, and every archive carries ~544 B of header, so payloads
  below ~4 KB grow rather than shrink.
* Shape is not preserved: a [8, 16, 32] tensor decompresses to a flat [4096] byte
  tensor and has to be viewed back into its original shape.
* The same path is what float8 (e4m3fn / e5m2 and the fnuz variants) has to use,
  since the float codec only supports float16 / bfloat16 / float32; see
  ``test_uint8_float8_payload`` for the view-in / view-out and NaN pitfalls.

Run under pytest::

    .venv/bin/pytest examples/uint8_test.py -v -s

or standalone, which prints a report for every check::

    .venv/bin/python examples/uint8_test.py
"""

import torch

import dietgpu

# False selects the byte-wise ANS codec; True would select the float codec, which
# only accepts float16 / bfloat16 / float32.
COMPRESS_AS_FLOAT = False

# Scratch space handed to the codec so that it never falls back to cudaMalloc
# mid-call (which logs "StackDeviceMemory: attempting to allocate ..." warnings).
TEMP_MEM_BYTES = 64 * 1024 * 1024


def make_temp_mem(dev: torch.device) -> torch.Tensor:
    """Allocate a reusable scratch buffer for the non-simple APIs."""
    return torch.empty([TEMP_MEM_BYTES], dtype=torch.uint8, device=dev)


def compress_one(
    t: torch.Tensor, checksum: bool = True, temp_mem: int | None = TEMP_MEM_BYTES
) -> torch.Tensor:
    """Compress a single tensor into a flat uint8 archive."""
    return dietgpu.compress_data_simple(COMPRESS_AS_FLOAT, [t], checksum, temp_mem)[0]


def decompress_one(
    comp: torch.Tensor, checksum: bool = True, temp_mem: int | None = TEMP_MEM_BYTES
) -> torch.Tensor:
    """Decompress a single archive produced by :func:`compress_one`."""
    return dietgpu.decompress_data_simple(
        COMPRESS_AS_FLOAT, [comp], checksum, temp_mem
    )[0]


def report(name: str, in_bytes: int, comp_bytes: int, exact: bool) -> None:
    """Print one achieved-ratio line; ``exact`` is the byte comparison result."""
    ratio = comp_bytes / in_bytes if in_bytes else float("nan")
    print(
        f"  {name:<34} {in_bytes:>9} B -> {comp_bytes:>9} B "
        f"({ratio:.4f}x) exact={exact}"
    )


def check_one(name: str, t: torch.Tensor, checksum: bool = True) -> float:
    """Round-trip one tensor through the simple API, verify it, and report.

    Returns the achieved compressed / uncompressed size ratio.
    """
    comp = compress_one(t, checksum)
    out = decompress_one(comp, checksum)

    exact = (
        out.dtype == torch.uint8
        and out.numel() == t.numel()
        and torch.equal(t.reshape(-1), out)
    )
    assert exact, f"{name}: round-trip was not byte-exact"

    report(name, t.numel(), comp.numel(), exact)
    return comp.numel() / t.numel() if t.numel() else 0.0


def test_uint8_simple_api():
    """Simplest path: one call in, one call out, outputs allocated for you."""
    dev = torch.device("cuda:0")
    print("\n[simple API] compress_data_simple / decompress_data_simple")

    for checksum in [False, True]:
        # temp_mem=None lets the codec cudaMalloc scratch space on demand; passing
        # a buffer keeps it off the allocator (and quiet).
        for temp_mem in [TEMP_MEM_BYTES, None]:
            for n in [1024, 100000, 1 << 20]:
                t = torch.randint(0, 65, [n], dtype=torch.uint8, device=dev)
                comp = compress_one(t, checksum, temp_mem)
                out = decompress_one(comp, checksum, temp_mem)

                assert out.dtype == torch.uint8
                assert out.numel() == n
                assert torch.equal(t, out)
                report(
                    f"n={n} checksum={int(checksum)} temp_mem={temp_mem is not None}",
                    n,
                    comp.numel(),
                    True,
                )


def test_uint8_batch_api():
    """Batched path with caller-provided outputs plus per-tensor status."""
    dev = torch.device("cuda:0")
    temp_mem = make_temp_mem(dev)
    print("\n[batch API] compress_data / decompress_data")

    ts = [
        torch.randint(0, 65, [n], dtype=torch.uint8, device=dev)
        for n in [1000, 4096, 100000, 1 << 20]
    ]

    comp, sizes, temp_usage = dietgpu.compress_data(
        COMPRESS_AS_FLOAT, ts, True, temp_mem
    )
    print(f"  compressed matrix {tuple(comp.shape)}, temp mem used {temp_usage} B")

    # comp is a padded [batch, max_compressed_size] matrix: only the first
    # sizes[i] bytes of row i are real. Truncating to exactly that also proves the
    # reported sizes are accurate, since decompression must succeed on them.
    truncated = [comp[i].narrow(0, 0, sizes[i].item()).clone() for i in range(len(ts))]

    out_ts = [torch.empty(t.size(), dtype=torch.uint8, device=dev) for t in ts]
    out_status = torch.empty([len(ts)], dtype=torch.uint8, device=dev)
    out_sizes = torch.empty([len(ts)], dtype=torch.int32, device=dev)

    dietgpu.decompress_data(
        COMPRESS_AS_FLOAT,
        truncated,
        out_ts,
        True,
        temp_mem,
        out_status,
        out_sizes,
    )

    for t, c, o, status, size in zip(
        ts, truncated, out_ts, out_status, out_sizes, strict=True
    ):
        assert status.item() == 1, "decompression reported failure"
        # For the byte-wise codec the reported size is in bytes, not elements
        assert size.item() == t.numel() * t.element_size()
        assert torch.equal(t, o)
        report(f"n={t.numel()}", t.numel(), c.numel(), True)


def test_uint8_preallocated_compressed_buffer():
    """Reuse a fixed compressed buffer instead of allocating one per call."""
    dev = torch.device("cuda:0")
    temp_mem = make_temp_mem(dev)
    print("\n[preallocated buffer] max_any_compressed_output_size")

    ts = [
        torch.randint(0, 65, [n], dtype=torch.uint8, device=dev)
        for n in [4096, 65536, 1 << 20]
    ]

    rows, cols = dietgpu.max_any_compressed_output_size(ts)
    comp_buf = torch.empty([rows, cols], dtype=torch.uint8, device=dev)
    sizes_buf = torch.zeros([len(ts)], dtype=torch.int32, device=dev)

    # The worst-case bound is far larger than the input (the header reserves
    # per-block state for kDefaultBlockSize blocks), so trust the returned sizes
    # and never cols when storing archives.
    max_in = max(t.numel() for t in ts)
    print(f"  worst-case buffer {rows} x {cols} B for {max_in} B input")

    comp, sizes, _ = dietgpu.compress_data(
        COMPRESS_AS_FLOAT, ts, True, temp_mem, comp_buf, sizes_buf
    )
    assert comp.data_ptr() == comp_buf.data_ptr(), "output buffer was not reused"
    assert sizes.data_ptr() == sizes_buf.data_ptr()

    out_ts = [torch.empty(t.size(), dtype=torch.uint8, device=dev) for t in ts]
    dietgpu.decompress_data(
        COMPRESS_AS_FLOAT,
        [comp[i].narrow(0, 0, sizes[i].item()) for i in range(len(ts))],
        out_ts,
        True,
        temp_mem,
    )

    for t, o, size in zip(ts, out_ts, sizes, strict=True):
        assert torch.equal(t, o)
        report(f"n={t.numel()}", t.numel(), size.item(), True)


def test_uint8_compression_ratio_by_entropy():
    """The ratio tracks the byte distribution; correctness holds in every case."""
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    n = 1 << 22
    print("\n[entropy] compression ratio vs. byte distribution")

    cases = {
        "all zeros": torch.zeros([n], dtype=torch.uint8, device=dev),
        "randint(0, 4)": torch.randint(0, 4, [n], dtype=torch.uint8, device=dev),
        "randint(0, 65)": torch.randint(0, 65, [n], dtype=torch.uint8, device=dev),
        "randint(0, 256)": torch.randint(0, 256, [n], dtype=torch.uint8, device=dev),
        "arange % 256": (torch.arange(n, device=dev) % 256).to(torch.uint8),
    }

    ratios = {name: check_one(name, t) for name, t in cases.items()}

    # Low entropy data compresses well; incompressible data must still round-trip
    assert ratios["all zeros"] < 0.05
    assert ratios["randint(0, 4)"] < 0.4
    assert ratios["randint(0, 65)"] < 0.9
    assert ratios["randint(0, 256)"] >= 1.0, "uniform random data cannot shrink"


def test_uint8_checksum_detects_corruption():
    """checksum=True turns a damaged archive into an error instead of garbage."""
    dev = torch.device("cuda:0")
    t = torch.randint(0, 65, [1 << 20], dtype=torch.uint8, device=dev)
    print("\n[checksum] corruption detection")

    for checksum in [True, False]:
        damaged = compress_one(t, checksum).clone()
        damaged[damaged.numel() // 2] ^= 0xFF

        raised = False
        try:
            out = decompress_one(damaged, checksum)
            # Without a checksum the decode succeeds but the data is silently wrong
            assert not torch.equal(t, out)
        except RuntimeError as e:
            raised = True
            assert "checksum mismatch" in str(e)

        assert raised == checksum
        print(f"  checksum={int(checksum)}: corrupted archive raised={raised}")


def test_uint8_shape_is_flattened_to_bytes():
    """Multi-dimensional inputs come back as a flat uint8 byte stream."""
    dev = torch.device("cuda:0")
    print("\n[shape] multi-dimensional tensors")

    for shape in [[1024], [32, 128], [8, 16, 32]]:
        t = torch.randint(0, 65, shape, dtype=torch.uint8, device=dev)
        comp = compress_one(t)
        out = decompress_one(comp)

        # Only the byte count survives; restore the shape with a view
        assert out.shape == torch.Size([t.numel()])
        assert torch.equal(t, out.view(t.shape))
        report(str(tuple(shape)), t.numel(), comp.numel(), True)
        print(f"    {tuple(t.shape)} -> {tuple(out.shape)} -> view {tuple(t.shape)}")


def test_uint8_float8_payload():
    """float8 tensors use this same byte path; verify them on the uint8 view.

    The float codec only knows float16 / bfloat16 / float32. Its gain comes from
    splitting each multi-byte word into a redundant high byte (ANS coded) plus raw
    low mantissa bytes, and a 1-byte word has nothing to split, so float8 has to go
    through ``compress_as_float=False``. That path accepts a float8 tensor as-is
    and consumes it as raw bytes, so feeding it the tensor and feeding it that
    tensor's uint8 view are the same compression problem: both archives come out
    the same size and decode to the same bytes.

    They are not byte-identical to each other -- but neither are any two archives
    of the same multi-block input, on either path. That is a property of the
    encoder, not of float8; see "Usage notes" in README.md.

    Two things to watch:
    * the archive decodes to a flat uint8 tensor, so restore the dtype with
      ``out.view(fp8_dtype)`` and the shape with ``out.view(shape)``;
    * compare the *decoded payload* as bytes, never with ``torch.equal`` on the
      float8 view: NaN compares unequal to itself, so a byte-exact round-trip of
      a payload holding NaN would be reported as a failure.
    """
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    print("\n[float8] float8 payloads through the byte path")

    fp8_dtypes = [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    ]

    src = torch.normal(0, 1.0, [1 << 20], device=dev)
    for dt in fp8_dtypes:
        t = src.to(dt)

        # The float codec rejects float8 outright
        try:
            dietgpu.compress_data_simple(True, [t], True, TEMP_MEM_BYTES)
            raise AssertionError(f"{dt}: float codec should have rejected float8")
        except RuntimeError:
            pass

        comp = compress_one(t)
        comp_view = compress_one(t.view(torch.uint8))

        # Feeding the float8 tensor directly is the same problem as feeding its
        # uint8 view: same symbols, same per-block lengths, so the same archive
        # size and the same decoded bytes. Compare those rather than the archive
        # bytes themselves, which vary run to run (README.md, "Usage notes").
        assert comp.numel() == comp_view.numel()
        assert torch.equal(decompress_one(comp), decompress_one(comp_view))

        out = decompress_one(comp)
        assert out.dtype == torch.uint8
        assert torch.equal(t.view(torch.uint8), out)
        assert torch.equal(t, out.view(dt))
        report(str(dt), t.numel(), comp.numel(), True)

    # NaN payloads still round-trip byte-exactly, but the float8 view does not
    # compare equal -- which is exactly why verification belongs on the byte view.
    for dt in [torch.float8_e4m3fn, torch.float8_e5m2]:
        payload = src[: 1 << 16].to(dt).view(torch.uint8).clone()
        payload[0] = 0x7F  # NaN in both e4m3fn and e5m2
        payload[1] = 0xFF
        t = payload.view(dt)
        assert torch.isnan(t.float()).any()

        out = decompress_one(compress_one(t))
        byte_equal = torch.equal(payload, out)
        value_equal = torch.equal(t, out.view(dt))
        assert byte_equal, "float8 payload did not round-trip byte-exactly"
        assert not value_equal, "NaN should have made the float8 view compare unequal"
        print(
            f"  {dt!s} with NaN: byte view equal={byte_equal}, "
            f"float8 view equal={value_equal}"
        )


def test_uint8_split_size_api():
    """Split one big buffer into per-tensor archives without copying it apart."""
    dev = torch.device("cuda:0")
    temp_mem = make_temp_mem(dev)
    print("\n[split] compress_data_split_size / decompress_data_split_size")

    # Interior splits must start on a kANSRequiredAlignment (4 byte) boundary, so
    # every size but the last one has to be a multiple of 4.
    split_sizes = [4096, 8192, 65536, 1000]
    total = sum(split_sizes)
    t = torch.randint(0, 65, [total], dtype=torch.uint8, device=dev)
    sizes_t = torch.IntTensor(split_sizes)

    comp, _, _ = dietgpu.compress_data_split_size(
        COMPRESS_AS_FLOAT, t, sizes_t, True, temp_mem
    )

    out = torch.empty([total], dtype=torch.uint8, device=dev)
    out_status = torch.empty([len(split_sizes)], dtype=torch.uint8, device=dev)
    out_sizes = torch.empty([len(split_sizes)], dtype=torch.int32, device=dev)
    dietgpu.decompress_data_split_size(
        COMPRESS_AS_FLOAT, comp, out, sizes_t, True, temp_mem, out_status, out_sizes
    )

    assert torch.equal(t, out)
    assert out_status.tolist() == [1] * len(split_sizes)
    assert out_sizes.tolist() == split_sizes

    for orig, decomp, c in zip(
        torch.split(t, split_sizes),
        torch.split(out, split_sizes),
        comp,
        strict=True,
    ):
        assert torch.equal(orig, decomp)
        report(f"split n={orig.numel()}", orig.numel(), c.numel(), True)

    # An unaligned interior split is rejected up front
    try:
        dietgpu.compress_data_split_size(
            COMPRESS_AS_FLOAT,
            t,
            torch.IntTensor([4095, total - 4095]),
            True,
            temp_mem,
        )
        raise AssertionError("unaligned interior split should have been rejected")
    except RuntimeError as e:
        print(f"  unaligned interior split rejected: {str(e).splitlines()[0]}")


def test_uint8_edge_cases():
    """Empty tensors, sizes that are not a multiple of 4, and input requirements."""
    dev = torch.device("cuda:0")
    print("\n[edge cases]")

    # An empty tensor still produces a header and round-trips
    empty = torch.empty([0], dtype=torch.uint8, device=dev)
    comp = compress_one(empty)
    out = decompress_one(comp)
    assert comp.numel() > 0
    assert out.numel() == 0
    assert torch.equal(empty, out)
    print(f"  empty tensor -> {comp.numel()} B header, round-trip ok")

    # Byte counts that are not a multiple of 4 are fine on the pointer-batch path
    for n in [1, 2, 3, 5, 101, 1000003]:
        t = torch.randint(0, 65, [n], dtype=torch.uint8, device=dev)
        assert torch.equal(decompress_one(compress_one(t)), t)
    print("  n in {1, 2, 3, 5, 101, 1000003} (not multiple of 4): round-trip ok")

    # Inputs must be contiguous CUDA tensors
    non_contig = torch.randint(0, 65, [4096, 2], dtype=torch.uint8, device=dev)[:, 0]
    assert not non_contig.is_contiguous()
    for bad in [non_contig, torch.zeros([1024], dtype=torch.uint8)]:
        try:
            compress_one(bad)
            raise AssertionError("expected the input to be rejected")
        except RuntimeError:
            pass
    print("  non-contiguous and CPU-only inputs rejected; use .contiguous().cuda()")


def test_uint8_large_tensor_roundtrip():
    """A 64 MB tensor: correctness plus compress / decompress throughput."""
    dev = torch.device("cuda:0")
    temp_mem = make_temp_mem(dev)
    n = 1 << 26
    t = torch.randint(0, 65, [n], dtype=torch.uint8, device=dev)
    print(f"\n[large] {n} B ({n / 1e6:.1f} MB) uint8 tensor")

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    comp, sizes, _ = dietgpu.compress_data(COMPRESS_AS_FLOAT, [t], True, temp_mem)
    end.record()
    torch.cuda.synchronize()
    comp_ms = start.elapsed_time(end)

    truncated = comp[0].narrow(0, 0, sizes[0].item()).clone()
    out = torch.empty([n], dtype=torch.uint8, device=dev)

    start.record()
    dietgpu.decompress_data(COMPRESS_AS_FLOAT, [truncated], [out], True, temp_mem)
    end.record()
    torch.cuda.synchronize()
    decomp_ms = start.elapsed_time(end)

    assert torch.equal(t, out)

    print(
        f"  compress   {comp_ms:.3f} ms ({n / 1e9 / (comp_ms * 1e-3):.1f} GB/s), "
        f"{n} B -> {sizes[0].item()} B ({sizes[0].item() / n:.4f}x)"
    )
    print(f"  decompress {decomp_ms:.3f} ms ({n / 1e9 / (decomp_ms * 1e-3):.1f} GB/s)")


def test_uint8_member_size_limit():
    """Over-limit members must raise, not abort; the cap is per member.

    A member is capped at ``max_uncompressed_size()`` (~1.56 GiB) by the int32
    archive fields. Was a glog CHECK_LE (abort/SIGIOT, uncatchable from Python),
    now a TORCH_CHECK. A batch whose *total* exceeds the cap is still fine.
    """
    dev = torch.device("cuda:0")
    limit = dietgpu.max_uncompressed_size()
    print(
        f"\n[size limit] max_uncompressed_size() = {limit} B ({limit / 2**30:.4f} GiB)"
    )

    # The limit must be the exact accept/reject boundary (bound-only, no alloc).
    assert dietgpu.max_any_compressed_size(limit) <= 2**31 - 1
    for over in (limit + 1, 2 << 30):
        try:
            dietgpu.max_any_compressed_size(over)
            raise AssertionError(f"{over} B should have been rejected")
        except RuntimeError as e:
            assert "int32" in str(e), str(e)
    print("  limit is the exact boundary; limit+1 and 2 GiB raise RuntimeError")

    # The float path is capped too, in words.
    fp16 = torch.empty([0], dtype=torch.float16, device=dev)
    try:
        dietgpu.max_float_compressed_size(fp16, limit + 1)
        raise AssertionError("over-limit float member should have been rejected")
    except RuntimeError as e:
        assert "int32" in str(e), str(e)
    print("  float path over-limit raises too")

    # A real over-sized tensor must raise without killing the process.
    big = torch.empty([2 << 30], dtype=torch.uint8, device=dev)
    try:
        compress_one(big)
        raise AssertionError("2 GiB member should have been rejected")
    except RuntimeError as e:
        print(f"  real 2 GiB tensor rejected: {str(e).splitlines()[0][:88]}")
    del big
    torch.cuda.empty_cache()

    # Two members whose *total* exceeds the per-member cap must round-trip.
    each = 800 * 1024 * 1024
    assert 2 * each > limit, "test must exceed the per-member cap in total"
    ts = [torch.randint(0, 65, [each], dtype=torch.uint8, device=dev) for _ in range(2)]
    temp = torch.empty([int(2 * each * 1.3)], dtype=torch.uint8, device=dev)
    comp, sizes, _ = dietgpu.compress_data(COMPRESS_AS_FLOAT, ts, True, temp)
    del temp
    torch.cuda.empty_cache()

    archives = [comp[i].narrow(0, 0, sizes[i].item()).clone() for i in range(2)]
    del comp
    torch.cuda.empty_cache()

    outs = [torch.empty([each], dtype=torch.uint8, device=dev) for _ in range(2)]
    dtemp = torch.empty([64 * 1024 * 1024], dtype=torch.uint8, device=dev)
    dietgpu.decompress_data(COMPRESS_AS_FLOAT, archives, outs, True, dtemp)
    assert all(torch.equal(outs[i], ts[i]) for i in range(2))
    print(
        f"  2 x {each / 2**20:.0f} MiB = {2 * each / 2**30:.3f} GiB total "
        f"(> per-member cap) round-trips byte-exactly"
    )


def test_uint8_mxfp_two_member():
    """Block-scaled formats: pass payload + scale as two members, not concatenated.

    MXFP8 / MXFP4 / NVFP4 arrive as a packed uint8 payload plus a separate uint8
    scale tensor (PyTorch has no float4_e2m1fn_x2 / float8_e8m0fnu dtype). Each
    batch member gets its own ANS table, so the near-pure-exponent scale stream
    compresses far better with its own table than shared with the payload. This
    checks the two-member layout round-trips exactly and beats concatenation.
    """
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    temp = make_temp_mem(dev)
    n = 1 << 22  # elements

    def e4m3(x):
        return (
            (x * (448.0 / x.abs().max().item()))
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )

    # MXFP8: e4m3 payload + E8M0 scale per 32 elements (clustered exponent bytes)
    mxfp8_payload = e4m3(torch.randn(n, device=dev))
    mxfp8_scale = torch.randint(120, 135, [n // 32], dtype=torch.uint8, device=dev)

    # NVFP4: packed FP4 payload (two 4-bit codes per byte, ~incompressible) +
    # e4m3 scale per 16 elements
    nvfp4_payload = torch.randint(0, 256, [n // 2], dtype=torch.uint8, device=dev)
    nvfp4_scale = e4m3(1.0 + 0.1 * torch.randn(n // 16, device=dev))

    for name, payload, scale in [
        ("MXFP8", mxfp8_payload, mxfp8_scale),
        ("NVFP4", nvfp4_payload, nvfp4_scale),
    ]:
        # two members: each gets its own ANS table
        comp, sizes, _ = dietgpu.compress_data(False, [payload, scale], True, temp)
        sc = sizes.cpu()
        arch_p = comp[0].narrow(0, 0, int(sc[0])).clone()
        arch_s = comp[1].narrow(0, 0, int(sc[1])).clone()
        two_member = int(sc.sum())

        out_p = torch.empty(payload.numel(), dtype=torch.uint8, device=dev)
        out_s = torch.empty(scale.numel(), dtype=torch.uint8, device=dev)
        dietgpu.decompress_data(False, [arch_p, arch_s], [out_p, out_s], True, temp)
        assert torch.equal(out_p, payload) and torch.equal(out_s, scale)

        # concatenated single tensor: one shared table for both distributions
        joined = torch.cat([payload, scale])
        _comp_j, sizes_j, _ = dietgpu.compress_data(False, [joined], True, temp)
        concat = int(sizes_j[0].item())

        gain = (concat - two_member) / concat * 100
        print(
            f"  {name}: two-member={two_member} B concat={concat} B "
            f"gain={gain:.2f}% (scale {scale.numel()} B)"
        )
        assert two_member < concat, f"{name}: two-member should beat concatenation"


def test_uint8_sparse_2to4():
    """2:4 structured sparsity codec: lossless, smaller than the plain byte path.

    Every aligned group of 4 bytes has exactly 2 non-zeros (Ampere+ sparse tensor
    core layout). compress_data_sparse_2to4 splits it into a pattern-index stream
    and a non-zero byte stream, compresses each with its own ANS table, and packs
    them behind a self-describing header. Checks byte-exact round-trips over all
    6 patterns, a ratio gain vs the plain byte path, and rejection of non-2:4.
    """
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    temp = make_temp_mem(dev)
    patterns = torch.tensor([3, 5, 6, 9, 10, 12], device=dev)  # 2-of-4 masks

    def make_24(n):
        x = torch.randn(n, device=dev)
        x = (
            (x * (448.0 / x.abs().max().item()))
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        x = torch.where(x == 0, torch.ones_like(x), x)  # non-zero stays non-zero
        g = x.reshape(-1, 4)
        m = patterns[torch.randint(0, 6, (g.shape[0],), device=dev)]
        keep = ((m.unsqueeze(1) >> torch.arange(4, device=dev)) & 1).bool()
        return torch.where(keep, g, torch.zeros_like(g)).reshape(-1)

    print("\n[2:4 sparse] lossless transform codec beats the plain byte path")
    x = make_24(1 << 22)
    arch = dietgpu.compress_data_sparse_2to4(x, checksum=True, temp_mem=temp)
    out = dietgpu.decompress_data_sparse_2to4(arch, checksum=True, temp_mem=temp)
    assert torch.equal(out, x), "2:4 round-trip not byte-exact"
    plain = dietgpu.compress_data_simple(False, [x], True, TEMP_MEM_BYTES)[0]
    gain = (plain.numel() - arch.numel()) / plain.numel() * 100
    print(
        f"  2:4={arch.numel()} B ({arch.numel() / x.numel():.4f}x) "
        f"plain={plain.numel()} B ({plain.numel() / x.numel():.4f}x) gain={gain:.2f}%"
    )
    assert arch.numel() < plain.numel()
    assert gain > 5.0

    # all 6 patterns round-trip
    for idx in range(6):
        g = torch.randint(1, 256, (1024, 4), dtype=torch.uint8, device=dev)
        m = patterns[idx].item()
        keep = torch.tensor([(m >> b) & 1 for b in range(4)], device=dev).bool()
        xx = torch.where(keep, g, torch.zeros_like(g)).reshape(-1)
        a = dietgpu.compress_data_sparse_2to4(xx, True, temp)
        assert torch.equal(dietgpu.decompress_data_sparse_2to4(a, True, temp), xx)
    print("  all 6 patterns byte-exact")

    # tiny group and rejection of non-conforming input
    tiny = torch.tensor([5, 0, 9, 0], dtype=torch.uint8, device=dev)
    a = dietgpu.compress_data_sparse_2to4(tiny, True, temp)
    assert torch.equal(dietgpu.decompress_data_sparse_2to4(a, True, temp), tiny)
    dense = torch.randint(1, 256, (1 << 16,), dtype=torch.uint8, device=dev)
    for bad in (dense, torch.zeros(7, dtype=torch.uint8, device=dev)):
        try:
            dietgpu.compress_data_sparse_2to4(bad, True, temp)
            raise AssertionError("non-2:4 / bad size should raise")
        except ValueError:
            pass
    print("  tiny N=4 ok; non-2:4 and non-multiple-of-4 rejected")


def test_uint8_zeroskip():
    """Zero-block skipping: a sparsity-aware bitmap header for whole zero blocks.

    compress_data_zeroskip records which fixed-size blocks are all-zero in a
    bitmap and compresses only the non-zero blocks. Big win for block-structured
    and very-high sparsity; neutral for moderate random sparsity (whose blocks
    hold a few non-zeros). Checks byte-exact round-trips, the gain profile, and
    edge cases (all-zero, dense, partial last block, tiny, empty rejection).
    """
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    temp = make_temp_mem(dev)
    n = 1 << 22

    def e4m3(x):
        x = torch.where(x == 0, torch.ones_like(x), x)
        return (
            (x * (448.0 / x.abs().max().item()))
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )

    def rt(t, **kw):
        a = dietgpu.compress_data_zeroskip(t, True, temp, **kw)
        o = dietgpu.decompress_data_zeroskip(a, True, temp)
        assert torch.equal(o, t.reshape(-1).view(torch.uint8)), "zeroskip not exact"
        return a.numel()

    def plain(t):
        return dietgpu.compress_data_simple(False, [t], True, TEMP_MEM_BYTES)[0].numel()

    print("\n[zero-block] sparsity-aware bitmap beats plain on whole zero blocks")
    base = e4m3(torch.randn(n, device=dev))

    # block-structured: half of the 4096-byte blocks fully zero
    g = base.reshape(-1, 4096).clone()
    g[torch.rand(g.shape[0], device=dev) > 0.5] = 0
    struct = g.reshape(-1)
    zs, ps = rt(struct), plain(struct)
    print(f"  structured 50% zero-blocks: gain={(ps - zs) / ps * 100:.2f}%")
    assert zs < ps * 0.85

    # very high random sparsity
    hi = torch.where(torch.rand(n, device=dev) > 0.9999, base, torch.zeros_like(base))
    zh, ph = rt(hi), plain(hi)
    print(f"  random 99.99% zeros: gain={(ph - zh) / ph * 100:.2f}%")
    assert zh < ph * 0.6

    # moderate random sparsity: neutral (blocks are not all-zero)
    mid = torch.where(torch.rand(n, device=dev) > 0.99, base, torch.zeros_like(base))
    zm, pm = rt(mid), plain(mid)
    print(f"  random 99% zeros: gain={(pm - zm) / pm * 100:+.2f}% (expected ~0)")
    assert abs(zm - pm) / pm < 0.03

    print("  edge cases byte-exact")
    for t in [
        torch.zeros(1 << 16, dtype=torch.uint8, device=dev),
        torch.randint(0, 256, (1 << 16,), dtype=torch.uint8, device=dev),
        torch.randint(0, 256, (4096 * 3 + 100,), dtype=torch.uint8, device=dev),
        torch.tensor([0, 0, 0, 7], dtype=torch.uint8, device=dev),
        torch.tensor([5], dtype=torch.uint8, device=dev),
    ]:
        rt(t)
    for zbs in (256, 1024, 16384):
        rt(hi, zero_block_size=zbs)
    try:
        dietgpu.compress_data_zeroskip(
            torch.zeros(0, dtype=torch.uint8, device=dev), True, temp
        )
        raise AssertionError("empty should raise")
    except ValueError:
        pass
    print("  zero_block_size variants ok; empty rejected")


def test_uint8_block_size():
    """Opt-in block_size: round-trips, self-describing decode, tuning interface.

    The byte path accepts block_size in {4096, 8192, 32768} (default 4096). A
    larger block amortizes the per-block header -- best ratio on sparse data --
    at the cost of decode latency. The archive records its block size, so decode
    needs no block_size argument and a batch may mix sizes. measure_block_size()
    reports ratio/latency per size so the caller can pick one; nothing changes by
    default.
    """
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    temp = make_temp_mem(dev)

    def sparse(n, zero_frac):
        x = torch.randn(n, device=dev) * (torch.rand(n, device=dev) > zero_frac)
        return (
            (x * (448.0 / x.abs().max().item()))
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )

    def roundtrip(t, bs):
        comp, sizes, _ = dietgpu.compress_data(False, [t], True, temp, block_size=bs)
        arch = comp[0].narrow(0, 0, int(sizes[0].item())).clone()
        out = torch.empty(t.numel(), dtype=torch.uint8, device=dev)
        # decode WITHOUT block_size: the archive must be self-describing
        dietgpu.decompress_data(False, [arch], [out], True, temp)
        assert torch.equal(out, t), f"block_size={bs} not byte-exact"
        return arch.numel()

    print("\n[block size] opt-in block sizes round-trip and self-describe")
    sp = sparse(1 << 22, 0.99)
    sizes = {bs: roundtrip(sp, bs) for bs in (4096, 8192, 32768)}
    for bs, n in sizes.items():
        print(f"  sp99 block_size={bs}: {n} B ({n / sp.numel():.4f}x)")
    assert sizes[32768] < sizes[8192] < sizes[4096]
    roundtrip(sparse(1 << 22, 0.0), 8192)  # dense at a non-default size too

    # A batch whose members were compressed at different block sizes decodes in
    # one call (decode picks the fast path per block from the archive).
    a, b = sparse(1 << 20, 0.0), sparse(1 << 20, 0.99)
    ca, sa, _ = dietgpu.compress_data(False, [a], True, temp, block_size=4096)
    cb, sb, _ = dietgpu.compress_data(False, [b], True, temp, block_size=32768)
    aa = ca[0].narrow(0, 0, int(sa[0].item())).clone()
    ab = cb[0].narrow(0, 0, int(sb[0].item())).clone()
    oa = torch.empty(a.numel(), dtype=torch.uint8, device=dev)
    ob = torch.empty(b.numel(), dtype=torch.uint8, device=dev)
    dietgpu.decompress_data(False, [aa, ab], [oa, ob], True, temp)
    assert torch.equal(oa, a) and torch.equal(ob, b)
    print("  mixed 4096+32768 batch decodes together")

    # Capacity bounds move with the block size.
    assert dietgpu.max_uncompressed_size(32768) > dietgpu.max_uncompressed_size(4096)
    n = 1 << 24
    assert dietgpu.max_any_compressed_size(n, 32768) < dietgpu.max_any_compressed_size(
        n, 4096
    )

    # An unsupported block size is a catchable error, not an abort.
    for bad in (1024, 5000, 65536):
        try:
            dietgpu.compress_data(False, [a], True, temp, block_size=bad)
            raise AssertionError(f"block_size={bad} should raise")
        except RuntimeError as e:
            assert "block" in str(e)
    print("  invalid block sizes raise RuntimeError")

    # The float codec is fixed at 4096 and rejects anything else.
    f = torch.randn(1000, dtype=torch.float16, device=dev)
    try:
        dietgpu.compress_data(True, [f], True, temp, block_size=8192)
        raise AssertionError("float + block_size=8192 should raise")
    except RuntimeError as e:
        assert "byte path" in str(e)
    print("  float path rejects non-default block_size")

    # Tuning interface: measurements cover every candidate. With a generous
    # latency tolerance the best-ratio size wins (32768 for sparse data, whose
    # ratio falls monotonically with block size); with a strict tolerance a small
    # input never picks 32768, whose decode grid is starved of warps there.
    small = sparse(1 << 18, 0.99)
    r = dietgpu.measure_block_size(
        [small], checksum=True, temp_mem=temp, iters=5, max_decode_slowdown=100.0
    )
    assert set(r["measurements"]) == {4096, 8192, 32768}
    assert r["recommended"] == 32768
    r2 = dietgpu.measure_block_size(
        [small], checksum=True, temp_mem=temp, iters=5, max_decode_slowdown=1.0
    )
    assert r2["recommended"] != 32768
    print(
        f"  measure_block_size: unconstrained={r['recommended']}, "
        f"strict={r2['recommended']}"
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")

    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"torch:  {torch.__version__}")

    for test in [
        test_uint8_simple_api,
        test_uint8_batch_api,
        test_uint8_preallocated_compressed_buffer,
        test_uint8_compression_ratio_by_entropy,
        test_uint8_checksum_detects_corruption,
        test_uint8_shape_is_flattened_to_bytes,
        test_uint8_float8_payload,
        test_uint8_split_size_api,
        test_uint8_edge_cases,
        test_uint8_large_tensor_roundtrip,
        test_uint8_member_size_limit,
        test_uint8_mxfp_two_member,
        test_uint8_sparse_2to4,
        test_uint8_zeroskip,
        test_uint8_block_size,
    ]:
        test()

    print("\nall uint8 checks passed")


if __name__ == "__main__":
    main()
