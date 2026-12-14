# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pipeline runtime tests: transform chains, terminal codecs, DGPC v3.

Round-trip property tests (empty / single element / all-zero / NaN payloads /
unaligned byte counts), reference side-information contracts, validation
errors, and legacy container compatibility.

Run under pytest::

    .venv/bin/pytest examples/pipeline_test.py -v -s

or standalone::

    .venv/bin/python examples/pipeline_test.py
"""

import struct

import torch

import dietgpu

DEV = torch.device("cuda:0")


def bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def _rand(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g).to(DEV)


def _roundtrip(pipe, ts, **kw):
    blob = pipe.compress(ts, **kw)
    dk = {k: v for k, v in kw.items() if k in ("checksum", "references")}
    outs = pipe.decompress(blob, **dk)
    assert len(outs) == len(ts)
    for a, b in zip(ts, outs, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert bytes_equal(a, b)
    return blob


def test_pipeline_size_preserving_matrix():
    """Every size-preserving transform round-trips edge-case byte counts."""
    for elem in (1, 2, 4, 8):
        for n in (0, 1, elem - 1, elem, elem + 1, 4097, 100003):
            t = _rand(n, n + elem)
            for name, params in [
                ("byte_shuffle", {"element_size": elem}),
                ("delta", {"element_size": elem}),
                ("bit_shuffle", {"element_size": elem, "block_size": elem * 8 * 16}),
            ]:
                pipe = dietgpu.Pipeline().transform(name, **params).codec("ans_byte")
                _roundtrip(pipe, [t], checksum=True)
    # xor is self-inverse with the same reference
    ref = _rand(100003, 9)
    cur = _rand(100003, 10)
    pipe = dietgpu.Pipeline().transform("xor").codec("ans_byte")
    _roundtrip(pipe, [cur], references=[ref])


def test_pipeline_structural_matrix():
    # zero-block skip: all-zero / structured / dense / unaligned
    for n in (1, 4095, 4096, 4097, 100007):
        for fill in ("zero", "dense", "structured"):
            t = torch.zeros(n, dtype=torch.uint8, device=DEV)
            if fill == "dense":
                t = _rand(n, n)
            elif fill == "structured":
                t[4096:8192] = 7
            pipe = (
                dietgpu.Pipeline()
                .transform("zero_block_skip", zero_block_size=4096)
                .codec("ans_byte")
            )
            _roundtrip(pipe, [t], checksum=True)
    # rle: constant / alternating / random / empty
    for t in (
        torch.empty(0, dtype=torch.uint8, device=DEV),
        torch.full((10000,), 7, dtype=torch.uint8, device=DEV),
        (torch.arange(10000, device=DEV) % 2).to(torch.uint8),
        _rand(100003, 3),
    ):
        pipe = dietgpu.Pipeline().transform("rle").codec("ans_byte")
        _roundtrip(pipe, [t])
    # bitpack: constant / small range / full range / tail
    for elem in (1, 2, 4, 8):
        for n in (0, elem - 1, elem, 1000 * elem + 3):
            t = _rand(n, n + elem)
            pipe = (
                dietgpu.Pipeline()
                .transform("bitpack", element_size=elem)
                .codec("ans_byte")
            )
            _roundtrip(pipe, [t])
    # 2:4: valid patterns
    g = torch.zeros(40000, dtype=torch.uint8, device=DEV)
    gen = torch.Generator(device="cpu").manual_seed(5)
    masks = torch.tensor([3, 5, 6, 9, 10, 12])
    chosen = masks[torch.randint(0, 6, (10000,), generator=gen)]
    for p in range(4):
        sel = (chosen >> p) & 1
        vals = torch.randint(1, 256, (10000,), dtype=torch.uint8, generator=gen)
        g[p::4] = torch.where(sel.bool(), vals, torch.zeros_like(vals)).to(DEV)
    pipe = dietgpu.Pipeline().transform("sparse_2to4").codec("ans_byte")
    _roundtrip(pipe, [g], checksum=True)


def test_pipeline_nan_payload():
    """NaN byte payloads are byte-exact (torch.equal on float views lies)."""
    t = torch.randn(10000, device=DEV).to(torch.float8_e4m3fn)
    t[::7] = float("nan")
    pipe = (
        dietgpu.Pipeline().transform("byte_shuffle", element_size=1).codec("ans_byte")
    )
    blob = pipe.compress([t], checksum=True)
    (out,) = pipe.decompress(blob, checksum=True)
    assert out.dtype == t.dtype
    assert bytes_equal(t, out)


def test_pipeline_chains():
    t = torch.zeros(100000, dtype=torch.int32, device=DEV)
    t[4096:8192] = torch.arange(4096, dtype=torch.int32, device=DEV) // 16
    chains = [
        [
            ("delta", {"element_size": 4}),
            ("zero_block_skip", {"zero_block_size": 4096}),
        ],
        [("byte_shuffle", {"element_size": 4}), ("rle", {})],
        [("delta", {"element_size": 4}), ("bitpack", {"element_size": 4})],
        [
            ("bit_shuffle", {"element_size": 4, "block_size": 4096}),
            ("delta", {"element_size": 4}),
        ],
    ]
    for chain in chains:
        pipe = dietgpu.Pipeline()
        for name, params in chain:
            pipe = pipe.transform(name, **params)
        pipe = pipe.codec("ans_byte")
        _roundtrip(pipe, [t], checksum=True)


def test_pipeline_codecs():
    h = torch.randn(10000, dtype=torch.float16, device=DEV)
    _roundtrip(dietgpu.Pipeline().codec("ans_float"), [h])
    u = _rand(50000, 1)
    _roundtrip(dietgpu.Pipeline().codec("raw"), [u])
    _roundtrip(dietgpu.Pipeline().codec("ans_byte"), [u], checksum=True)
    # raw + transform still lossless
    _roundtrip(dietgpu.Pipeline().transform("delta", element_size=1).codec("raw"), [u])


def test_pipeline_xor_reference_contract():
    ref = torch.randn(50000, dtype=torch.float32, device=DEV)
    cur = ref + 0.001 * torch.randn_like(ref)
    pipe = dietgpu.Pipeline().transform("xor").codec("ans_byte")
    blob = pipe.compress([cur], references=[ref])
    (out,) = pipe.decompress(blob, references=[ref])
    assert torch.equal(out, cur)
    # wrong reference: size/checksum mismatch is a clear error
    try:
        pipe.decompress(blob, references=[torch.randn_like(ref)])
        raise AssertionError("wrong reference accepted")
    except ValueError:
        pass
    # missing reference
    try:
        pipe.decompress(blob)
        raise AssertionError("missing reference accepted")
    except ValueError:
        pass
    # compress without reference
    try:
        pipe.compress([cur])
        raise AssertionError("compress without reference accepted")
    except ValueError:
        pass


def test_pipeline_validation():
    p = dietgpu.Pipeline()
    for bad in ("nope",):
        try:
            p.transform(bad)
            raise AssertionError("unknown transform accepted")
        except ValueError:
            pass
    try:
        p.codec("zstd")
        raise AssertionError("unknown codec accepted")
    except ValueError:
        pass
    try:
        dietgpu.Pipeline().transform("byte_shuffle", element_size=3)
        raise AssertionError("bad element_size accepted")
    except ValueError:
        pass
    try:
        dietgpu.Pipeline().transform("bit_shuffle", element_size=4, block_size=100)
        raise AssertionError("bad block_size accepted")
    except ValueError:
        pass
    # structural must be last; at most one
    try:
        (dietgpu.Pipeline().transform("rle").transform("delta", element_size=1))
        raise AssertionError("transform after structural accepted")
    except ValueError:
        pass
    try:
        dietgpu.Pipeline().transform("rle").transform("bitpack", element_size=1)
        raise AssertionError("two structurals accepted")
    except ValueError:
        pass
    try:
        dietgpu.Pipeline().transform("delta", element_size=1).codec("ans_float")
        raise AssertionError("ans_float with chain accepted")
    except ValueError:
        pass
    # invalid 2:4 data
    bad = torch.zeros(16, dtype=torch.uint8, device=DEV)
    bad[0] = 1
    try:
        dietgpu.Pipeline().transform("sparse_2to4").compress([bad])
        raise AssertionError("non-2:4 data accepted")
    except ValueError:
        pass
    try:
        dietgpu.Pipeline().compress([])
        raise AssertionError("empty batch accepted")
    except ValueError:
        pass


def test_pipeline_v3_metadata_and_dispatch():
    t = _rand(10000, 2)
    pipe = (
        dietgpu.Pipeline()
        .transform("delta", element_size=1)
        .transform("rle")
        .codec("ans_byte")
    )
    blob = pipe.compress([t], checksum=True)
    magic, version, _flags, n = struct.unpack_from("<4sBBI", blob)
    assert magic == b"DGPC" and version == 3 and n == 1
    # decompress_from_bytes dispatches v3 to the Pipeline reader
    (out,) = dietgpu.decompress_from_bytes(blob, checksum=True)
    assert bytes_equal(out, t)
    # corrupt container rejected
    for bad in (b"", blob[:4], b"XXXX" + blob[4:], blob[:-1]):
        try:
            dietgpu.decompress_from_bytes(bad)
            raise AssertionError("corrupt container accepted")
        except ValueError:
            pass


def test_pipeline_batch_mixed():
    batch = [
        torch.randn(1000, dtype=torch.bfloat16, device=DEV),
        torch.empty(0, dtype=torch.uint8, device=DEV),
        torch.tensor(3.5, dtype=torch.float16, device=DEV),
        _rand(4097, 4),
        torch.randint(-1000, 1000, (3, 17, 5), dtype=torch.int64, device=DEV),
    ]
    pipe = (
        dietgpu.Pipeline().transform("byte_shuffle", element_size=2).codec("ans_byte")
    )
    _roundtrip(pipe, batch, checksum=True)


def test_legacy_containers_still_readable():
    # v2 (compress_to_bytes) and the legacy one-shots keep their formats
    ts = [_rand(777, 6), torch.randn(2048, dtype=torch.float32, device=DEV)]
    v2 = dietgpu.compress_to_bytes(False, ts, checksum=True)
    assert struct.unpack_from("<4sB", v2)[1] == 2
    outs = dietgpu.decompress_from_bytes(v2, checksum=True)
    for a, b in zip(ts, outs, strict=True):
        assert bytes_equal(a, b)
    # legacy 2:4 / zeroskip one-shots (now over C++ kernels)
    g = torch.zeros(40000, dtype=torch.uint8, device=DEV)
    g[0::4] = 1
    g[1::4] = 2
    arch = dietgpu.compress_data_sparse_2to4(g, checksum=True)
    assert bytes_equal(dietgpu.decompress_data_sparse_2to4(arch, checksum=True), g)
    z = torch.zeros(100007, dtype=torch.uint8, device=DEV)
    z[4096:8192] = 7
    zarch = dietgpu.compress_data_zeroskip(z, checksum=True)
    assert bytes_equal(dietgpu.decompress_data_zeroskip(zarch, checksum=True), z)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")
    print(f"device: {torch.cuda.get_device_name(0)}")
    for test in [
        test_pipeline_size_preserving_matrix,
        test_pipeline_structural_matrix,
        test_pipeline_nan_payload,
        test_pipeline_chains,
        test_pipeline_codecs,
        test_pipeline_xor_reference_contract,
        test_pipeline_validation,
        test_pipeline_v3_metadata_and_dispatch,
        test_pipeline_batch_mixed,
        test_legacy_containers_still_readable,
    ]:
        test()
        print(f"  {test.__name__} passed")
    print("\nall pipeline checks passed")


if __name__ == "__main__":
    main()
