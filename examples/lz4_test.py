# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""LZ4 codec tests: round trips, CPU liblz4 interoperability (both directions),
corrupt-stream handling, and Pipeline transform chains.

The interop tests require the ``lz4`` package (``uv pip install lz4``); they
skip when it is absent. Round-trip and corruption tests need only dietgpu.

Run under pytest::

    .venv/bin/pytest examples/lz4_test.py -v -s

or standalone::

    .venv/bin/python examples/lz4_test.py
"""

import struct

import torch

import dietgpu

DEV = torch.device("cuda:0")
TEMP = None


def _temp():
    global TEMP
    if TEMP is None:
        TEMP = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    return TEMP


def _rand(n, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g).to(DEV)


def _repetitive(n):
    phrase = b"the quick brown fox jumps over the lazy dog. "
    return torch.frombuffer(
        bytearray((phrase * (n // len(phrase) + 1))[:n]), dtype=torch.uint8
    ).to(DEV)


def _parse(arch_bytes):
    nc, cs = struct.unpack_from("<II", arch_bytes, 0)
    total = struct.unpack_from("<Q", arch_bytes, 8)[0]
    offs = struct.unpack_from(f"<{nc + 1}I", arch_bytes, 16)
    hb = 16 + 4 * (nc + 1)
    return nc, cs, total, offs, hb


def test_lz4_roundtrip_shapes():
    for cs in (32768, 65536, 1 << 20):
        for t in (
            torch.empty(0, dtype=torch.uint8, device=DEV),
            _rand(1, 1),
            _rand(100, 2),
            _rand(65536, 3),
            _rand(65537, 4),
            _rand(100003, 5),
            _repetitive(200000),
            torch.zeros(100000, dtype=torch.uint8, device=DEV),
        ):
            arch = dietgpu.lz4.compress(t, cs, _temp())
            out = dietgpu.lz4.decompress(arch, temp_mem=_temp())
            assert torch.equal(out, t), (cs, t.numel())
    # repetitive data must actually shrink
    t = _repetitive(1 << 20)
    arch = dietgpu.lz4.compress(t, 65536, _temp())
    assert arch.numel() < t.numel() // 4


def test_lz4_cpu_interop():
    lz4_block = __import__("pytest").importorskip("lz4.block")

    for raw in (
        bytes(_repetitive(225000).cpu().numpy().tobytes()),
        bytes(_rand(100003, 9).cpu().numpy().tobytes()),
        b"x",
        b"",
    ):
        n = len(raw)
        # GPU -> CPU: every chunk is a standalone standard LZ4 block
        t = (
            torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(DEV)
            if n
            else torch.empty(0, dtype=torch.uint8, device=DEV)
        )
        arch = dietgpu.lz4.compress(t, 65536, _temp())
        a = arch.cpu().numpy().tobytes()
        nc, cs, total, offs, hb = _parse(a)
        assert total == n
        for c in range(nc):
            blk = a[hb + offs[c] : hb + offs[c + 1]]
            want = raw[c * cs : (c + 1) * cs]
            assert lz4_block.decompress(blk, uncompressed_size=len(want)) == want
        assert nc == (n + 65535) // 65536
        # CPU -> GPU: wrap CPU-compressed chunks in the dietgpu archive
        cs2 = 65536
        nc2 = (n + cs2 - 1) // cs2
        blocks = [
            lz4_block.compress(raw[c * cs2 : (c + 1) * cs2], store_size=False)
            for c in range(nc2)
        ]
        offs2 = [0]
        for blk in blocks:
            offs2.append(offs2[-1] + len(blk))
        arch2 = (
            struct.pack("<IIQ", nc2, cs2, n)
            + struct.pack(f"<{nc2 + 1}I", *offs2)
            + b"".join(blocks)
        )
        out = dietgpu.lz4.decompress(
            torch.frombuffer(bytearray(arch2), dtype=torch.uint8).to(DEV),
            temp_mem=_temp(),
        )
        assert out.cpu().numpy().tobytes() == raw
        assert out.numel() == n


def test_lz4_corrupt_fails_cleanly():
    t = _repetitive(200000)
    arch = dietgpu.lz4.compress(t, 65536, _temp())
    a = bytearray(arch.cpu().numpy().tobytes())
    n = t.numel()

    def status(buf):
        ten = torch.frombuffer(bytearray(buf), dtype=torch.uint8).to(DEV)
        _, ok = dietgpu.lz4.decompress_with_status(ten, n, _temp())
        return ok

    flipped = bytearray(a)
    flipped[-10] ^= 0x40
    assert not status(flipped)
    assert not status(a[:-1])  # truncated
    bad_off = bytearray(a)
    bad_off[20] = 0xFF  # offsets[1] past the data
    bad_off[21] = 0xFF
    bad_off[22] = 0xFF
    bad_off[23] = 0x7F
    assert not status(bad_off)
    # raising variant
    try:
        dietgpu.lz4.decompress(
            torch.frombuffer(bytearray(flipped), dtype=torch.uint8).to(DEV),
            temp_mem=_temp(),
        )
        raise AssertionError("corrupt archive accepted")
    except ValueError:
        pass
    # insufficient capacity
    _, ok = dietgpu.lz4.decompress_with_status(arch, n - 1, _temp())
    assert not ok
    # the context must still be alive
    assert torch.equal(dietgpu.lz4.decompress(arch, temp_mem=_temp()), t)


def test_lz4_pipeline_chains():
    t = torch.zeros(200000, dtype=torch.int32, device=DEV)
    t[4096:8192] = torch.arange(4096, dtype=torch.int32, device=DEV) // 16
    chains = [
        [("delta", {"element_size": 4})],
        [("byte_shuffle", {"element_size": 4, "split_planes": True})],
        [("zero_block_skip", {"zero_block_size": 4096})],
        [("delta", {"element_size": 4}), ("rle", {})],
    ]
    for chain in chains:
        pipe = dietgpu.Pipeline()
        for name, params in chain:
            pipe = pipe.transform(name, **params)
        pipe = pipe.codec("lz4", chunk_size=65536)
        blob = pipe.compress([t])
        (out,) = pipe.decompress(blob)
        assert torch.equal(out, t), chain
    # dispatch through decompress_from_bytes
    pipe = dietgpu.Pipeline().transform("delta", element_size=4).codec("lz4")
    blob = pipe.compress([t])
    (out,) = dietgpu.decompress_from_bytes(blob)
    assert torch.equal(out, t)


def test_lz4_pipeline_batch():
    batch = [
        _repetitive(100000),
        _rand(65537, 7),
        torch.empty(0, dtype=torch.uint8, device=DEV),
        torch.randn(10000, dtype=torch.float32, device=DEV),
    ]
    pipe = dietgpu.Pipeline().codec("lz4")
    blob = pipe.compress(batch)
    outs = pipe.decompress(blob)
    for a, b in zip(batch, outs, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")
    print(f"device: {torch.cuda.get_device_name(0)}")
    for test in [
        test_lz4_roundtrip_shapes,
        test_lz4_cpu_interop,
        test_lz4_corrupt_fails_cleanly,
        test_lz4_pipeline_chains,
        test_lz4_pipeline_batch,
    ]:
        test()
        print(f"  {test.__name__} passed")
    print("\nall lz4 checks passed")


if __name__ == "__main__":
    main()
