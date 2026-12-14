# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Round-trip tensors through ``compress_to_bytes`` / ``decompress_from_bytes``.

The helpers wrap the ANS archives in a self-describing host-side container
(magic ``DGPC``): each member's dtype and shape travel with its archive, so
unlike the tensor APIs the restored tensors need no ``view`` / ``reshape`` by
the caller. The ANS archive format itself is unchanged -- the container is a
Python-layer transform, like the 2:4 and zero-block codecs.

Run under pytest::

    .venv/bin/pytest examples/bytes_test.py -v -s

or standalone::

    .venv/bin/python examples/bytes_test.py
"""

import struct
import tempfile
from pathlib import Path

import torch

import dietgpu


def bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Compare on the uint8 byte view: NaN payloads are byte-exact but not
    ``torch.equal`` on their float view (NaN != NaN)."""
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


def test_bytes_roundtrip_byte_path():
    """Any dtype goes through the byte path; dtype and shape come back."""
    dev = torch.device("cuda:0")
    ts = [
        torch.randint(0, 65, [100000], dtype=torch.uint8, device=dev),
        torch.randn(4096, dtype=torch.float32, device=dev),
        torch.randint(-1000, 1000, [3, 17, 5], dtype=torch.int64, device=dev),
        torch.zeros([8192], dtype=torch.uint8, device=dev),
    ]
    for checksum in [False, True]:
        data = dietgpu.compress_to_bytes(False, ts, checksum=checksum)
        assert isinstance(data, bytes)
        outs = dietgpu.decompress_from_bytes(data, checksum=checksum)
        assert len(outs) == len(ts)
        for a, b in zip(ts, outs, strict=True):
            assert a.dtype == b.dtype
            assert a.shape == b.shape
            assert bytes_equal(a, b)


def test_bytes_roundtrip_float_path():
    """The float codec path: one dtype per batch, exact float round trip."""
    dev = torch.device("cuda:0")
    for dt in [torch.float16, torch.bfloat16, torch.float32]:
        ts = [torch.randn(n, dtype=dt, device=dev) for n in [1000, 100000]]
        data = dietgpu.compress_to_bytes(True, ts, checksum=True)
        outs = dietgpu.decompress_from_bytes(data, checksum=True)
        for a, b in zip(ts, outs, strict=True):
            assert a.dtype == b.dtype
            assert a.shape == b.shape
            assert torch.equal(a, b)


def test_bytes_roundtrip_float8():
    """float8 must use the byte path; compare on the uint8 view (NaN pitfall)."""
    dev = torch.device("cuda:0")
    for dt in [torch.float8_e4m3fn, torch.float8_e5m2]:
        t = (torch.randn(10000, device=dev) * 3).to(dt)
        data = dietgpu.compress_to_bytes(False, [t], checksum=True)
        (out,) = dietgpu.decompress_from_bytes(data, checksum=True)
        assert out.dtype == dt
        assert out.shape == t.shape
        assert bytes_equal(t, out)


def test_bytes_edge_shapes():
    """Empty tensors, 0-dim scalars and non-contiguous inputs all round-trip."""
    dev = torch.device("cuda:0")
    ts = [
        torch.empty([0], dtype=torch.uint8, device=dev),
        torch.tensor(3.5, dtype=torch.float16, device=dev),
        torch.randn(64, 128, device=dev).t(),  # non-contiguous
    ]
    data = dietgpu.compress_to_bytes(False, ts, checksum=True)
    outs = dietgpu.decompress_from_bytes(data, checksum=True)
    for a, b in zip(ts, outs, strict=True):
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        assert bytes_equal(a, b)


def test_bytes_device_arg():
    """Decompression runs on CUDA; results can land on CPU."""
    dev = torch.device("cuda:0")
    t = torch.randint(0, 65, [10000], dtype=torch.uint8, device=dev)
    data = dietgpu.compress_to_bytes(False, [t], checksum=True)
    (out_cpu,) = dietgpu.decompress_from_bytes(data, checksum=True, device="cpu")
    assert out_cpu.device.type == "cpu"
    assert torch.equal(t.cpu(), out_cpu)


def test_bytes_file_roundtrip():
    """The container is plain bytes: write it to a file, read it back."""
    dev = torch.device("cuda:0")
    ts = [
        torch.randn(8192, dtype=torch.bfloat16, device=dev),
        torch.randint(0, 256, [1 << 16], dtype=torch.uint8, device=dev),
    ]
    data = dietgpu.compress_to_bytes(False, ts, checksum=True)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "checkpoint.dgpc"
        p.write_bytes(data)
        outs = dietgpu.decompress_from_bytes(p.read_bytes(), checksum=True)
    for a, b in zip(ts, outs, strict=True):
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        assert bytes_equal(a, b)


def test_bytes_rejects_corrupt_container():
    """Truncation and bad magic raise ValueError, not a crash or bad data."""
    dev = torch.device("cuda:0")
    t = torch.randint(0, 65, [10000], dtype=torch.uint8, device=dev)
    data = dietgpu.compress_to_bytes(False, [t], checksum=True)

    for bad in [b"", data[:4], b"XXXX" + data[4:], data[:-1]]:
        try:
            dietgpu.decompress_from_bytes(bad, checksum=True)
            raise AssertionError("corrupt container accepted")
        except ValueError:
            pass

    try:
        dietgpu.compress_to_bytes(False, [])
        raise AssertionError("empty batch accepted")
    except ValueError:
        pass


def test_bytes_container_v2_metadata():
    """The v2 container records codec id, uncompressed size and checksum flag
    per member (dietgpu._core.container); the reader cross-checks the decoded
    size."""
    dev = torch.device("cuda:0")
    ts = [
        torch.randint(0, 65, [10000], dtype=torch.uint8, device=dev),
        torch.randn(2048, dtype=torch.float32, device=dev),
        torch.empty([0], dtype=torch.uint8, device=dev),
    ]
    for checksum in (False, True):
        data = dietgpu.compress_to_bytes(False, ts, checksum=checksum)
        magic, version, _flags, n = struct.unpack_from("<4sBBI", data)
        assert magic == b"DGPC" and version == 2 and n == len(ts)
        pos = struct.calcsize("<4sBBI")
        for t in ts:
            name_len, ndim, arch_len, codec, chain_len, unc_bytes, options = (
                struct.unpack_from("<HIQBBQI", data, pos)
            )
            assert codec == 0  # ans_byte
            assert chain_len == 0  # Phase 0: no transform chains yet
            assert unc_bytes == t.numel() * t.element_size()
            assert bool(options & 1) == checksum
            pos += struct.calcsize("<HIQBBQI") + name_len + 8 * ndim + arch_len
        assert pos == len(data)
        outs = dietgpu.decompress_from_bytes(data, checksum=checksum)
        for a, b in zip(ts, outs, strict=True):
            assert bytes_equal(a, b)


def test_bytes_container_v1_compat():
    """Containers written by the pre-v2 writer (no per-member codec/size
    fields) must remain readable."""
    dev = torch.device("cuda:0")
    ts = [
        torch.randint(0, 65, [777], dtype=torch.uint8, device=dev),
        torch.randint(0, 16, [5000], dtype=torch.uint8, device=dev),
    ]
    archs = dietgpu.compress_data_simple(False, ts)
    out = bytearray(struct.pack("<4sBBI", b"DGPC", 1, 0, len(ts)))
    for t, arch in zip(ts, archs, strict=True):
        name = b"uint8"
        arch_bytes = arch.cpu().numpy().tobytes()
        out += struct.pack("<HIQ", len(name), 1, len(arch_bytes))
        out += name
        out += struct.pack("<1q", t.numel())
        out += arch_bytes
    outs = dietgpu.decompress_from_bytes(bytes(out))
    for a, b in zip(ts, outs, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert bytes_equal(a, b)


def test_bytes_checksum_flag_guard():
    """Asking for checksum verification on a container compressed without
    checksums is a clear error, not a silent mismatch."""
    dev = torch.device("cuda:0")
    t = torch.randint(0, 65, [10000], dtype=torch.uint8, device=dev)
    data = dietgpu.compress_to_bytes(False, [t], checksum=False)
    try:
        dietgpu.decompress_from_bytes(data, checksum=True)
        raise AssertionError("checksum=True accepted on a checksum-free container")
    except ValueError:
        pass
    (out,) = dietgpu.decompress_from_bytes(data, checksum=False)
    assert bytes_equal(t, out)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")

    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"torch:  {torch.__version__}")

    for test in [
        test_bytes_roundtrip_byte_path,
        test_bytes_roundtrip_float_path,
        test_bytes_roundtrip_float8,
        test_bytes_edge_shapes,
        test_bytes_device_arg,
        test_bytes_file_roundtrip,
        test_bytes_rejects_corrupt_container,
        test_bytes_container_v2_metadata,
        test_bytes_container_v1_compat,
        test_bytes_checksum_flag_guard,
    ]:
        test()
        print(f"  {test.__name__} passed")

    print("\nall bytes-container checks passed")


if __name__ == "__main__":
    main()
