# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026 Yee Hin Chong (yuxuan-z) — modifications to the original work
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import random

import torch

import dietgpu


def run_test(
    dev: torch.device,
    ts: list[torch.Tensor],
    checksum: bool,
    temp_mem: torch.Tensor | None = None,
):
    comp, sizes, _ = dietgpu.compress_data(False, ts, checksum, temp_mem)
    for s, t in zip(sizes, ts, strict=True):
        t_bytes = t.numel() * t.element_size()
        print(f"{t_bytes} bytes -> {s.item()} bytes ({s.item() / t_bytes}x)")

    # Truncate the output data to exactly the sizes that are used
    # (i.e., we are testing that the byte sizes we report in compression are accurate)
    truncated_comp = []
    for size, t in zip(sizes, [*comp]):
        truncated_t = t.narrow(0, 0, size.item()).clone()
        truncated_comp.append(truncated_t)

    out_ts = []
    for t in ts:
        out_ts.append(torch.empty(t.size(), dtype=t.dtype, device=t.device))

    if temp_mem is not None:
        out_status = torch.empty([len(ts)], dtype=torch.uint8, device=dev)
        out_sizes = torch.empty([len(ts)], dtype=torch.int32, device=dev)

        dietgpu.decompress_data(
            False, truncated_comp, out_ts, checksum, temp_mem, out_status, out_sizes
        )

        for t, status, size in zip(ts, out_status, out_sizes):
            assert status.item()
            assert t.numel() * t.element_size() == size.item()
    else:
        dietgpu.decompress_data(False, truncated_comp, out_ts, checksum)

    for a, b in zip(ts, out_ts):
        assert torch.equal(a, b)


def test_codec():
    dev = torch.device("cuda:0")
    temp_mem = torch.empty([64 * 1024 * 1024], dtype=torch.uint8, device=dev)

    for dt in [torch.float32]:
        for tm in [False, True]:
            for checksum in [False, True]:
                ts = [
                    torch.normal(0, 1.0, [10000], dtype=dt, device=dev),
                    torch.normal(0, 1.0, [100000], dtype=dt, device=dev),
                    torch.normal(0, 1.0, [1000000], dtype=dt, device=dev),
                ]
                if tm:
                    run_test(dev, ts, checksum, temp_mem)
                else:
                    run_test(dev, ts, checksum)


def test_empty():
    dev = torch.device("cuda:0")
    ts = [torch.empty([0], dtype=torch.uint8, device=dev)]
    comp_ts = dietgpu.compress_data_simple(False, ts, True)

    # should have a header
    assert comp_ts[0].numel() > 0

    decomp_ts = dietgpu.decompress_data_simple(False, comp_ts, True)
    assert torch.equal(ts[0], decomp_ts[0])


def test_split_compress():
    dev = torch.device("cuda:0")
    temp_mem = torch.empty([64 * 1024 * 1024], dtype=torch.uint8, device=dev)

    for _ in range(5):
        batch_size = random.randrange(1, 15)
        sizes = []

        sum_sizes = 0
        max_size = 0
        for _ in range(batch_size):
            size = random.randrange(1, 10000)
            # meet required alignment
            size += 4 - (size % 4)

            sizes.append(size)
            sum_sizes += size
            max_size = max(size, max_size)

        t = torch.randint(0, 65, [sum_sizes], dtype=torch.uint8, device=dev)
        sizes_t = torch.IntTensor(sizes)
        splits = torch.split(t, sizes)

        comp_ts, _, _ = dietgpu.compress_data_split_size(
            False, t, sizes_t, True, temp_mem
        )
        decomp_ts = dietgpu.decompress_data_simple(False, comp_ts, True)

        for orig, decomp in zip(splits, decomp_ts):
            assert torch.equal(orig, decomp)


def test_split_decompress():
    dev = torch.device("cuda:0")
    temp_mem = torch.empty([64 * 1024 * 1024], dtype=torch.uint8, device=dev)

    for _ in range(5):
        batch_size = random.randrange(1, 15)
        sizes = []

        sum_sizes = 0
        for _ in range(batch_size):
            size = random.randrange(1, 10000)
            # meet required alignment
            size += 4 - (size % 4)

            sizes.append(size)
            sum_sizes += size

        t = torch.randint(0, 65, [sum_sizes], dtype=torch.uint8, device=dev)
        sizes_t = torch.IntTensor(sizes)

        splits = torch.split(t, sizes)
        comp_ts = dietgpu.compress_data_simple(False, splits, True)

        decomp_t = torch.empty([sum_sizes], dtype=torch.uint8, device=dev)
        dietgpu.decompress_data_split_size(
            False, comp_ts, decomp_t, sizes_t, True, temp_mem
        )

        assert torch.equal(t, decomp_t)


def test_external_histogram():
    """A caller-supplied exact histogram skips the encoder's histogram kernel.

    The normalized table is a deterministic function of (counts, member size),
    so an exact external histogram must yield the same compressed sizes as the
    internal one, and the archives must decode byte-exactly.
    """
    dev = torch.device("cuda:0")
    temp_mem = torch.empty([64 * 1024 * 1024], dtype=torch.uint8, device=dev)

    ts = [
        torch.randint(0, 65, [100000], dtype=torch.uint8, device=dev),
        torch.randint(0, 256, [1 << 20], dtype=torch.uint8, device=dev),
        torch.zeros([8192], dtype=torch.uint8, device=dev),
    ]
    hist = torch.stack([torch.bincount(t, minlength=256) for t in ts]).to(torch.int32)

    for checksum in [False, True]:
        for block_size in [4096, 8192, 32768]:
            _, sizes_a, _ = dietgpu.compress_data(
                False, ts, checksum, temp_mem, block_size=block_size
            )
            comp_b, sizes_b, _ = dietgpu.compress_data(
                False,
                ts,
                checksum,
                temp_mem,
                block_size=block_size,
                histogram=hist,
            )
            assert torch.equal(sizes_a, sizes_b)

            sc = sizes_b.cpu()
            archives = [
                comp_b[i].narrow(0, 0, int(sc[i])).clone() for i in range(len(ts))
            ]
            outs = [torch.empty_like(t) for t in ts]
            dietgpu.decompress_data(False, archives, outs, checksum, temp_mem)
            for a, b in zip(ts, outs):
                assert torch.equal(a, b)

    # The float path histograms split high bytes, not raw bytes: rejected.
    try:
        dietgpu.compress_data(
            True,
            [torch.randn(1024, dtype=torch.float16, device=dev)],
            histogram=hist[:1],
        )
        raise AssertionError("float path accepted a histogram")
    except RuntimeError:
        pass

    # Wrong dtype / shape are rejected before any launch.
    for bad in [hist.to(torch.int64), hist[:, :128], hist[:1]]:
        try:
            dietgpu.compress_data(False, ts, histogram=bad)
            raise AssertionError("bad histogram accepted")
        except RuntimeError:
            pass


def test_mixed_dtype_byte_batch():
    """The byte path accepts mixed dtypes; the output bound must be in bytes.

    Regression: max_any_compressed_output_size used max(numel) *
    ts[0].element_size(), so a wide-dtype member behind a narrow one (uint8
    ahead of float32) under-allocated the output matrix and the encode kernel
    wrote past it, corrupting adjacent allocations (garbage compressed sizes,
    checksum mismatches).
    """
    dev = torch.device("cuda:0")
    temp_mem = torch.empty([64 * 1024 * 1024], dtype=torch.uint8, device=dev)

    ts = [
        torch.empty([0], dtype=torch.uint8, device=dev),
        torch.tensor(3.5, dtype=torch.float16, device=dev),
        torch.randn(64, 128, device=dev),  # float32: 4 bytes/elem, widest
        torch.randint(0, 256, [1 << 16], dtype=torch.uint8, device=dev),
    ]
    for checksum in [False, True]:
        comp, sizes, _ = dietgpu.compress_data(False, ts, checksum, temp_mem)
        sc = sizes.cpu()
        # Every reported size must fit the matrix it was written into.
        assert all(int(s) <= comp.size(1) for s in sc)

        archives = [comp[i].narrow(0, 0, int(sc[i])).clone() for i in range(len(ts))]
        outs = [
            torch.empty(t.numel() * t.element_size(), dtype=torch.uint8, device=dev)
            for t in ts
        ]
        dietgpu.decompress_data(False, archives, outs, checksum, temp_mem)
        for a, b in zip(ts, outs):
            assert torch.equal(a.reshape(-1).view(torch.uint8), b)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")

    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"torch:  {torch.__version__}")

    for test in [
        test_codec,
        test_empty,
        test_split_compress,
        test_split_decompress,
        test_external_histogram,
        test_mixed_dtype_byte_batch,
    ]:
        test()

    print("\nall uint8 checks passed")


if __name__ == "__main__":
    main()
