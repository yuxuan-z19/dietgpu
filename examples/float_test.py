# Copyright (c) (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import random

import torch

import dietgpu


def run_test(dev, ts, temp_mem=None):
    comp, sizes, _ = dietgpu.compress_data(True, ts, True, temp_mem)
    for s, t in zip(sizes, ts):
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
            True, truncated_comp, out_ts, True, temp_mem, out_status, out_sizes
        )

        for t, status, size in zip(ts, out_status, out_sizes):
            assert status.item()
            assert t.numel() == size.item()
    else:
        dietgpu.decompress_data(True, truncated_comp, out_ts, True)

    for a, b in zip(ts, out_ts):
        assert torch.equal(a, b)


def test_codec():
    dev = torch.device("cuda:0")
    temp_mem = torch.empty([64 * 1024 * 1024], dtype=torch.uint8, device=dev)

    for dt in [torch.bfloat16, torch.float16, torch.float32]:
        for tm in [False, True]:
            ts = [
                torch.normal(0, 1.0, [i], dtype=dt, device=dev)
                for i in [10000, 100000, 1000000]
            ]
            if tm:
                run_test(dev, ts, temp_mem)
            else:
                run_test(dev, ts)


def test_large():
    dev = torch.device("cuda:0")
    temp_mem = torch.empty([64 * 1024 * 1024], dtype=torch.uint8, device=dev)

    for dt in [torch.bfloat16, torch.float16, torch.float32]:
        for tm in [False, True]:
            ts = [torch.normal(0, 1.0, [123456789], dtype=dt, device=dev)]
            if tm:
                run_test(dev, ts, temp_mem)
            else:
                run_test(dev, ts)


def test_simple():
    dev = torch.device("cuda:0")
    for dt in [torch.bfloat16, torch.float16, torch.float32]:
        ts = [
            torch.normal(0, 1.0, [i], dtype=dt, device=dev)
            for i in [10000, 100000, 1000000]
        ]

        cts = dietgpu.compress_data_simple(True, ts, True)
        for before, after in zip(ts, cts):
            # We should actually be compressing data
            assert (
                before.numel() * before.element_size()
                > after.numel() * after.element_size()
            )

        dts = dietgpu.decompress_data_simple(True, cts, True)
        for orig, after in zip(ts, dts):
            assert torch.equal(orig, after)


def test_empty():
    dev = torch.device("cuda:0")
    for dt in [torch.bfloat16, torch.float16, torch.float32]:
        ts = [torch.empty([0], dtype=dt, device=dev)]
        comp_ts = dietgpu.compress_data_simple(True, ts, True)

        # should have a header
        assert comp_ts[0].numel() > 0

        decomp_ts = dietgpu.decompress_data_simple(True, comp_ts, True)
        assert torch.equal(ts[0], decomp_ts[0])


def test_split_compress():
    dev = torch.device("cuda:0")
    temp_mem = torch.empty([64 * 1024 * 1024], dtype=torch.uint8, device=dev)

    for dt in [torch.bfloat16, torch.float16, torch.float32]:
        for align16 in [True, False]:
            for _ in range(5):
                batch_size = random.randrange(1, 15)
                sizes = []

                sum_sizes = 0
                max_size = 0
                for _ in range(batch_size):
                    size = random.randrange(1, 10000)
                    if align16:
                        # 2 bytes per float, ensure 16 byte alignment
                        size *= 8

                    sizes.append(size)
                    sum_sizes += size
                    max_size = max(size, max_size)

                t = torch.normal(0, 1.0, [sum_sizes], dtype=dt, device=dev)
                sizes_t = torch.IntTensor(sizes)
                splits = torch.split(t, sizes)

                comp_ts, _, _ = dietgpu.compress_data_split_size(
                    True, t, sizes_t, True, temp_mem
                )
                decomp_ts = dietgpu.decompress_data_simple(True, comp_ts, True)

                for orig, decomp in zip(splits, decomp_ts):
                    assert torch.equal(orig, decomp)


def test_split_decompress():
    dev = torch.device("cuda:0")
    temp_mem = torch.empty([64 * 1024 * 1024], dtype=torch.uint8, device=dev)

    for dt in [torch.bfloat16, torch.float16, torch.float32]:
        for align16 in [True, False]:
            for _ in range(5):
                batch_size = random.randrange(1, 15)
                sizes = []

                sum_sizes = 0
                for _ in range(batch_size):
                    size = random.randrange(1, 10000)
                    if align16:
                        # 2 bytes per float, ensure 16 byte alignment
                        size *= 8

                    sizes.append(size)
                    sum_sizes += size

                t = torch.normal(0, 1.0, [sum_sizes], dtype=dt, device=dev)
                sizes_t = torch.IntTensor(sizes)

                splits = torch.split(t, sizes)
                comp_ts = dietgpu.compress_data_simple(True, splits, True)

                decomp_t = torch.empty([sum_sizes], dtype=dt, device=dev)
                dietgpu.decompress_data_split_size(
                    True, comp_ts, decomp_t, sizes_t, True, temp_mem
                )

                assert torch.equal(t, decomp_t)


def test_float_checksum_covers_all_bytes():
    """Regression: the float checksum must cover ALL input bytes, not just
    the first numel bytes (word count vs byte count bug). A single-bit flip
    in the raw mantissa region must be detected."""
    dev = torch.device("cuda:0")
    torch.manual_seed(3)
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        t = torch.randn(10000, dtype=dt, device=dev)
        comp = dietgpu.compress_data_simple(True, [t], True)[0]
        a = bytearray(comp.cpu().numpy().tobytes())
        # Single flip in the raw remainder region, beyond the first numel
        # bytes (the region the old word-count checksum never covered). The
        # raw region starts right after the 16-byte float header.
        es = t.element_size()
        raw_len = t.numel() * (es - 1)
        pos = 16 + max(t.numel() - 10, raw_len // 2)
        a[pos] ^= 0x40
        bad = torch.frombuffer(bytes(a), dtype=torch.uint8).to(dev)
        try:
            dietgpu.decompress_data_simple(True, [bad], True)
            raise AssertionError(f"{dt}: corrupt raw region not detected")
        except RuntimeError:
            pass
        # pristine still round-trips
        out = dietgpu.decompress_data_simple(True, [comp], True)[0]
        assert torch.equal(out, t)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")

    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"torch:  {torch.__version__}")

    for test in [
        test_codec,
        test_large,
        test_simple,
        test_empty,
        test_split_compress,
        test_split_decompress,
        test_float_checksum_covers_all_bytes,
    ]:
        test()

    print("\nall float checks passed")


if __name__ == "__main__":
    main()
