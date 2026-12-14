# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Reproducible low-precision compression benchmark for DietGPU's byte path.

Standalone script (not collected by pytest). Measures archive ratio and
encode/decode throughput for the data forms that matter for FP8/FP4 inference,
plus the two layout choices that buy ratio for free or cheap:

* byte-path ratio/throughput vs data form (dense / ReLU / sparse / narrow) for
  e4m3 and e5m2, at one or more sizes;
* block_size sweep (4096 / 8192 / 32768) on a sparse payload -- larger blocks
  amortize the per-block header but cost decode latency, especially when small;
* MXFP8 payload+scale as two batch members vs one concatenated tensor;
* 2:4 structured sparsity: compress_data_sparse_2to4 vs the plain byte path;
* zero-block skipping: compress_data_zeroskip on structured / very-high sparsity.

Run::

    .venv/bin/python examples/benchmark/low_precision_bench.py
    .venv/bin/python examples/benchmark/low_precision_bench.py --sizes 16 256 --iters 20

Sizes are in MiB of *element count* (1 byte per element for the fp8 payloads).
Always passes temp_mem to both compress and decompress: without it the codec
falls back to cudaMalloc per call and the timings are meaningless.
"""

import argparse
import statistics
import time

import torch

import dietgpu


def _median_us(fn, iters):
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(samples)


def _e4m3(x):
    return (
        (x * (448.0 / x.abs().max().item())).to(torch.float8_e4m3fn).view(torch.uint8)
    )


def make_data(kind, n, dev):
    if kind == "dense":
        return _e4m3(torch.randn(n, device=dev))
    if kind == "relu50":
        return _e4m3(torch.relu(torch.randn(n, device=dev)))
    if kind == "sp90":
        return _e4m3(torch.randn(n, device=dev) * (torch.rand(n, device=dev) > 0.90))
    if kind == "sp99":
        return _e4m3(torch.randn(n, device=dev) * (torch.rand(n, device=dev) > 0.99))
    if kind == "sp999":
        return _e4m3(torch.randn(n, device=dev) * (torch.rand(n, device=dev) > 0.999))
    if kind == "narrow":
        return _e4m3(1.0 + 0.05 * torch.randn(n, device=dev))
    if kind == "e5m2":
        x = torch.randn(n, device=dev)
        return (
            (x * (57344.0 / x.abs().max().item()))
            .to(torch.float8_e5m2)
            .view(torch.uint8)
        )
    if kind == "2to4":
        x = _e4m3(torch.randn(n, device=dev))
        x = torch.where(x == 0, torch.ones_like(x), x)
        g = x.reshape(-1, 4)
        patterns = torch.tensor([3, 5, 6, 9, 10, 12], device=dev)
        m = patterns[torch.randint(0, 6, (g.shape[0],), device=dev)]
        keep = ((m.unsqueeze(1) >> torch.arange(4, device=dev)) & 1).bool()
        return torch.where(keep, g, torch.zeros_like(g)).reshape(-1)
    raise ValueError(kind)


def bench_byte(t, temp, iters, block_size=4096):
    n = t.numel()
    comp, sizes, _ = dietgpu.compress_data(
        False, [t], True, temp, block_size=block_size
    )
    arch = comp[0].narrow(0, 0, int(sizes[0].item())).clone()
    out = torch.empty(n, dtype=torch.uint8, device=t.device)
    dietgpu.decompress_data(False, [arch], [out], True, temp)
    torch.cuda.synchronize()
    assert torch.equal(out, t)
    enc = _median_us(
        lambda: dietgpu.compress_data(False, [t], True, temp, block_size=block_size),
        iters,
    )
    dec = _median_us(
        lambda: dietgpu.decompress_data(False, [arch], [out], True, temp), iters
    )
    return arch.numel() / n, n / enc / 1e3, n / dec / 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[16, 256],
        help="payload sizes in MiB (default: 16 256)",
    )
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    temp = torch.empty(768 * 1024 * 1024, dtype=torch.uint8, device=dev)
    print(f"device: {torch.cuda.get_device_name(0)}  torch: {torch.__version__}")

    for mib in args.sizes:
        n = mib * 1024 * 1024
        print(f"\n=== {mib} MiB byte-path ratio / throughput (GB/s) ===")
        print(f"{'form':10}{'ratio':>9}{'enc GB/s':>11}{'dec GB/s':>11}")
        for kind in ["dense", "relu50", "sp90", "sp99", "sp999", "narrow", "e5m2"]:
            t = make_data(kind, n, dev)
            r, e, d = bench_byte(t, temp, args.iters)
            print(f"{kind:10}{r:9.4f}{e:11.1f}{d:11.1f}")
            del t
            torch.cuda.empty_cache()

        print(f"\n--- {mib} MiB sp999 block_size sweep ---")
        t = make_data("sp999", n, dev)
        for bs in (4096, 8192, 32768):
            r, e, d = bench_byte(t, temp, args.iters, block_size=bs)
            print(f"  block_size={bs:5}: ratio={r:.4f} enc={e:.1f} dec={d:.1f} GB/s")
        del t
        torch.cuda.empty_cache()

        print(f"\n--- {mib} MiB MXFP8 two-member vs concatenated ---")
        payload = make_data("dense", n, dev)
        scale = torch.randint(120, 135, [n // 32], dtype=torch.uint8, device=dev)
        _c2, s2, _ = dietgpu.compress_data(False, [payload, scale], True, temp)
        two = int(s2.cpu().sum())
        _cj, sj, _ = dietgpu.compress_data(
            False, [torch.cat([payload, scale])], True, temp
        )
        concat = int(sj[0].item())
        print(
            f"  two-member={two} B concat={concat} B "
            f"gain={(concat - two) / concat * 100:.2f}%"
        )
        del payload, scale
        torch.cuda.empty_cache()

        print(f"\n--- {mib} MiB 2:4 structured sparsity vs plain byte path ---")
        t = make_data("2to4", n, dev)
        arch = dietgpu.compress_data_sparse_2to4(t, True, temp)
        out = dietgpu.decompress_data_sparse_2to4(arch, True, temp)
        assert torch.equal(out, t)
        plain = dietgpu.compress_data_simple(False, [t], True, 768 * 1024 * 1024)[0]
        print(
            f"  2:4={arch.numel()} B ({arch.numel() / n:.4f}x) "
            f"plain={plain.numel()} B ({plain.numel() / n:.4f}x) "
            f"gain={(plain.numel() - arch.numel()) / plain.numel() * 100:.2f}%"
        )
        del t
        torch.cuda.empty_cache()

        print(f"\n--- {mib} MiB zero-block skipping (structured / very-high) ---")
        base = make_data("dense", n, dev)
        g = base.reshape(-1, 4096).clone()
        g[torch.rand(g.shape[0], device=dev) > 0.5] = 0
        struct = g.reshape(-1)
        hi = torch.where(
            torch.rand(n, device=dev) > 0.9999, base, torch.zeros_like(base)
        )
        for name, tt in [("struct50%", struct), ("rand99.99%", hi)]:
            zs = dietgpu.compress_data_zeroskip(tt, True, temp)
            out = dietgpu.decompress_data_zeroskip(zs, True, temp)
            assert torch.equal(out, tt)
            ps = dietgpu.compress_data_simple(False, [tt], True, 768 * 1024 * 1024)[0]
            print(
                f"  {name}: zeroskip={zs.numel()} B ({zs.numel() / n:.4f}x) "
                f"plain={ps.numel()} B ({ps.numel() / n:.4f}x) "
                f"gain={(ps.numel() - zs.numel()) / ps.numel() * 100:.2f}%"
            )
        del base, struct, hi
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
