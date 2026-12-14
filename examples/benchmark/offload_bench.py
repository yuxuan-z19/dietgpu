# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""PCIe offload end-to-end benchmark (python-only).

    .venv/bin/python examples/benchmark/offload_bench.py

Measures effective host<->device bandwidth for activation/optimizer-style
offload: raw pinned copy vs compress-on-GPU -> copy -> decompress-on-GPU.
Effective GB/s counts the ORIGINAL bytes moved per wall second, so compression
wins when (de)compression is cheaper than the bytes it removes. This is the
single-node data-movement path that works without P2P/NVLink.
"""

import time

import torch

import dietgpu

DEV = torch.device("cuda:0")
N = 256 * 1024 * 1024  # 256 MiB of fp16 elements


def timeit(fn, n=5):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def main():
    print(f"device: {torch.cuda.get_device_name(0)}")
    rows = []
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        width = torch.empty((), dtype=dt).element_size()
        t = torch.randn(N // width, dtype=dt, device=DEV)
        raw_bytes = t.numel() * t.element_size()
        host = torch.empty(t.shape, dtype=dt, pin_memory=True)
        temp = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device=DEV)

        # raw D2H + H2D
        def raw_roundtrip(host=host, t=t):
            host.copy_(t, non_blocking=True)
            t2 = host.to(DEV, non_blocking=True)
            return t2

        t_raw = timeit(raw_roundtrip)
        # compressed D2H + H2D (float codec)
        comp = dietgpu.compress_data_simple(True, [t], True, temp.numel())[0]
        comp_host = torch.empty(comp.shape, dtype=torch.uint8, pin_memory=True)

        def comp_roundtrip(t=t, temp=temp, comp_host=comp_host):
            c = dietgpu.compress_data_simple(True, [t], True, temp.numel())[0]
            comp_host[: c.numel()].copy_(c, non_blocking=True)
            c2 = comp_host[: c.numel()].to(DEV, non_blocking=True)
            return dietgpu.decompress_data_simple(True, [c2], True, temp.numel())[0]

        t_comp = timeit(comp_roundtrip)
        ratio = comp.numel() / raw_bytes
        rows.append(
            {
                "dtype": str(dt),
                "raw_MB": raw_bytes / 1e6,
                "ratio": ratio,
                "raw_GB_s": raw_bytes / t_raw / 1e9,
                "comp_GB_s": raw_bytes / t_comp / 1e9,
            }
        )
        print(
            f"{dt!s:16} raw {raw_bytes / 1e6:7.1f} MB  ratio {ratio:.3f}  "
            f"raw {raw_bytes / t_raw / 1e9:6.1f} GB/s  compressed-effective "
            f"{raw_bytes / t_comp / 1e9:6.1f} GB/s"
        )

    lines = [
        "# PCIe offload end-to-end report",
        "",
        f"Device: {torch.cuda.get_device_name(0)}; 256 MiB payloads, pinned staging.",
        "Effective GB/s = original bytes / wall time (compress+copy+decompress).",
        "Regenerate: `.venv/bin/python examples/benchmark/offload_bench.py`.",
        "",
        "| dtype | raw MB | archive ratio | raw GB/s | compressed effective GB/s |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['dtype']} | {r['raw_MB']:.1f} | {r['ratio']:.3f} | "
            f"{r['raw_GB_s']:.1f} | {r['comp_GB_s']:.1f} |"
        )
    lines.append("")
    import os

    out = os.path.join(os.path.dirname(__file__), "fragments", "offload.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
