# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Distributed gradient-exchange benchmark over gloo (python-only).

    .venv/bin/python examples/benchmark/distributed_bench.py

Two ranks on one node exchange gradients two ways:
  baseline:    GPU -> CPU copy -> gloo all_reduce -> GPU copy
  compressed:  GPU compress (float ANS) -> CPU copy -> gloo send/recv of the
               archive -> GPU decompress -> local average

Compressed bytes cannot be summed, so the compressed path exchanges archives
point-to-point and averages after decompression (a 2-rank ring step). This is
the data-movement path that works WITHOUT P2P/NVLink: the persistent
device-initiated all-reduce remains blocked on this machine (8x RTX 4090,
no peer access), and this benchmark documents the host-staging alternative.
"""

import os
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import dietgpu

N = 16 * 1024 * 1024  # 16 MiB fp32 gradients per rank
ITERS = 20


def worker(rank, world, tmp, results):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29517"
    dist.init_process_group("gloo", rank=rank, world_size=world)
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    grad = torch.randn(N // 4, dtype=torch.float32, device=dev)
    temp = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
    host = torch.empty(grad.shape, dtype=torch.float32, pin_memory=True)

    # baseline: all_reduce on host
    def baseline():
        host.copy_(grad, non_blocking=True)
        torch.cuda.synchronize()
        dist.all_reduce(host)
        grad.copy_(host, non_blocking=True)
        torch.cuda.synchronize()

    # compressed: send/recv archives, decompress, average
    peer = 1 - rank
    arch = dietgpu.compress_data_simple(True, [grad], False, temp.numel())[0]
    arch_host = torch.empty(arch.shape, dtype=torch.uint8, pin_memory=True)
    recv_host = torch.empty(arch.shape, dtype=torch.uint8, pin_memory=True)

    def compressed():
        c = dietgpu.compress_data_simple(True, [grad], False, temp.numel())[0]
        arch_host[: c.numel()].copy_(c, non_blocking=True)
        torch.cuda.synchronize()
        if rank == 0:
            dist.send(arch_host[: c.numel()], peer)
            dist.recv(recv_host[: c.numel()], peer)
        else:
            dist.recv(recv_host[: c.numel()], peer)
            dist.send(arch_host[: c.numel()], peer)
        c2 = recv_host[: c.numel()].to(dev, non_blocking=True)
        other = dietgpu.decompress_data_simple(True, [c2], False, temp.numel())[0]
        grad.add_(other).div_(2)
        torch.cuda.synchronize()

    for fn, name in ((baseline, "baseline"), (compressed, "compressed")):
        for _ in range(3):
            fn()
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(ITERS):
            fn()
        dt = (time.perf_counter() - t0) / ITERS
        if rank == 0:
            results[name] = dt * 1e3
    dist.barrier()
    dist.destroy_process_group()


def main():
    if not dist.is_gloo_available():
        print("gloo unavailable; skipping")
        return
    print(f"device: {torch.cuda.get_device_name(0)}; {N / 1e6:.0f} MB fp32 grads/rank")
    with tempfile.TemporaryDirectory() as tmp:
        mgr = mp.Manager()
        results = mgr.dict()
        mp.spawn(worker, args=(2, tmp, results), nprocs=2, join=True)
        base = results["baseline"]
        comp = results["compressed"]
        print(f"baseline all_reduce:   {base:8.2f} ms/iter")
        print(f"compressed send/recv:  {comp:8.2f} ms/iter  ({base / comp:.2f}x)")
        lines = [
            "# Distributed gradient-exchange report (gloo, host staging)",
            "",
            f"Device: {torch.cuda.get_device_name(0)}; 2 ranks, {N / 1e6:.0f} MB fp32/rank.",
            "Regenerate: `.venv/bin/python examples/benchmark/distributed_bench.py`.",
            "",
            "| path | ms/iter |",
            "|---|---|",
            f"| baseline all_reduce | {base:.2f} |",
            f"| compressed send/recv | {comp:.2f} |",
            "",
            "Persistent device-initiated all-reduce remains blocked on this",
            "machine (no P2P); this is the host-staging alternative.",
            "",
        ]
        out = os.path.join(os.path.dirname(__file__), "fragments", "distributed.md")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            f.write("\n".join(lines))
        print(f"report: {out}")


if __name__ == "__main__":
    main()
