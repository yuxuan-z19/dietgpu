# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Throughput / ratio benchmark for the learned / context ANS mode.

Compares rANS (warp-per-row) and tANS (thread-per-row) across batch sizes,
distribution counts and precision.

Two size columns are reported, deliberately separate:

* ``ratio`` -- the **real archive**: ``len(stream.to_bytes()) / (symbols * 4)``.
  This is what a caller actually stores or transmits, so it includes the
  per-row lengths, the final lane states and any in-stream bypass bits. It is
  the only number that should be quoted as a compression ratio.
* ``payload`` -- pure entropy-coder efficiency: coded bits / raw bits, ignoring
  serialization metadata. Useful for judging the coder against the source
  entropy, but NOT a deliverable size.

Run::

    .venv/bin/python examples/benchmark/learned_bench.py
    .venv/bin/python examples/benchmark/learned_bench.py --rows 4096 --iters 20
"""

import argparse
import statistics
import time

import torch

from dietgpu import learned


def make_pmf(num_dist: int, alphabet: int, device: str, skew: float) -> torch.Tensor:
    # Skewed PMFs (symbol 0 dominant) so compression is meaningful.
    pmf = torch.rand(num_dist, alphabet, device=device) * skew + 0.001
    pmf[:, 0] += 1.0
    return pmf / pmf.sum(dim=1, keepdim=True)


def bench_one(
    impl: str,
    rows: int,
    n: int,
    num_dist: int,
    alphabet: int,
    prob_bits: int,
    device: str,
    iters: int,
    use_bypass: bool,
    interleaves: int = 1,
    reuse_buffers: bool = False,
) -> dict:
    pmf = make_pmf(num_dist, alphabet, device, skew=0.05)
    coder = learned.TorchANSInterface(
        impl=impl,
        freq_precision=prob_bits,
        device=device,
        use_bypass=use_bypass,
        num_interleaves=(interleaves if impl.startswith("tans") else 32),
        reuse_buffers=reuse_buffers,
    )
    coder.init_params(pmf)
    # Draw symbols from each row's distribution (row r uses dist r % num_dist).
    idx = (torch.arange(rows, device=device) % num_dist).unsqueeze(1).expand(rows, n)
    idx = idx.contiguous().to(torch.int32)
    syms = torch.multinomial(pmf[idx.long()].reshape(-1, alphabet), 1).reshape(rows, n)
    syms = syms.to(torch.int32).contiguous()

    def enc():
        return coder.encode_with_indexes(syms, idx)

    stream = enc()

    def dec():
        return coder.decode_with_indexes(stream, idx)

    assert torch.equal(dec(), syms)
    blob = stream.to_bytes()
    restored = learned.LearnedStream.from_bytes(blob, device=device)
    assert torch.equal(coder.decode_with_indexes(restored, idx), syms)

    def timeit(fn):
        torch.cuda.synchronize()
        samples = []
        for _ in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - t0)
        return statistics.median(samples)

    enc_s = timeit(enc)
    dec_s = timeit(dec)
    nsym = rows * n
    if impl.startswith("tans"):
        payload_bits = int(stream.num_words.sum())  # tANS stores total bits
    else:
        payload_bits = int(stream.num_words.sum()) * 16 + rows * 32 * 32
    return {
        "enc_gsym": nsym / enc_s / 1e9,
        "dec_gsym": nsym / dec_s / 1e9,
        "ratio": len(blob) / (nsym * 4),
        "payload": payload_bits / (nsym * 32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--bypass",
        action="store_true",
        help="enable in-stream bypass (free when all symbols are in range)",
    )
    ap.add_argument(
        "--interleaves",
        type=int,
        default=1,
        help="tANS lane-group width: 1, 2, 4, 8 or 32",
    )
    ap.add_argument(
        "--reuse-buffers",
        action="store_true",
        help="cache output buffers (returned tensors are overwritten by the "
        "next call of the same shape)",
    )
    args = ap.parse_args()

    print(f"device: {torch.cuda.get_device_name(0)}  torch {torch.__version__}")
    print(
        f"rows={args.rows} n={args.n} iters={args.iters} use_bypass={args.bypass} "
        f"interleaves={args.interleaves} reuse_buffers={args.reuse_buffers}\n"
    )
    header = (
        f"{'impl':<10}{'dist':>6}{'alpha':>7}{'pb':>4}"
        f"{'enc Gsym/s':>12}{'dec Gsym/s':>12}{'ratio':>8}{'payload':>9}"
    )
    print(header)
    print("-" * len(header))
    for impl in ("rans32_16", "tans32"):
        for num_dist, alphabet, pb in (
            (1, 256, 12),
            (64, 256, 12),
            (256, 256, 12),
            (64, 64, 8),
        ):
            r = bench_one(
                impl,
                args.rows,
                args.n,
                num_dist,
                alphabet,
                pb,
                args.device,
                args.iters,
                args.bypass,
                args.interleaves,
                args.reuse_buffers,
            )
            print(
                f"{impl:<10}{num_dist:>6}{alphabet:>7}{pb:>4}"
                f"{r['enc_gsym']:>12.2f}{r['dec_gsym']:>12.2f}"
                f"{r['ratio']:>8.3f}{r['payload']:>9.3f}"
            )
    print("\nratio = real serialized archive / raw int32 input (quote this one)")
    print("payload = coded bits / raw bits, excluding serialization metadata")


if __name__ == "__main__":
    main()
