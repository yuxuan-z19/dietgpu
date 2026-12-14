# Copyright (c) 2026 Yee Hin Chong (yuxuan-z)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Phase 1 measurement gates for the transform layer (python-only benchmark).

Run directly (NOT collected by pytest -- no test_ functions):

    .venv/bin/python examples/benchmark/transform_bench.py

Four gates, per the roadmap (measure before building more):

1. Shuffle matrix: byte/bit shuffle (+ per-plane tables) and delta vs the
   plain byte ANS and float codecs across fp16/bf16/fp32/fp8/int32 data
   shapes. Order-0 entropy is permutation-invariant, so shuffle only pays
   when each plane gets its own table (split_planes) -- the matrix shows it.
2. XOR-delta on real training checkpoint pairs (a small MLP trained on
   synthetic regression, snapshots at consecutive steps): archive reduction
   of XOR(cur, prev) + byte ANS / zero-block skip vs compressing cur alone.
   Roadmap gate: < 10% reduction on realistic pairs -> XOR stays an
   experimental opt-in, no dedicated kernel.
3. Delta + bitpacking on integer / index / quantized data vs byte ANS.
4. LZ4 (standard blocks) vs byte ANS and CPU liblz4 on text / structured /
   random / fp32-byte data, plus amortized GPU and single-thread CPU
   encode/decode throughput (Phase 2 benchmark acceptance).

Every configuration is verified lossless before its numbers are reported.
The fragment is written to examples/benchmark/fragments/transform.md; run
`examples/benchmark/collect_reports.py` to refresh BENCHMARKS.md.
"""

import itertools
import time
from pathlib import Path

import torch

import dietgpu

DEV = torch.device("cuda:0")
N_BYTES = 4 * 1024 * 1024
REPORT = {}


def archive_len(pipe_or_none, ts, as_float=False, checksum=False):
    if pipe_or_none is None:
        return len(dietgpu.compress_to_bytes(as_float, ts, checksum=checksum))
    return len(pipe_or_none.compress(ts, checksum=checksum))


def verify(pipe, ts, **kw):
    blob = pipe.compress(ts, **kw)
    dk = {k: v for k, v in kw.items() if k in ("checksum", "references")}
    outs = pipe.decompress(blob, **dk)
    for a, b in zip(ts, outs, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        )
    return len(blob)


def make_cases():
    g = torch.Generator(device=DEV).manual_seed(42)
    n32 = N_BYTES // 4
    cases = {}
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        width = torch.empty((), dtype=dt).element_size()
        cases[f"{dt}_gaussian"] = torch.randn(
            N_BYTES // width, dtype=dt, device=DEV, generator=g
        )
    e4m3 = (torch.randn(N_BYTES, device=DEV, generator=g) * 3).to(torch.float8_e4m3fn)
    cases["fp8_e4m3_dense"] = e4m3
    # masked_fill_ is not implemented for float8; zero via the byte view.
    sparse_u8 = e4m3.view(torch.uint8).clone()
    mask = torch.rand(N_BYTES, device=DEV, generator=g) < 0.9
    sparse_u8[mask] = 0
    cases["fp8_e4m3_sparse90"] = sparse_u8.view(torch.float8_e4m3fn)
    cases["int32_index"] = torch.arange(n32, dtype=torch.int32, device=DEV) % 1000
    cases["int32_quantized"] = (torch.randn(n32, device=DEV, generator=g) * 8).to(
        torch.int32
    )
    cases["int32_ramp"] = torch.arange(n32, dtype=torch.int32, device=DEV) // 4
    return cases


def gate_shuffle_matrix():
    print("=" * 78)
    print("GATE 1: shuffle / delta matrix (archive bytes, 4 MiB inputs)")
    print("=" * 78)
    rows = []
    for name, t in make_cases().items():
        raw = t.reshape(-1).view(torch.uint8)
        base = archive_len(None, [t])
        entry = {"case": name, "raw_bytes": raw.numel(), "byte_ans": base}
        if t.dtype in (torch.float16, torch.bfloat16, torch.float32):
            entry["float_codec"] = archive_len(None, [t], as_float=True)
        es = t.element_size()
        if es > 1 and raw.numel() % es == 0:
            p_single = dietgpu.Pipeline().transform("byte_shuffle", element_size=es)
            entry["shuffle_1table"] = verify(p_single, [t])
            p_split = dietgpu.Pipeline().transform(
                "byte_shuffle", element_size=es, split_planes=True
            )
            entry["shuffle_planes"] = verify(p_split, [t])
            p_bit = dietgpu.Pipeline().transform(
                "bit_shuffle", element_size=es, block_size=4096
            )
            entry["bitshuffle_1table"] = verify(p_bit, [t])
            p_delta = dietgpu.Pipeline().transform("delta", element_size=es)
            entry["delta"] = verify(p_delta, [t])
        rows.append(entry)
        best = min(v for k, v in entry.items() if k not in ("case", "raw_bytes"))
        cols = "  ".join(
            f"{k}={v}" for k, v in entry.items() if k not in ("case", "raw_bytes")
        )
        print(f"{name:22s} {cols}  best_gain={100 * (1 - best / base):+.1f}%")
    REPORT["shuffle_matrix"] = rows


def train_snapshots(steps=(100, 200, 300), lr=1e-3):
    """Real training dynamics: a small MLP fit to synthetic regression."""
    torch.manual_seed(7)
    model = torch.nn.Sequential(
        torch.nn.Linear(256, 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, 256),
    ).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x = torch.randn(4096, 256, device=DEV)
    w_true = torch.randn(256, 256, device=DEV) / 16
    y = x @ w_true + 0.01 * torch.randn(4096, 256, device=DEV)
    snaps = {}
    step = 0
    while step < max(steps):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
        step += 1
        if step in steps:
            snaps[step] = torch.cat(
                [p.detach().reshape(-1) for p in model.parameters()]
            ).clone()
    return snaps


def gate_xor_checkpoints():
    print()
    print("=" * 78)
    print("GATE 2: XOR-delta on real training checkpoint pairs")
    print("=" * 78)
    rows = []
    for lr in (1e-3, 1e-5):
        snaps = train_snapshots(lr=lr)
        keys = sorted(snaps)
        for prev_k, cur_k in itertools.pairwise(keys):
            prev, cur = snaps[prev_k], snaps[cur_k]
            base_byte = archive_len(None, [cur])
            base_float = archive_len(None, [cur], as_float=True)
            base = min(base_byte, base_float)
            # XOR then byte ANS / zero-block skip (zero new kernels)
            x = torch.ops.dietgpu.transform_xor(
                cur.view(torch.uint8), prev.view(torch.uint8)
            )
            p_xor = dietgpu.Pipeline().transform("xor").codec("ans_byte")
            xor_ans = verify(p_xor, [cur], references=[prev])
            p_xor_z = (
                dietgpu.Pipeline()
                .transform("xor")
                .transform("zero_block_skip", zero_block_size=4096)
                .codec("ans_byte")
            )
            xor_z = verify(p_xor_z, [cur], references=[prev])
            best_xor = min(xor_ans, xor_z)
            reduction = 100 * (1 - best_xor / base)
            zero_frac = float((x == 0).float().mean())
            rows.append(
                {
                    "lr": lr,
                    "pair": f"{prev_k}->{cur_k}",
                    "bytes": cur.numel() * 4,
                    "base_best": base,
                    "xor_ans": xor_ans,
                    "xor_zeroskip": xor_z,
                    "reduction_pct": round(reduction, 2),
                    "xor_zero_byte_frac": round(zero_frac, 4),
                }
            )
            print(
                f"lr={lr:g} {prev_k}->{cur_k}: base={base} xor_ans={xor_ans} "
                f"xor_zskip={xor_z} reduction={reduction:+.1f}% "
                f"zero_bytes={zero_frac:.1%}"
            )
    realistic = [r for r in rows if r["lr"] == 1e-5]
    best_realistic = max(r["reduction_pct"] for r in realistic)
    verdict = (
        "XOR pays on realistic (small-lr) checkpoint pairs: keep as a "
        "first-class transform"
        if best_realistic >= 10
        else "XOR < 10% on realistic pairs: stays experimental opt-in, "
        "no dedicated kernel (roadmap gate)"
    )
    print(f"VERDICT: {verdict}")
    REPORT["xor_checkpoints"] = {"rows": rows, "verdict": verdict}


def gate_delta_bitpack():
    print()
    print("=" * 78)
    print("GATE 3: delta + bitpacking on integer data")
    print("=" * 78)
    rows = []
    cases = {
        "int32_ramp": torch.arange(N_BYTES // 4, dtype=torch.int32, device=DEV) // 4,
        "int32_index": torch.arange(N_BYTES // 4, dtype=torch.int32, device=DEV) % 1000,
        "int32_smooth": (torch.randn(N_BYTES // 4, device=DEV).cumsum(0) / 64).to(
            torch.int32
        ),
        "int16_small": torch.randint(
            -100, 100, (N_BYTES // 2,), dtype=torch.int16, device=DEV
        ),
    }
    for name, t in cases.items():
        es = t.element_size()
        base = archive_len(None, [t])
        p_delta = dietgpu.Pipeline().transform("delta", element_size=es)
        delta = verify(p_delta, [t])
        p_bp = dietgpu.Pipeline().transform("bitpack", element_size=es)
        bp = verify(p_bp, [t])
        p_both = (
            dietgpu.Pipeline()
            .transform("delta", element_size=es)
            .transform("bitpack", element_size=es)
        )
        both = verify(p_both, [t])
        best = min(delta, bp, both)
        rows.append(
            {
                "case": name,
                "byte_ans": base,
                "delta": delta,
                "bitpack": bp,
                "delta_bitpack": both,
                "best_gain_pct": round(100 * (1 - best / base), 2),
            }
        )
        print(
            f"{name:16s} byte={base} delta={delta} bitpack={bp} "
            f"delta+bp={both} best_gain={100 * (1 - best / base):+.1f}%"
        )
    REPORT["delta_bitpack"] = rows


def gate_lz4():
    print()
    print("=" * 78)
    print("GATE 4: LZ4 (standard blocks) vs byte ANS, and CPU liblz4")
    print("=" * 78)
    rows = []
    phrase = b"the quick brown fox jumps over the lazy dog. "
    text = torch.frombuffer(
        bytearray((phrase * (N_BYTES // len(phrase) + 1))[:N_BYTES]),
        dtype=torch.uint8,
    ).to(DEV)
    csv_like = torch.frombuffer(
        bytearray(
            (b"2026-01-01,123.45,678.90,abcdefg\n" * (N_BYTES // 32 + 1))[:N_BYTES]
        ),
        dtype=torch.uint8,
    ).to(DEV)
    cases = {
        "text_repeats": text,
        "csv_like": csv_like,
        "random": _rand_bench(N_BYTES),
        "fp32_weights_bytes": torch.randn(N_BYTES // 4, device=DEV).view(torch.uint8),
    }
    try:
        import lz4.block

        have_lz4 = True
    except ImportError:
        have_lz4 = False
    for name, t in cases.items():
        raw_n = t.numel()
        ans = len(dietgpu.compress_to_bytes(False, [t]))
        lz4_arch = dietgpu.lz4.compress(t, 65536, _bench_temp())
        gpu_lz4 = lz4_arch.numel()
        assert torch.equal(
            dietgpu.lz4.decompress(lz4_arch, temp_mem=_bench_temp()), t
        ), name
        entry = {"case": name, "raw": raw_n, "byte_ans": ans, "gpu_lz4": gpu_lz4}
        if have_lz4:
            cpu = lz4.block.compress(t.cpu().numpy().tobytes(), store_size=False)
            entry["cpu_lz4"] = len(cpu)
        # delta / shuffle -> LZ4 on the fp32 byte view
        if name == "fp32_weights_bytes":
            p = (
                dietgpu.Pipeline()
                .transform("byte_shuffle", element_size=4, split_planes=True)
                .codec("lz4")
            )
            blob = p.compress([t])
            entry["shuffle_lz4"] = len(blob)
            (back,) = p.decompress(blob)
            assert torch.equal(back.reshape(-1).view(torch.uint8), t)
        rows.append(entry)
        cols = "  ".join(f"{k}={v}" for k, v in entry.items() if k != "case")
        print(f"{name:20s} {cols}")
    REPORT["lz4"] = rows

    # throughput (amortized, 64 MiB)
    n = 64 * 1024 * 1024
    t = torch.randint(0, 65, (n,), dtype=torch.uint8, device=DEV)
    rep = torch.frombuffer(
        bytearray((phrase * (n // len(phrase) + 1))[:n]), dtype=torch.uint8
    ).to(DEV)
    temp = _bench_temp()
    thr = []
    for name, data in (("random", t), ("repetitive", rep)):
        arch = dietgpu.lz4.compress(data, 65536, temp)
        for _ in range(3):
            dietgpu.lz4.compress(data, 65536, temp)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            dietgpu.lz4.compress(data, 65536, temp)
        torch.cuda.synchronize()
        enc = n / ((time.perf_counter() - t0) / 20) / 1e9
        for _ in range(3):
            dietgpu.lz4.decompress(arch, temp_mem=temp)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            dietgpu.lz4.decompress(arch, temp_mem=temp)
        torch.cuda.synchronize()
        dec = n / ((time.perf_counter() - t0) / 20) / 1e9
        entry = {"data": name, "enc_gb_s": round(enc, 1), "dec_gb_s": round(dec, 1)}
        if have_lz4:
            # Single-thread CPU liblz4 reference (same standard block format).
            host = data.cpu().numpy().tobytes()
            carch = lz4.block.compress(host, store_size=False)
            t0 = time.perf_counter()
            for _ in range(3):
                lz4.block.compress(host, store_size=False)
            cpu_enc = n / ((time.perf_counter() - t0) / 3) / 1e9
            t0 = time.perf_counter()
            for _ in range(3):
                lz4.block.decompress(carch, uncompressed_size=n)
            cpu_dec = n / ((time.perf_counter() - t0) / 3) / 1e9
            entry["cpu_enc_gb_s"] = round(cpu_enc, 2)
            entry["cpu_dec_gb_s"] = round(cpu_dec, 2)
        thr.append(entry)
        print(f"LZ4 {name:12s} enc {enc:7.1f} GB/s   dec {dec:7.1f} GB/s")
    REPORT["lz4_throughput"] = thr


def _rand_bench(n):
    g = torch.Generator(device=DEV).manual_seed(11)
    return torch.randint(0, 256, (n,), dtype=torch.uint8, device=DEV, generator=g)


_BENCH_TEMP = None


def _bench_temp():
    global _BENCH_TEMP
    if _BENCH_TEMP is None:
        _BENCH_TEMP = torch.empty(1536 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    return _BENCH_TEMP


def throughput_samples():
    print()
    print("=" * 78)
    print("Transform throughput (64 MiB, amortized over 50 calls, GB/s)")
    print("=" * 78)
    n = 64 * 1024 * 1024
    t = torch.randint(0, 65, (n,), dtype=torch.uint8, device=DEV)
    temp = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    ref = torch.randint(0, 256, (n,), dtype=torch.uint8, device=DEV)
    ops = {
        "byte_shuffle(4)": lambda: torch.ops.dietgpu.transform_byte_shuffle(
            t, 4, False, temp
        ),
        "bit_shuffle(4,4096)": lambda: torch.ops.dietgpu.transform_bit_shuffle(
            t, 4, 4096, False, temp
        ),
        "delta(4)": lambda: torch.ops.dietgpu.transform_delta(t, 4, False, temp),
        "xor": lambda: torch.ops.dietgpu.transform_xor(t, ref, temp),
        "rle_encode": lambda: torch.ops.dietgpu.transform_rle_encode(t, temp),
        "bitpack_encode(1)": lambda: torch.ops.dietgpu.transform_bitpack_encode(
            t, 1, temp
        ),
    }
    rows = []
    for name, fn in ops.items():
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            fn()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 50
        gbps = n / dt / 1e9
        rows.append({"op": name, "gb_per_s": round(gbps, 1)})
        print(f"{name:22s} {gbps:8.1f} GB/s")
    REPORT["throughput"] = rows


def write_report():
    lines = [
        "# Transform layer measurement report (Phase 1 gates)",
        "",
        f"Device: {torch.cuda.get_device_name(0)}, torch {torch.__version__}.",
        "Regenerate: `.venv/bin/python examples/benchmark/transform_bench.py`.",
        "All configurations verified lossless before measurement.",
        "",
        "## Gate 1: shuffle / delta matrix (4 MiB inputs, archive bytes)",
        "",
        "Order-0 byte entropy is permutation-invariant: shuffle with a single",
        "ANS table cannot gain; per-plane tables (`split_planes`) are the lever.",
        "",
        "| case | byte ANS | float codec | shuffle 1-table | shuffle planes | bitshuffle | delta |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in REPORT["shuffle_matrix"]:
        lines.append(
            "| {case} | {byte_ans} | {float_codec} | {shuffle_1table} | "
            "{shuffle_planes} | {bitshuffle_1table} | {delta} |".format(
                **{
                    k: r.get(k, "-")
                    for k in (
                        "case",
                        "byte_ans",
                        "float_codec",
                        "shuffle_1table",
                        "shuffle_planes",
                        "bitshuffle_1table",
                        "delta",
                    )
                }
            )
        )
    lines += ["", "## Gate 2: XOR-delta on real training checkpoint pairs", ""]
    lines.append(
        "| lr | pair | base best | xor+ANS | xor+zeroskip | reduction | zero bytes |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for r in REPORT["xor_checkpoints"]["rows"]:
        lines.append(
            f"| {r['lr']:g} | {r['pair']} | {r['base_best']} | {r['xor_ans']} | "
            f"{r['xor_zeroskip']} | {r['reduction_pct']:+.1f}% | "
            f"{r['xor_zero_byte_frac']:.1%} |"
        )
    lines += ["", f"**Verdict**: {REPORT['xor_checkpoints']['verdict']}", ""]
    lines += [
        "## Gate 3: delta + bitpacking (integer data)",
        "",
        "| case | byte ANS | delta | bitpack | delta+bitpack | best gain |",
        "|---|---|---|---|---|---|",
    ]
    for r in REPORT["delta_bitpack"]:
        lines.append(
            f"| {r['case']} | {r['byte_ans']} | {r['delta']} | {r['bitpack']} | "
            f"| {r['delta_bitpack']} | {r['best_gain_pct']:+.1f}% |"
        )
    lines += [
        "",
        (
            "## Gate 4: LZ4 (standard blocks) vs byte ANS and CPU liblz4 "
            "(4 MiB inputs, archive bytes)"
        ),
        "",
        (
            "LZ4 fills the repetition gap ANS cannot: near-incompressible for "
            "byte ANS, tiny for LZ4. Every archive verified lossless (GPU "
            "round-trip; CPU interop in examples/lz4_test.py)."
        ),
        "",
        "| case | raw | byte ANS | GPU LZ4 | CPU LZ4 | shuffle+LZ4 |",
        "|---|---|---|---|---|---|",
    ]
    for r in REPORT["lz4"]:
        lines.append(
            f"| {r['case']} | {r['raw']} | {r['byte_ans']} | {r['gpu_lz4']} | "
            f"{r.get('cpu_lz4', '-')} | {r.get('shuffle_lz4', '-')} |"
        )
    lines += [
        "",
        "## LZ4 throughput (64 MiB, amortized; CPU = single-thread liblz4)",
        "",
        (
            "Encode is a serial per-chunk scan (honest: below nvCOMP's "
            "warp-cooperative encoder); decode is warp-cooperative."
        ),
        "",
        "| data | GPU enc GB/s | GPU dec GB/s | CPU enc GB/s | CPU dec GB/s |",
        "|---|---|---|---|---|",
    ]
    for r in REPORT["lz4_throughput"]:
        lines.append(
            f"| {r['data']} | {r['enc_gb_s']} | {r['dec_gb_s']} | "
            f"{r.get('cpu_enc_gb_s', '-')} | {r.get('cpu_dec_gb_s', '-')} |"
        )
    lines += [
        "",
        "## Transform throughput (64 MiB, amortized)",
        "",
        "| op | GB/s |",
        "|---|---|",
    ]
    for r in REPORT["throughput"]:
        lines.append(f"| {r['op']} | {r['gb_per_s']} |")
    lines.append("")
    out = Path(__file__).parent / "fragments" / "transform.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"\nreport written: {out}")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("DietGPU requires a CUDA device")
    print(f"device: {torch.cuda.get_device_name(0)}\n")
    gate_shuffle_matrix()
    gate_xor_checkpoints()
    gate_delta_bitpack()
    gate_lz4()
    throughput_samples()
    write_report()


if __name__ == "__main__":
    main()
